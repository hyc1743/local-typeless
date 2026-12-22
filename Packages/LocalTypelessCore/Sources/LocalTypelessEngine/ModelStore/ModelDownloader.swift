import CryptoKit
import Foundation

/// Immutable progress snapshot emitted while downloading or verifying a model bundle.
public struct DownloadProgress: Sendable, Equatable {
    public let kind: ModelKind
    public let fileName: String
    public let completedFiles: Int
    public let totalFiles: Int
    public let completedBytes: Int64
    public let totalBytes: Int64
    public let bytesPerSecond: Double
    public let isVerifying: Bool
    public let isComplete: Bool
    public let errorMessage: String?

    public var fractionCompleted: Double {
        guard totalBytes > 0 else { return isComplete ? 1.0 : 0.0 }
        return min(1.0, max(0.0, Double(completedBytes) / Double(totalBytes)))
    }

    public init(
        kind: ModelKind,
        fileName: String,
        completedFiles: Int,
        totalFiles: Int,
        completedBytes: Int64,
        totalBytes: Int64,
        bytesPerSecond: Double,
        isVerifying: Bool,
        isComplete: Bool,
        errorMessage: String?
    ) {
        self.kind = kind
        self.fileName = fileName
        self.completedFiles = completedFiles
        self.totalFiles = totalFiles
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
        self.bytesPerSecond = bytesPerSecond
        self.isVerifying = isVerifying
        self.isComplete = isComplete
        self.errorMessage = errorMessage
    }
}

/// Errors thrown by `ModelDownloader`.
public enum ModelDownloaderError: Error, LocalizedError, Sendable {
    case invalidURL(String)
    case httpError(statusCode: Int, file: String)
    case sizeMismatch(file: String, expected: Int64, actual: Int64)
    case checksumMismatch(file: String, expected: String, actual: String)
    case cancelled
    case ioError(String)

    public var errorDescription: String? {
        switch self {
        case .invalidURL(let url):
            return "Invalid Hugging Face download URL: \(url)"
        case .httpError(let code, let file):
            return "HTTP \(code) while downloading \(file)."
        case .sizeMismatch(let file, let expected, let actual):
            return "Size mismatch for \(file): expected \(expected) bytes, got \(actual) bytes."
        case .checksumMismatch(let file, let expected, let actual):
            return "SHA-256 mismatch for \(file): expected \(expected.prefix(12))..., got \(actual.prefix(12))..."
        case .cancelled:
            return "Download cancelled."
        case .ioError(let message):
            return "Storage error: \(message)"
        }
    }
}

/// Resumable, streaming, SHA-256-verifying model downloader backed by `URLSession` and `CryptoKit`.
///
/// Writes models under `Application Support/LocalTypelessModels/<folderName>/` with
/// `isExcludedFromBackup = true` so multi-GB model bundles do not consume iCloud backup quota.
public final class ModelDownloader: @unchecked Sendable {
    /// Apple Core AI compilation cache can be evicted below ~15 GB free disk space.
    public static let recommendedFreeDiskBytes: Int64 = 15 * 1024 * 1024 * 1024
    private static let hashChunkBytes = 1_048_576 // 1 MB streaming chunks
    private static let maxAttemptsPerFile = 3

    public let rootDirectory: URL
    private let sessionConfiguration: URLSessionConfiguration
    private let lock = NSLock()
    private var activeCancellers: [ModelKind: @Sendable () -> Void] = [:]
    private var cancelledKinds: Set<ModelKind> = []

    public init(rootDirectory: URL? = nil, sessionConfiguration: URLSessionConfiguration? = nil) {
        if let rootDirectory {
            self.rootDirectory = rootDirectory
        } else {
            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            self.rootDirectory = appSupport.appendingPathComponent("LocalTypelessModels", isDirectory: true)
        }

        if let sessionConfiguration {
            self.sessionConfiguration = sessionConfiguration
        } else {
            let config = URLSessionConfiguration.default
            config.waitsForConnectivity = true
            config.timeoutIntervalForRequest = 60
            config.timeoutIntervalForResource = 3600
            self.sessionConfiguration = config
        }
    }

    // MARK: - Storage & Disk Inspection

    public func modelDirectory(for kind: ModelKind) -> URL {
        rootDirectory.appendingPathComponent(ModelManifest.spec(for: kind).folderName, isDirectory: true)
    }

    /// Returns `true` when every required file in the manifest exists locally with the exact expected byte size.
    public func isInstalled(_ kind: ModelKind) -> Bool {
        let spec = ModelManifest.spec(for: kind)
        let dir = modelDirectory(for: kind)

        for file in spec.files {
            let url = dir.appendingPathComponent(file.relativePath)
            guard let size = fileSize(at: url),
                  size == file.expectedBytes else {
                return false
            }
        }
        return true
    }

    /// Total bytes currently stored on disk inside the model's directory (including any partial `.part` files).
    public func installedBytes(_ kind: ModelKind) -> Int64 {
        let dir = modelDirectory(for: kind)
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.path),
              let enumerator = fm.enumerator(at: dir, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true,
                  let size = values.fileSize else {
                continue
            }
            total += Int64(size)
        }
        return total
    }

    /// Deletes all downloaded and partial files for `kind`, cancelling any active download first.
    public func deleteModel(_ kind: ModelKind) throws {
        cancel(kind)
        let dir = modelDirectory(for: kind)
        let fm = FileManager.default
        if fm.fileExists(atPath: dir.path) {
            try fm.removeItem(at: dir)
        }
    }

    /// Returns available disk capacity in bytes, preferring important-usage capacity on Apple platforms.
    public static func availableDiskBytes() -> Int64 {
        let homeURL = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        if let values = try? homeURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let bytes = values.volumeAvailableCapacityForImportantUsage,
           bytes > 0 {
            return bytes
        }
        if let values = try? homeURL.resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let bytes = values.volumeAvailableCapacity {
            return Int64(bytes)
        }
        return 0
    }

    /// Deletes `coreai-cache` directories under `Caches` and `Application Support` to recover from stale ANE cache `nilError`.
    public static func clearCoreAICache() throws {
        let fm = FileManager.default
        let searchDirs: [FileManager.SearchPathDirectory] = [.cachesDirectory, .applicationSupportDirectory]
        for searchDir in searchDirs {
            guard let base = fm.urls(for: searchDir, in: .userDomainMask).first else { continue }
            let cacheURL = base.appendingPathComponent("coreai-cache", isDirectory: true)
            if fm.fileExists(atPath: cacheURL.path) {
                try fm.removeItem(at: cacheURL)
            }
        }
    }

    // MARK: - Cancellation

    public func cancel(_ kind: ModelKind) {
        lock.lock()
        cancelledKinds.insert(kind)
        let canceller = activeCancellers.removeValue(forKey: kind)
        lock.unlock()
        canceller?()
    }

    public func cancelAll() {
        lock.lock()
        for kind in ModelKind.allCases {
            cancelledKinds.insert(kind)
        }
        let cancellers = Array(activeCancellers.values)
        activeCancellers.removeAll()
        lock.unlock()
        for canceller in cancellers {
            canceller()
        }
    }

    // MARK: - Resumable Download & Verify

    /// Downloads every file for `kind` with HTTP `Range` resumption, exponential retry backoff,
    /// and streaming 1 MB SHA-256 verification.
    public func download(
        _ kind: ModelKind,
        baseURL: String = ModelManifest.defaultHuggingFaceBaseURL,
        onProgress: @escaping @Sendable (DownloadProgress) -> Void
    ) async throws {
        let spec = ModelManifest.spec(for: kind)
        let modelDir = modelDirectory(for: kind)
        let totalFiles = spec.files.count
        let totalBytes = spec.totalBytes

        _ = lock.withLock {
            cancelledKinds.remove(kind)
        }

        do {
            try ensureExcludedDirectory(at: rootDirectory)
            try ensureExcludedDirectory(at: modelDir)
        } catch {
            let msg = error.localizedDescription
            onProgress(DownloadProgress(
                kind: kind,
                fileName: "",
                completedFiles: 0,
                totalFiles: totalFiles,
                completedBytes: 0,
                totalBytes: totalBytes,
                bytesPerSecond: 0,
                isVerifying: false,
                isComplete: false,
                errorMessage: msg
            ))
            throw error
        }

        let startTime = Date()
        var completedFiles = 0
        var completedBytesBeforeCurrent: Int64 = 0
        var downloadedInThisSession: Int64 = 0

        for file in spec.files {
            try checkCancelled(kind)

            let destURL = modelDir.appendingPathComponent(file.relativePath)
            let partURL = destURL.appendingPathExtension("part")
            let parentDir = destURL.deletingLastPathComponent()
            try ensureExcludedDirectory(at: parentDir)

            // Skip already-installed files matching exact byte count.
            if let existingSize = fileSize(at: destURL), existingSize == file.expectedBytes {
                completedFiles += 1
                completedBytesBeforeCurrent += file.expectedBytes
                onProgress(DownloadProgress(
                    kind: kind,
                    fileName: file.relativePath,
                    completedFiles: completedFiles,
                    totalFiles: totalFiles,
                    completedBytes: completedBytesBeforeCurrent,
                    totalBytes: totalBytes,
                    bytesPerSecond: speed(bytes: downloadedInThisSession, since: startTime),
                    isVerifying: false,
                    isComplete: false,
                    errorMessage: nil
                ))
                continue
            }

            guard let url = spec.downloadURL(for: file, baseURL: baseURL) else {
                let err = ModelDownloaderError.invalidURL("\(baseURL)/\(spec.repoID)/\(file.relativePath)")
                onProgress(DownloadProgress(
                    kind: kind,
                    fileName: file.relativePath,
                    completedFiles: completedFiles,
                    totalFiles: totalFiles,
                    completedBytes: completedBytesBeforeCurrent,
                    totalBytes: totalBytes,
                    bytesPerSecond: 0,
                    isVerifying: false,
                    isComplete: false,
                    errorMessage: err.localizedDescription
                ))
                throw err
            }

            var lastError: Error?
            var succeeded = false

            for attempt in 1...Self.maxAttemptsPerFile {
                try checkCancelled(kind)
                do {
                    let priorPartSize = fileSize(at: partURL) ?? 0
                    if priorPartSize > file.expectedBytes {
                        try? FileManager.default.removeItem(at: partURL)
                    }

                    let resumeOffset = fileSize(at: partURL) ?? 0
                    if resumeOffset < file.expectedBytes {
                        let baseCompleted = completedBytesBeforeCurrent
                        let sessionStartBytes = downloadedInThisSession
                        let completedFilesSnapshot = completedFiles
                        let tracker = FileProgressTracker(initialBytes: resumeOffset)

                        try await downloadFileWithResume(
                            kind: kind,
                            url: url,
                            relativePath: file.relativePath,
                            partURL: partURL,
                            expectedBytes: file.expectedBytes,
                            initialOffset: resumeOffset
                        ) { currentFileBytes, isReset in
                            let now = Date()
                            let shouldEmit = tracker.record(
                                bytes: currentFileBytes,
                                isReset: isReset,
                                now: now,
                                force: currentFileBytes == file.expectedBytes
                            )

                            if shouldEmit {
                                let base = isReset ? sessionStartBytes : sessionStartBytes + max(0, currentFileBytes - resumeOffset)
                                let sessionDelta = isReset ? (base + currentFileBytes) : base
                                onProgress(DownloadProgress(
                                    kind: kind,
                                    fileName: file.relativePath,
                                    completedFiles: completedFilesSnapshot,
                                    totalFiles: totalFiles,
                                    completedBytes: baseCompleted + min(currentFileBytes, file.expectedBytes),
                                    totalBytes: totalBytes,
                                    bytesPerSecond: Self.computeSpeed(bytes: max(0, sessionDelta), since: startTime),
                                    isVerifying: false,
                                    isComplete: false,
                                    errorMessage: nil
                                ))
                            }
                        }

                        let snapshot = tracker.snapshot()
                        let fileDelta = snapshot.didReset ? snapshot.bytes : max(0, snapshot.bytes - resumeOffset)
                        downloadedInThisSession += fileDelta
                    }

                    try checkCancelled(kind)

                    // Verify exact byte size.
                    let actualBytes = fileSize(at: partURL) ?? 0
                    guard actualBytes == file.expectedBytes else {
                        try? FileManager.default.removeItem(at: partURL)
                        throw ModelDownloaderError.sizeMismatch(
                            file: file.relativePath,
                            expected: file.expectedBytes,
                            actual: actualBytes
                        )
                    }

                    // Stream SHA-256 verification when digest is provided in manifest.
                    if let expectedDigest = file.sha256?.lowercased() {
                        onProgress(DownloadProgress(
                            kind: kind,
                            fileName: file.relativePath,
                            completedFiles: completedFiles,
                            totalFiles: totalFiles,
                            completedBytes: completedBytesBeforeCurrent + file.expectedBytes,
                            totalBytes: totalBytes,
                            bytesPerSecond: speed(bytes: downloadedInThisSession, since: startTime),
                            isVerifying: true,
                            isComplete: false,
                            errorMessage: nil
                        ))

                        let actualDigest = try Self.streamingSHA256Hex(of: partURL)
                        guard actualDigest == expectedDigest else {
                            try? FileManager.default.removeItem(at: partURL)
                            throw ModelDownloaderError.checksumMismatch(
                                file: file.relativePath,
                                expected: expectedDigest,
                                actual: actualDigest
                            )
                        }
                    }

                    // Atomically place verified file into final destination.
                    let fm = FileManager.default
                    if fm.fileExists(atPath: destURL.path) {
                        try fm.removeItem(at: destURL)
                    }
                    try fm.moveItem(at: partURL, to: destURL)
                    Self.markExcludedFromBackup(destURL)
                    succeeded = true
                    break
                } catch is CancellationError {
                    let err = ModelDownloaderError.cancelled
                    onProgress(DownloadProgress(
                        kind: kind,
                        fileName: file.relativePath,
                        completedFiles: completedFiles,
                        totalFiles: totalFiles,
                        completedBytes: completedBytesBeforeCurrent,
                        totalBytes: totalBytes,
                        bytesPerSecond: 0,
                        isVerifying: false,
                        isComplete: false,
                        errorMessage: err.localizedDescription
                    ))
                    throw err
                } catch ModelDownloaderError.cancelled {
                    onProgress(DownloadProgress(
                        kind: kind,
                        fileName: file.relativePath,
                        completedFiles: completedFiles,
                        totalFiles: totalFiles,
                        completedBytes: completedBytesBeforeCurrent,
                        totalBytes: totalBytes,
                        bytesPerSecond: 0,
                        isVerifying: false,
                        isComplete: false,
                        errorMessage: ModelDownloaderError.cancelled.localizedDescription
                    ))
                    throw ModelDownloaderError.cancelled
                } catch {
                    lastError = error
                    if attempt < Self.maxAttemptsPerFile {
                        let backoffSeconds = UInt64(1 << (attempt - 1)) // 1s, 2s
                        try? await Task.sleep(nanoseconds: backoffSeconds * 1_000_000_000)
                    }
                }
            }

            if !succeeded {
                let err = lastError ?? ModelDownloaderError.ioError("Failed downloading \(file.relativePath)")
                onProgress(DownloadProgress(
                    kind: kind,
                    fileName: file.relativePath,
                    completedFiles: completedFiles,
                    totalFiles: totalFiles,
                    completedBytes: completedBytesBeforeCurrent,
                    totalBytes: totalBytes,
                    bytesPerSecond: 0,
                    isVerifying: false,
                    isComplete: false,
                    errorMessage: err.localizedDescription
                ))
                throw err
            }

            completedFiles += 1
            completedBytesBeforeCurrent += file.expectedBytes
        }

        onProgress(DownloadProgress(
            kind: kind,
            fileName: "",
            completedFiles: completedFiles,
            totalFiles: totalFiles,
            completedBytes: totalBytes,
            totalBytes: totalBytes,
            bytesPerSecond: speed(bytes: downloadedInThisSession, since: startTime),
            isVerifying: false,
            isComplete: true,
            errorMessage: nil
        ))
    }

    /// Computes SHA-256 hex digest of a file using 1 MB streaming chunks (constant low memory footprint).
    public static func streamingSHA256Hex(of fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }

        var hasher = SHA256()
        while true {
            var shouldStop = false
            try autoreleasepool {
                guard let chunk = try handle.read(upToCount: hashChunkBytes), !chunk.isEmpty else {
                    shouldStop = true
                    return
                }
                hasher.update(data: chunk)
            }
            if shouldStop { break }
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Private Helpers

    private func downloadFileWithResume(
        kind: ModelKind,
        url: URL,
        relativePath: String,
        partURL: URL,
        expectedBytes: Int64,
        initialOffset: Int64,
        onBytes: @escaping @Sendable (_ totalFileBytes: Int64, _ didResetToZero: Bool) -> Void
    ) async throws {
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.cachePolicy = .reloadIgnoringLocalCacheData
        if initialOffset > 0 {
            request.setValue("bytes=\(initialOffset)-", forHTTPHeaderField: "Range")
        }

        let transfer = SingleFileDownloadTransfer(
            relativePath: relativePath,
            partURL: partURL,
            expectedBytes: expectedBytes,
            initialOffset: initialOffset,
            onBytes: onBytes
        )

        let alreadyCancelled: Bool = lock.withLock {
            let cancelled = cancelledKinds.contains(kind)
            if !cancelled {
                activeCancellers[kind] = { transfer.cancel() }
            }
            return cancelled
        }

        if alreadyCancelled {
            throw ModelDownloaderError.cancelled
        }

        defer {
            _ = lock.withLock {
                activeCancellers.removeValue(forKey: kind)
            }
        }

        try await withTaskCancellationHandler {
            try await transfer.run(request: request, configuration: sessionConfiguration)
        } onCancel: {
            transfer.cancel()
        }
    }

    private func checkCancelled(_ kind: ModelKind) throws {
        if Task.isCancelled {
            throw ModelDownloaderError.cancelled
        }
        lock.lock()
        let isCancelled = cancelledKinds.contains(kind)
        lock.unlock()
        if isCancelled {
            throw ModelDownloaderError.cancelled
        }
    }

    private func fileSize(at url: URL) -> Int64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let number = attrs[.size] as? NSNumber else {
            return nil
        }
        return number.int64Value
    }

    private func ensureExcludedDirectory(at url: URL) throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: url.path) {
            try fm.createDirectory(at: url, withIntermediateDirectories: true)
        }
        Self.markExcludedFromBackup(url)
    }

    private static func markExcludedFromBackup(_ url: URL) {
        var mutableURL = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutableURL.setResourceValues(values)
    }

    private func speed(bytes: Int64, since start: Date) -> Double {
        Self.computeSpeed(bytes: bytes, since: start)
    }

    private static func computeSpeed(bytes: Int64, since start: Date) -> Double {
        let elapsed = Date().timeIntervalSince(start)
        guard elapsed > 0.01, bytes > 0 else { return 0 }
        return Double(bytes) / elapsed
    }
}

/// Thread-safe per-file progress throttle and byte counter (avoids mutable `@Sendable` captures).
private final class FileProgressTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var lastReported: Date = .distantPast
    private var latestBytes: Int64
    private var didReset: Bool = false

    init(initialBytes: Int64) {
        self.latestBytes = initialBytes
    }

    func record(bytes: Int64, isReset: Bool, now: Date, force: Bool) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        latestBytes = bytes
        if isReset {
            didReset = true
        }
        if force || now.timeIntervalSince(lastReported) >= 0.12 {
            lastReported = now
            return true
        }
        return false
    }

    func snapshot() -> (bytes: Int64, didReset: Bool) {
        lock.lock()
        defer { lock.unlock() }
        return (latestBytes, didReset)
    }
}

/// Per-file streaming `URLSessionDataDelegate` that appends directly to a `.part` file on disk.
private final class SingleFileDownloadTransfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let relativePath: String
    private let partURL: URL
    private let expectedBytes: Int64
    private let initialOffset: Int64
    private let onBytes: @Sendable (_ totalFileBytes: Int64, _ didResetToZero: Bool) -> Void

    private let lock = NSLock()
    private var session: URLSession?
    private var task: URLSessionDataTask?
    private var fileHandle: FileHandle?
    private var writtenBytes: Int64
    private var didReset = false
    private var didResume = false
    private var cancelled = false
    private var completedRangeAlready = false
    private var continuation: CheckedContinuation<Void, Error>?

    init(
        relativePath: String,
        partURL: URL,
        expectedBytes: Int64,
        initialOffset: Int64,
        onBytes: @escaping @Sendable (_ totalFileBytes: Int64, _ didResetToZero: Bool) -> Void
    ) {
        self.relativePath = relativePath
        self.partURL = partURL
        self.expectedBytes = expectedBytes
        self.initialOffset = initialOffset
        self.writtenBytes = initialOffset
        self.onBytes = onBytes
    }

    func run(request: URLRequest, configuration: URLSessionConfiguration) async throws {
        try await withCheckedThrowingContinuation { cont in
            let queue = OperationQueue()
            queue.maxConcurrentOperationCount = 1
            queue.qualityOfService = .utility

            let urlSession = URLSession(configuration: configuration, delegate: self, delegateQueue: queue)
            let dataTask = urlSession.dataTask(with: request)

            lock.lock()
            self.continuation = cont
            self.session = urlSession
            self.task = dataTask
            let shouldCancelNow = self.cancelled
            lock.unlock()

            if shouldCancelNow {
                finish(with: .failure(ModelDownloaderError.cancelled))
            } else {
                dataTask.resume()
            }
        }
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let activeTask = task
        lock.unlock()
        activeTask?.cancel()
    }

    private func finish(with result: Result<Void, Error>) {
        lock.lock()
        guard !didResume else {
            lock.unlock()
            return
        }
        didResume = true
        let handle = fileHandle
        fileHandle = nil
        let cont = continuation
        continuation = nil
        let urlSession = session
        session = nil
        task = nil
        lock.unlock()

        try? handle?.synchronize()
        try? handle?.close()
        urlSession?.invalidateAndCancel()

        if let cont {
            switch result {
            case .success:
                cont.resume(returning: ())
            case .failure(let error):
                cont.resume(throwing: error)
            }
        }
    }

    // MARK: - URLSessionDataDelegate

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            finish(with: .failure(ModelDownloaderError.ioError("Non-HTTP response for \(relativePath).")))
            return
        }

        let status = http.statusCode
        let fm = FileManager.default

        if status == 416 && initialOffset == expectedBytes {
            lock.lock()
            completedRangeAlready = true
            lock.unlock()
            completionHandler(.cancel)
            finish(with: .success(()))
            return
        }

        if status == 416 {
            try? fm.removeItem(at: partURL)
            completionHandler(.cancel)
            finish(with: .failure(ModelDownloaderError.httpError(statusCode: status, file: relativePath)))
            return
        }

        guard status == 200 || status == 206 else {
            completionHandler(.cancel)
            finish(with: .failure(ModelDownloaderError.httpError(statusCode: status, file: relativePath)))
            return
        }

        do {
            let handle: FileHandle
            if status == 206 && initialOffset > 0 && fm.fileExists(atPath: partURL.path) {
                handle = try FileHandle(forWritingTo: partURL)
                try handle.seekToEnd()
                lock.lock()
                fileHandle = handle
                writtenBytes = initialOffset
                didReset = false
                lock.unlock()
            } else {
                // 200 OK (server ignored Range or fresh download): truncate and start from 0.
                if fm.fileExists(atPath: partURL.path) {
                    try fm.removeItem(at: partURL)
                }
                fm.createFile(atPath: partURL.path, contents: nil)
                handle = try FileHandle(forWritingTo: partURL)
                lock.lock()
                fileHandle = handle
                writtenBytes = 0
                didReset = initialOffset > 0
                lock.unlock()
            }
            completionHandler(.allow)
        } catch {
            completionHandler(.cancel)
            finish(with: .failure(ModelDownloaderError.ioError(error.localizedDescription)))
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.lock()
        guard let handle = fileHandle, !didResume else {
            lock.unlock()
            return
        }
        let resetFlag = didReset
        lock.unlock()

        do {
            try handle.write(contentsOf: data)
            lock.lock()
            writtenBytes += Int64(data.count)
            let total = writtenBytes
            lock.unlock()
            onBytes(total, resetFlag)
        } catch {
            dataTask.cancel()
            finish(with: .failure(ModelDownloaderError.ioError(error.localizedDescription)))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lock.lock()
        let wasCancelled = cancelled
        let wasRangeDone = completedRangeAlready
        lock.unlock()

        if wasRangeDone {
            finish(with: .success(()))
            return
        }
        if wasCancelled {
            finish(with: .failure(ModelDownloaderError.cancelled))
            return
        }
        if let error {
            let nsErr = error as NSError
            if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
                finish(with: .failure(ModelDownloaderError.cancelled))
            } else {
                finish(with: .failure(error))
            }
            return
        }
        finish(with: .success(()))
    }
}

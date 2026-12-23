import AVFoundation
import Foundation
import LocalTypelessIPC

/// Errors thrown by `AudioCaptureService`.
public enum AudioCaptureError: Error, LocalizedError, Sendable {
    case permissionDenied
    case invalidInputFormat
    case converterCreationFailed
    case engineStartFailed(String)

    public var errorDescription: String? {
        switch self {
        case .permissionDenied:
            return "Microphone permission was denied."
        case .invalidInputFormat:
            return "Audio input format has zero sample rate or channel count."
        case .converterCreationFailed:
            return "Unable to create 16 kHz mono audio resampler."
        case .engineStartFailed(let message):
            return "Audio engine failed to start: \(message)"
        }
    }
}

/// Diagnostic telemetry snapshot captured from `AudioCaptureService`.
public struct AudioCaptureStats: Codable, Sendable, Equatable {
    public let tapCallbackCount: Int
    public let capturedSampleCount: Int
    public let durationSeconds: Double
    public let rms: Float
    public let peak: Float
    public let maxWindowRMS: Float
    public let routeChangeCount: Int
    public let lastRouteReason: String
    public let conversionErrorCount: Int
    public let lastConversionError: String?
    public let inputFormatDescription: String

    public init(
        tapCallbackCount: Int = 0,
        capturedSampleCount: Int = 0,
        durationSeconds: Double = 0,
        rms: Float = 0,
        peak: Float = 0,
        maxWindowRMS: Float = 0,
        routeChangeCount: Int = 0,
        lastRouteReason: String = "none",
        conversionErrorCount: Int = 0,
        lastConversionError: String? = nil,
        inputFormatDescription: String = "unknown"
    ) {
        self.tapCallbackCount = tapCallbackCount
        self.capturedSampleCount = capturedSampleCount
        self.durationSeconds = durationSeconds
        self.rms = rms
        self.peak = peak
        self.maxWindowRMS = maxWindowRMS
        self.routeChangeCount = routeChangeCount
        self.lastRouteReason = lastRouteReason
        self.conversionErrorCount = conversionErrorCount
        self.lastConversionError = lastConversionError
        self.inputFormatDescription = inputFormatDescription
    }
}

/// Manages 16 kHz mono PCM capture, resampling, dBFS metering, windowed silence gating,
/// and a zero-amplitude keep-alive loop for background ANE dictation (`UIBackgroundModes: audio`).
public final class AudioCaptureService: @unchecked Sendable {
    public static let targetSampleRate: Double = 16_000
    public static let hardMaxSeconds: Double = 30.0
    public static let defaultMaxClipSeconds: Double = 18.0
    public static let defaultSilenceThreshold: Float = 0.002
    public static let defaultSilencePeakThreshold: Float = 0.015

    private static let minLevelIntervalSeconds: CFAbsoluteTime = 1.0 / 18.0

    private let lock = NSLock()
    /// Dedicated lock guarding `AVAudioConverter` so route changes and tap callbacks never race.
    private let converterLock = NSLock()
    private let engine = AVAudioEngine()
    private let silentPlayerNode = AVAudioPlayerNode()
    private let targetFormat: AVAudioFormat

    private var converter: AVAudioConverter?
    private var converterInputFormat: AVAudioFormat?
    private var converterNeedsRebuild = false

    private var isSilentNodeAttached = false
    private var isTapInstalled = false
    private var isKeepAliveActive = false
    private var isRecordingActive = false
    private var isSessionActive = false
    private var didStartEngineWithInput = false
    private var didFireMaxClipCallback = false

    private var maxClipSamples: Int = Int(defaultMaxClipSeconds * targetSampleRate)
    private let hardMaxSamples: Int = Int(hardMaxSeconds * targetSampleRate)
    private var sampleBuffer: [Float] = []
    private var smoothedLevel: Float = 0.0
    private var lastLevelDispatchTime: CFAbsoluteTime = 0

    // Per-recording diagnostics
    private var tapCallbackCount: Int = 0
    private var routeChangeCount: Int = 0
    private var lastRouteReason: String = "none"
    private var conversionErrorCount: Int = 0
    private var lastConversionError: String?
    private var inputFormatDescription: String = "unknown"

    private var idleTimerWorkItem: DispatchWorkItem?
    private var idleTimeoutMinutes: Int = 15
    private var observerTokens: [NSObjectProtocol] = []

    /// Fired with smoothed dBFS level normalized to `[0, 1]` (throttled to ~18 Hz).
    public var onLevelUpdate: (@Sendable (Float) -> Void)?
    /// Fired when newly resampled 16 kHz mono samples arrive.
    public var onSamplesAppended: (@Sendable ([Float]) -> Void)?
    /// Fired once when the active clip reaches `maxClipSeconds`.
    public var onMaxClipDurationReached: (@Sendable () -> Void)?
    /// Fired when audio session interruption begins (`true`) or ends (`false`).
    public var onInterruption: (@Sendable (Bool) -> Void)?
    /// Fired when the warm keep-alive session auto-stops after idling.
    public var onIdleTimeout: (@Sendable () -> Void)?
    /// Fired when audio route changes (e.g., Bluetooth headset connected/disconnected).
    public var onRouteChange: (@Sendable () -> Void)?

    public init() {
        self.targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Self.targetSampleRate,
            channels: 1,
            interleaved: false
        )!
        self.sampleBuffer.reserveCapacity(Int(Self.defaultMaxClipSeconds * Self.targetSampleRate))
        registerNotifications()
    }

    deinit {
        _ = stopRecordingInternalWithStats()
        stopWarmKeepAlive()
        let center = NotificationCenter.default
        for token in observerTokens {
            center.removeObserver(token)
        }
    }

    // MARK: - Static Audio Utilities

    /// Computes RMS amplitude for a slice of normalized Float32 PCM samples (treating non-finite values as 0).
    public static func computeRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSquares: Double = 0
        for s in samples where s.isFinite {
            let d = Double(s)
            sumSquares += d * d
        }
        return Float(sqrt(sumSquares / Double(samples.count)))
    }

    /// Computes overall RMS, absolute peak, and maximum 100 ms windowed RMS (50% overlap).
    public static func computeMetrics(
        _ samples: [Float],
        sampleRate: Double = 16_000
    ) -> (rms: Float, peak: Float, maxWindowRMS: Float) {
        guard !samples.isEmpty else { return (0, 0, 0) }
        let safeRate = (sampleRate.isFinite && sampleRate > 0) ? sampleRate : targetSampleRate
        let windowSize = max(1, Int(safeRate * 0.1))

        var sumSquares: Double = 0
        var peak: Float = 0
        for s in samples {
            guard s.isFinite else { continue }
            let absVal = abs(s)
            if absVal > peak {
                peak = absVal
            }
            let d = Double(s)
            sumSquares += d * d
        }
        let rms = Float(sqrt(sumSquares / Double(samples.count)))

        let maxWindowRMS: Float
        if samples.count <= windowSize {
            maxWindowRMS = rms
        } else {
            let hop = max(1, windowSize / 2)
            var bestWindowSum: Double = 0
            var start = 0
            let lastValidStart = samples.count - windowSize
            while start <= lastValidStart {
                var winSum: Double = 0
                let end = start + windowSize
                for i in start..<end {
                    let s = samples[i]
                    if s.isFinite {
                        let d = Double(s)
                        winSum += d * d
                    }
                }
                if winSum > bestWindowSum {
                    bestWindowSum = winSum
                }
                start += hop
            }
            // Ensure the final trailing window is always evaluated.
            if start - hop < lastValidStart {
                var winSum: Double = 0
                for i in lastValidStart..<samples.count {
                    let s = samples[i]
                    if s.isFinite {
                        let d = Double(s)
                        winSum += d * d
                    }
                }
                if winSum > bestWindowSum {
                    bestWindowSum = winSum
                }
            }
            maxWindowRMS = Float(sqrt(bestWindowSum / Double(windowSize)))
        }

        return (rms: rms, peak: peak, maxWindowRMS: maxWindowRMS)
    }

    /// Returns `true` when peak 100 ms windowed RMS stays below `threshold` AND absolute peak is below `0.015`.
    /// Avoids falsely rejecting quiet iPhone speech buffered with leading/trailing silence.
    public static func isSilent(
        _ samples: [Float],
        threshold: Float = defaultSilenceThreshold
    ) -> Bool {
        guard !samples.isEmpty else { return true }
        let metrics = computeMetrics(samples, sampleRate: targetSampleRate)
        return metrics.maxWindowRMS < threshold && metrics.peak < defaultSilencePeakThreshold
    }

    /// Maps RMS amplitude to a responsive `[0, 1]` dBFS meter level (`-52 dBFS .. -10 dBFS -> 0 .. 1`).
    public static func meterLevel(rms: Float) -> Float {
        guard rms.isFinite, rms > 1e-6 else { return 0 }
        let db = 20.0 * log10f(rms)
        return min(1.0, max(0.0, (db + 52.0) / 42.0))
    }

    /// Requests microphone permission safely on iOS 27 and macOS 27.
    public static func requestMicrophonePermission() async -> Bool {
        #if os(iOS)
        return await AVAudioApplication.requestRecordPermission()
        #else
        return await AVCaptureDevice.requestAccess(for: .audio)
        #endif
    }

    // MARK: - State Accessors

    public var isRecording: Bool {
        lock.withLock { isRecordingActive }
    }

    public var isWarmKeepAliveRunning: Bool {
        lock.withLock { isKeepAliveActive }
    }

    public var currentLevel: Float {
        lock.withLock { smoothedLevel }
    }

    /// Returns a snapshot copy of currently captured 16 kHz mono samples.
    public func rollingSamples() -> [Float] {
        lock.withLock { sampleBuffer }
    }

    public func recordedDurationSeconds() -> Double {
        lock.withLock { Double(sampleBuffer.count) / Self.targetSampleRate }
    }

    /// Returns live diagnostic stats for the current or most recently stopped recording.
    public func currentStats() -> AudioCaptureStats {
        let snapshot = lock.withLock {
            (
                samples: sampleBuffer,
                tapCallbackCount: tapCallbackCount,
                routeChangeCount: routeChangeCount,
                lastRouteReason: lastRouteReason,
                conversionErrorCount: conversionErrorCount,
                lastConversionError: lastConversionError,
                inputFormatDescription: inputFormatDescription
            )
        }
        return Self.buildStats(
            samples: snapshot.samples,
            tapCallbackCount: snapshot.tapCallbackCount,
            routeChangeCount: snapshot.routeChangeCount,
            lastRouteReason: snapshot.lastRouteReason,
            conversionErrorCount: snapshot.conversionErrorCount,
            lastConversionError: snapshot.lastConversionError,
            inputFormatDescription: snapshot.inputFormatDescription
        )
    }

    public func clearBuffer() {
        lock.withLock {
            sampleBuffer.removeAll(keepingCapacity: true)
            didFireMaxClipCallback = false
            smoothedLevel = 0.0
            lastLevelDispatchTime = 0
        }
    }

    // MARK: - Silent Keep-Alive Warm Session

    /// Activates the audio session and starts a zero-amplitude looping player node so `UIBackgroundModes: audio`
    /// keeps the host app alive on ANE while the screen is locked or user is in another app.
    public func startWarmKeepAlive(idleTimeoutMinutes: Int = 15) throws {
        try configureAndActivateSessionIfNeeded()
        attachSilentNodeIfNeeded()

        let minutes = max(0, idleTimeoutMinutes)
        lock.withLock {
            self.idleTimeoutMinutes = minutes
        }

        if !engine.isRunning {
            engine.prepare()
            do {
                try engine.start()
                lock.withLock {
                    didStartEngineWithInput = isTapInstalled
                }
            } catch {
                DiagnosticsLog.shared.error("audio", "Warm keep-alive engine start failed: \(Self.formatError(error))")
                throw AudioCaptureError.engineStartFailed(error.localizedDescription)
            }
        }

        startSilentLoop()

        let recordingNow = lock.withLock {
            isKeepAliveActive = true
            return isRecordingActive
        }

        logAudioSessionSnapshot(reason: "startWarmKeepAlive")
        if !recordingNow {
            scheduleIdleTimer(minutes: minutes)
        } else {
            cancelIdleTimer()
        }
    }

    /// Stops the silent keep-alive loop and deactivates the audio session if not actively recording.
    public func stopWarmKeepAlive() {
        cancelIdleTimer()
        silentPlayerNode.stop()

        let shouldStopEngine = lock.withLock {
            isKeepAliveActive = false
            return !isRecordingActive
        }

        if shouldStopEngine {
            if engine.isRunning {
                engine.stop()
            }
            lock.withLock {
                didStartEngineWithInput = false
            }
            deactivateSessionIfNeeded()
        }
    }

    /// Refreshes the idle warm-session shutdown countdown.
    public func touchActivity() {
        let (active, minutes) = lock.withLock {
            (isKeepAliveActive && !isRecordingActive, idleTimeoutMinutes)
        }
        if active {
            scheduleIdleTimer(minutes: minutes)
        }
    }

    // MARK: - Capture Lifecycle

    /// Begins capturing and resampling microphone audio to 16 kHz mono Float32.
    public func startRecording(maxClipSeconds: Double = defaultMaxClipSeconds) throws {
        let clampedSeconds = min(max(1.0, maxClipSeconds), Self.hardMaxSeconds)
        try configureAndActivateSessionIfNeeded()
        cancelIdleTimer()

        // If `startWarmKeepAlive()` started an output-only engine before any input tap was active,
        // stop -> re-prepare -> install tap -> start so iOS CoreAudio brings up the mic IO unit cleanly.
        let (hadInputStarted, keepAliveNow) = lock.withLock {
            (didStartEngineWithInput, isKeepAliveActive)
        }
        let needRestartForInput = engine.isRunning && !hadInputStarted
        if needRestartForInput {
            DiagnosticsLog.shared.info("audio", "Restarting output-only warm engine before installing input tap.")
            engine.stop()
        }

        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        let fmtDesc = Self.describeFormat(inputFormat)
        logAudioSessionSnapshot(reason: "startRecording")

        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            DiagnosticsLog.shared.error("audio", "Invalid input format on bus 0: \(fmtDesc)")
            throw AudioCaptureError.invalidInputFormat
        }

        let needInstallTap = lock.withLock { () -> Bool in
            maxClipSamples = min(hardMaxSamples, Int(clampedSeconds * Self.targetSampleRate))
            sampleBuffer.removeAll(keepingCapacity: true)
            didFireMaxClipCallback = false
            smoothedLevel = 0.0
            lastLevelDispatchTime = 0
            tapCallbackCount = 0
            routeChangeCount = 0
            lastRouteReason = "none"
            conversionErrorCount = 0
            lastConversionError = nil
            inputFormatDescription = fmtDesc
            return !isTapInstalled
        }

        // Reset any existing converter state; pre-warm if non-bypassable, or rebuild lazily on live buffers.
        let prewarmError: String? = converterLock.withLock {
            converterNeedsRebuild = false
            if Self.isDirectTargetFormat(inputFormat) {
                converter = nil
                converterInputFormat = nil
                return nil
            }
            if let existing = converter, Self.formatsMatch(converterInputFormat, inputFormat) {
                existing.reset()
                return nil
            }
            if let newConverter = AVAudioConverter(from: inputFormat, to: targetFormat) {
                converter = newConverter
                converterInputFormat = inputFormat
                return nil
            }
            converter = nil
            converterInputFormat = nil
            converterNeedsRebuild = true
            return "Deferred converter creation for \(fmtDesc); will rebuild from live tap format."
        }
        if let prewarmError {
            DiagnosticsLog.shared.warning("audio", prewarmError)
        }

        if needInstallTap {
            inputNode.removeTap(onBus: 0)
            // Pass `format: nil` so AVFoundation delivers the live hardware format without -50 mismatch.
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, _ in
                self?.handleIncomingAudio(buffer)
            }
            lock.withLock {
                isTapInstalled = true
            }
        }

        if !engine.isRunning {
            engine.prepare()
            do {
                try engine.start()
                lock.withLock {
                    didStartEngineWithInput = true
                }
            } catch {
                removeTapIfInstalled()
                DiagnosticsLog.shared.error("audio", "AudioEngine start failed: \(Self.formatError(error))")
                throw AudioCaptureError.engineStartFailed(error.localizedDescription)
            }
        } else {
            lock.withLock {
                didStartEngineWithInput = true
            }
        }

        if needRestartForInput && keepAliveNow {
            startSilentLoop()
        }

        lock.withLock {
            isRecordingActive = true
        }
        DiagnosticsLog.shared.info("audio", "Recording started: input=\(fmtDesc) maxClip=\(String(format: "%.1f", clampedSeconds))s")
    }

    /// Stops microphone capture and returns both the captured 16 kHz mono samples and diagnostic stats.
    @discardableResult
    public func stopRecordingWithStats() -> (samples: [Float], stats: AudioCaptureStats) {
        let snapshot = stopRecordingInternalWithStats()
        let (keepAlive, minutes) = lock.withLock {
            (isKeepAliveActive, idleTimeoutMinutes)
        }

        if keepAlive {
            scheduleIdleTimer(minutes: minutes)
        } else {
            if engine.isRunning {
                engine.stop()
            }
            lock.withLock {
                didStartEngineWithInput = false
            }
            deactivateSessionIfNeeded()
        }

        let stats = Self.buildStats(
            samples: snapshot.samples,
            tapCallbackCount: snapshot.tapCallbackCount,
            routeChangeCount: snapshot.routeChangeCount,
            lastRouteReason: snapshot.lastRouteReason,
            conversionErrorCount: snapshot.conversionErrorCount,
            lastConversionError: snapshot.lastConversionError,
            inputFormatDescription: snapshot.inputFormatDescription
        )
        return (samples: snapshot.samples, stats: stats)
    }

    /// Stops microphone capture and returns the captured 16 kHz mono Float32 PCM samples.
    @discardableResult
    public func stopRecording() -> [Float] {
        stopRecordingWithStats().samples
    }

    /// Stops recording and clears the buffer immediately.
    public func cancelRecording() {
        _ = stopRecordingWithStats()
        clearBuffer()
    }

    // MARK: - Private Audio Pipeline

    private struct RawCaptureSnapshot {
        let samples: [Float]
        let tapCallbackCount: Int
        let routeChangeCount: Int
        let lastRouteReason: String
        let conversionErrorCount: Int
        let lastConversionError: String?
        let inputFormatDescription: String
    }

    private func stopRecordingInternalWithStats() -> RawCaptureSnapshot {
        removeTapIfInstalled()
        return lock.withLock {
            isRecordingActive = false
            smoothedLevel = 0.0
            lastLevelDispatchTime = 0
            return RawCaptureSnapshot(
                samples: sampleBuffer,
                tapCallbackCount: tapCallbackCount,
                routeChangeCount: routeChangeCount,
                lastRouteReason: lastRouteReason,
                conversionErrorCount: conversionErrorCount,
                lastConversionError: lastConversionError,
                inputFormatDescription: inputFormatDescription
            )
        }
    }

    private func removeTapIfInstalled() {
        let installed = lock.withLock { () -> Bool in
            let wasInstalled = isTapInstalled
            isTapInstalled = false
            return wasInstalled
        }
        if installed {
            engine.inputNode.removeTap(onBus: 0)
        }
    }

    private func attachSilentNodeIfNeeded() {
        let shouldAttach = lock.withLock { () -> Bool in
            if isSilentNodeAttached { return false }
            isSilentNodeAttached = true
            return true
        }
        guard shouldAttach else { return }

        engine.attach(silentPlayerNode)
        engine.connect(silentPlayerNode, to: engine.mainMixerNode, format: targetFormat)
    }

    private func startSilentLoop() {
        guard let silentBuffer = makeOneSecondSilentBuffer() else { return }
        silentPlayerNode.stop()
        silentPlayerNode.volume = 0.0
        silentPlayerNode.scheduleBuffer(silentBuffer, at: nil, options: .loops, completionHandler: nil)
        if !silentPlayerNode.isPlaying {
            silentPlayerNode.play()
        }
    }

    private func makeOneSecondSilentBuffer() -> AVAudioPCMBuffer? {
        let frameCount = AVAudioFrameCount(Self.targetSampleRate)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: frameCount) else {
            return nil
        }
        buffer.frameLength = frameCount
        if let channelData = buffer.floatChannelData?[0] {
            channelData.initialize(repeating: 0.0, count: Int(frameCount))
        }
        return buffer
    }

    private func handleIncomingAudio(_ inputBuffer: AVAudioPCMBuffer) {
        let inFormat = inputBuffer.format
        let fmtDesc = Self.describeFormat(inFormat)

        let state: (active: Bool, maxSamples: Int, hardCap: Int, tapCount: Int) = lock.withLock {
            guard isRecordingActive else {
                return (false, 0, 0, 0)
            }
            tapCallbackCount += 1
            inputFormatDescription = fmtDesc
            return (true, maxClipSamples, hardMaxSamples, tapCallbackCount)
        }
        guard state.active else { return }

        guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else {
            let errText = "Invalid live buffer format: \(fmtDesc)"
            let shouldLog = recordConversionError(errText)
            if shouldLog {
                DiagnosticsLog.shared.warning("audio", errText)
            }
            return
        }
        guard inputBuffer.frameLength > 0 else { return }

        let chunk: [Float]
        if Self.isDirectTargetFormat(inFormat) {
            guard let channelPtr = inputBuffer.floatChannelData?[0] else { return }
            let count = Int(inputBuffer.frameLength)
            chunk = Self.copySanitizedSamples(from: channelPtr, count: count)
            if state.tapCount == 1 {
                DiagnosticsLog.shared.info("audio", "Direct 16 kHz mono Float32 bypass active (\(fmtDesc)).")
            }
        } else {
            guard let converted = convertBufferToTarget(inputBuffer, formatDescription: fmtDesc) else {
                return
            }
            chunk = converted
        }

        guard !chunk.isEmpty else { return }

        let rms = Self.computeRMS(chunk)
        let normalized = Self.meterLevel(rms: rms)

        var shouldNotifyMax = false
        var levelCallback: (@Sendable (Float) -> Void)?
        var samplesCallback: (@Sendable ([Float]) -> Void)?
        var maxCallback: (@Sendable () -> Void)?
        var currentSmoothed: Float = 0
        let now = CFAbsoluteTimeGetCurrent()

        let stillActive = lock.withLock { () -> Bool in
            guard isRecordingActive else { return false }
            if sampleBuffer.count < state.hardCap {
                let remaining = state.hardCap - sampleBuffer.count
                if chunk.count <= remaining {
                    sampleBuffer.append(contentsOf: chunk)
                } else {
                    sampleBuffer.append(contentsOf: chunk.prefix(remaining))
                }
            }
            let alpha: Float = normalized > smoothedLevel ? 0.55 : 0.30
            smoothedLevel = smoothedLevel * (1.0 - alpha) + normalized * alpha
            currentSmoothed = smoothedLevel

            if lastLevelDispatchTime == 0 || (now - lastLevelDispatchTime) >= Self.minLevelIntervalSeconds {
                lastLevelDispatchTime = now
                levelCallback = onLevelUpdate
            }
            if !didFireMaxClipCallback && sampleBuffer.count >= state.maxSamples {
                didFireMaxClipCallback = true
                shouldNotifyMax = true
                maxCallback = onMaxClipDurationReached
            }
            samplesCallback = onSamplesAppended
            return true
        }
        guard stillActive else { return }

        levelCallback?(currentSmoothed)
        samplesCallback?(chunk)
        if shouldNotifyMax {
            maxCallback?()
        }
    }

    private func convertBufferToTarget(
        _ inputBuffer: AVAudioPCMBuffer,
        formatDescription fmtDesc: String
    ) -> [Float]? {
        let inFormat = inputBuffer.format
        let ratio = Self.targetSampleRate / inFormat.sampleRate
        let expectedFrames = AVAudioFrameCount(ceil(Double(inputBuffer.frameLength) * ratio)) + 16
        guard expectedFrames > 0,
              let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: expectedFrames) else {
            let errText = "Failed to allocate output PCM buffer (\(expectedFrames) frames) for \(fmtDesc)"
            if recordConversionError(errText) {
                DiagnosticsLog.shared.warning("audio", errText)
            }
            return nil
        }

        enum ConvertOutcome {
            case success([Float], rebuiltMessage: String?)
            case empty(rebuiltMessage: String?)
            case error(String, rebuiltMessage: String?)
        }

        let outcome: ConvertOutcome = converterLock.withLock {
            var rebuiltMessage: String?
            let activeConverter: AVAudioConverter
            if let existing = converter,
               !converterNeedsRebuild,
               Self.formatsMatch(converterInputFormat, inFormat) {
                activeConverter = existing
            } else {
                guard let newConverter = AVAudioConverter(from: inFormat, to: targetFormat) else {
                    converter = nil
                    converterInputFormat = nil
                    converterNeedsRebuild = true
                    return .error("AVAudioConverter creation failed for \(fmtDesc) -> 16kHz 1ch f32", rebuiltMessage: nil)
                }
                converter = newConverter
                converterInputFormat = inFormat
                converterNeedsRebuild = false
                activeConverter = newConverter
                rebuiltMessage = "Rebuilt AVAudioConverter: \(fmtDesc) -> 16000Hz 1ch float32"
            }

            var didSupply = false
            var conversionError: NSError?
            let status = activeConverter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
                if didSupply {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                didSupply = true
                outStatus.pointee = .haveData
                return inputBuffer
            }

            if status == .error || conversionError != nil {
                let errDetail: String
                if let err = conversionError {
                    errDetail = "status=\(status.rawValue) \(err.domain)(\(err.code)): \(err.localizedDescription) [\(fmtDesc)]"
                } else {
                    errDetail = "status=\(status.rawValue) [\(fmtDesc)]"
                }
                return .error(errDetail, rebuiltMessage: rebuiltMessage)
            }

            let produced = Int(outputBuffer.frameLength)
            guard produced > 0, let channelPtr = outputBuffer.floatChannelData?[0] else {
                return .empty(rebuiltMessage: rebuiltMessage)
            }
            return .success(Self.copySanitizedSamples(from: channelPtr, count: produced), rebuiltMessage: rebuiltMessage)
        }

        switch outcome {
        case .success(let samples, let rebuiltMessage):
            if let rebuiltMessage {
                DiagnosticsLog.shared.info("audio", rebuiltMessage)
            }
            return samples
        case .empty(let rebuiltMessage):
            if let rebuiltMessage {
                DiagnosticsLog.shared.info("audio", rebuiltMessage)
            }
            return nil
        case .error(let errText, let rebuiltMessage):
            if let rebuiltMessage {
                DiagnosticsLog.shared.info("audio", rebuiltMessage)
            }
            if recordConversionError(errText) {
                DiagnosticsLog.shared.warning("audio", "Conversion error: \(errText)")
            }
            return nil
        }
    }

    /// Returns `true` when the caller should emit a log entry (throttles repeated tap-rate errors).
    private func recordConversionError(_ message: String) -> Bool {
        lock.withLock {
            conversionErrorCount += 1
            lastConversionError = message
            return conversionErrorCount <= 5 || conversionErrorCount % 50 == 0
        }
    }

    // MARK: - Idle Timer

    private func scheduleIdleTimer(minutes: Int) {
        cancelIdleTimer()
        guard minutes > 0 else { return }
        let workItem = DispatchWorkItem { [weak self] in
            guard let self else { return }
            let (shouldExpire, cb) = self.lock.withLock {
                (self.isKeepAliveActive && !self.isRecordingActive, self.onIdleTimeout)
            }
            guard shouldExpire else { return }
            self.stopWarmKeepAlive()
            cb?()
        }
        lock.withLock {
            idleTimerWorkItem = workItem
        }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + .seconds(minutes * 60), execute: workItem)
    }

    private func cancelIdleTimer() {
        let item = lock.withLock { () -> DispatchWorkItem? in
            let current = idleTimerWorkItem
            idleTimerWorkItem = nil
            return current
        }
        item?.cancel()
    }

    // MARK: - Session & Notifications

    private func configureAndActivateSessionIfNeeded() throws {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        let options: AVAudioSession.CategoryOptions = [
            .defaultToSpeaker,
            .allowBluetoothHFP,
            .mixWithOthers
        ]
        let needsCategory = session.category != .playAndRecord ||
            session.mode != .default ||
            session.categoryOptions != options
        let alreadyActive = lock.withLock { isSessionActive }

        do {
            if needsCategory {
                try session.setCategory(.playAndRecord, mode: .default, options: options)
                try session.setPreferredSampleRate(Self.targetSampleRate)
            }
            if !alreadyActive || needsCategory {
                try session.setActive(true)
                lock.withLock {
                    isSessionActive = true
                }
            }
        } catch {
            DiagnosticsLog.shared.error("audio", "AVAudioSession configure/activate failed: \(Self.formatError(error))")
            throw error
        }
        #endif
    }

    private func deactivateSessionIfNeeded() {
        #if os(iOS)
        lock.withLock {
            isSessionActive = false
        }
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setActive(false, options: .notifyOthersOnDeactivation)
        } catch {
            DiagnosticsLog.shared.debug("audio", "AVAudioSession deactivate note: \(Self.formatError(error))")
        }
        #endif
    }

    private func logAudioSessionSnapshot(reason: String) {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        let inputs = session.currentRoute.inputs.map { "\($0.portType.rawValue):\($0.portName)" }.joined(separator: ",")
        let outputs = session.currentRoute.outputs.map { "\($0.portType.rawValue):\($0.portName)" }.joined(separator: ",")
        let dataSource = session.inputDataSource?.dataSourceName ?? "default"
        DiagnosticsLog.shared.info(
            "audio",
            "[\(reason)] cat=\(session.category.rawValue) mode=\(session.mode.rawValue) opts=\(session.categoryOptions.rawValue) sr=\(Int(session.sampleRate))Hz prefSR=\(Int(session.preferredSampleRate))Hz src=\(dataSource) in=[\(inputs)] out=[\(outputs)] engineRunning=\(engine.isRunning)"
        )
        #else
        DiagnosticsLog.shared.info("audio", "[\(reason)] macOS engineRunning=\(engine.isRunning)")
        #endif
    }

    private func registerNotifications() {
        #if os(iOS)
        let center = NotificationCenter.default
        let interruptionToken = center.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: nil,
            queue: nil
        ) { [weak self] notification in
            guard let self,
                  let userInfo = notification.userInfo,
                  let typeValue = userInfo[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: typeValue) else {
                return
            }
            switch type {
            case .began:
                let cb = self.lock.withLock { () -> (@Sendable (Bool) -> Void)? in
                    self.isSessionActive = false
                    self.didStartEngineWithInput = false
                    return self.onInterruption
                }
                DiagnosticsLog.shared.warning("audio", "Audio session interruption began.")
                cb?(true)
            case .ended:
                let optionsValue = userInfo[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
                let options = AVAudioSession.InterruptionOptions(rawValue: optionsValue)
                DiagnosticsLog.shared.info("audio", "Audio session interruption ended (shouldResume=\(options.contains(.shouldResume))).")
                if options.contains(.shouldResume) {
                    try? self.configureAndActivateSessionIfNeeded()
                }
                let cb = self.lock.withLock { self.onInterruption }
                cb?(false)
            @unknown default:
                break
            }
        }

        let routeToken = center.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: nil,
            queue: nil
        ) { [weak self] notification in
            guard let self else { return }
            let reasonValue = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt ?? 0
            let reason = AVAudioSession.RouteChangeReason(rawValue: reasonValue) ?? .unknown
            let reasonName = Self.describeRouteChangeReason(reason)
            let isBenignDuringRecording = (reason == .categoryChange || reason == .override)

            let (wasRecording, cb) = self.lock.withLock { () -> (Bool, (@Sendable () -> Void)?) in
                self.routeChangeCount += 1
                self.lastRouteReason = reasonName
                if !self.isRecordingActive && !isBenignDuringRecording {
                    self.didStartEngineWithInput = false
                }
                return (self.isRecordingActive, self.onRouteChange)
            }

            if !isBenignDuringRecording {
                // Never nil out `converter` mid-recording — mark for lazy rebuild on the next live buffer.
                self.converterLock.withLock {
                    self.converterNeedsRebuild = true
                }
            }

            self.logAudioSessionSnapshot(
                reason: "routeChange:\(reasonName) recording=\(wasRecording) rebuild=\(!isBenignDuringRecording)"
            )
            cb?()
        }

        observerTokens = [interruptionToken, routeToken]
        #endif
    }

    // MARK: - Formatting & Helpers

    private static func buildStats(
        samples: [Float],
        tapCallbackCount: Int,
        routeChangeCount: Int,
        lastRouteReason: String,
        conversionErrorCount: Int,
        lastConversionError: String?,
        inputFormatDescription: String
    ) -> AudioCaptureStats {
        let metrics = computeMetrics(samples, sampleRate: targetSampleRate)
        return AudioCaptureStats(
            tapCallbackCount: tapCallbackCount,
            capturedSampleCount: samples.count,
            durationSeconds: Double(samples.count) / targetSampleRate,
            rms: metrics.rms,
            peak: metrics.peak,
            maxWindowRMS: metrics.maxWindowRMS,
            routeChangeCount: routeChangeCount,
            lastRouteReason: lastRouteReason,
            conversionErrorCount: conversionErrorCount,
            lastConversionError: lastConversionError,
            inputFormatDescription: inputFormatDescription
        )
    }

    private static func isDirectTargetFormat(_ format: AVAudioFormat) -> Bool {
        format.sampleRate == targetSampleRate &&
            format.channelCount == 1 &&
            format.commonFormat == .pcmFormatFloat32
    }

    private static func formatsMatch(_ lhs: AVAudioFormat?, _ rhs: AVAudioFormat) -> Bool {
        guard let lhs else { return false }
        return lhs.sampleRate == rhs.sampleRate &&
            lhs.channelCount == rhs.channelCount &&
            lhs.commonFormat == rhs.commonFormat &&
            lhs.isInterleaved == rhs.isInterleaved &&
            lhs.channelLayout?.layoutTag == rhs.channelLayout?.layoutTag
    }

    private static func copySanitizedSamples(from ptr: UnsafePointer<Float>, count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let v = ptr[i]
            out[i] = v.isFinite ? v : 0
        }
        return out
    }

    private static func describeFormat(_ format: AVAudioFormat) -> String {
        let kind: String
        switch format.commonFormat {
        case .pcmFormatFloat32: kind = "f32"
        case .pcmFormatFloat64: kind = "f64"
        case .pcmFormatInt16: kind = "i16"
        case .pcmFormatInt32: kind = "i32"
        case .otherFormat: kind = "other"
        @unknown default: kind = "unk(\(format.commonFormat.rawValue))"
        }
        let inter = format.isInterleaved ? "inter" : "nonInter"
        return "\(Int(format.sampleRate))Hz/\(format.channelCount)ch/\(kind)/\(inter)"
    }

    private static func formatError(_ error: Error) -> String {
        let ns = error as NSError
        return "\(ns.domain)(\(ns.code)): \(error.localizedDescription)"
    }

    #if os(iOS)
    private static func describeRouteChangeReason(_ reason: AVAudioSession.RouteChangeReason) -> String {
        switch reason {
        case .unknown: return "unknown"
        case .newDeviceAvailable: return "newDeviceAvailable"
        case .oldDeviceUnavailable: return "oldDeviceUnavailable"
        case .categoryChange: return "categoryChange"
        case .override: return "override"
        case .wakeFromSleep: return "wakeFromSleep"
        case .noSuitableRouteForCategory: return "noSuitableRouteForCategory"
        case .routeConfigurationChange: return "routeConfigurationChange"
        @unknown default: return "raw(\(reason.rawValue))"
        }
    }
    #endif
}

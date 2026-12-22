// SPDX-License-Identifier: Apache-2.0

import Foundation
import os

#if canImport(CoreFoundation) && canImport(Darwin)
import CoreFoundation
#endif

/// Lifetime token for a Darwin notification observer. Removing/deallocating this token
/// safely unregisters the observer without dereferencing `self` from the C callback.
public final class DarwinNotificationToken: @unchecked Sendable {
    private let lock = NSLock()
    private let id: UInt
    private let name: String
    private var isCancelled = false

    fileprivate init(id: UInt, name: String) {
        self.id = id
        self.name = name
    }

    public func cancel() {
        lock.lock()
        guard !isCancelled else {
            lock.unlock()
            return
        }
        isCancelled = true
        lock.unlock()

        DarwinNotificationRegistry.shared.remove(id: id, name: name)
    }

    deinit {
        cancel()
    }
}

private final class DarwinNotificationRegistry: @unchecked Sendable {
    static let shared = DarwinNotificationRegistry()

    private let lock = NSLock()
    private var nextID: UInt = 1
    private var handlers: [UInt: @Sendable () -> Void] = [:]

    private init() {}

    func add(name: String, handler: @escaping @Sendable () -> Void) -> DarwinNotificationToken {
        lock.lock()
        let id = nextID
        nextID &+= 1
        if nextID == 0 {
            nextID = 1
        }
        handlers[id] = handler
        lock.unlock()

        #if canImport(CoreFoundation) && canImport(Darwin)
        if let observer = UnsafeRawPointer(bitPattern: id),
           let center = CFNotificationCenterGetDarwinNotifyCenter() {
            CFNotificationCenterAddObserver(
                center,
                observer,
                darwinNotificationCallback,
                name as CFString,
                nil,
                .deliverImmediately
            )
        }
        #endif

        return DarwinNotificationToken(id: id, name: name)
    }

    func remove(id: UInt, name: String) {
        lock.lock()
        let removed = handlers.removeValue(forKey: id)
        lock.unlock()

        guard removed != nil else { return }

        #if canImport(CoreFoundation) && canImport(Darwin)
        if let observer = UnsafeRawPointer(bitPattern: id),
           let center = CFNotificationCenterGetDarwinNotifyCenter() {
            CFNotificationCenterRemoveObserver(
                center,
                observer,
                CFNotificationName(rawValue: name as CFString),
                nil
            )
        }
        #endif
    }

    func invoke(id: UInt) {
        lock.lock()
        let handler = handlers[id]
        lock.unlock()
        handler?()
    }
}

#if canImport(CoreFoundation) && canImport(Darwin)
private func darwinNotificationCallback(
    _ center: CFNotificationCenter?,
    _ observer: UnsafeMutableRawPointer?,
    _ name: CFNotificationName?,
    _ object: UnsafeRawPointer?,
    _ userInfo: CFDictionary?
) {
    guard let observer else { return }
    let id = UInt(bitPattern: observer)
    DarwinNotificationRegistry.shared.invoke(id: id)
}
#endif

/// Cross-process Darwin notification helper (safe no-op on non-Darwin platforms).
public enum DarwinNotificationCenter {
    public static func post(name: String) {
        #if canImport(CoreFoundation) && canImport(Darwin)
        guard let center = CFNotificationCenterGetDarwinNotifyCenter() else { return }
        CFNotificationCenterPostNotification(
            center,
            CFNotificationName(rawValue: name as CFString),
            nil,
            nil,
            true
        )
        #endif
    }

    public static func observe(
        name: String,
        handler: @escaping @Sendable () -> Void
    ) -> DarwinNotificationToken {
        DarwinNotificationRegistry.shared.add(name: name, handler: handler)
    }
}

/// Atomic file-based IPC bridge backed by the dynamically resolved App Group container,
/// with graceful fallback when running standalone without an App Group entitlement.
public final class DictationBridge: @unchecked Sendable {
    private static let logger = Logger(
        subsystem: SharedConstants.osLogSubsystem,
        category: "DictationBridge"
    )

    public let resolver: AppGroupResolver
    public let appGroupStatus: AppGroupStatus
    private let fallbackDefaults: UserDefaults?
    private let defaultsKeyPrefix: String
    private let fileManager = FileManager.default
    private let lock = NSLock()
    private var didLogUnavailable = false

    public var isSharedContainerAvailable: Bool {
        appGroupStatus.isAvailable
    }

    public init(
        resolver: AppGroupResolver = .shared,
        fallbackDefaults: UserDefaults? = .standard,
        defaultsKeyPrefix: String = "localtypeless.ipc."
    ) {
        self.resolver = resolver
        self.appGroupStatus = resolver.resolve()
        self.fallbackDefaults = fallbackDefaults
        self.defaultsKeyPrefix = defaultsKeyPrefix

        if appGroupStatus.isAvailable {
            Self.logger.debug(
                "Resolved App Group \(self.appGroupStatus.resolvedGroupID ?? "unknown", privacy: .public) via \(self.appGroupStatus.source.rawValue, privacy: .public)"
            )
        } else {
            Self.logger.notice("App Group container unavailable; running in standalone fallback mode.")
        }
    }

    /// Creates a deterministic JSON encoder preserving sub-second timestamp precision.
    public static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .millisecondsSince1970
        return encoder
    }

    /// Creates a matching JSON decoder preserving sub-second timestamp precision.
    public static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .millisecondsSince1970
        return decoder
    }

    public func fileURL(for fileName: String) -> URL? {
        appGroupStatus.containerURL?.appendingPathComponent(fileName, isDirectory: false)
    }

    // MARK: - State

    public func readState() -> DictationState? {
        read(DictationState.self, fileName: SharedConstants.stateFileName)
    }

    @discardableResult
    public func writeState(_ state: DictationState, notify: Bool = true) -> Bool {
        let ok = write(state, fileName: SharedConstants.stateFileName)
        if ok && notify && isSharedContainerAvailable {
            postStateNotification()
        }
        return ok
    }

    // MARK: - Command

    public func readCommand() -> DictationCommand? {
        read(DictationCommand.self, fileName: SharedConstants.commandFileName)
    }

    @discardableResult
    public func writeCommand(_ command: DictationCommand, notify: Bool = true) -> Bool {
        let ok = write(command, fileName: SharedConstants.commandFileName)
        if ok && notify && isSharedContainerAvailable {
            postCommandNotification()
        }
        return ok
    }

    public func clearCommand() {
        remove(fileName: SharedConstants.commandFileName)
    }

    // MARK: - Settings

    public func readSettings() -> SharedSettings? {
        read(SharedSettings.self, fileName: SharedConstants.settingsFileName)
    }

    @discardableResult
    public func writeSettings(_ settings: SharedSettings) -> Bool {
        write(settings, fileName: SharedConstants.settingsFileName)
    }

    // MARK: - History

    public func readHistory() -> [DictationHistoryItem] {
        read([DictationHistoryItem].self, fileName: SharedConstants.historyFileName) ?? []
    }

    @discardableResult
    public func writeHistory(_ items: [DictationHistoryItem]) -> Bool {
        write(items, fileName: SharedConstants.historyFileName)
    }

    @discardableResult
    public func appendHistoryItem(
        _ item: DictationHistoryItem,
        maxCount: Int = SharedConstants.maxHistoryItems
    ) -> [DictationHistoryItem] {
        var items = readHistory()
        items.insert(item, at: 0)
        if maxCount >= 0 && items.count > maxCount {
            items = Array(items.prefix(maxCount))
        }
        _ = writeHistory(items)
        return items
    }

    // MARK: - Darwin Notifications

    public func postCommandNotification() {
        DarwinNotificationCenter.post(name: SharedConstants.commandNotificationName)
    }

    public func postStateNotification() {
        DarwinNotificationCenter.post(name: SharedConstants.stateNotificationName)
    }

    public func observeCommands(
        handler: @escaping @Sendable () -> Void
    ) -> DarwinNotificationToken {
        DarwinNotificationCenter.observe(
            name: SharedConstants.commandNotificationName,
            handler: handler
        )
    }

    public func observeStateChanges(
        handler: @escaping @Sendable () -> Void
    ) -> DarwinNotificationToken {
        DarwinNotificationCenter.observe(
            name: SharedConstants.stateNotificationName,
            handler: handler
        )
    }

    // MARK: - Generic Atomic Storage

    private func read<T: Decodable>(_ type: T.Type, fileName: String) -> T? {
        let data: Data
        if let url = fileURL(for: fileName) {
            guard fileManager.fileExists(atPath: url.path) else { return nil }
            do {
                data = try Data(contentsOf: url)
            } catch {
                Self.logger.error("Failed reading \(fileName, privacy: .public): \(error.localizedDescription, privacy: .public)")
                return nil
            }
        } else {
            logUnavailableOnceIfNeeded()
            guard let fallbackDefaults,
                  let fallbackData = fallbackDefaults.data(forKey: defaultsKey(for: fileName)) else {
                return nil
            }
            data = fallbackData
        }

        do {
            return try Self.makeDecoder().decode(T.self, from: data)
        } catch {
            Self.logger.error("Failed decoding \(fileName, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    private func write<T: Encodable>(_ value: T, fileName: String) -> Bool {
        let data: Data
        do {
            data = try Self.makeEncoder().encode(value)
        } catch {
            Self.logger.error("Failed encoding \(fileName, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return false
        }

        if let url = fileURL(for: fileName) {
            do {
                let directory = url.deletingLastPathComponent()
                if !fileManager.fileExists(atPath: directory.path) {
                    try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
                }
                #if os(iOS)
                try data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
                #else
                try data.write(to: url, options: [.atomic])
                #endif
                return true
            } catch {
                Self.logger.error("Failed writing \(fileName, privacy: .public): \(error.localizedDescription, privacy: .public)")
                return false
            }
        }

        logUnavailableOnceIfNeeded()
        guard let fallbackDefaults else { return false }
        fallbackDefaults.set(data, forKey: defaultsKey(for: fileName))
        return true
    }

    private func remove(fileName: String) {
        if let url = fileURL(for: fileName) {
            guard fileManager.fileExists(atPath: url.path) else { return }
            do {
                try fileManager.removeItem(at: url)
            } catch {
                Self.logger.error("Failed removing \(fileName, privacy: .public): \(error.localizedDescription, privacy: .public)")
            }
            return
        }

        fallbackDefaults?.removeObject(forKey: defaultsKey(for: fileName))
    }

    private func defaultsKey(for fileName: String) -> String {
        defaultsKeyPrefix + fileName
    }

    private func logUnavailableOnceIfNeeded() {
        lock.lock()
        let shouldLog = !didLogUnavailable
        didLogUnavailable = true
        lock.unlock()

        if shouldLog {
            Self.logger.debug("Using fallback UserDefaults/no-op IPC because App Group container is unavailable.")
        }
    }
}

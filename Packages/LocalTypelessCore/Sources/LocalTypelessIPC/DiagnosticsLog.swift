// SPDX-License-Identifier: Apache-2.0

import Foundation
import os

/// Severity level for in-app diagnostic log entries.
public enum DiagnosticLevel: String, Codable, Sendable, CaseIterable {
    case debug
    case info
    case warning
    case error

    /// Fixed-width 3-character tag used in formatted log lines.
    public var shortTag: String {
        switch self {
        case .debug:
            return "DBG"
        case .info:
            return "INF"
        case .warning:
            return "WRN"
        case .error:
            return "ERR"
        }
    }
}

/// Immutable snapshot of a single diagnostic log event.
public struct DiagnosticEntry: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let timestamp: Date
    public let level: DiagnosticLevel
    public let category: String
    public let message: String

    private static let formatterLock = NSLock()
    private static let timestampFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "HH:mm:ss.SSS"
        return formatter
    }()

    public init(
        id: UUID = UUID(),
        timestamp: Date = Date(),
        level: DiagnosticLevel,
        category: String,
        message: String
    ) {
        self.id = id
        self.timestamp = timestamp
        self.level = level
        self.category = category
        self.message = message
    }

    /// Formats the entry as `HH:mm:ss.SSS | LVL | cat | msg`.
    public var formattedLine: String {
        let stamp = Self.formatTimestamp(timestamp)
        return "\(stamp) | \(level.shortTag) | \(category) | \(message)"
    }

    private static func formatTimestamp(_ date: Date) -> String {
        formatterLock.withLock {
            timestampFormatter.string(from: date)
        }
    }
}

/// Thread-safe in-memory ring buffer for runtime diagnostics, mirrored to `os.Logger`.
public final class DiagnosticsLog: @unchecked Sendable {
    public static let shared = DiagnosticsLog()
    public static let defaultMaxEntries = 250
    public static let didAppendNotification = Notification.Name("com.localtypeless.diagnostics.didAppend")

    public let maxEntries: Int

    private let mirrorToOSLog: Bool
    private let notificationCenter: NotificationCenter
    private let lock = NSLock()
    private var entries: [DiagnosticEntry] = []
    private var loggers: [String: Logger] = [:]

    public init(
        maxEntries: Int = DiagnosticsLog.defaultMaxEntries,
        mirrorToOSLog: Bool = true,
        notificationCenter: NotificationCenter = .default
    ) {
        self.maxEntries = max(1, maxEntries)
        self.mirrorToOSLog = mirrorToOSLog
        self.notificationCenter = notificationCenter
        self.entries.reserveCapacity(self.maxEntries)
    }

    public var count: Int {
        lock.withLock {
            entries.count
        }
    }

    public func log(_ level: DiagnosticLevel, category: String, _ message: String) {
        let entry = DiagnosticEntry(level: level, category: category, message: message)
        let logger: Logger? = lock.withLock {
            entries.append(entry)
            if entries.count > maxEntries {
                entries.removeFirst(entries.count - maxEntries)
            }
            guard mirrorToOSLog else { return nil }
            if let existing = loggers[category] {
                return existing
            }
            let created = Logger(subsystem: SharedConstants.osLogSubsystem, category: category)
            loggers[category] = created
            return created
        }

        if let logger {
            switch level {
            case .debug:
                logger.debug("\(message, privacy: .public)")
            case .info:
                logger.info("\(message, privacy: .public)")
            case .warning:
                logger.warning("\(message, privacy: .public)")
            case .error:
                logger.error("\(message, privacy: .public)")
            }
        }

        notificationCenter.post(name: Self.didAppendNotification, object: self)
    }

    public func debug(_ category: String, _ message: String) {
        log(.debug, category: category, message)
    }

    public func info(_ category: String, _ message: String) {
        log(.info, category: category, message)
    }

    public func warning(_ category: String, _ message: String) {
        log(.warning, category: category, message)
    }

    public func error(_ category: String, _ message: String) {
        log(.error, category: category, message)
    }

    public func snapshot() -> [DiagnosticEntry] {
        lock.withLock {
            entries
        }
    }

    public func formattedReport(header: String = "") -> String {
        let items = snapshot()
        let body = items.map(\.formattedLine).joined(separator: "\n")
        let trimmedHeader = header.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedHeader.isEmpty {
            return body
        }
        if body.isEmpty {
            return "\(trimmedHeader)\n\n--- Diagnostics Log (0 entries) ---\n(empty)"
        }
        return "\(trimmedHeader)\n\n--- Diagnostics Log (\(items.count) entries) ---\n\(body)"
    }

    public func clear() {
        lock.withLock {
            entries.removeAll(keepingCapacity: true)
        }
        notificationCenter.post(name: Self.didAppendNotification, object: self)
    }
}

// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Lifecycle phase of the on-device dictation pipeline.
public enum DictationPhase: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case idle
    case warmingUp
    case listening
    case transcribing
    case tidying
    case ready
    case error

    public var isActive: Bool {
        switch self {
        case .warmingUp, .listening, .transcribing, .tidying:
            return true
        case .idle, .ready, .error:
            return false
        }
    }

    public var displayTitle: String {
        switch self {
        case .idle:
            return "Idle"
        case .warmingUp:
            return "Warming Up"
        case .listening:
            return "Listening"
        case .transcribing:
            return "Transcribing"
        case .tidying:
            return "Tidying"
        case .ready:
            return "Ready"
        case .error:
            return "Error"
        }
    }
}

/// Candidate token and probability emitted by ASR for uncertain-word tap-to-replace UI.
public struct WordAlternative: Codable, Sendable, Equatable, Hashable {
    public var token: String
    public var probability: Float

    public init(token: String, probability: Float) {
        self.token = token
        self.probability = probability
    }
}

/// Structured reason describing how the most recent dictation attempt ended.
public enum DictationOutcomeKind: String, Codable, Sendable, Equatable, CaseIterable {
    case success
    case noAudioReceived
    case tooShort
    case tooQuiet
    case emptyASR
    case cancelled
    case failed
}

/// User-visible summary and diagnostic detail for the most recent dictation attempt.
public struct DictationOutcome: Codable, Sendable, Equatable {
    public var kind: DictationOutcomeKind
    public var message: String
    public var detail: String?
    public var timestamp: Date

    public init(
        kind: DictationOutcomeKind,
        message: String,
        detail: String? = nil,
        timestamp: Date = Date()
    ) {
        self.kind = kind
        self.message = message
        self.detail = detail
        self.timestamp = timestamp
    }
}

/// Liveness and Full Access telemetry written by the keyboard extension into the App Group.
public struct KeyboardHeartbeat: Codable, Sendable, Equatable {
    public var lastSeenAt: Date
    public var hasFullAccess: Bool
    public var lastCommittedSessionID: String?

    public init(
        lastSeenAt: Date = Date(),
        hasFullAccess: Bool,
        lastCommittedSessionID: String? = nil
    ) {
        self.lastSeenAt = lastSeenAt
        self.hasFullAccess = hasFullAccess
        self.lastCommittedSessionID = lastCommittedSessionID
    }
}

/// Live dictation state published by the host app and read by the keyboard/widget extensions.
public struct DictationState: Codable, Sendable, Equatable {
    public var phase: DictationPhase
    public var sessionID: String
    public var isWarm: Bool
    public var audioLevel: Float
    public var rawTranscript: String
    public var tidiedTranscript: String
    public var finalText: String
    public var detectedLanguage: String
    public var latencyASRMs: Int
    public var latencyTidyMs: Int
    public var durationSeconds: Double
    public var errorMessage: String?
    public var selectedPresetID: String
    public var alternatives: [[WordAlternative]]?
    public var updatedAt: Date
    public var memoryAvailableMB: Int?
    public var asrOnlyMode: Bool
    public var lastOutcome: DictationOutcome?
    public var keyboardLastSeenAt: Date?

    public init(
        phase: DictationPhase = .idle,
        sessionID: String = "",
        isWarm: Bool = false,
        audioLevel: Float = 0,
        rawTranscript: String = "",
        tidiedTranscript: String = "",
        finalText: String = "",
        detectedLanguage: String = "",
        latencyASRMs: Int = 0,
        latencyTidyMs: Int = 0,
        durationSeconds: Double = 0,
        errorMessage: String? = nil,
        selectedPresetID: String = PromptPreset.defaultID,
        alternatives: [[WordAlternative]]? = nil,
        updatedAt: Date = Date(),
        memoryAvailableMB: Int? = nil,
        asrOnlyMode: Bool = false,
        lastOutcome: DictationOutcome? = nil,
        keyboardLastSeenAt: Date? = nil
    ) {
        self.phase = phase
        self.sessionID = sessionID
        self.isWarm = isWarm
        self.audioLevel = audioLevel
        self.rawTranscript = rawTranscript
        self.tidiedTranscript = tidiedTranscript
        self.finalText = finalText
        self.detectedLanguage = detectedLanguage
        self.latencyASRMs = latencyASRMs
        self.latencyTidyMs = latencyTidyMs
        self.durationSeconds = durationSeconds
        self.errorMessage = errorMessage
        self.selectedPresetID = selectedPresetID
        self.alternatives = alternatives
        self.updatedAt = updatedAt
        self.memoryAvailableMB = memoryAvailableMB
        self.asrOnlyMode = asrOnlyMode
        self.lastOutcome = lastOutcome
        self.keyboardLastSeenAt = keyboardLastSeenAt
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.phase = try container.decodeIfPresent(DictationPhase.self, forKey: .phase) ?? .idle
        self.sessionID = try container.decodeIfPresent(String.self, forKey: .sessionID) ?? ""
        self.isWarm = try container.decodeIfPresent(Bool.self, forKey: .isWarm) ?? false
        self.audioLevel = try container.decodeIfPresent(Float.self, forKey: .audioLevel) ?? 0
        self.rawTranscript = try container.decodeIfPresent(String.self, forKey: .rawTranscript) ?? ""
        self.tidiedTranscript = try container.decodeIfPresent(String.self, forKey: .tidiedTranscript) ?? ""
        self.finalText = try container.decodeIfPresent(String.self, forKey: .finalText) ?? ""
        self.detectedLanguage = try container.decodeIfPresent(String.self, forKey: .detectedLanguage) ?? ""
        self.latencyASRMs = try container.decodeIfPresent(Int.self, forKey: .latencyASRMs) ?? 0
        self.latencyTidyMs = try container.decodeIfPresent(Int.self, forKey: .latencyTidyMs) ?? 0
        self.durationSeconds = try container.decodeIfPresent(Double.self, forKey: .durationSeconds) ?? 0
        self.errorMessage = try container.decodeIfPresent(String.self, forKey: .errorMessage)
        self.selectedPresetID = try container.decodeIfPresent(String.self, forKey: .selectedPresetID) ?? PromptPreset.defaultID
        self.alternatives = try container.decodeIfPresent([[WordAlternative]].self, forKey: .alternatives)
        self.updatedAt = try container.decodeIfPresent(Date.self, forKey: .updatedAt) ?? .distantPast
        self.memoryAvailableMB = try container.decodeIfPresent(Int.self, forKey: .memoryAvailableMB)
        self.asrOnlyMode = try container.decodeIfPresent(Bool.self, forKey: .asrOnlyMode) ?? false
        self.lastOutcome = try container.decodeIfPresent(DictationOutcome.self, forKey: .lastOutcome)
        self.keyboardLastSeenAt = try container.decodeIfPresent(Date.self, forKey: .keyboardLastSeenAt)
    }

    /// Returns `true` when the host app reports an active warm background session with a fresh heartbeat.
    public func isHeartbeatFresh(
        referenceDate: Date = Date(),
        timeout: TimeInterval = SharedConstants.warmHeartbeatTimeoutSeconds
    ) -> Bool {
        guard isWarm else { return false }
        return referenceDate.timeIntervalSince(updatedAt) <= timeout
    }
}

/// Command sent from the keyboard extension or shortcuts to the host app.
public enum DictationCommandAction: String, Codable, Sendable, Equatable, CaseIterable {
    case start
    case stop
    case toggle
    case cancel
    case setPreset
    case ping
}

public struct DictationCommand: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var action: DictationCommandAction
    public var presetID: String?
    public var timestamp: Date

    public init(
        id: String = UUID().uuidString,
        action: DictationCommandAction,
        presetID: String? = nil,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.action = action
        self.presetID = presetID
        self.timestamp = timestamp
    }
}

/// Persisted record for a completed dictation session.
public struct DictationHistoryItem: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID
    public var createdAt: Date
    public var rawText: String
    public var finalText: String
    public var language: String
    public var presetID: String
    public var asrMs: Int
    public var tidyMs: Int
    public var durationSeconds: Double

    public init(
        id: UUID = UUID(),
        createdAt: Date = Date(),
        rawText: String,
        finalText: String,
        language: String = "",
        presetID: String = PromptPreset.defaultID,
        asrMs: Int = 0,
        tidyMs: Int = 0,
        durationSeconds: Double = 0
    ) {
        self.id = id
        self.createdAt = createdAt
        self.rawText = rawText
        self.finalText = finalText
        self.language = language
        self.presetID = presetID
        self.asrMs = asrMs
        self.tidyMs = tidyMs
        self.durationSeconds = durationSeconds
    }
}

/// User configuration shared across the host app and extensions via the App Group container.
public struct SharedSettings: Codable, Sendable, Equatable {
    public var selectedPresetID: String
    public var preferredLanguage: String
    public var autoTidyEnabled: Bool
    public var asrOnlyMode: Bool
    public var warmSessionIdleMinutes: Int
    public var hfMirrorBaseURL: String
    public var hotwords: [String]
    public var customPrompts: [PromptPreset]
    public var autoCopyInApp: Bool
    public var showRawComparison: Bool

    public static let `default` = SharedSettings()

    public init(
        selectedPresetID: String = PromptPreset.defaultID,
        preferredLanguage: String = "auto",
        autoTidyEnabled: Bool = true,
        asrOnlyMode: Bool = false,
        warmSessionIdleMinutes: Int = 15,
        hfMirrorBaseURL: String = SharedConstants.huggingFaceBaseURL,
        hotwords: [String] = [],
        customPrompts: [PromptPreset] = [],
        autoCopyInApp: Bool = true,
        showRawComparison: Bool = true
    ) {
        self.selectedPresetID = selectedPresetID
        self.preferredLanguage = preferredLanguage
        self.autoTidyEnabled = autoTidyEnabled
        self.asrOnlyMode = asrOnlyMode
        self.warmSessionIdleMinutes = warmSessionIdleMinutes
        self.hfMirrorBaseURL = hfMirrorBaseURL
        self.hotwords = hotwords
        self.customPrompts = customPrompts
        self.autoCopyInApp = autoCopyInApp
        self.showRawComparison = showRawComparison
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.selectedPresetID = try container.decodeIfPresent(String.self, forKey: .selectedPresetID) ?? PromptPreset.defaultID
        self.preferredLanguage = try container.decodeIfPresent(String.self, forKey: .preferredLanguage) ?? "auto"
        self.autoTidyEnabled = try container.decodeIfPresent(Bool.self, forKey: .autoTidyEnabled) ?? true
        self.asrOnlyMode = try container.decodeIfPresent(Bool.self, forKey: .asrOnlyMode) ?? false
        self.warmSessionIdleMinutes = try container.decodeIfPresent(Int.self, forKey: .warmSessionIdleMinutes) ?? 15
        self.hfMirrorBaseURL = try container.decodeIfPresent(String.self, forKey: .hfMirrorBaseURL) ?? SharedConstants.huggingFaceBaseURL
        self.hotwords = try container.decodeIfPresent([String].self, forKey: .hotwords) ?? []
        self.customPrompts = try container.decodeIfPresent([PromptPreset].self, forKey: .customPrompts) ?? []
        self.autoCopyInApp = try container.decodeIfPresent(Bool.self, forKey: .autoCopyInApp) ?? true
        self.showRawComparison = try container.decodeIfPresent(Bool.self, forKey: .showRawComparison) ?? true
    }

    public var allPresets: [PromptPreset] {
        PromptPreset.builtIn + customPrompts
    }

    public func preset(withID id: String) -> PromptPreset? {
        allPresets.first { $0.id == id }
    }

    public var activePreset: PromptPreset {
        preset(withID: selectedPresetID) ?? .bilingualClean
    }
}

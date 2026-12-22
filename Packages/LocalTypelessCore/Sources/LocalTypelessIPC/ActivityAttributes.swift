// SPDX-License-Identifier: Apache-2.0

#if os(iOS) && canImport(ActivityKit)
import ActivityKit
import Foundation

/// Local `ActivityKit` attributes for Dynamic Island and Lock Screen dictation controls.
///
/// Updates are driven strictly locally from the host app via `Activity.update(_:)` with zero
/// APNs push entitlement required, ensuring compatibility with free Apple ID sideloading.
public struct LocalTypelessActivityAttributes: ActivityAttributes {
    public struct ContentState: Codable, Hashable, Sendable {
        public var phase: DictationPhase
        public var isWarm: Bool
        public var audioLevel: Float
        public var previewText: String
        public var presetName: String
        public var elapsedSeconds: Int
        public var errorMessage: String?

        public init(
            phase: DictationPhase = .idle,
            isWarm: Bool = false,
            audioLevel: Float = 0,
            previewText: String = "",
            presetName: String = "",
            elapsedSeconds: Int = 0,
            errorMessage: String? = nil
        ) {
            self.phase = phase
            self.isWarm = isWarm
            self.audioLevel = audioLevel
            self.previewText = previewText
            self.presetName = presetName
            self.elapsedSeconds = elapsedSeconds
            self.errorMessage = errorMessage
        }
    }

    public var sessionID: String

    public init(sessionID: String = UUID().uuidString) {
        self.sessionID = sessionID
    }
}
#endif

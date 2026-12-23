// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Shared constants used across the host app, keyboard extension, and widget extension.
public enum SharedConstants {
    public static let appName = "Local Typeless"
    public static let urlScheme = "localtypeless"

    public static let dictateURL = URL(string: "localtypeless://dictate")!
    public static let stopURL = URL(string: "localtypeless://stop")!
    public static let settingsURL = URL(string: "localtypeless://settings")!

    /// Builds a `localtypeless://dictate` URL, optionally carrying a return scheme query parameter.
    public static func dictateURL(returnScheme: String?) -> URL {
        guard let returnScheme, !returnScheme.isEmpty,
              var components = URLComponents(url: dictateURL, resolvingAgainstBaseURL: false) else {
            return dictateURL
        }
        components.queryItems = [URLQueryItem(name: "return", value: returnScheme)]
        return components.url ?? dictateURL
    }

    public static let defaultAppGroupFallback = "group.com.localtypeless.shared"
    public static let appGroupInfoPlistKey = "AppGroupIdentifier"
    public static let osLogSubsystem = "com.localtypeless.app"

    // Darwin notification names (cross-process IPC signals).
    public static let commandNotificationName = "com.localtypeless.command"
    public static let stateNotificationName = "com.localtypeless.state"

    // Hugging Face public, non-gated Core AI ANE model repositories (Apache-2.0).
    public static let asrModelRepoID = "luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE"
    public static let tidyModelRepoID = "luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE"

    public static let huggingFaceBaseURL = "https://huggingface.co"
    public static let huggingFaceMirrorBaseURL = "https://hf-mirror.com"
    public static let huggingFaceBaseURLPresets: [String] = [
        huggingFaceBaseURL,
        huggingFaceMirrorBaseURL
    ]

    // Shared App Group IPC filenames.
    public static let stateFileName = "state.json"
    public static let commandFileName = "command.json"
    public static let historyFileName = "history.json"
    public static let settingsFileName = "settings.json"
    public static let keyboardHeartbeatFileName = "keyboard.json"
    public static let lastCommittedSessionFileName = "last_committed_session.json"
    public static let lastCommittedSessionKey = "localtypeless.keyboard.lastCommittedSessionID"

    // Host app local model storage folder names (under Application Support).
    public static let modelsDirectoryName = "LocalTypelessModels"
    public static let asrModelFolderName = "asr"
    public static let tidyModelFolderName = "q08"

    // Operational defaults.
    public static let warmHeartbeatTimeoutSeconds: TimeInterval = 5.0
    public static let maxHistoryItems = 200
}

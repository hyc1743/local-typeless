import AppIntents
import Foundation
import LocalTypelessIPC

extension Notification.Name {
    static let localTypelessIntentCommand = Notification.Name("com.localtypeless.intentCommand")
}

@discardableResult
private func dispatchIntentCommand(_ action: DictationCommandAction) -> Bool {
    let command = DictationCommand(action: action)
    let bridge = DictationBridge()
    let wrote = bridge.writeCommand(command)
    NotificationCenter.default.post(name: .localTypelessIntentCommand, object: command)
    return wrote
}

struct StartDictationIntent: AppIntent {
    static var title: LocalizedStringResource = "Start Dictation"
    static var description = IntentDescription("Start on-device voice dictation using Local Typeless.")
    static var openAppWhenRun: Bool = true

    func perform() async throws -> some IntentResult {
        dispatchIntentCommand(.start)
        return .result()
    }
}

struct StopDictationIntent: AppIntent {
    static var title: LocalizedStringResource = "Stop & Tidy Dictation"
    static var description = IntentDescription("Stop recording, tidy text on Neural Engine, and copy the result.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ProvidesDialog {
        let bridge = DictationBridge()
        let state = bridge.readState()
        let isWarmOrListening = state?.isHeartbeatFresh() == true || state?.phase == .listening
        guard isWarmOrListening else {
            return .result(dialog: "Local Typeless isn't warm or listening right now. Open the app to start or stop dictation.")
        }
        let wrote = dispatchIntentCommand(.stop)
        if !wrote && !bridge.isSharedContainerAvailable {
            return .result(dialog: "Sent stop signal to the active app session. If nothing happens, open Local Typeless.")
        }
        return .result(dialog: "Stopping dictation and tidying on-device.")
    }
}

struct ToggleDictationIntent: AppIntent {
    static var title: LocalizedStringResource = "Toggle Dictation"
    static var description = IntentDescription("Toggle on-device voice dictation on or off.")
    static var openAppWhenRun: Bool = true

    func perform() async throws -> some IntentResult {
        dispatchIntentCommand(.toggle)
        return .result()
    }
}

struct LocalTypelessShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: ToggleDictationIntent(),
            phrases: [
                "Toggle dictation in \(.applicationName)",
                "Voice input with \(.applicationName)",
                "Dictate with \(.applicationName)"
            ],
            shortTitle: "Toggle Dictation",
            systemImageName: "mic.fill"
        )
        AppShortcut(
            intent: StartDictationIntent(),
            phrases: [
                "Start dictation in \(.applicationName)",
                "Listen with \(.applicationName)"
            ],
            shortTitle: "Start Dictation",
            systemImageName: "waveform"
        )
        AppShortcut(
            intent: StopDictationIntent(),
            phrases: [
                "Stop dictation in \(.applicationName)"
            ],
            shortTitle: "Stop & Tidy",
            systemImageName: "stop.circle.fill"
        )
    }
}

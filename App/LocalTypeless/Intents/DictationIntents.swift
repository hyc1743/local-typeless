import AppIntents
import Foundation
import LocalTypelessIPC

extension Notification.Name {
    static let localTypelessIntentCommand = Notification.Name("com.localtypeless.intentCommand")
}

private func dispatchIntentCommand(_ action: DictationCommandAction) {
    let command = DictationCommand(action: action)
    let bridge = DictationBridge()
    bridge.writeCommand(command)
    NotificationCenter.default.post(name: .localTypelessIntentCommand, object: command)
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

    func perform() async throws -> some IntentResult {
        dispatchIntentCommand(.stop)
        return .result()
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

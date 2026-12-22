import Foundation
import LocalTypelessIPC

#if canImport(ActivityKit)
import ActivityKit
#endif

/// Local-only ActivityKit wrapper (zero APNs dependency).
/// Gracefully becomes a no-op if Live Activities are disabled or stripped during sideloading.
@MainActor
final class LiveActivityManager {
    static let shared = LiveActivityManager()

    #if canImport(ActivityKit)
    private var currentActivity: Activity<LocalTypelessActivityAttributes>?
    #endif

    private init() {}

    var isSupported: Bool {
        #if canImport(ActivityKit)
        return ActivityAuthorizationInfo().areActivitiesEnabled
        #else
        return false
        #endif
    }

    func startOrUpdate(
        sessionID: String,
        phase: DictationPhase,
        isWarm: Bool,
        audioLevel: Float,
        previewText: String,
        presetName: String,
        elapsedSeconds: Int,
        errorMessage: String? = nil
    ) {
        #if canImport(ActivityKit)
        guard ActivityAuthorizationInfo().areActivitiesEnabled else { return }

        let contentState = LocalTypelessActivityAttributes.ContentState(
            phase: phase,
            isWarm: isWarm,
            audioLevel: audioLevel,
            previewText: previewText,
            presetName: presetName,
            elapsedSeconds: elapsedSeconds,
            errorMessage: errorMessage
        )
        let content = ActivityContent(state: contentState, staleDate: Date().addingTimeInterval(30))

        if let activity = currentActivity, activity.activityState == .active {
            Task {
                await activity.update(content)
            }
            return
        }

        // Reuse any already-active activity owned by this process after scene restoration.
        if let existing = Activity<LocalTypelessActivityAttributes>.activities.first(where: { $0.activityState == .active }) {
            currentActivity = existing
            Task {
                await existing.update(content)
            }
            return
        }

        do {
            let attributes = LocalTypelessActivityAttributes(sessionID: sessionID.isEmpty ? UUID().uuidString : sessionID)
            currentActivity = try Activity.request(
                attributes: attributes,
                content: content,
                pushType: nil
            )
        } catch {
            // Silently ignore when Widget Extension is stripped (e.g. free Apple ID w/o extensions).
            currentActivity = nil
        }
        #endif
    }

    func end(immediately: Bool = false) {
        #if canImport(ActivityKit)
        let target = currentActivity
        currentActivity = nil
        guard let activity = target ?? Activity<LocalTypelessActivityAttributes>.activities.first else { return }
        Task {
            await activity.end(nil, dismissalPolicy: immediately ? .immediate : .after(Date().addingTimeInterval(4)))
        }
        #endif
    }
}

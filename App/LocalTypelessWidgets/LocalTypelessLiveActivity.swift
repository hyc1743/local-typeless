import ActivityKit
import LocalTypelessIPC
import SwiftUI
import WidgetKit

struct LocalTypelessLiveActivity: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: LocalTypelessActivityAttributes.self) { context in
            LockScreenLiveActivityView(state: context.state)
                .activityBackgroundTint(Color(red: 0.06, green: 0.08, blue: 0.13).opacity(0.94))
                .activitySystemActionForegroundColor(.white)
        } dynamicIsland: { context in
            DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    HStack(spacing: 8) {
                        phaseBadge(for: context.state.phase, size: 28)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(phaseTitle(for: context.state))
                                .font(.system(size: 13, weight: .semibold, design: .rounded))
                                .foregroundStyle(.white)
                            Text(context.state.presetName)
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(.white.opacity(0.62))
                                .lineLimit(1)
                        }
                    }
                    .padding(.leading, 4)
                }

                DynamicIslandExpandedRegion(.trailing) {
                    Text(formatElapsed(context.state.elapsedSeconds))
                        .font(.system(size: 13, weight: .semibold, design: .monospaced))
                        .foregroundStyle(accentColor(for: context.state.phase))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(accentColor(for: context.state.phase).opacity(0.16), in: Capsule())
                        .padding(.trailing, 4)
                }

                DynamicIslandExpandedRegion(.bottom) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(previewMessage(for: context.state))
                            .font(.system(size: 13, weight: .regular))
                            .foregroundStyle(.white.opacity(context.state.errorMessage == nil ? 0.9 : 0.95))
                            .lineLimit(2)
                            .frame(maxWidth: .infinity, alignment: .leading)

                        HStack(spacing: 10) {
                            Link(destination: actionURL(for: context.state.phase)) {
                                Label(
                                    context.state.phase == .listening ? "Stop & Tidy" : "Dictate",
                                    systemImage: context.state.phase == .listening ? "stop.fill" : "mic.fill"
                                )
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(accentColor(for: context.state.phase), in: Capsule())
                            }

                            Link(destination: SharedConstants.dictateURL) {
                                Text("Open App")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(.white.opacity(0.75))
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 6)
                                    .background(.white.opacity(0.10), in: Capsule())
                            }

                            Spacer(minLength: 0)

                            if context.state.isWarm {
                                HStack(spacing: 4) {
                                    Circle()
                                        .fill(Color.emeraldAccent)
                                        .frame(width: 6, height: 6)
                                    Text("ANE Warm")
                                        .font(.system(size: 10, weight: .medium))
                                        .foregroundStyle(.white.opacity(0.65))
                                }
                            }
                        }
                    }
                    .padding(.horizontal, 4)
                    .padding(.top, 2)
                }
            } compactLeading: {
                Image(systemName: symbolName(for: context.state.phase))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(accentColor(for: context.state.phase))
                    .padding(.leading, 4)
            } compactTrailing: {
                if context.state.phase == .listening {
                    Text(formatElapsed(context.state.elapsedSeconds))
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(accentColor(for: context.state.phase))
                        .padding(.trailing, 4)
                } else {
                    Circle()
                        .fill(context.state.isWarm ? Color.emeraldAccent : accentColor(for: context.state.phase))
                        .frame(width: 7, height: 7)
                        .padding(.trailing, 6)
                }
            } minimal: {
                Image(systemName: symbolName(for: context.state.phase))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(accentColor(for: context.state.phase))
            }
            .widgetURL(actionURL(for: context.state.phase))
            .keylineTint(accentColor(for: context.state.phase))
        }
    }

    private func phaseBadge(for phase: DictationPhase, size: CGFloat) -> some View {
        ZStack {
            Circle()
                .fill(accentColor(for: phase).opacity(0.22))
                .frame(width: size, height: size)
            Image(systemName: symbolName(for: phase))
                .font(.system(size: size * 0.46, weight: .semibold))
                .foregroundStyle(accentColor(for: phase))
        }
    }

    private func symbolName(for phase: DictationPhase) -> String {
        switch phase {
        case .idle: return "waveform"
        case .warmingUp: return "flame.fill"
        case .listening: return "mic.fill"
        case .transcribing: return "waveform.badge.magnifyingglass"
        case .tidying: return "sparkles"
        case .ready: return "checkmark.circle.fill"
        case .error: return "exclamationmark.triangle.fill"
        }
    }

    private func phaseTitle(for state: LocalTypelessActivityAttributes.ContentState) -> String {
        switch state.phase {
        case .idle: return state.isWarm ? "Ready" : "Paused"
        case .warmingUp: return "Warming ANE"
        case .listening: return "Listening"
        case .transcribing: return "Transcribing"
        case .tidying: return "Tidying"
        case .ready:
            return state.previewText.localizedCaseInsensitiveContains("copied") ? "Copied" : "Ready"
        case .error: return "Error"
        }
    }

    private func accentColor(for phase: DictationPhase) -> Color {
        switch phase {
        case .idle: return Color(red: 0.44, green: 0.62, blue: 1.0)
        case .warmingUp: return Color(red: 0.98, green: 0.68, blue: 0.25)
        case .listening: return Color(red: 1.0, green: 0.36, blue: 0.38)
        case .transcribing: return Color(red: 0.30, green: 0.78, blue: 0.96)
        case .tidying: return Color(red: 0.68, green: 0.50, blue: 1.0)
        case .ready: return Color.emeraldAccent
        case .error: return Color(red: 1.0, green: 0.40, blue: 0.35)
        }
    }

    private func previewMessage(for state: LocalTypelessActivityAttributes.ContentState) -> String {
        if let err = state.errorMessage, !err.isEmpty {
            return err
        }
        if !state.previewText.isEmpty {
            return state.previewText
        }
        switch state.phase {
        case .idle:
            return state.isWarm ? "Tap mic on keyboard to dictate without switching." : "Open Local Typeless to warm up models."
        case .warmingUp:
            return "Loading Qwen3-ASR and Qwen3.5 onto Neural Engine..."
        case .listening:
            return "Speak naturally — fillers and corrections will be tidied."
        case .transcribing:
            return "Running on-device speech recognition..."
        case .tidying:
            return "Polishing phrasing locally..."
        case .ready:
            return "Transcript ready."
        case .error:
            return "Something went wrong. Tap to inspect."
        }
    }

    private func actionURL(for phase: DictationPhase) -> URL {
        phase == .listening ? SharedConstants.stopURL : SharedConstants.dictateURL
    }

    private func formatElapsed(_ seconds: Int) -> String {
        let total = max(0, seconds)
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

private struct LockScreenLiveActivityView: View {
    let state: LocalTypelessActivityAttributes.ContentState

    var body: some View {
        HStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(tint.opacity(0.22))
                    .frame(width: 44, height: 44)
                Image(systemName: icon)
                    .font(.system(size: 19, weight: .semibold))
                    .foregroundStyle(tint)
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text("Local Typeless")
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white.opacity(0.65))
                    Text("·")
                        .foregroundStyle(.white.opacity(0.35))
                    Text(state.presetName)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.white.opacity(0.65))
                    Spacer(minLength: 4)
                    Text(formattedTime)
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(tint)
                }

                Text(bodyLine)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(.white)
                    .lineLimit(2)
            }

            Link(destination: state.phase == .listening ? SharedConstants.stopURL : SharedConstants.dictateURL) {
                Image(systemName: state.phase == .listening ? "stop.fill" : "mic.fill")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundStyle(.white)
                    .frame(width: 36, height: 36)
                    .background(tint, in: Circle())
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
    }

    private var icon: String {
        switch state.phase {
        case .idle: return "waveform"
        case .warmingUp: return "flame.fill"
        case .listening: return "mic.fill"
        case .transcribing: return "waveform.badge.magnifyingglass"
        case .tidying: return "sparkles"
        case .ready: return "checkmark.circle.fill"
        case .error: return "exclamationmark.triangle.fill"
        }
    }

    private var tint: Color {
        switch state.phase {
        case .idle: return Color(red: 0.44, green: 0.62, blue: 1.0)
        case .warmingUp: return Color(red: 0.98, green: 0.68, blue: 0.25)
        case .listening: return Color(red: 1.0, green: 0.36, blue: 0.38)
        case .transcribing: return Color(red: 0.30, green: 0.78, blue: 0.96)
        case .tidying: return Color(red: 0.68, green: 0.50, blue: 1.0)
        case .ready: return Color.emeraldAccent
        case .error: return Color(red: 1.0, green: 0.40, blue: 0.35)
        }
    }

    private var bodyLine: String {
        if let err = state.errorMessage, !err.isEmpty { return err }
        if !state.previewText.isEmpty { return state.previewText }
        switch state.phase {
        case .idle: return state.isWarm ? "Warm on Neural Engine — ready" : "Tap to start dictation"
        case .warmingUp: return "Warming up Neural Engine..."
        case .listening: return "Listening..."
        case .transcribing: return "Transcribing speech..."
        case .tidying: return "Tidying transcript..."
        case .ready: return "Transcript ready"
        case .error: return "Dictation error"
        }
    }

    private var formattedTime: String {
        let total = max(0, state.elapsedSeconds)
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

private extension Color {
    static let emeraldAccent = Color(red: 0.20, green: 0.84, blue: 0.60)
}

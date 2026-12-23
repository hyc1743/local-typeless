import LocalTypelessIPC
import SwiftUI
import UIKit

enum LTTheme {
    // Calm, tactile adaptive palette (dark obsidian + crisp ceramic light)
    static let background = Color(uiColor: .systemGroupedBackground)
    static let cardBackground = Color(uiColor: .secondarySystemGroupedBackground)
    static let elevatedSurface = Color(uiColor: .tertiarySystemGroupedBackground)

    static let indigo = Color(red: 0.35, green: 0.50, blue: 0.98)
    static let cyan = Color(red: 0.24, green: 0.78, blue: 0.95)
    static let emerald = Color(red: 0.16, green: 0.79, blue: 0.54)
    static let amber = Color(red: 0.96, green: 0.65, blue: 0.19)
    static let coral = Color(red: 0.98, green: 0.34, blue: 0.38)
    static let violet = Color(red: 0.63, green: 0.45, blue: 0.98)

    static func phaseColor(_ phase: DictationPhase, isWarm: Bool = false) -> Color {
        switch phase {
        case .idle: return isWarm ? emerald : indigo
        case .warmingUp: return amber
        case .listening: return coral
        case .transcribing: return cyan
        case .tidying: return violet
        case .ready: return emerald
        case .error: return coral
        }
    }

    static func phaseLabel(_ phase: DictationPhase, isWarm: Bool = false) -> String {
        switch phase {
        case .idle: return isWarm ? "Ready · Warm" : "Ready"
        case .warmingUp: return "Warming ANE"
        case .listening: return "Listening"
        case .transcribing: return "Transcribing"
        case .tidying: return "Tidying"
        case .ready: return "Done"
        case .error: return "Attention Needed"
        }
    }

    static func phaseSymbol(_ phase: DictationPhase) -> String {
        switch phase {
        case .idle: return "mic.fill"
        case .warmingUp: return "flame.fill"
        case .listening: return "stop.fill"
        case .transcribing: return "waveform"
        case .tidying: return "sparkles"
        case .ready: return "mic.fill"
        case .error: return "exclamationmark.triangle.fill"
        }
    }
}

/// Animated central Typeless voice orb button with tactile spring rings & glow.
struct VoiceOrbView: View {
    let phase: DictationPhase
    let isWarm: Bool
    let audioLevel: Float
    let action: () -> Void

    @State private var breathing = false

    private var tint: Color {
        LTTheme.phaseColor(phase, isWarm: isWarm)
    }

    private var isBusy: Bool {
        phase == .transcribing || phase == .tidying || phase == .warmingUp
    }

    private var dynamicScale: CGFloat {
        switch phase {
        case .listening:
            return 1.0 + CGFloat(max(0, min(1, audioLevel))) * 0.14
        case .transcribing, .tidying:
            return breathing ? 1.05 : 0.96
        default:
            return breathing ? 1.02 : 0.99
        }
    }

    var body: some View {
        Button {
            let impact = UIImpactFeedbackGenerator(style: phase == .listening ? .rigid : .medium)
            impact.impactOccurred()
            action()
        } label: {
            ZStack {
                // Soft outer ambient glow ring
                Circle()
                    .fill(
                        RadialGradient(
                            colors: [tint.opacity(phase == .listening ? 0.42 : 0.22), tint.opacity(0.0)],
                            center: .center,
                            startRadius: 38,
                            endRadius: 96
                        )
                    )
                    .frame(width: 196, height: 196)
                    .scaleEffect(dynamicScale * (breathing ? 1.08 : 0.96))

                // Concentric precision halo
                Circle()
                    .strokeBorder(tint.opacity(phase == .listening ? 0.48 : 0.22), lineWidth: 1.5)
                    .frame(width: 146, height: 146)
                    .scaleEffect(phase == .listening ? 1.0 + CGFloat(audioLevel) * 0.18 : 1.0)

                // Main tactile orb body
                Circle()
                    .fill(
                        LinearGradient(
                            colors: [
                                tint.opacity(0.96),
                                tint.opacity(0.76)
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 118, height: 118)
                    .overlay(
                        Circle()
                            .strokeBorder(Color.white.opacity(0.28), lineWidth: 1.2)
                    )
                    .shadow(color: tint.opacity(0.38), radius: phase == .listening ? 22 : 14, x: 0, y: 8)
                    .scaleEffect(phase == .listening ? 1.0 + CGFloat(audioLevel) * 0.08 : 1.0)

                // Core icon / spinning shimmer
                VStack(spacing: 4) {
                    if isBusy {
                        ProgressView()
                            .progressViewStyle(.circular)
                            .tint(.white)
                            .scaleEffect(1.25)
                    } else {
                        Image(systemName: LTTheme.phaseSymbol(phase))
                            .font(.system(size: 34, weight: .semibold))
                            .foregroundStyle(.white)
                            .contentTransition(.symbolEffect(.replace))
                    }
                }
            }
        }
        .buttonStyle(OrbPressStyle())
        .accessibilityLabel(phase == .listening ? "Stop recording" : "Start dictation")
        .onAppear {
            withAnimation(.easeInOut(duration: 2.2).repeatForever(autoreverses: true)) {
                breathing = true
            }
        }
    }
}

private struct OrbPressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.93 : 1.0)
            .animation(.spring(response: 0.25, dampingFraction: 0.68), value: configuration.isPressed)
    }
}

/// Smooth reactive 7-bar waveform equalizer.
/// Displays distinct flat muted dots when listening at level == 0 so real mic silence
/// is visually unmistakable from live speech input.
struct WaveformBarsView: View {
    let level: Float
    let isActive: Bool
    let tint: Color

    private let weights: [CGFloat] = [0.35, 0.65, 0.88, 1.0, 0.84, 0.60, 0.34]

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 24.0, paused: !isActive)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            let clampedLevel = max(0, min(1, level))
            let isSilentListening = isActive && clampedLevel <= 0.0005
            let isSpeechActive = isActive && clampedLevel > 0.02

            HStack(spacing: 5) {
                ForEach(0..<weights.count, id: \.self) { index in
                    let w = weights[index]
                    let wave = 0.5 + 0.5 * sin(t * 9.0 + Double(index) * 0.85)
                    let height: CGFloat = {
                        if !isActive {
                            return 6 + 5 * w * 0.45
                        }
                        if isSilentListening {
                            return 4.5
                        }
                        if isSpeechActive {
                            let shaped = 0.62 + 0.38 * wave
                            return max(7, CGFloat(clampedLevel) * 34 * w * CGFloat(shaped) + 6)
                        }
                        // Crisp breathing minimal wave for very low non-zero input (0 < level <= 0.02)
                        return 6 + CGFloat(2.5 + 4.5 * wave) * w
                    }()

                    let fillColor: Color = {
                        if !isActive {
                            return tint.opacity(0.26)
                        }
                        if isSilentListening {
                            return Color.secondary.opacity(0.45)
                        }
                        return isSpeechActive ? tint : tint.opacity(0.75)
                    }()

                    Capsule()
                        .fill(fillColor)
                        .frame(width: 4.5, height: height)
                }
            }
            .frame(height: 40)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(isSilentListening ? "Microphone silent" : (isActive ? "Audio level active" : "Waveform idle"))
        }
    }
}

struct MetricBadge: View {
    let label: String
    let value: String
    var tint: Color = LTTheme.indigo

    var body: some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.caption2.weight(.medium))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption2.monospacedDigit().weight(.semibold))
                .foregroundStyle(tint)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(tint.opacity(0.11), in: Capsule())
    }
}

import SwiftUI

struct OnboardingView: View {
    @EnvironmentObject private var coordinator: AppCoordinator
    @Environment(\.dismiss) private var dismiss
    @State private var page = 0

    var body: some View {
        VStack(spacing: 24) {
            HStack {
                Spacer()
                Button("Skip") {
                    finish()
                }
                .font(.subheadline.weight(.medium))
                .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 20)
            .padding(.top, 16)

            TabView(selection: $page) {
                onboardingCard(
                    icon: "arrow.down.circle.fill",
                    tint: LTTheme.cyan,
                    step: "STEP 1 OF 3",
                    title: "Download Local Models",
                    body: "Fetch Qwen3-ASR-1.7B (2.14 GiB) and optional Qwen3.5-0.8B (0.86 GiB) directly to your device. Everything runs privately on the Neural Engine."
                )
                .tag(0)

                onboardingCard(
                    icon: "keyboard.fill",
                    tint: LTTheme.indigo,
                    step: "STEP 2 OF 3",
                    title: "Enable Keyboard & Full Access",
                    body: "Open Settings → General → Keyboard → Keyboards → Add Local Typeless, then turn on Allow Full Access so transcripts insert seamlessly."
                )
                .tag(1)

                onboardingCard(
                    icon: "mic.circle.fill",
                    tint: LTTheme.emerald,
                    step: "STEP 3 OF 3",
                    title: "Tap Mic Anywhere",
                    body: "Warm the Neural Engine once to dictate without switching apps. You can also bind Local Typeless to the Action Button or Back Tap."
                )
                .tag(2)
            }
            .tabViewStyle(.page(indexDisplayMode: .always))
            .indexViewStyle(.page(backgroundDisplayMode: .always))

            Button {
                if page < 2 {
                    withAnimation(.spring(response: 0.35, dampingFraction: 0.8)) {
                        page += 1
                    }
                } else {
                    finish()
                    if !coordinator.isASRInstalled {
                        coordinator.selectedTab = .models
                    }
                }
            } label: {
                Text(page < 2 ? "Continue" : (coordinator.isASRInstalled ? "Start Dictating" : "Go to Models"))
                    .font(.headline.weight(.semibold))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 15)
                    .background(LTTheme.indigo, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .padding(.horizontal, 24)
            .padding(.bottom, 28)
        }
        .background(LTTheme.background)
        .interactiveDismissDisabled()
    }

    private func onboardingCard(icon: String, tint: Color, step: String, title: String, body: String) -> some View {
        VStack(spacing: 18) {
            Spacer()

            ZStack {
                Circle()
                    .fill(tint.opacity(0.14))
                    .frame(width: 112, height: 112)
                Image(systemName: icon)
                    .font(.system(size: 50, weight: .semibold))
                    .foregroundStyle(tint)
            }

            Text(step)
                .font(.caption.weight(.bold))
                .tracking(1.2)
                .foregroundStyle(tint)

            Text(title)
                .font(.title2.weight(.bold))
                .multilineTextAlignment(.center)

            Text(body)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .lineSpacing(4)
                .padding(.horizontal, 28)

            Spacer()
        }
    }

    private func finish() {
        coordinator.completeOnboarding()
        dismiss()
    }
}

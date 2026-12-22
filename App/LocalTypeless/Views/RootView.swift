import SwiftUI

struct RootView: View {
    @EnvironmentObject private var coordinator: AppCoordinator

    var body: some View {
        ZStack(alignment: .top) {
            TabView(selection: $coordinator.selectedTab) {
                DictateView()
                    .tabItem {
                        Label(AppCoordinator.Tab.dictate.title, systemImage: AppCoordinator.Tab.dictate.systemImage)
                    }
                    .tag(AppCoordinator.Tab.dictate)

                ModelsView()
                    .tabItem {
                        Label(AppCoordinator.Tab.models.title, systemImage: AppCoordinator.Tab.models.systemImage)
                    }
                    .tag(AppCoordinator.Tab.models)
                    .badge(coordinator.isASRInstalled ? nil : "!")

                SettingsView()
                    .tabItem {
                        Label(AppCoordinator.Tab.settings.title, systemImage: AppCoordinator.Tab.settings.systemImage)
                    }
                    .tag(AppCoordinator.Tab.settings)
            }
            .tint(LTTheme.indigo)

            if let toast = coordinator.toastMessage {
                Text(toast)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial, in: Capsule())
                    .background(Color.black.opacity(0.65), in: Capsule())
                    .shadow(color: .black.opacity(0.18), radius: 10, y: 4)
                    .padding(.top, 10)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .animation(.spring(response: 0.3, dampingFraction: 0.8), value: coordinator.toastMessage)
                    .allowsHitTesting(false)
            }
        }
        .sheet(isPresented: $coordinator.isShowingOnboarding) {
            OnboardingView()
                .environmentObject(coordinator)
        }
    }
}

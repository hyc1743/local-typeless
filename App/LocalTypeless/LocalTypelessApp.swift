import SwiftUI

@main
struct LocalTypelessApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var coordinator = AppCoordinator()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(coordinator)
                .onOpenURL { url in
                    coordinator.handleOpenURL(url)
                }
                .onChange(of: scenePhase) { _, newPhase in
                    coordinator.handleScenePhaseChange(newPhase)
                }
        }
    }
}

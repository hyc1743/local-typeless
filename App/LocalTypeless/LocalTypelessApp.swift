import SwiftUI

@main
struct LocalTypelessApp: App {
    @StateObject private var coordinator = AppCoordinator()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(coordinator)
                .onOpenURL { url in
                    coordinator.handleOpenURL(url)
                }
        }
    }
}

// swift-tools-version: 6.2
// SPDX-License-Identifier: Apache-2.0

import PackageDescription

let package = Package(
    name: "LocalTypelessCore",
    platforms: [
        .iOS("27.0"),
        .macOS("27.0")
    ],
    products: [
        .library(
            name: "LocalTypelessIPC",
            targets: ["LocalTypelessIPC"]
        ),
        .library(
            name: "LocalTypelessEngine",
            targets: ["LocalTypelessEngine"]
        )
    ],
    targets: [
        .target(
            name: "LocalTypelessIPC",
            path: "Sources/LocalTypelessIPC",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .target(
            name: "LocalTypelessEngine",
            dependencies: ["LocalTypelessIPC"],
            path: "Sources/LocalTypelessEngine",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "LocalTypelessCoreTests",
            dependencies: ["LocalTypelessIPC", "LocalTypelessEngine"],
            path: "Tests/LocalTypelessCoreTests",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ],
    swiftLanguageModes: [.v5]
)

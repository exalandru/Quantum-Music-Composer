// swift-tools-version: 6.0
import PackageDescription

let swift5: [SwiftSetting] = [.swiftLanguageMode(.v5)]

let package = Package(
    name: "QMCApp",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "QMCCore", targets: ["QMCCore"]),
        .library(name: "QMCUI", targets: ["QMCUI"]),
        .executable(name: "QMC", targets: ["QMC"]),
        .executable(name: "QMCVerify", targets: ["QMCVerify"]),
    ],
    targets: [
        .target(
            name: "QMCCore",
            path: "Sources/QMCCore",
            swiftSettings: swift5
        ),
        // Views and `AppModel`: everything the window shows, driven by QMCCore.
        .target(
            name: "QMCUI",
            dependencies: ["QMCCore"],
            path: "Sources/QMCUI",
            swiftSettings: swift5
        ),
        // The shipped app.
        .executableTarget(
            name: "QMC",
            dependencies: ["QMCCore", "QMCUI"],
            path: "Sources/QMC",
            swiftSettings: swift5
        ),
        // Dev-only: renders states off-screen to PNG and drives the model in-process. Never shipped.
        .executableTarget(
            name: "QMCVerify",
            dependencies: ["QMCCore", "QMCUI"],
            path: "Sources/QMCVerify",
            swiftSettings: swift5
        ),
        // Test-only `qmc-engine --serve` stand-in: writes small sine WAVs and speaks PROTOCOL v1.
        .executableTarget(
            name: "StubQMCEngine",
            path: "Tests/StubQMCEngine",
            swiftSettings: swift5
        ),
        .testTarget(
            name: "QMCCoreTests",
            dependencies: ["QMCCore", "StubQMCEngine"],
            path: "Tests/QMCCoreTests",
            exclude: ["real-engine-session.jsonl"],
            swiftSettings: swift5
        ),
        .testTarget(
            name: "QMCUITests",
            dependencies: ["QMCCore", "QMCUI", "StubQMCEngine"],
            path: "Tests/QMCUITests",
            swiftSettings: swift5
        ),
    ]
)

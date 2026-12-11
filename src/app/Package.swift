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
    ],
    dependencies: [
        // The shared model store client and the in-app Models sheet (AppModels, ModelsSheet); Music Composer is an app of the suite.
        // Consumed by path in development (ADR 0004: no copy of QuantumKit code here).
        .package(path: "../../../QuantumKit"),
    ],
    targets: [
        // Resources: quantum-requirements.json (store spec §3.3). The app bundle carries it in Contents/Resources (scripts/build-app.sh);
        // SwiftPM builds (tests, swift run) read it from the resource bundle.
        .target(
            name: "QMCCore",
            dependencies: [.product(name: "QuantumStore", package: "QuantumKit"), .product(name: "QuantumModels", package: "QuantumKit"), .product(name: "QuantumRewriting", package: "QuantumKit")],
            path: "Sources/QMCCore",
            resources: [.copy("Resources")],
            swiftSettings: swift5
        ),
        // Views and `AppModel`: everything the window shows, driven by QMCCore.
        .target(
            name: "QMCUI",
            dependencies: ["QMCCore", .product(name: "QuantumModels", package: "QuantumKit"), .product(name: "QuantumUI", package: "QuantumKit"), .product(name: "QuantumUpdates", package: "QuantumKit"), .product(name: "QuantumSafety", package: "QuantumKit")],
            path: "Sources/QMCUI",
            swiftSettings: swift5
        ),
        // The shipped app.
        .executableTarget(
            name: "QMC",
            dependencies: ["QMCCore", "QMCUI", .product(name: "QuantumModels", package: "QuantumKit")],
            path: "Sources/QMC",
            swiftSettings: swift5
        ),
        // Test-only `qmc-engine --serve` stand-in: writes small sine WAVs and speaks PROTOCOL v1.
        .executableTarget(
            name: "StubQMCEngine",
            path: "Tests/StubQMCEngine",
            swiftSettings: swift5
        ),
        // Test-only: an in-memory model store (QuantumKit's transport, a synthetic catalogue of the seven models QMC requires).
        .target(
            name: "QMCTestSupport",
            dependencies: ["QMCCore", .product(name: "QuantumStore", package: "QuantumKit"), .product(name: "QuantumModels", package: "QuantumKit")],
            path: "Tests/QMCTestSupport",
            swiftSettings: swift5
        ),
        .testTarget(
            name: "QMCCoreTests",
            dependencies: ["QMCCore", "StubQMCEngine", "QMCTestSupport", .product(name: "QuantumStore", package: "QuantumKit"), .product(name: "QuantumModels", package: "QuantumKit")],
            path: "Tests/QMCCoreTests",
            exclude: ["real-engine-session.jsonl"],
            swiftSettings: swift5
        ),
        .testTarget(
            name: "QMCUITests",
            dependencies: ["QMCCore", "QMCUI", "StubQMCEngine", "QMCTestSupport", .product(name: "QuantumStore", package: "QuantumKit"), .product(name: "QuantumModels", package: "QuantumKit"), .product(name: "QuantumSafety", package: "QuantumKit")],
            path: "Tests/QMCUITests",
            swiftSettings: swift5
        ),
    ]
)

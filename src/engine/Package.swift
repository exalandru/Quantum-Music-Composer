// swift-tools-version: 6.0
//
// QMCEngine — MLX Swift music engine for Quantum Music Composer.
// Ground truth: the pinned ACE-Step 1.5 package (torch + MLX-py), see tools/goldens/acestep_xl_capture.py.
import PackageDescription

let package = Package(
    name: "QMCEngine",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "QMCEngine", targets: ["QMCEngine"]),
        .executable(name: "qmc-bench", targets: ["QMCBench"]),
        .executable(name: "qmc-engine", targets: ["QMCEngineServer"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
        // The engine links only QuantumRewriting (Foundation only: the rewriter logic it shares with Quantum Image Studio). The tests also use
        // QuantumStore: the real-weight suites resolve the store's files through it (QP_STORE_ROOT).
        .package(path: "../../../QuantumKit"),
    ],
    targets: [
        .target(
            name: "QMCEngine",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "QuantumRewriting", package: "QuantumKit"),
            ],
            resources: [.copy("Resources/genres_vocab.txt")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QMCBench",
            dependencies: [
                "QMCEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QMCEngineServer",
            dependencies: [
                "QMCEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "QMCEngineTests",
            dependencies: [
                "QMCEngine",
                "QMCEngineServer",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "QuantumStore", package: "QuantumKit"),
            ],
            exclude: ["Fixtures"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)

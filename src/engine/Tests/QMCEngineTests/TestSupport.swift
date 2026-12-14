import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Root of the developer data (golden references, real-weight checkpoints, scratch outputs): `QUANTUM_DEV_DATA`.
/// Unset, every path below points at a folder that does not exist, so the tests that need it skip with the reason.
enum DevData {
    static func path(_ subtree: String) -> String {
        let root = ProcessInfo.processInfo.environment["QUANTUM_DEV_DATA"].flatMap { $0.isEmpty ? nil : $0 } ?? "/QUANTUM_DEV_DATA-not-set"
        return root + "/" + subtree
    }
}

/// Locations and helpers shared by the parity tests. Everything outside the repo (goldens, weights) is addressed
/// through environment variables, each defaulting to its place under `QUANTUM_DEV_DATA`; absent, the tests skip with the reason.
enum TestSupport {
    static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // QMCEngineTests
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // engine
        .deletingLastPathComponent()  // src
        .deletingLastPathComponent()  // repo root

    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static let goldens = URL(fileURLWithPath: env["QMC_GOLDENS"] ?? DevData.path("QMC/goldens/acestep-xl"), isDirectory: true)
    static let hub = URL(fileURLWithPath: (env["QMC_HF_HOME"] ?? DevData.path("QMC/hf")) + "/hub", isDirectory: true)

    /// Upstream MLX's `-fno-fast-math` metallib (SwiftPM builds mlx-swift's with fast math).
    static func configureMetal() {
        let p = env["QMC_MLX_METALLIB"]
            ?? repoRoot.appendingPathComponent("build/goldens-venv/lib/python3.12/site-packages/mlx/lib/mlx.metallib").path
        configureMetalLibrary(path: p)
    }

    static func snapshot(_ repo: String) -> URL? {
        let dir = hub.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--")).appendingPathComponent("snapshots")
        guard let first = try? FileManager.default.contentsOfDirectory(atPath: dir.path).sorted().first else { return nil }
        return dir.appendingPathComponent(first, isDirectory: true)
    }

    static func bundle() throws -> URL {
        guard let s = snapshot("ACE-Step/Ace-Step1.5") else { throw XCTSkip("ACE-Step/Ace-Step1.5 not downloaded under \(hub.path)") }
        return s
    }

    static func variant(_ name: String) throws -> URL {
        let repo = name == "turbo" ? "ACE-Step/acestep-v15-xl-turbo" : "ACE-Step/acestep-v15-xl-sft"
        guard let s = snapshot(repo) else { throw XCTSkip("\(repo) not downloaded under \(hub.path)") }
        return s
    }

    static func golden(_ name: String) throws -> [String: MLXArray] {
        let url = goldens.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("golden \(name) missing in \(goldens.path); run tools/goldens/acestep_xl_capture.py")
        }
        return try loadSafetensors(url)
    }

    static func rel(_ a: MLXArray, _ b: MLXArray) -> (relL2: Double, maxAbs: Double) {
        let x = hostFloats(a), y = hostFloats(b)
        precondition(x.count == y.count, "shape mismatch \(a.shape) vs \(b.shape)")
        var num = 0.0, den = 0.0, mx = 0.0
        for i in 0 ..< x.count {
            let d = Double(x[i]) - Double(y[i])
            num += d * d
            den += Double(y[i]) * Double(y[i])
            mx = max(mx, abs(d))
        }
        return ((num / max(den, 1e-30)).squareRoot(), mx)
    }

    /// Records one line of the parity table (appended to a file when QMC_PARITY_LOG is set).
    static func log(_ block: String, _ r: (relL2: Double, maxAbs: Double), tolRel: Double) {
        let line = String(format: "%@\trelL2=%.3e\tmaxAbs=%.3e\ttol(relL2)=%.1e", block, r.relL2, r.maxAbs, tolRel)
        print("PARITY " + line)
        if let p = env["QMC_PARITY_LOG"], let h = FileHandle(forWritingAtPath: p) ?? { FileManager.default.createFile(atPath: p, contents: nil); return FileHandle(forWritingAtPath: p) }() {
            h.seekToEndOfFile()
            h.write((line + "\n").data(using: .utf8)!)
            try? h.close()
        }
    }

    static func check(_ block: String, _ a: MLXArray, _ b: MLXArray, tolRel: Double, file: StaticString = #filePath, line: UInt = #line) {
        let r = rel(a, b)
        log(block, r, tolRel: tolRel)
        XCTAssertLessThanOrEqual(r.relL2, tolRel, "\(block): relL2 \(r.relL2) maxAbs \(r.maxAbs)", file: file, line: line)
    }
}

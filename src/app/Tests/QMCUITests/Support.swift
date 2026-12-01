import AppKit
import Foundation
import XCTest
@testable import QMCCore
@testable import QMCUI

/// Shared helpers. Tests NEVER touch the real data directory: every model lives in a temporary root.
@MainActor
enum UISupport {
    static func tempRoot() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-ui-test-\(UUID().uuidString)", isDirectory: true)
        precondition(!dir.path.contains("com.exalandru.qmc"), "tests must never use the real data root")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func stubURL(for testCase: XCTestCase) throws -> URL {
        let products = Bundle(for: type(of: testCase)).bundleURL.deletingLastPathComponent()
        let url = products.appendingPathComponent("StubQMCEngine")
        guard FileManager.default.isExecutableFile(atPath: url.path) else {
            struct Missing: Error, CustomStringConvertible { var description: String }
            throw Missing(description: "StubQMCEngine not found at \(url.path)")
        }
        return url
    }

    /// A model over a temporary library. `stub` attaches the stub engine (as `QMC_ENGINE_PATH` would).
    static func model(root: URL, stub: URL? = nil) -> AppModel {
        AppModel(paths: Paths(root: root), engineURL: stub, tokens: MemoryTokenStore(), startTimers: false)
    }

    /// A converted directory as the engine's `convert` leaves it: `qmc-model.json` listing one file of the right size.
    static func fakeConverted(_ models: URL, part: String, variant: String?, bits: Int, bytes: Int = 16, family: Family = .acestep) throws {
        let dir = part == "shared" || part == "codec" ? ModelLayout.sharedDir(models, bits: bits, family: family)
            : ModelLayout.ditDir(models, variant: variant ?? (family == .heartmula ? "happy-new-year" : "turbo"), bits: bits)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("weights.safetensors"))
        var m: [String: Any] = ["format": 1, "family": ModelLayout.manifestFamily(family), "part": part, "bits": family == .heartmula && part == "codec" ? 0 : bits, "group": 64,
                                "files": [["name": "weights.safetensors", "bytes": bytes]]]
        if let variant, family == .acestep { m["variant"] = variant }
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }

    static func content(_ id: String, _ path: String, _ n: Int) -> Data {
        var d = Data(); var i = 0
        let seed = Array((id + path).utf8)
        while d.count < n { d.append(seed[i % seed.count] &+ UInt8(truncatingIfNeeded: i / seed.count)); i += 1 }
        return d
    }

    static func fixtureRepo(_ id: String, _ rev: Character, _ files: [(String, Int)]) -> SourceRepo {
        SourceRepo(id: id, role: "x", revision: String(repeating: rev, count: 40), files: files.map { SourceFile($0.0, Int64($0.1)) })
    }

    /// Small stand-ins for the four ACE-Step repositories (no checksums: sizes only).
    static let fixtureSources = ModelSourceSet(
        root: fixtureRepo("T/root", "a", [("vae/config.json", 300), ("vae/w.safetensors", 5000)]),
        planner: fixtureRepo("T/planner", "b", [("config.json", 200), ("model.safetensors", 9000)]),
        turbo: fixtureRepo("T/turbo", "c", [("config.json", 100), ("model.safetensors", 7000)]),
        sft: fixtureRepo("T/sft", "d", [("config.json", 100), ("model.safetensors", 8000)]))

    /// A hub cache (`<dir>/hub/models--…/snapshots/<rev>/…`, files are links to blobs) holding the fixture repositories.
    static func hubCache(root: URL) throws -> URL {
        let cache = root.appendingPathComponent("hf-cache")
        let fm = FileManager.default
        let s = fixtureSources
        for r in [s.root, s.planner, s.turbo, s.sft] {
            let base = cache.appendingPathComponent("hub/\(r.hubDirectoryName)")
            try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
            for (i, f) in r.files.enumerated() {
                let blob = base.appendingPathComponent("blobs/b\(i)")
                try content(r.id, f.path, Int(f.bytes)).write(to: blob)
                let link = base.appendingPathComponent("snapshots/\(r.revision)/\(f.path)")
                try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
                try fm.createSymbolicLink(atPath: link.path, withDestinationPath: String(repeating: "../", count: f.path.split(separator: "/").count + 1) + "blobs/b\(i)")
            }
        }
        return cache
    }

    static func eventually(_ timeout: TimeInterval = 10, _ condition: @MainActor () -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return condition()
    }

    static func writeWAV(_ url: URL, seconds: Double = 1.0) throws {
        let rate = 8000
        let n = Int(seconds * Double(rate))
        var pcm = Data()
        for i in 0..<n {
            let v = Int16(12000 * sin(2 * .pi * 440 * Double(i) / Double(rate)))
            pcm.append(UInt8(truncatingIfNeeded: v)); pcm.append(UInt8(truncatingIfNeeded: v >> 8))
        }
        func le32(_ x: UInt32) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 4) }
        func le16(_ x: UInt16) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 2) }
        var h = Data("RIFF".utf8)
        h += le32(UInt32(36 + pcm.count)); h += Data("WAVEfmt ".utf8); h += le32(16); h += le16(1); h += le16(1)
        h += le32(UInt32(rate)); h += le32(UInt32(rate * 2)); h += le16(2); h += le16(16)
        h += Data("data".utf8); h += le32(UInt32(pcm.count)); h += pcm
        try h.write(to: url)
    }

    /// A finished request with one take and a real WAV, for the feed/player tests.
    @discardableResult
    static func addTrack(_ app: AppModel, project: String, prompt: String = "warm pads", family: Family = .acestep,
                         variant: String = "sft", instrumental: Bool = false, lyrics: String = "", seed: UInt64 = 42) throws -> (ComposeRequest, Take) {
        let r = ComposeRequest(projectID: project, family: family, variant: variant, prompt: prompt, lyrics: lyrics, instrumental: instrumental,
                               bpm: 92, key: "D minor", duration: 1, params: ["steps": .int(32)], status: .done)
        let t = Take(requestID: r.id, index: 0, seed: seed, status: .done, audioFile: "t-\(seed).wav", duration: 1, sampleRate: 8000)
        try app.store.insert(request: r, takes: [t])
        try writeWAV(app.paths.audioURL(fileName: "t-\(seed).wav"))
        app.reloadAll(); app.reloadFeed()
        return (r, t)
    }
}

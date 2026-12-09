import Foundation
import XCTest

@testable import QMCEngine

/// The real `qmc-engine --serve` executable, command `enhance` (PROTOCOL.md § enhance). The validation tests need no weights; the
/// others need the rewriter's published weights (`QMC_REWRITER_DIR`, default the P9 parity copy).
final class EnhanceServeTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-enh-serve-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    static var rewriterDir: URL {
        URL(fileURLWithPath: TestSupport.env["QMC_REWRITER_DIR"] ?? "$QUANTUM_DEV_DATA/QMC/p9-parity/gemma-4-e4b", isDirectory: true)
    }

    func weightsOrSkip() throws -> [String: Any] {
        guard FileManager.default.fileExists(atPath: Self.rewriterDir.appendingPathComponent("config.json").path) else {
            throw XCTSkip("rewriter weights not at \(Self.rewriterDir.path) (QMC_REWRITER_DIR)")
        }
        // the parity copy is the 4-bit mlx-community snapshot (group 64); the store's gemma-4-e4b-it is 8-bit, same layout
        return try JobFixtures.gemma(flat: Self.rewriterDir, bits: 4)
    }

    func start() throws -> EngineProcess {
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" }, "no ready line\n\(e.stderrLog)")
        return e
    }

    func request(_ id: String, weights w: [String: Any], prompt: String = "synthwave night drive", target: String = "acestep", extra: [String: Any] = [:]) -> [String: Any] {
        var o: [String: Any] = ["cmd": "enhance", "id": id, "weights": w, "target": target, "prompt": prompt, "instrumental": true, "hasLyrics": false, "language": "en", "greedy": true, "seed": 1]
        for (k, v) in extra { o[k] = v }
        return o
    }

    func terminal(_ e: EngineProcess, id: String, timeout: TimeInterval = 180) -> [String: Any]? {
        guard let i = e.wait(timeout: timeout, { ($0["id"] as? String) == id && terminalEvents.contains(eventName($0)) }) else { return nil }
        return e.snapshot()[i]
    }

    func names(_ e: EngineProcess, id: String) -> [String] {
        e.snapshot().filter { ($0["id"] as? String) == id }.map { eventName($0) }
    }

    // MARK: no weights needed

    func testValidation() throws {
        let e = try start()
        let w = JobFixtures.models([JobFixtures.entry("gemma-4-e4b-it", bits: 8, files: ["model/config.json": "/nonexistent/config.json"])])
        var n = 0
        func expectInvalid(_ o: [String: Any], _ fragment: String, file: StaticString = #filePath, line: UInt = #line) {
            n += 1
            var o = o
            o["id"] = "v\(n)"
            e.send(o)
            let t = terminal(e, id: "v\(n)", timeout: 10)
            XCTAssertEqual(t.flatMap { $0["code"] as? String }, "invalid", "\(o)", file: file, line: line)
            XCTAssertTrue((t?["message"] as? String ?? "").contains(fragment), "\(String(describing: t?["message"])) lacks \(fragment)", file: file, line: line)
        }
        expectInvalid(request("x", weights: w, target: "nope"), "unknown family")
        expectInvalid(request("x", weights: w, prompt: "   "), "nothing to build on")
        expectInvalid(request("x", weights: w, prompt: String(repeating: "x", count: 1001)), "1000")
        expectInvalid(request("x", weights: JobFixtures.models([JobFixtures.entry("gemma-4-e4b-it", bits: 8, files: ["model/config.json": "relative/config.json"])])), "absolute")
        expectInvalid(request("x", weights: [:]), "weights.models")
        expectInvalid(request("x", weights: ["rewriter": scratch.path]), "weights.models")
        expectInvalid(request("x", weights: ["converted": "/x", "shared": "/y"]), "no longer accepted")
        expectInvalid(request("x", weights: JobFixtures.models([JobFixtures.entry("other-model", bits: 8, files: ["model/config.json": "/nonexistent/config.json"])])), "gemma-4-e4b-it")
        expectInvalid(request("x", weights: w, extra: ["seed": -1]), "seed")
        expectInvalid(request("x", weights: w, extra: ["greedy": 1]), "greedy")
        var noTarget = request("x", weights: w); noTarget["target"] = nil
        expectInvalid(noTarget, "target")
    }

    func testMissingWeightsAreNamed() throws {
        let e = try start()
        func job(_ files: [String: String]) -> [String: Any] { JobFixtures.models([JobFixtures.entry("gemma-4-e4b-it", bits: 8, files: files)]) }
        e.send(request("m1", weights: job(["tokenizer/tokenizer.json": scratch.appendingPathComponent("t.json").path])))
        let t = try XCTUnwrap(terminal(e, id: "m1", timeout: 20))
        XCTAssertEqual(t["code"] as? String, "weights")
        XCTAssertTrue((t["message"] as? String ?? "").contains("model/config.json"), "the logical path is named: \(t)")
        XCTAssertFalse(names(e, id: "m1").contains("loading"))
        // config and tokenizer there, no shard
        var files: [String: String] = [:]
        for (logical, f) in [("model/config.json", "config.json"), ("tokenizer/tokenizer.json", "tokenizer.json"), ("tokenizer/tokenizer_config.json", "tokenizer_config.json")] {
            try Data("{}".utf8).write(to: scratch.appendingPathComponent(f))
            files[logical] = scratch.appendingPathComponent(f).path
        }
        e.send(request("m2", weights: job(files)))
        let t2 = try XCTUnwrap(terminal(e, id: "m2", timeout: 20))
        XCTAssertEqual(t2["code"] as? String, "weights")
        XCTAssertTrue((t2["message"] as? String ?? "").contains("safetensors"), "\(t2)")
    }

    func testADescriptionAtTheLimitIsAnsweredWithoutReadingTheWeights() throws {
        let e = try start()
        let full = String(repeating: "synthwave ", count: 90)
        e.send(request("f1", weights: JobFixtures.models([JobFixtures.entry("gemma-4-e4b-it", bits: 8, files: ["model/config.json": scratch.appendingPathComponent("not-there").path])]), prompt: full))
        let t = try XCTUnwrap(terminal(e, id: "f1", timeout: 20))
        XCTAssertEqual(eventName(t), "done")
        XCTAssertEqual(t["changed"] as? Bool, false)
        XCTAssertEqual(t["prompt"] as? String, full.trimmingCharacters(in: .whitespaces))
        XCTAssertTrue((t["note"] as? String ?? "").contains("limit"))
        XCTAssertEqual(names(e, id: "f1"), ["done"])
    }

    // MARK: with the real rewriter

    func testGreedyEnhanceIsDeterministicAndKeepsTheRewriterResident() throws {
        let w = try weightsOrSkip()
        let e = try start()
        let extra: [String: Any] = ["target": "heartmula", "instrumental": false, "hasLyrics": true]
        e.send(request("e1", weights: w, extra: extra))
        let t1 = try XCTUnwrap(terminal(e, id: "e1"))
        XCTAssertEqual(eventName(t1), "done", "\(t1)\n\(e.stderrLog)")
        let n1 = names(e, id: "e1")
        XCTAssertEqual(n1.first, "loading")
        XCTAssertTrue(n1.contains("loaded") && n1.contains("stage") && n1.contains("progress"), "\(n1)")
        let loading = e.snapshot().first { eventName($0) == "loading" }
        XCTAssertEqual(loading?["component"] as? String, "rewriter")
        let p1 = try XCTUnwrap(t1["prompt"] as? String)
        XCTAssertFalse(p1.isEmpty)
        XCTAssertGreaterThanOrEqual(t1["attempts"] as? Int ?? 0, 1)
        XCTAssertEqual(t1["rewriterResident"] as? Bool, RewriterResidency.coResident(), "residency follows the rule on this Mac")
        // a second greedy request: the same answer, the rewriter is not loaded again
        e.send(request("e2", weights: w, extra: extra))
        let t2 = try XCTUnwrap(terminal(e, id: "e2"))
        XCTAssertEqual(t2["prompt"] as? String, p1)
        if RewriterResidency.coResident() { XCTAssertFalse(names(e, id: "e2").contains("loading"), "still resident") }
        // unload covers the rewriter: the next request loads it again
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 20) { eventName($0) == "unloaded" })
        e.send(request("e3", weights: w, extra: extra))
        XCTAssertEqual(terminal(e, id: "e3")?["prompt"] as? String, p1)
        XCTAssertTrue(names(e, id: "e3").contains("loading"))
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    func testCancelAndBusy() throws {
        let w = try weightsOrSkip()
        let e = try start()
        e.send(request("c1", weights: w, prompt: "melancholic instrumental synthwave evoking a night drive through a neon city in 1986, Juno-106 pads, LinnDrum, portamento sawtooth lead, saxophone solo", target: "minimax3"))
        XCTAssertNotNil(e.wait(timeout: 60) { eventName($0) == "stage" && ($0["id"] as? String) == "c1" })
        // while it runs: another enhance, a generate, an unload are refused
        e.send(request("c2", weights: w))
        XCTAssertEqual(terminal(e, id: "c2", timeout: 10)?["code"] as? String, "busy")
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 10) { eventName($0) == "error" && $0["code"] as? String == "busy" && $0["id"] == nil })
        e.send(["cmd": "cancel", "id": "c1"])
        let t = try XCTUnwrap(terminal(e, id: "c1"))
        XCTAssertEqual(eventName(t), "cancelled", "\(t)")
        // the engine is free again, and the rewriter works after a cancel
        e.send(request("c3", weights: w))
        XCTAssertEqual(eventName(try XCTUnwrap(terminal(e, id: "c3"))), "done")
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }
}

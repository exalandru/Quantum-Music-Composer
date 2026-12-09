import CryptoKit
import XCTest
@testable import QMCCore

/// Enhance in the core: the `enhance` command and its answer on the wire (src/engine/PROTOCOL.md § enhance), and the queue's hold on the engine.
/// The rewriter is the store model `gemma-4-e4b-it` (installing and resolving it: `ModelSourceTests`).
final class EnhanceTests: XCTestCase {
    func tmp() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-enh-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    // MARK: the pin

    // MARK: install

    // MARK: the command and its answer

    func testTheCommandOnTheWire() throws {
        let gemma = JobWeights(models: [JobModel(modelId: "gemma-4-e4b-it", variant: "q8", bits: 8, groupSize: 64,
                                                 files: ["model/config.json": "/store/blobs/aa", "tokenizer/tokenizer.json": "/store/blobs/bb"])])
        let c = EnhanceCommand(id: "e1", weights: gemma, target: .heartmula, prompt: "synthwave", instrumental: false, hasLyrics: true, language: "en")
        let j = c.json()
        XCTAssertEqual(j["cmd"] as? String, "enhance")
        XCTAssertEqual(j["target"] as? String, "heartmula")
        let models = try XCTUnwrap((j["weights"] as? [String: Any])?["models"] as? [[String: Any]])
        XCTAssertEqual(models.count, 1)
        XCTAssertEqual(models[0]["modelId"] as? String, "gemma-4-e4b-it")
        XCTAssertEqual(models[0]["bits"] as? Int, 8); XCTAssertEqual(models[0]["groupSize"] as? Int, 64)
        XCTAssertEqual(models[0]["files"] as? [String: String], ["model/config.json": "/store/blobs/aa", "tokenizer/tokenizer.json": "/store/blobs/bb"])
        XCTAssertEqual(j["hasLyrics"] as? Bool, true)
        XCTAssertEqual(j["language"] as? String, "en")
        XCTAssertNil(j["greedy"]); XCTAssertNil(j["seed"], "the test mode is never sent by the app")
        XCTAssertNil(EnhanceCommand(id: "e2", weights: .empty, target: .acestep, prompt: "x").json()["language"])
        XCTAssertEqual(EnhanceCommand(id: "e3", weights: .empty, target: .acestep, prompt: "x", greedy: true, seed: 5).json()["seed"] as? UInt64, 5)
    }

    func testAnEnhanceDoneIsParsedAsTheDescriptionAndIsTerminal() throws {
        let line = #"{"attempts":2,"changed":true,"event":"done","id":"e1","note":"","peakMemoryGB":2.9,"prompt":"rich description","seconds":4.5}"#
        let ev = try XCTUnwrap(EngineEventParser.parse(line))
        XCTAssertEqual(ev, .enhanced(id: "e1", prompt: "rich description", changed: true, note: "", attempts: 2, seconds: 4.5))
        XCTAssertTrue(ev.isTerminal)
        XCTAssertEqual(ev.id, "e1")
        // a generate's done is unchanged
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"done","id":"g","seconds":1.5,"peakMemoryGB":2.0,"peakFootprintGB":3.0}"#),
                       .done(id: "g", seconds: 1.5, peakMemoryGB: 2.0, peakFootprintGB: 3.0))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"done","id":"e1","prompt":"x","changed":false,"note":"The description is already as full as the limit allows.","seconds":0.01}"#),
                       .enhanced(id: "e1", prompt: "x", changed: false, note: "The description is already as full as the limit allows.", attempts: 0, seconds: 0.01))
    }

    // MARK: the queue's hold on the engine

    final class Slow: EngineRunner, @unchecked Sendable {
        let lock = NSLock(); var order: [String] = []; var gate: [String: CheckedContinuation<Void, Never>] = [:]
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            lock.withLock { order.append("start " + cmd.prompt) }
            try? await Task.sleep(nanoseconds: 150_000_000)
            for (i, t) in cmd.takes.enumerated() {
                try? Data(count: 4).write(to: URL(fileURLWithPath: t.out))
                onEvent(.take(id: cmd.id, take: i, seed: t.seed, out: t.out, seconds: 0.1, duration: 1, sampleRate: 8000))
            }
            lock.withLock { order.append("end " + cmd.prompt) }
            return .done(seconds: 0.15, peakMemoryGB: nil, peakFootprintGB: nil)
        }
        func cancel(id: String) {}
    }

    /// Runs until the test releases it.
    final class Gated: EngineRunner, @unchecked Sendable {
        let lock = NSLock(); var released = false
        func release() { lock.withLock { released = true } }
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            while !lock.withLock({ released }) { try? await Task.sleep(nanoseconds: 5_000_000) }
            for (i, t) in cmd.takes.enumerated() {
                try? Data(count: 4).write(to: URL(fileURLWithPath: t.out))
                onEvent(.take(id: cmd.id, take: i, seed: t.seed, out: t.out, seconds: 0.1, duration: 1, sampleRate: 8000))
            }
            return .done(seconds: 0.1, peakMemoryGB: nil, peakFootprintGB: nil)
        }
        func cancel(id: String) {}
    }

    func testAHoldWaitsForTheRunningRequestAndKeepsTheNextOneWaiting() async throws {
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (store, root2) = try Support.makeStore(); defer { try? FileManager.default.removeItem(at: root2) }
        let pid = try store.createProject(title: "P", id: "p1").id
        let runner = Slow()
        let q = try Queue(store: store, runner: runner)
        var d = DraftRequest(family: .acestep, variant: "turbo", prompt: "one", takes: 1)
        try q.enqueue(projectID: pid, draft: d)
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNotNil(q.runningRequestID)
        let got = await q.acquireEngine()          // returns once "one" has ended
        XCTAssertTrue(got)
        XCTAssertNil(q.runningRequestID)
        XCTAssertEqual(runner.order, ["start one", "end one"])
        var d2 = d; d2.prompt = "two"
        try q.enqueue(projectID: pid, draft: d2)   // enqueued while held: waits, does not fail
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertEqual(runner.order, ["start one", "end one"], "nothing starts while the engine is held")
        XCTAssertTrue(q.engineIsHeld)
        q.releaseEngine()
        let idle1 = await q.waitUntilIdle(timeout: 10)
        XCTAssertTrue(idle1)
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(runner.order, ["start one", "end one", "start two", "end two"])
        XCTAssertFalse(q.engineIsHeld)
    }

    func testACancelledWaitHoldsNothing() async throws {
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (store, root2) = try Support.makeStore(); defer { try? FileManager.default.removeItem(at: root2) }
        let pid = try store.createProject(title: "P", id: "p1").id
        // The request is held running until the wait has been cancelled: fixed sleeps raced under load (the request had already
        // ended, so the "cancelled" wait acquired the engine).
        let runner = Gated()
        let q = try Queue(store: store, runner: runner)
        let d = DraftRequest(family: .acestep, variant: "turbo", prompt: "one", takes: 1)
        try q.enqueue(projectID: pid, draft: d)
        while q.runningRequestID == nil { try await Task.sleep(nanoseconds: 5_000_000) }
        let waiter = Task { await q.acquireEngine() }
        while !q.engineIsHeld { try await Task.sleep(nanoseconds: 5_000_000) }
        waiter.cancel()
        let value = await waiter.value
        XCTAssertEqual(value, false)
        XCTAssertNotNil(q.runningRequestID, "the request was still running when the wait gave up")
        runner.release()
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertFalse(q.engineIsHeld, "the hold was given back")
        let idle2 = await q.waitUntilIdle(timeout: 10)
        XCTAssertTrue(idle2)
    }
}

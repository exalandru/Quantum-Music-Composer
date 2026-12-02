import CryptoKit
import XCTest
@testable import QMCCore

/// Enhance in the core: the rewriter's pin (QMC 0.3 `enhance/catalogue.py`), its install through the installer (download or local cache, checksums,
/// resume, cancel, remove), the `enhance` command and its answer on the wire (src/engine/PROTOCOL.md § enhance), and the queue's hold on the engine.
final class EnhanceTests: XCTestCase {
    static let repo: SourceRepo = ModelInstallerTests.repo(
        "T/rewriter", role: "rewriter", rev: String(repeating: "7", count: 40),
        files: [("added_tokens.json", 70, false), ("config.json", 90, false), ("model.safetensors", 40_000, true), ("model.safetensors.index.json", 600, false),
                ("tokenizer.json", 3_000, true), ("tokenizer_config.json", 500, false)])
    static var sources: ModelSourceSet { var s = ModelInstallerTests.sources; s.rewriter = repo; return s }

    func installer(models: URL, local: URL? = nil, free: Int64 = 1 << 50) -> ModelInstaller {
        let cfg = ModelInstaller.Config(models: models, baseURL: URL(string: "https://hf.test")!, localHFCache: local, sources: Self.sources,
                                        sessionConfiguration: { let c = URLSessionConfiguration.ephemeral; c.protocolClasses = [FixtureHF.self]; return c },
                                        freeBytes: { _ in free }, volumeName: { _ in "Fixture" })
        return ModelInstaller(config: cfg, converter: FakeConverter())
    }

    func serve(tamper: Set<String> = []) {
        let repo = Self.repo
        FixtureHF.reset { req in
            let comps = req.url!.pathComponents.filter { $0 != "/" }
            guard comps.count >= 5, comps[2] == "resolve", comps[0] + "/" + comps[1] == repo.id, comps[3] == repo.revision,
                  let f = repo.files.first(where: { $0.path == comps[4...].joined(separator: "/") }) else { return .init(status: 404) }
            var body = ModelInstallerTests.content(repo.id, f.path, Int(f.bytes))
            if tamper.contains(f.path) { body[0] ^= 0xff }
            return .init(status: 200, headers: ["X-Linked-Size": "\(body.count)"], body: body)
        }
    }

    func tmp() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-enh-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    // MARK: the pin

    func testThePinIsZeroPointThrees() {
        let r = ModelSources.rewriter
        XCTAssertEqual(r.id, "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        XCTAssertEqual(r.revision, "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b", "QMC 0.3 qmc/enhance/catalogue.py REVISION (commit c25d628)")
        XCTAssertEqual(r.revision.count, 40)
        XCTAssertEqual(r.files.map(\.path), r.files.map(\.path).sorted())
        XCTAssertFalse(r.files.contains { $0.path == "README.md" || $0.path == ".gitattributes" })
        XCTAssertEqual(r.files.first { $0.path == "model.safetensors" }?.bytes, 2_263_022_417)
        XCTAssertEqual(r.files.filter { $0.sha256 != nil }.map(\.path), ["model.safetensors", "tokenizer.json"], "the LFS files carry their oids")
        XCTAssertEqual(r.totalBytes, 2_278_969_697, "sum of the files the engine reads (the Hub tree API at the pinned revision)")
        XCTAssertTrue(r.totalBytes > 2_270_000_000 && r.totalBytes < 2_290_000_000, "0.3's EXPECTED_BYTES is 2.279 GB")
        XCTAssertFalse(r.usesSnapshotLayout)
    }

    // MARK: install

    func testInstallsFromTheNetworkAndLeavesAManifestTheEngineAndTheAppRead() async throws {
        serve()
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("models")
        let inst = installer(models: models)
        let plan = try XCTUnwrap(inst.rewriterPlan())
        XCTAssertEqual(plan.fetchBytes, Self.repo.totalBytes)
        XCTAssertEqual(plan.localFiles, 0)
        let seen = Box<InstallProgress.Phase>()
        _ = try await inst.installRewriter { p in seen.append(p.phase) }
        var phases: [InstallProgress.Phase] = []
        for p in seen.all where phases.last != p { phases.append(p) }
        XCTAssertEqual(phases, [.preparing, .downloading, .converting, .finishing, .done])
        XCTAssertEqual(inst.bytesDownloaded, Self.repo.totalBytes)
        let dir = ModelLayout.rewriterDir(models)
        XCTAssertEqual(dir.path, models.path + "/rewriter/qwen3-4b")
        for f in Self.repo.files {
            XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(f.path)), ModelInstallerTests.content(Self.repo.id, f.path, Int(f.bytes)), f.path)
        }
        let m = try XCTUnwrap(ConvertedManifest.read(dir: dir, part: "model", variant: nil, bits: 4, familyName: "rewriter"))
        XCTAssertEqual(m.sourceRevision, [Self.repo.id: Self.repo.revision])
        XCTAssertEqual(m.totalBytes, Self.repo.totalBytes)
        XCTAssertEqual(InstalledModels.scan(models: models).rewriterBytes, Self.repo.totalBytes)
        XCTAssertNil(inst.rewriterPlan(), "installed: nothing to do")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path), "the staging folder goes")
        XCTAssertNil(InstalledModels.scan(models: models).weights(models: models, variant: "qwen3-4b"), "not a music variant")
        // a music-family reader does not take it for one of its own
        XCTAssertNil(ConvertedManifest.read(dir: dir, part: "model", variant: nil, bits: 4, family: .acestep))
    }

    func testTheLocalHubCacheIsUsedInPlaceAndNeverTouched() async throws {
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let cache = root.appendingPathComponent("hf-cache")
        let base = cache.appendingPathComponent("hub/\(Self.repo.hubDirectoryName)")
        let fm = FileManager.default
        try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        for f in Self.repo.files {
            let blob = f.sha256 ?? "git-\(f.path.hashValue.magnitude)"
            try ModelInstallerTests.content(Self.repo.id, f.path, Int(f.bytes)).write(to: base.appendingPathComponent("blobs/\(blob)"))
            let link = base.appendingPathComponent("snapshots/\(Self.repo.revision)/\(f.path)")
            try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "../../blobs/\(blob)")
        }
        FixtureHF.reset { _ in .init(status: 500) }
        let models = root.appendingPathComponent("models")
        let inst = installer(models: models, local: cache)
        let plan = try XCTUnwrap(inst.rewriterPlan())
        XCTAssertEqual(plan.fetchBytes, 0)
        XCTAssertEqual(plan.localFiles, Self.repo.files.count)
        _ = try await inst.installRewriter { _ in }
        XCTAssertEqual(inst.bytesDownloaded, 0)
        XCTAssertEqual(inst.bytesFromLocal, Self.repo.totalBytes)
        XCTAssertEqual(InstalledModels.scan(models: models).rewriterBytes, Self.repo.totalBytes)
        XCTAssertTrue(fm.fileExists(atPath: base.appendingPathComponent("snapshots/\(Self.repo.revision)/config.json").path), "the cache is untouched")
        XCTAssertTrue(FixtureHF.seen.isEmpty, "no request was made")
    }

    func testAWrongChecksumIsDiscardedAndNothingIsLeftInstalled() async throws {
        serve(tamper: ["model.safetensors"])
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("models")
        do { _ = try await installer(models: models).installRewriter { _ in }; XCTFail("must fail") } catch let e as InstallError {
            XCTAssertEqual(e, .checksumMismatch(file: "model.safetensors"))
        }
        XCTAssertNil(InstalledModels.scan(models: models).rewriterBytes)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.rewriterDir(models).path))
    }

    func testNotEnoughDiskIsSaidBeforeAnythingIsWritten() async throws {
        serve()
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("models")
        do { _ = try await installer(models: models, free: 1000).installRewriter { _ in }; XCTFail("must fail") } catch let e as InstallError {
            XCTAssertEqual(e, .notEnoughDisk(needed: Self.repo.totalBytes, free: 1000, volume: "Fixture"))
            XCTAssertTrue(e.localizedDescription.contains("Fixture"))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: models.path), "nothing was created")
    }

    func testCancelRemovesWhatWasWritten() async throws {
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("models")
        let inst = installer(models: models)
        serve()
        // cancel from the first progress report that has bytes
        let t = Task { try await inst.installRewriter { p in if p.phase == .downloading, p.downloadedBytes > 0 { inst.cancel() } } }
        do { _ = try await t.value; XCTFail("must be cancelled") } catch let e as InstallError { XCTAssertEqual(e, .cancelled) }
        XCTAssertNil(InstalledModels.scan(models: models).rewriterBytes)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.rewriterDir(models).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
    }

    func testAPartialDirectoryIsNotAnInstallAndRemoveFreesTheFolder() async throws {
        serve()
        let root = try tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("models")
        let dir = ModelLayout.rewriterDir(models)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: 10).write(to: dir.appendingPathComponent("config.json"))
        XCTAssertNil(InstalledModels.scan(models: models).rewriterBytes, "no manifest: not installed")
        _ = try await installer(models: models).installRewriter { _ in }
        XCTAssertNotNil(InstalledModels.scan(models: models).rewriterBytes)
        // a shard truncated after the install: no longer "installed" (the manifest lists its size)
        let shard = dir.appendingPathComponent("model.safetensors")
        let h = try FileHandle(forWritingTo: shard); try h.truncate(atOffset: 100); try h.close()
        XCTAssertNil(InstalledModels.scan(models: models).rewriterBytes)
        XCTAssertGreaterThan(ModelInstaller.removeRewriter(models: models), 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: models.appendingPathComponent("rewriter").path), "the family folder goes with it")
        XCTAssertEqual(ModelInstaller.removeRewriter(models: models), 0, "removing twice is harmless")
    }

    // MARK: the command and its answer

    func testTheCommandOnTheWire() throws {
        let c = EnhanceCommand(id: "e1", weights: ["rewriter": "/m/rewriter/qwen3-4b"], target: .heartmula, prompt: "synthwave", instrumental: false, hasLyrics: true, language: "en")
        let j = c.json()
        XCTAssertEqual(j["cmd"] as? String, "enhance")
        XCTAssertEqual(j["target"] as? String, "heartmula")
        XCTAssertEqual((j["weights"] as? [String: String]), ["rewriter": "/m/rewriter/qwen3-4b"])
        XCTAssertEqual(j["hasLyrics"] as? Bool, true)
        XCTAssertEqual(j["language"] as? String, "en")
        XCTAssertNil(j["greedy"]); XCTAssertNil(j["seed"], "the test mode is never sent by the app")
        XCTAssertNil(EnhanceCommand(id: "e2", weights: [:], target: .acestep, prompt: "x").json()["language"])
        XCTAssertEqual(EnhanceCommand(id: "e3", weights: [:], target: .acestep, prompt: "x", greedy: true, seed: 5).json()["seed"] as? UInt64, 5)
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

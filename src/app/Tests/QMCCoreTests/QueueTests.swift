import XCTest
@testable import QMCCore

/// A scripted engine for queue logic that does not need a process.
final class ScriptedRunner: EngineRunner, @unchecked Sendable {
    let log = Box<String>()
    func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
        log.append(cmd.id)
        return .failed(code: "runtime", message: "scripted", completed: [])
    }
    func cancel(id: String) {}
}

/// Store models of a fixed shape for the queue tests (no store: `ModelSourceTests` runs the real one).
struct FixedModels: JobModels {
    var weights = JobWeights(models: [JobModel(modelId: "acestep-15-xl-turbo", variant: "q8", bits: 8, groupSize: 64, files: ["dit/config.json": "/store/blobs/aa"])])
    var fail: Error?
    final class Handle: JobModelsHandle, @unchecked Sendable {
        let weights: JobWeights
        let ended = Box<GenerateOutcome>()
        init(_ w: JobWeights) { weights = w }
        func end(_ outcome: GenerateOutcome) async { ended.append(outcome) }
    }
    func begin(family: Family, variant: String?) async throws -> JobModelsHandle {
        if let fail { throw fail }
        return Handle(weights)
    }
}

final class QueueTests: XCTestCase {
    private struct Rig {
        var store: Store
        var host: EngineHost
        var queue: Queue
        var project: Project
        var dir: URL
    }

    private func rig(_ env: [String: String] = [:], models: JobModels? = FixedModels(),
                     store existing: Store? = nil) throws -> Rig {
        let (store, root) = try existing.map { ($0, $0.paths.root) } ?? Support.makeStore()
        var e = env
        e["STUB_LOG"] = root.appendingPathComponent("commands.log").path
        let host = EngineHost(config: .init(executable: try Support.stubURL(for: self), environment: e,
                                            logURL: store.paths.engineLogURL, readyTimeout: 20, idleCheckInterval: 0.2))
        let q = try Queue(store: store, runner: host, models: models)
        let p = try store.project(id: "p1") ?? store.createProject(title: "Project", id: "p1")
        return Rig(store: store, host: host, queue: q, project: p, dir: root)
    }

    private func sentCommands(_ r: Rig) -> [[String: Any]] {
        let text = (try? String(contentsOf: r.dir.appendingPathComponent("commands.log"))) ?? ""
        return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            .filter { $0["cmd"] as? String == "generate" }
    }

    func testThreeTakeRequestRunsToDone() async throws {
        let r = try rig()
        defer { Task { await r.host.stopAndWait() } }
        let events = Box<QueueEvent>()
        r.queue.onEvent = { events.append($0) }
        let req = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(takes: 3, lyrics: "[Verse]\nhello"))
        let takesAtEnqueue = try r.store.takes(requestID: req.id)
        XCTAssertEqual(takesAtEnqueue.count, 3)
        XCTAssertEqual(Set(takesAtEnqueue.map(\.seed)).count, 3, "three different seeds, recorded before the run")
        XCTAssertEqual(req.params["steps"], .int(8), "turbo default recorded")
        let idle = await r.queue.waitUntilIdle()
        XCTAssertTrue(idle)

        XCTAssertEqual(try r.store.request(id: req.id)?.status, .done)
        let takes = try r.store.takes(requestID: req.id)
        XCTAssertEqual(takes.map(\.status), [.done, .done, .done])
        XCTAssertEqual(takes.map(\.seed), takesAtEnqueue.map(\.seed))
        for t in takes {
            let audio = r.store.paths.audioURL(fileName: try XCTUnwrap(t.audioFile))
            XCTAssertEqual(audio.lastPathComponent, "\(t.id).wav")
            XCTAssertTrue(FileManager.default.fileExists(atPath: audio.path))
            XCTAssertTrue(FileManager.default.fileExists(atPath: r.store.paths.peaksURL(takeID: t.id).path), "peaks written")
            XCTAssertEqual(t.duration ?? 0, 0.5, accuracy: 0.01)
            XCTAssertEqual(t.sampleRate, 8000)
            XCTAssertEqual(t.meta["lyrics"], .string("[Verse]\nla la la"), "planner output kept per take")
            XCTAssertEqual(t.meta["bpm"], .int(96)); XCTAssertEqual(t.meta["plannedOnce"], .bool(true))
            XCTAssertNotNil(t.timings["generate"])
        }
        XCTAssertTrue(events.all.contains(.finished(requestID: req.id, status: .done)))
        // the engine got ONE generate with three takes and the app's recorded seeds / paths
        let sent = sentCommands(r)
        XCTAssertEqual(sent.count, 1)
        let sentTakes = try XCTUnwrap(sent[0]["takes"] as? [[String: Any]])
        XCTAssertEqual(sentTakes.compactMap { ($0["seed"] as? NSNumber)?.uint64Value }, takes.map(\.seed))
        XCTAssertEqual(sentTakes.map { URL(fileURLWithPath: $0["out"] as! String).lastPathComponent }, takes.map { "\($0.id).wav" })
        XCTAssertEqual((sent[0]["weights"] as? NSDictionary), ["models": [["modelId": "acestep-15-xl-turbo", "variant": "q8", "bits": 8, "groupSize": 64,
                                                                           "files": ["dit/config.json": "/store/blobs/aa"]]]] as NSDictionary)
        XCTAssertEqual(try r.store.queuedRequestIDs(), [])
    }

    func testGlobalFIFOAcrossProjectsOneJobAtATime() async throws {
        let r = try rig(["STUB_STEP_MS": "5"])
        defer { Task { await r.host.stopAndWait() } }
        let other = try r.store.createProject(title: "Other")
        try r.queue.pause()
        let a = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "a"))
        let b = try r.queue.enqueue(projectID: other.id, draft: Support.draft(prompt: "b"))
        let c = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "c"))
        XCTAssertEqual(try r.queue.snapshot().waiting.map(\.id), [a.id, b.id, c.id])
        XCTAssertEqual(sentCommands(r).count, 0, "paused: nothing starts")
        try r.queue.resume()
        _ = await r.queue.waitUntilIdle()
        XCTAssertEqual(sentCommands(r).compactMap { $0["id"] as? String }, [a.id, b.id, c.id], "FIFO across projects")
        XCTAssertEqual(r.host.spawnCount, 1)
        for id in [a.id, b.id, c.id] { XCTAssertEqual(try r.store.request(id: id)?.status, .done) }
    }

    func testCancelRunningKeepsFinishedTakes() async throws {
        let r = try rig(["STUB_STEP_MS": "80"])
        defer { Task { await r.host.stopAndWait() } }
        let req = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(takes: 3))
        let ok = await Support.eventually(15) { ((try? self.store(r, req)).map { $0.first?.status == .done }) ?? false }
        XCTAssertTrue(ok, "take 0 finished")
        r.queue.cancelRunning()
        _ = await r.queue.waitUntilIdle()
        let takes = try r.store.takes(requestID: req.id)
        XCTAssertEqual(takes.map(\.status), [.done, .cancelled, .cancelled])
        XCTAssertEqual(try r.store.request(id: req.id)?.status, .cancelled)
        XCTAssertTrue(FileManager.default.fileExists(atPath: r.store.paths.audioURL(fileName: takes[0].audioFile!).path))
        let files = try FileManager.default.contentsOfDirectory(atPath: r.store.paths.audioDir.path)
        XCTAssertEqual(files, [takes[0].audioFile!], "only the finished take's file; no .part")
        XCTAssertNil(try r.store.take(id: takes[1].id)?.audioFile)
    }

    private func store(_ r: Rig, _ req: ComposeRequest) throws -> [Take] { try r.store.takes(requestID: req.id) }

    func testPauseAfterCurrentTakeThenResume() async throws {
        let r = try rig(["STUB_STEP_MS": "60"])
        defer { Task { await r.host.stopAndWait() } }
        let req = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(takes: 3))
        let next = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "second"))
        let paused = Box<Bool>()
        let q = r.queue
        r.queue.onEvent = { ev in
            // first progress inside take 0 → pause
            if case .progress(_, 0, "diffuse", 2, _) = ev, paused.all.isEmpty { paused.append(true); try? q.pause() }
        }
        let idle = await r.queue.waitUntilIdle(timeout: 30)
        XCTAssertTrue(idle)
        XCTAssertTrue(r.queue.isPaused)
        let takes = try r.store.takes(requestID: req.id)
        XCTAssertEqual(takes[0].status, .done, "the current take was finished")
        XCTAssertEqual(takes[1].status, .queued); XCTAssertEqual(takes[2].status, .queued)
        XCTAssertEqual(try r.store.request(id: req.id)?.status, .queued)
        XCTAssertEqual(try r.store.request(id: next.id)?.status, .queued, "nothing else started while paused")
        XCTAssertEqual(try r.store.queuedRequestIDs(), [req.id, next.id], "the paused request stays at the head")
        XCTAssertEqual(try r.store.metaValue(Queue.pausedKey), "1", "pause is persisted")
        XCTAssertEqual(try r.queue.snapshot().paused, true)

        r.queue.onEvent = nil
        try r.queue.resume()
        _ = await r.queue.waitUntilIdle(timeout: 30)
        XCTAssertEqual(try r.store.takes(requestID: req.id).map(\.status), [.done, .done, .done])
        XCTAssertEqual(try r.store.request(id: req.id)?.status, .done)
        XCTAssertEqual(try r.store.request(id: next.id)?.status, .done)
        let sent = sentCommands(r)
        XCTAssertEqual(sent.count, 3, "run, rest of the first request, second request")
        XCTAssertEqual((sent[1]["takes"] as? [[String: Any]])?.count, 2, "only the two unmade takes are asked for")
        XCTAssertNil(try r.store.metaValue(Queue.pausedKey))
        // finished take 0 was not remade
        XCTAssertEqual(try r.store.takes(requestID: req.id)[0].id, takes[0].id)
    }

    func testRemoveAndMoveUpWhileWaitingAndPersistence() async throws {
        let r = try rig()
        defer { Task { await r.host.stopAndWait() } }
        try r.queue.pause()
        let a = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "a"))
        let b = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "b"))
        let c = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "c"))
        try r.queue.moveUp(requestID: c.id)
        XCTAssertEqual(try r.queue.snapshot().waiting.map(\.id), [a.id, c.id, b.id])
        try r.queue.moveUp(requestID: a.id)  // already first: no-op
        XCTAssertEqual(try r.queue.snapshot().waiting.map(\.id), [a.id, c.id, b.id])
        try r.queue.remove(requestID: c.id)
        XCTAssertNil(try r.store.request(id: c.id), "a request that never ran is deleted")
        XCTAssertThrowsError(try r.queue.remove(requestID: "nope"))
        // "relaunch": a new Queue over the same Store sees the same order and the pause
        let r2 = try rig(store: r.store)
        defer { Task { await r2.host.stopAndWait() } }
        XCTAssertTrue(r2.queue.isPaused)
        XCTAssertEqual(try r2.queue.snapshot().waiting.map(\.id), [a.id, b.id])
        try r2.queue.resume()
        _ = await r2.queue.waitUntilIdle()
        XCTAssertEqual(try r2.store.request(id: a.id)?.status, .done)
        XCTAssertEqual(try r2.store.request(id: b.id)?.status, .done)
    }

    func testRunningTakeFoundAtLaunchBecomesFailed() async throws {
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "P", id: "p1")
        let running = ComposeRequest(projectID: p.id, family: .acestep, variant: "turbo", prompt: "was running", status: .running)
        let t0 = Take(requestID: running.id, index: 0, seed: 1, status: .running)
        try store.insert(request: running, takes: [t0], queueSeq: 1)
        let waiting = ComposeRequest(projectID: p.id, family: .acestep, variant: "turbo", prompt: "waiting", status: .queued)
        try store.insert(request: waiting, takes: [Take(requestID: waiting.id, index: 0, seed: 2)], queueSeq: 2)

        let r = try rig(store: store)
        defer { Task { await r.host.stopAndWait() } }
        XCTAssertEqual(try store.take(id: t0.id)?.status, .failed)
        XCTAssertEqual(try store.take(id: t0.id)?.error, "interrupted when the app quit")
        XCTAssertEqual(try store.request(id: running.id)?.status, .failed)
        XCTAssertEqual(try r.queue.snapshot().waiting.map(\.id), [waiting.id])
        XCTAssertNil(try r.queue.snapshot().running)
        r.queue.kick()
        _ = await r.queue.waitUntilIdle()
        XCTAssertEqual(try store.request(id: waiting.id)?.status, .done, "the persisted queue continues after launch")
    }

    func testCrashFailsRequestWithReasonAndNextRequestRespawns() async throws {
        let marker = try Support.tempDir("qmc-marker").appendingPathComponent("crashed").path
        let r = try rig(["STUB_CRASH_AT_TAKE": "1", "STUB_CRASH_MARKER": marker])
        defer { Task { await r.host.stopAndWait() } }
        let doomed = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "doomed", takes: 3))
        _ = await r.queue.waitUntilIdle(timeout: 30)
        let takes = try r.store.takes(requestID: doomed.id)
        XCTAssertEqual(takes.map(\.status), [.done, .failed, .failed], "the written take is kept")
        let req = try XCTUnwrap(try r.store.request(id: doomed.id))
        XCTAssertEqual(req.status, .failed)
        XCTAssertTrue(req.error?.contains("killed by the system") == true, req.error ?? "nil")
        XCTAssertEqual(takes[1].error, req.error)
        let files = try FileManager.default.contentsOfDirectory(atPath: r.store.paths.audioDir.path)
        XCTAssertEqual(files.filter { $0.hasSuffix(".part") }, [], "the crashed take's .part is removed")
        XCTAssertEqual(files.count, 1)

        let fine = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: "fine", takes: 2))
        _ = await r.queue.waitUntilIdle(timeout: 30)
        XCTAssertEqual(try r.store.request(id: fine.id)?.status, .done)
        XCTAssertEqual(r.host.spawnCount, 2, "respawned lazily for the next request")
    }

    func testMissingWeightsFailTheRequestWithoutStartingTheEngine() async throws {
        struct NotInstalled: LocalizedError { var errorDescription: String? { "Download ACE-Step XL Turbo first" } }
        let r = try rig(models: FixedModels(fail: NotInstalled()))
        let req = try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(takes: 2))
        _ = await r.queue.waitUntilIdle()
        XCTAssertEqual(try r.store.request(id: req.id)?.status, .failed)
        XCTAssertEqual(try r.store.request(id: req.id)?.error, "Download ACE-Step XL Turbo first")
        XCTAssertEqual(try r.store.takes(requestID: req.id).map(\.status), [.failed, .failed])
        XCTAssertEqual(r.host.spawnCount, 0)
    }

    func testEnqueueValidatesAndEngineErrorsFailTheRequest() async throws {
        let r = try rig()
        defer { Task { await r.host.stopAndWait() } }
        XCTAssertThrowsError(try r.queue.enqueue(projectID: r.project.id, draft: Support.draft(prompt: ""))) {
            XCTAssertEqual(($0 as? QueueError), .invalid([Problem(code: .emptyPrompt, field: "prompt", message: "Write a description first")]))
        }
        XCTAssertThrowsError(try r.queue.enqueue(projectID: "nope", draft: Support.draft()))
        XCTAssertEqual(try r.store.counts().requests, 0, "nothing was stored for refused drafts")

        let scripted = ScriptedRunner()
        let q = try Queue(store: r.store, runner: scripted)
        let req = try q.enqueue(projectID: r.project.id, draft: Support.draft(takes: 2))
        _ = await q.waitUntilIdle()
        XCTAssertEqual(scripted.log.all, [req.id])
        XCTAssertEqual(try r.store.request(id: req.id)?.status, .failed)
        XCTAssertEqual(try r.store.request(id: req.id)?.error, "scripted")
    }
}

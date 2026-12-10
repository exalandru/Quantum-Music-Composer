import XCTest
@testable import QMCCore

final class EngineHostTests: XCTestCase {
    private func makeHost(_ env: [String: String] = [:], termAfter: Double = 3, killAfter: Double = 10,
                          readyTimeout: Double = 20, cancelGrace: Double = 600) throws -> (EngineHost, URL) {
        let dir = try Support.tempDir("qmc-host")
        var e = env
        e["STUB_LOG"] = dir.appendingPathComponent("commands.log").path
        let host = EngineHost(config: .init(executable: try Support.stubURL(for: self), environment: e,
                                            logURL: dir.appendingPathComponent("logs/engine.log"),
                                            readyTimeout: readyTimeout, termAfter: termAfter, killAfter: killAfter,
                                            idleCheckInterval: 0.2, cancelGrace: cancelGrace, cancelKillAfter: 2))
        return (host, dir)
    }

    private func command(_ dir: URL, id: String = "req-1", takes: Int = 3, family: Family = .acestep) -> GenerateCommand {
        GenerateCommand(id: id, family: family, variant: "turbo", weights: JobWeights(models: [JobModel(modelId: "acestep-15-xl-turbo", variant: "q8", bits: 8, groupSize: 64, files: ["dit/config.json": "/store/blobs/aa"])]), prompt: "warm pad",
                        lyrics: "[Verse]\nla", bpm: 96, key: "D minor", timeSignature: 4, duration: 1, language: "en",
                        takes: (0..<takes).map { .init(seed: UInt64(100 + $0), out: dir.appendingPathComponent("t\($0).wav").path) },
                        params: ["steps": .int(8), "planner": .bool(true)])
    }

    private func logLines(_ dir: URL) -> [[String: Any]] {
        let text = (try? String(contentsOf: dir.appendingPathComponent("commands.log"))) ?? ""
        return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
    }

    func testCommandJSONFollowsTheProtocol() throws {
        var c = command(URL(fileURLWithPath: "/tmp"))
        let j = c.json()
        XCTAssertEqual(j["cmd"] as? String, "generate")
        XCTAssertEqual(j["family"] as? String, "acestep")
        XCTAssertEqual(j["timeSignature"] as? Int, 4)
        XCTAssertEqual(j["format"] as? String, "wav")
        XCTAssertEqual((j["takes"] as? [[String: Any]])?.count, 3)
        XCTAssertEqual((j["params"] as? [String: Any])?["steps"] as? Int64, 8)
        c.bpm = nil; c.key = ""; c.lyrics = ""; c.timeSignature = nil; c.duration = nil; c.language = ""; c.params = [:]
        let k = Set(c.json().keys)
        XCTAssertTrue(k.isDisjoint(with: ["bpm", "key", "lyrics", "timeSignature", "duration", "language", "params"]),
                      "absent = auto: optional fields are omitted")
    }

    func testEventParser() {
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"ready","protocol":1,"pid":5,"families":["acestep"]}"#),
                       .ready(protocolVersion: 1, pid: 5, families: ["acestep"]))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"take","id":"a","take":2,"seed":18446744073709551615,"out":"/x.wav","seconds":1.5,"duration":30,"sampleRate":48000}"#),
                       .take(id: "a", take: 2, seed: UInt64.max, out: "/x.wav", seconds: 1.5, duration: 30, sampleRate: 48000))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"error","code":"busy","message":"m","completed":[0]}"#),
                       .error(id: nil, code: "busy", message: "m", completed: [0]))
        XCTAssertNil(EngineEventParser.parse("not json"))
        XCTAssertNil(EngineEventParser.parse(#"{"event":"mystery"}"#))
        XCTAssertNil(EngineEventParser.parse(#"{"event":"stage"}"#), "stage without id")
    }

    func testReadyThenOneTake() async throws {
        let (host, dir) = try makeHost()
        defer { Task { await host.stopAndWait() } }
        XCTAssertFalse(host.isRunning, "lazy: nothing is spawned before the first request")
        let events = Box<EngineEvent>()
        let out = await host.generate(command(dir, takes: 1)) { events.append($0) }
        guard case .done = out else { return XCTFail("\(out)") }
        XCTAssertEqual(host.spawnCount, 1)
        XCTAssertEqual(host.families, ["acestep", "stableaudio3", "heartmula", "minimax3"])
        XCTAssertTrue(host.isRunning)
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("t0.wav").path))
        // stdout carries protocol lines only; stderr goes to the log file (created by the host)
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("logs").path))
    }

    func testThreeTakesEventsInOrder() async throws {
        let (host, dir) = try makeHost()
        defer { Task { await host.stopAndWait() } }
        let events = Box<EngineEvent>()
        let out = await host.generate(command(dir)) { events.append($0) }
        guard case .done = out else { return XCTFail("\(out)") }
        let all = events.all
        // exactly one terminal event, the last
        XCTAssertEqual(all.filter(\.isTerminal).count, 1)
        guard case .done = all.last else { return XCTFail("last is \(String(describing: all.last))") }
        // loading/loaded first (cold), then plan, planned, then per take: stage diffuse → progress … → stage decode → take
        let take0 = all.firstIndex { if case .take(_, 0, _, _, _, _, _) = $0 { return true }; return false }!
        let take1 = all.firstIndex { if case .take(_, 1, _, _, _, _, _) = $0 { return true }; return false }!
        let take2 = all.firstIndex { if case .take(_, 2, _, _, _, _, _) = $0 { return true }; return false }!
        XCTAssertLessThan(take0, take1); XCTAssertLessThan(take1, take2)
        let planned = all.firstIndex { if case .planned = $0 { return true }; return false }!
        XCTAssertLessThan(planned, take0, "the planner ran before the first take")
        XCTAssertEqual(all.filter { if case .planned = $0 { return true }; return false }.count, 1, "planner once per request")
        if case .loading = all.first {} else { XCTFail("first event \(String(describing: all.first))") }
        for i in 0..<3 {
            let stage = all.firstIndex { if case .stage(_, "diffuse", i) = $0 { return true }; return false }
            let t = all.firstIndex { if case .take(_, i, _, _, _, _, _) = $0 { return true }; return false }!
            XCTAssertNotNil(stage); XCTAssertLessThan(stage!, t)
        }
        // seeds echoed in the take events, files written by `.part` → rename
        var seeds: [UInt64] = []
        for e in all { if case .take(_, _, let s, let out, _, let d, let r) = e {
            seeds.append(s)
            XCTAssertTrue(FileManager.default.fileExists(atPath: out)); XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".part"))
            XCTAssertEqual(d, 1.0, accuracy: 0.001); XCTAssertEqual(r, 8000)
        } }
        XCTAssertEqual(seeds, [100, 101, 102])
        // progress events carry step/steps
        XCTAssertTrue(all.contains { if case .progress(_, 1, "diffuse", 4, 4) = $0 { return true }; return false })
        // what the host wrote to the engine
        let sent = logLines(dir)
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(sent[0]["cmd"] as? String, "generate")
        XCTAssertEqual((sent[0]["takes"] as? [[String: Any]])?.map { $0["seed"] as? Int }, [100, 101, 102])
    }

    func testSecondRequestReusesTheWarmEngine() async throws {
        let (host, dir) = try makeHost()
        defer { Task { await host.stopAndWait() } }
        let e1 = Box<EngineEvent>(), e2 = Box<EngineEvent>()
        _ = await host.generate(command(dir, id: "a", takes: 1)) { e1.append($0) }
        _ = await host.generate(command(dir, id: "b", takes: 1)) { e2.append($0) }
        XCTAssertEqual(host.spawnCount, 1)
        XCTAssertTrue(e1.all.contains { if case .loading = $0 { return true }; return false })
        XCTAssertFalse(e2.all.contains { if case .loading = $0 { return true }; return false }, "models stay resident")
    }

    func testCancelMidTakeKeepsFinishedTakeAndRemovesPart() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "80"])
        defer { Task { await host.stopAndWait() } }
        let events = Box<EngineEvent>()
        let out = await host.generate(command(dir)) { ev in
            events.append(ev)
            if case .progress(let id, 1, _, 2, _) = ev { host.cancel(id: id) }  // in the middle of take 1
        }
        XCTAssertEqual(out, .cancelled(completed: [0]))
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("t0.wav").path), "finished take kept")
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appendingPathComponent("t1.wav").path))
        let left = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".part") }
        XCTAssertEqual(left, [], ".part gone")
        XCTAssertEqual(events.all.filter(\.isTerminal).count, 1)
        // the engine is still there and usable
        let again = await host.generate(command(dir, id: "next", takes: 1)) { _ in }
        guard case .done = again else { return XCTFail("\(again)") }
        XCTAssertEqual(host.spawnCount, 1)
    }

    func testCancelOfAnUnknownIdIsIgnored() async throws {
        let (host, dir) = try makeHost()
        defer { Task { await host.stopAndWait() } }
        let out = await host.generate(command(dir, takes: 1)) { _ in host.cancel(id: "stale") }
        guard case .done = out else { return XCTFail("\(out)") }
    }

    func testQuitWhileBusyEndsCancelledAndTheProcessIsGone() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "80"])
        let events = Box<EngineEvent>()
        let outcome = Box<GenerateOutcome>()
        let started = expectation(description: "take 0 done"); started.assertForOverFulfill = false
        let task = Task {
            let o = await host.generate(self.command(dir)) { ev in
                events.append(ev)
                if case .take(_, 0, _, _, _, _, _) = ev { started.fulfill() }
            }
            outcome.append(o)
        }
        await fulfillment(of: [started], timeout: 10)
        let pid = try XCTUnwrap(host.processID)
        await host.stopAndWait()
        await task.value
        XCTAssertEqual(outcome.all, [.cancelled(completed: [0])], "a running request ends `cancelled` on quit")
        XCTAssertFalse(host.isRunning)
        XCTAssertEqual(kill(pid, 0), -1, "process reaped"); XCTAssertEqual(errno, ESRCH)
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("t0.wav").path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".part") }, [])
        // lazy respawn afterwards
        let again = await host.generate(command(dir, id: "after", takes: 1)) { _ in }
        guard case .done = again else { return XCTFail("\(again)") }
        XCTAssertEqual(host.spawnCount, 2)
        await host.stopAndWait()
    }

    func testStopEscalatesToSIGTERMWhenQuitIsIgnored() async throws {
        let (host, dir) = try makeHost(["STUB_IGNORE_QUIT": "quit"], termAfter: 0.4, killAfter: 6)
        _ = await host.generate(command(dir, takes: 1)) { _ in }
        let pid = try XCTUnwrap(host.processID)
        let t0 = Date()
        await host.stopAndWait()
        let dt = Date().timeIntervalSince(t0)
        XCTAssertGreaterThanOrEqual(dt, 0.35, "waited for the quit grace")
        XCTAssertLessThan(dt, 3, "SIGTERM was enough, no wait for the KILL deadline")
        XCTAssertEqual(kill(pid, 0), -1)
    }

    func testStopEscalatesToSIGKILLWhenTermIsIgnoredToo() async throws {
        let (host, dir) = try makeHost(["STUB_IGNORE_QUIT": "all"], termAfter: 0.3, killAfter: 1.2)
        _ = await host.generate(command(dir, takes: 1)) { _ in }
        let pid = try XCTUnwrap(host.processID)
        let t0 = Date()
        await host.stopAndWait()
        let dt = Date().timeIntervalSince(t0)
        XCTAssertGreaterThanOrEqual(dt, 1.1, "SIGKILL only at the deadline")
        XCTAssertLessThan(dt, 5)
        XCTAssertEqual(kill(pid, 0), -1)
    }

    func testCrashReportsReasonAndNextRequestRespawns() async throws {
        let dir0 = try Support.tempDir("qmc-marker")
        let (host, dir) = try makeHost(["STUB_CRASH_AT_TAKE": "1", "STUB_CRASH_MARKER": dir0.appendingPathComponent("crashed").path])
        defer { Task { await host.stopAndWait() } }
        let events = Box<EngineEvent>()
        let out = await host.generate(command(dir)) { events.append($0) }
        guard case .died(let reason, _, let signal) = out else { return XCTFail("\(out)") }
        XCTAssertEqual(signal, SIGKILL)
        XCTAssertTrue(reason.contains("killed by the system"), reason)
        XCTAssertEqual(host.lastDeath, reason)
        XCTAssertFalse(host.isRunning)
        XCTAssertEqual(events.all.filter { if case .take = $0 { return true }; return false }.count, 1, "take 0 was written before")
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("t0.wav").path))
        // respawn on the next request
        let next = await host.generate(command(dir, id: "second")) { _ in }
        guard case .done = next else { return XCTFail("\(next)") }
        XCTAssertEqual(host.spawnCount, 2)
    }

    func testExitBeforeReadyIsReported() async throws {
        let (host, dir) = try makeHost(["STUB_EXIT_BEFORE_READY": "1"])
        let out = await host.generate(command(dir, takes: 1)) { _ in }
        guard case .died(let reason, _, _) = out else { return XCTFail("\(out)") }
        XCTAssertTrue(reason.contains("exit status 42"), reason)
    }

    func testMissingExecutableIsReported() async throws {
        let host = EngineHost(config: .init(executable: URL(fileURLWithPath: "/nonexistent/qmc-engine")))
        let out = await host.generate(command(try Support.tempDir(), takes: 1)) { _ in }
        guard case .died(let reason, _, _) = out else { return XCTFail("\(out)") }
        XCTAssertTrue(reason.contains("could not be started"), reason)
    }

    func testOnlyOneRequestAtATime() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "60"])
        defer { Task { await host.stopAndWait() } }
        let started = expectation(description: "running"); started.assertForOverFulfill = false
        let first = Task { await host.generate(self.command(dir, id: "one")) { if case .stage = $0 { started.fulfill() } } }
        await fulfillment(of: [started], timeout: 10)
        let second = await host.generate(command(dir, id: "two", takes: 1)) { _ in }
        guard case .failed(let code, _, _) = second else { return XCTFail("\(second)") }
        XCTAssertEqual(code, "busy")
        host.cancel(id: "one")
        _ = await first.value
    }

    func testIdleUnloadIsSentByTheHost() async throws {
        let (host, dir) = try makeHost()
        defer { Task { await host.stopAndWait() } }
        host.idleSecondsProvider = { 1 }
        _ = await host.generate(command(dir, takes: 1)) { _ in }
        let sent = await Support.eventually(8) { self.logLines(dir).contains { $0["cmd"] as? String == "unload" } }
        XCTAssertTrue(sent, "host sends `unload` after the idle delay")
        // unload while busy is refused
        let (busyHost, d2) = try makeHost(["STUB_STEP_MS": "80"])
        let started = expectation(description: "running"); started.assertForOverFulfill = false
        let run = Task { await busyHost.generate(self.command(d2, id: "z")) { if case .stage = $0 { started.fulfill() } } }
        await fulfillment(of: [started], timeout: 10)
        do { try await busyHost.unload(deferWhenBusy: false); XCTFail("should throw") } catch { XCTAssertEqual(error as? EngineHostError, .busy) }
        busyHost.cancel(id: "z"); _ = await run.value
        await busyHost.stopAndWait()
    }

    func testExplicitUnload() async throws {
        let (host, dir) = try makeHost()
        defer { Task { await host.stopAndWait() } }
        _ = await host.generate(command(dir, takes: 1)) { _ in }
        try await host.unload()
        let events = Box<EngineEvent>()
        _ = await host.generate(command(dir, id: "again", takes: 1)) { events.append($0) }
        XCTAssertTrue(events.all.contains { if case .loading = $0 { return true }; return false }, "models were released")
    }

    // MARK: unload while a request runs

    private func unloadLineCount(_ dir: URL) -> Int { logLines(dir).filter { $0["cmd"] as? String == "unload" }.count }

    func testUnloadAskedMidRequestWaitsForTheRequestEnd() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "60"])
        defer { Task { await host.stopAndWait() } }
        let events = Box<EngineEvent>()
        let unloadSentBeforeTerminal = Box<Bool>()
        let unloadTask = Box<Task<Void, Error>>()
        let outcome = await host.generate(command(dir)) { ev in
            events.append(ev)
            if case .stage(_, "diffuse", 0) = ev { unloadTask.append(Task { try await host.unload() }) }
            if ev.isTerminal { unloadSentBeforeTerminal.append(self.unloadLineCount(dir) > 0) }
        }
        guard case .done = outcome else { return XCTFail("\(outcome)") }
        XCTAssertEqual(events.all.filter(\.isTerminal).count, 1)
        XCTAssertEqual(events.all.filter { if case .take = $0 { return true }; return false }.count, 3, "the request ran to its end")
        XCTAssertEqual(unloadSentBeforeTerminal.all, [false], "no `unload` reached the engine while the request ran")
        let waiter = try XCTUnwrap(unloadTask.all.first)
        try await waiter.value  // the waiter resumes once the engine answered
        let cmds = logLines(dir).compactMap { $0["cmd"] as? String }
        XCTAssertEqual(cmds, ["generate", "unload"], "unload written after the request ended, once")
        let again = Box<EngineEvent>()
        _ = await host.generate(command(dir, id: "again", takes: 1)) { again.append($0) }
        XCTAssertTrue(again.all.contains { if case .loading = $0 { return true }; return false }, "models were released")
        XCTAssertEqual(host.spawnCount, 1)
    }

    func testIdLessBusyDuringARequestWithAnUnloadInFlightEndsNoRequest() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "80", "STUB_UNLOAD_BUSY": "1"])
        defer { Task { await host.stopAndWait() } }
        _ = await host.generate(command(dir, id: "warm", takes: 1)) { _ in }  // the engine is up and idle
        let unloadTask = Task { try await host.unload() }
        let sent = await Support.eventually(10) { self.unloadLineCount(dir) > 0 }
        XCTAssertTrue(sent)
        // The request starts after the `unload` line; the engine answers that `unload` with an id-less `busy` while it runs.
        let events = Box<EngineEvent>()
        let outcome = await host.generate(command(dir, id: "running", takes: 3)) { events.append($0) }
        guard case .done = outcome else { return XCTFail("the request must end with its own terminal event, got \(outcome)") }
        XCTAssertEqual(events.all.filter(\.isTerminal).count, 1)
        XCTAssertEqual(events.all.filter { if case .take = $0 { return true }; return false }.count, 3)
        do { try await unloadTask.value; XCTFail("the engine refused the unload") }
        catch { XCTAssertEqual(error as? EngineHostError, .busy, "the waiter resumed with the refusal") }
    }

    // MARK: cancel escalation

    func testCancelHonouredInTimeKillsNothing() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "80"], cancelGrace: 30)
        defer { Task { await host.stopAndWait() } }
        let events = Box<EngineEvent>()
        let out = await host.generate(command(dir)) { ev in
            events.append(ev)
            if case .progress(let id, 1, _, 2, _) = ev { host.cancel(id: id) }
        }
        XCTAssertEqual(out, .cancelled(completed: [0]))
        XCTAssertEqual(events.all.filter(\.isTerminal).count, 1)
        let pid = try XCTUnwrap(host.processID)
        let again = await host.generate(command(dir, id: "next", takes: 1)) { _ in }
        guard case .done = again else { return XCTFail("\(again)") }
        XCTAssertEqual(host.spawnCount, 1)
        XCTAssertEqual(host.processID, pid)
    }

    func testCancelIgnoredByTheEngineKillsItAndTheNextRequestRespawns() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "400", "STUB_IGNORE_CANCEL": "1"], cancelGrace: 0.3)
        defer { Task { await host.stopAndWait() } }
        let events = Box<EngineEvent>()
        let pids = Box<Int32>()
        let out = await host.generate(command(dir, id: "stuck")) { ev in
            events.append(ev)
            if case .take(_, 0, _, _, _, _, _) = ev { pids.append(host.processID ?? 0); host.cancel(id: "stuck") }
        }
        XCTAssertEqual(out, .cancelled(completed: [0]), "ends cancelled with the take that was finished")
        XCTAssertEqual(events.all.filter(\.isTerminal).count, 1)
        guard case .cancelled(_, let c) = events.all.last else { return XCTFail("last event \(String(describing: events.all.last))") }
        XCTAssertEqual(c, [0])
        let oldPid = try XCTUnwrap(pids.all.first)
        let gone = await Support.eventually(10) { kill(oldPid, 0) == -1 && errno == ESRCH }
        XCTAssertTrue(gone, "the engine process was terminated")
        let next = await host.generate(command(dir, id: "next", takes: 1)) { _ in }
        guard case .done = next else { return XCTFail("\(next)") }
        XCTAssertEqual(host.spawnCount, 2, "a fresh engine served the next request")
        XCTAssertNotEqual(host.processID, oldPid)
    }

    func testTerminalEventBeforeTheGraceEndsCancelsTheEscalation() async throws {
        let (host, dir) = try makeHost(["STUB_STEP_MS": "100", "STUB_CANCEL_DELAY_MS": "500"], cancelGrace: 1.5)
        defer { Task { await host.stopAndWait() } }
        let out = await host.generate(command(dir, id: "late", takes: 3)) { ev in
            if case .stage(_, "diffuse", 0) = ev { host.cancel(id: "late") }
        }
        guard case .cancelled = out else { return XCTFail("\(out)") }
        let pid = try XCTUnwrap(host.processID)
        // A newer request is running when the old grace period ends: it must not be touched.
        let next = await host.generate(command(dir, id: "newer", takes: 8)) { _ in }
        guard case .done = next else { return XCTFail("\(next)") }
        XCTAssertEqual(host.spawnCount, 1)
        XCTAssertEqual(host.processID, pid)
        XCTAssertEqual(kill(pid, 0), 0, "the engine is alive")
    }
}

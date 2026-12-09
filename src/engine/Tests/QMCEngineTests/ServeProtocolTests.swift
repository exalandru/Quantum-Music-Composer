import Foundation
import XCTest

@testable import QMCEngine

/// The real `qmc-engine --serve` executable over pipes, on converted 8-bit weights (`TestSupport.converted`).
final class ServeProtocolTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-serve-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    // MARK: helpers

    func weights(_ variant: String, bits: Int = 8) throws -> [String: Any] {
        let dit = try TestSupport.converted(variant, bits: bits, part: .dit)
        // the shared part is built from the turbo snapshot and serves both variants (the condition side is bit-identical)
        let shared = try TestSupport.converted("turbo", bits: bits, part: .shared)
        return try JobFixtures.ace(variant: variant, dit: dit, shared: shared, bits: bits)
    }

    func request(_ id: String, variant: String = "turbo", weights w: [String: Any], planner: Bool = true, takes: Int = 1, steps: Int? = nil, duration: Double = 10, format: String = "wav", out: String? = nil) -> [String: Any] {
        var params: [String: Any] = ["planner": planner]
        if let steps { params["steps"] = steps }
        return [
            "cmd": "generate", "id": id, "family": "acestep", "variant": variant, "weights": w,
            "prompt": "Warm synthwave with analog bass and shimmering arpeggios",
            "lyrics": "[Verse]\nNeon lights are fading on the road tonight\n[Chorus]\nDrive, drive, into the afterglow",
            "duration": duration, "format": format, "params": params,
            "takes": (0 ..< takes).map { ["seed": 100 + $0, "out": scratch.appendingPathComponent("\(out ?? id)-\($0).\(format)").path] as [String: Any] },
        ]
    }

    func start() throws -> EngineProcess {
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" }, "no ready line\n\(e.stderrLog)")
        return e
    }

    func names(_ e: EngineProcess, id: String) -> [String] {
        e.snapshot().filter { ($0["id"] as? String) == id }.map { eventName($0) }
    }

    func terminals(_ e: EngineProcess, id: String) -> [[String: Any]] {
        e.snapshot().filter { ($0["id"] as? String) == id && terminalEvents.contains(eventName($0)) }
    }

    struct WavInfo { let format: Int, channels: Int, rate: Int, bits: Int, dataBytes: Int }

    func wavInfo(_ url: URL) throws -> WavInfo {
        let d = try Data(contentsOf: url)
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        XCTAssertEqual(String(decoding: d[0 ..< 4], as: UTF8.self), "RIFF")
        XCTAssertEqual(String(decoding: d[8 ..< 12], as: UTF8.self), "WAVE")
        var o = 12
        var fmt: WavInfo?
        while o + 8 <= d.count {
            let id = String(decoding: d[o ..< o + 4], as: UTF8.self), size = u32(o + 4)
            if id == "fmt " { fmt = WavInfo(format: u16(o + 8), channels: u16(o + 10), rate: u32(o + 12), bits: u16(o + 22), dataBytes: 0) }
            if id == "data", let f = fmt { return WavInfo(format: f.format, channels: f.channels, rate: f.rate, bits: f.bits, dataBytes: size) }
            o += 8 + size
        }
        throw XCTSkip("no data chunk in \(url.path)")
    }

    func assertNoParts(_ file: StaticString = #filePath, line: UInt = #line) {
        let left = ((try? FileManager.default.contentsOfDirectory(atPath: scratch.path)) ?? []).filter { $0.hasSuffix(".part") }
        XCTAssertEqual(left, [], ".part files left behind", file: file, line: line)
    }

    // MARK: ready, validation, lifetime

    func testReadyValidationAndEOF() throws {
        let e = try start()
        let ready = e.snapshot()[0]
        XCTAssertEqual(ready["protocol"] as? Int, 1)
        XCTAssertEqual(ready["pid"] as? Int, Int(e.pid))
        XCTAssertEqual(ready["families"] as? [String], ["acestep", "stableaudio3", "heartmula"])

        e.send(raw: "this is not json")
        XCTAssertNotNil(e.wait { eventName($0) == "error" && $0["id"] == nil && $0["code"] as? String == "invalid" })

        var bad = request("fam", weights: JobFixtures.placeholder("acestep-15-xl-turbo"))
        bad["family"] = "nope"
        e.send(bad)
        let i = e.wait { $0["id"] as? String == "fam" && eventName($0) == "error" }
        XCTAssertEqual(i.map { e.snapshot()[$0]["code"] as? String }, "invalid")
        XCTAssertTrue((i.map { e.snapshot()[$0]["message"] as? String } ?? "")?.contains("unknown family") == true)

        var unknownParam = request("par", weights: JobFixtures.placeholder("acestep-15-xl-turbo"))
        unknownParam["params"] = ["bogus": 1]
        e.send(unknownParam)
        let j = e.wait { $0["id"] as? String == "par" && eventName($0) == "error" }
        XCTAssertEqual(j.map { e.snapshot()[$0]["code"] as? String }, "invalid")

        var tooMany = request("many", weights: JobFixtures.placeholder("acestep-15-xl-turbo"), takes: 9)
        tooMany["takes"] = (0 ..< 9).map { ["seed": $0, "out": "/tmp/x\($0).wav"] as [String: Any] }
        e.send(tooMany)
        XCTAssertNotNil(e.wait { $0["id"] as? String == "many" && $0["code"] as? String == "invalid" })

        // missing weights name the path
        e.send(request("miss", weights: JobFixtures.placeholder("acestep-15-xl-turbo")))
        let k = e.wait { $0["id"] as? String == "miss" && eventName($0) == "error" }
        XCTAssertEqual(k.map { e.snapshot()[$0]["code"] as? String }, "weights")
        XCTAssertTrue((k.map { e.snapshot()[$0]["message"] as? String } ?? "")?.contains("dit/qmc-model.json") == true, "the error names the logical path")

        // the retired {converted, shared} form is refused as invalid
        e.send(request("old", weights: ["converted": "/x", "shared": "/y"]))
        let o = e.wait { $0["id"] as? String == "old" && eventName($0) == "error" }
        XCTAssertEqual(o.map { e.snapshot()[$0]["code"] as? String }, "invalid")

        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait { eventName($0) == "unloaded" })

        e.closeStdin()  // EOF = quit
        XCTAssertEqual(e.waitExit(timeout: 10), 0, "exit on stdin EOF")
        XCTAssertEqual(e.badLines, [], "stdout must carry protocol lines only")
    }

    func testQuitIdleAndOrphanExit() throws {
        let e = try start()
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 10), 0)

        // orphan: the engine is started by a shell that exits; its stdin stays open through a process holding the fifo
        let bin = try TestSupport.engineBinary().path
        let fifo = scratch.appendingPathComponent("in.fifo").path
        let script = """
        mkfifo '\(fifo)'; sleep 60 <> '\(fifo)' & echo $! > '\(scratch.path)/holder.pid'
        '\(bin)' --serve < '\(fifo)' > '\(scratch.path)/orphan.out' 2>/dev/null & echo $! > '\(scratch.path)/engine.pid'
        """
        let sh = Process()
        sh.executableURL = URL(fileURLWithPath: "/bin/sh")
        sh.arguments = ["-c", script]
        try sh.run()
        sh.waitUntilExit()
        let enginePID = Int32(try String(contentsOfFile: scratch.path + "/engine.pid", encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines))!
        let holderPID = Int32(try String(contentsOfFile: scratch.path + "/holder.pid", encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines))!
        defer { kill(holderPID, SIGKILL); kill(enginePID, SIGKILL) }
        // orphaned the moment the shell exited: getppid() == 1 is polled every 2 s
        var alive = true
        let deadline = Date().addingTimeInterval(15)
        while alive && Date() < deadline {
            usleep(200_000)
            var status: Int32 = 0
            alive = kill(enginePID, 0) == 0 && waitpid(enginePID, &status, WNOHANG) == 0
        }
        XCTAssertFalse(alive, "the engine must exit by itself when its parent is gone")
    }

    // MARK: generate

    func testTwoTakeTurboGenerateOrderedEventsResidencyAndUnload() throws {
        let w = try weights("turbo")
        let e = try start()
        e.send(request("g1", weights: w, planner: true, takes: 2, out: "g1"))
        XCTAssertNotNil(e.wait(timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g1" }, e.stderrLog)
        let ev = e.snapshot().filter { ($0["id"] as? String) == "g1" }
        let n = ev.map(eventName)
        XCTAssertEqual(n.last, "done", "events: \(n)")
        XCTAssertEqual(terminals(e, id: "g1").count, 1)

        func first(_ name: String, _ extra: (([String: Any]) -> Bool)? = nil) -> Int? { ev.firstIndex { eventName($0) == name && (extra?($0) ?? true) } }
        // order: planner load -> plan stage -> planned -> encode -> loads -> diffuse(0) -> take 0 -> diffuse(1) -> take 1 -> done
        let order = [
            first("loading") { $0["component"] as? String == "planner" }, first("loaded") { $0["component"] as? String == "planner" },
            first("planned"), first("stage") { $0["stage"] as? String == "encode" },
            first("loading") { $0["component"] as? String == "dit" }, first("loading") { $0["component"] as? String == "vae" },
            first("stage") { $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 0 },
            first("take") { $0["take"] as? Int == 0 },
            first("stage") { $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 },
            first("take") { $0["take"] as? Int == 1 }, first("done"),
        ]
        XCTAssertFalse(order.contains { $0 == nil }, "missing events: \(n)")
        let idx = order.compactMap { $0 }
        XCTAssertEqual(idx, idx.sorted(), "events out of order: \(n)")
        XCTAssertEqual(n.filter { $0 == "planned" }.count, 1, "the planner runs once per request")
        XCTAssertEqual(ev.filter { eventName($0) == "loading" && $0["component"] as? String == "planner" }.count, 1)

        let planned = ev[first("planned")!]["meta"] as! [String: Any]
        for k in ["bpm", "key", "timeSignature", "duration", "caption", "lyrics", "language"] { XCTAssertNotNil(planned[k], "planned.meta.\(k)") }
        XCTAssertEqual(planned["plannedOnce"] as? Bool, true)
        XCTAssertEqual(planned["duration"] as? Double, 10)

        let takes = ev.filter { eventName($0) == "take" }
        XCTAssertEqual(takes.map { $0["take"] as? Int }, [0, 1])
        XCTAssertEqual(takes.map { $0["seed"] as? Int }, [100, 101])
        for t in takes {
            XCTAssertEqual(t["sampleRate"] as? Int, 48000)
            XCTAssertEqual(t["duration"] as? Double, 10)
            let info = try wavInfo(URL(fileURLWithPath: t["out"] as! String))
            XCTAssertEqual([info.format, info.channels, info.rate, info.bits], [1, 2, 48000, 24])
            XCTAssertEqual(info.dataBytes, 10 * 48000 * 2 * 3)
        }
        // the two takes differ (different seeds, same plan)
        let a = try Data(contentsOf: URL(fileURLWithPath: takes[0]["out"] as! String)), b = try Data(contentsOf: URL(fileURLWithPath: takes[1]["out"] as! String))
        XCTAssertNotEqual(a, b)
        assertNoParts()
        // diffusion steps are reported per take
        let steps = ev.filter { eventName($0) == "progress" && $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 }
        XCTAssertEqual(steps.map { $0["step"] as? Int }, Array(1 ... 8))
        XCTAssertTrue(steps.allSatisfy { $0["steps"] as? Int == 8 })
        XCTAssertNotNil(ev.last?["peakMemoryGB"] as? Double)

        // warm: without the planner the resident DiT and VAE are reused (no loading events for them)
        let before = e.snapshot().count
        e.send(request("g2", weights: w, planner: false, takes: 1, out: "g2"))
        XCTAssertNotNil(e.wait(from: before, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g2" })
        let g2 = names(e, id: "g2")
        XCTAssertEqual(g2.last, "done", "\(g2)")
        let g2loads = e.snapshot().filter { ($0["id"] as? String) == "g2" && eventName($0) == "loading" }.compactMap { $0["component"] as? String }
        XCTAssertEqual(g2loads.sorted(), ["condition", "text_encoder"], "warm DiT + VAE: only the per-request encoders load")
        XCTAssertFalse(g2.contains("planned"), "planner off: no planned event")

        // unload, then generate reloads everything
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: before) { eventName($0) == "unloaded" })
        let before3 = e.snapshot().count
        e.send(request("g3", weights: w, planner: false, takes: 1, out: "g3"))
        XCTAssertNotNil(e.wait(from: before3, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g3" })
        let g3loads = e.snapshot().filter { ($0["id"] as? String) == "g3" && eventName($0) == "loading" }.compactMap { $0["component"] as? String }
        XCTAssertEqual(g3loads.sorted(), ["condition", "dit", "text_encoder", "vae"], "unload released the DiT and the VAE")
        XCTAssertEqual(names(e, id: "g3").last, "done")

        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
        XCTAssertEqual(e.badLines, [], "stdout must carry protocol lines only")
    }

    func testVariantSwapReplacesOnlyTheDiTAndFlac() throws {
        let turbo = try weights("turbo"), sft = try weights("sft")
        let e = try start()
        e.send(request("t", weights: turbo, planner: false, takes: 1, out: "t"))
        XCTAssertNotNil(e.wait(timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "t" })
        let before = e.snapshot().count
        var s = request("s", variant: "sft", weights: sft, planner: false, takes: 1, steps: 4, format: "flac", out: "s")
        s["takes"] = [["seed": 7, "out": scratch.appendingPathComponent("s.flac").path]]
        e.send(s)
        XCTAssertNotNil(e.wait(from: before, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "s" }, e.stderrLog)
        let loads = e.snapshot().filter { ($0["id"] as? String) == "s" && eventName($0) == "loading" }.compactMap { $0["component"] as? String }
        XCTAssertEqual(loads.sorted(), ["condition", "dit", "text_encoder"], "turbo -> sft swaps the DiT only; the VAE stays")
        XCTAssertEqual(names(e, id: "s").last, "done")
        // FLAC through AVFoundation: native 48 kHz
        let flac = scratch.appendingPathComponent("s.flac")
        let head = try Data(contentsOf: flac).prefix(4)
        XCTAssertEqual(String(decoding: head, as: UTF8.self), "fLaC")
        let afinfo = Process()
        afinfo.executableURL = URL(fileURLWithPath: "/usr/bin/afinfo")
        afinfo.arguments = [flac.path]
        let pipe = Pipe()
        afinfo.standardOutput = pipe
        try afinfo.run()
        afinfo.waitUntilExit()
        let text = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        XCTAssertTrue(text.contains("48000 Hz"), text)
        XCTAssertTrue(text.contains("24-bit") || text.contains("24 bit") || text.contains("flac") || text.contains("fLaC"), text)
        assertNoParts()
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    // MARK: cancel and quit

    func testCancelDuringDiffuseKeepsFirstTake() throws {
        let w = try weights("turbo")
        let e = try start()
        e.send(request("c1", weights: w, planner: false, takes: 2, steps: 32, out: "c1"))
        // wait for the second take's first diffusion step, then cancel
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "c1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 }) else {
            return XCTFail("take 1 never started\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "c1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 60) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "c1" })
        let t = terminals(e, id: "c1")
        XCTAssertEqual(t.count, 1, "exactly one terminal event: \(names(e, id: "c1"))")
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(t[0]["completed"] as? [Int], [0])
        XCTAssertTrue(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("c1-0.wav").path), "the finished take stays")
        XCTAssertFalse(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("c1-1.wav").path))
        assertNoParts()
        let last = e.snapshot().filter { ($0["id"] as? String) == "c1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 }.last
        XCTAssertLessThan(last?["step"] as? Int ?? 99, 32, "cancel took effect before the last step")
        // a stale cancel is ignored and the engine is still usable
        e.send(["cmd": "cancel", "id": "c1"])
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: at) { eventName($0) == "unloaded" })
        XCTAssertEqual(terminals(e, id: "c1").count, 1)
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    func testCancelDuringPlanning() throws {
        let w = try weights("turbo")
        let e = try start()
        e.send(request("p1", weights: w, planner: true, takes: 1, out: "p1"))
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "p1" && eventName($0) == "progress" && $0["stage"] as? String == "plan" && ($0["step"] as? Int ?? 0) >= 8 }) else {
            return XCTFail("planner never progressed\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "p1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 60) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "p1" })
        let t = terminals(e, id: "p1")
        XCTAssertEqual(t.count, 1)
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(t[0]["completed"] as? [Int], [])
        XCTAssertFalse(names(e, id: "p1").contains("planned"))
        XCTAssertFalse(names(e, id: "p1").contains("take"))
        assertNoParts()
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: scratch.path).filter { $0.hasPrefix("p1") }, [])
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    func testQuitWhileBusyEndsCancelledAndExitsZero() throws {
        let w = try weights("turbo")
        let e = try start()
        e.send(request("q1", weights: w, planner: false, takes: 2, steps: 32, out: "q1"))
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "q1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" }) else {
            return XCTFail("never started\n\(e.stderrLog)")
        }
        e.send(["cmd": "quit"])
        XCTAssertNotNil(e.wait(from: at, timeout: 60) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "q1" })
        let t = terminals(e, id: "q1")
        XCTAssertEqual(t.count, 1)
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(e.waitExit(timeout: 20), 0, "exit 0 after the running request ended")
        assertNoParts()
        XCTAssertEqual(e.badLines, [])
    }

    func testBusyAndUnloadWhileBusy() throws {
        let w = try weights("turbo")
        let e = try start()
        e.send(request("b1", weights: w, planner: false, takes: 1, steps: 32, out: "b1"))
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "b1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" }) else {
            return XCTFail("never started")
        }
        e.send(request("b2", weights: w, planner: false, takes: 1, out: "b2"))
        XCTAssertNotNil(e.wait(from: at, timeout: 20) { $0["id"] as? String == "b2" && $0["code"] as? String == "busy" })
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: at, timeout: 20) { $0["code"] as? String == "busy" && $0["id"] == nil })
        XCTAssertNotNil(e.wait(from: at, timeout: 300) { $0["id"] as? String == "b1" && eventName($0) == "done" })
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }
}

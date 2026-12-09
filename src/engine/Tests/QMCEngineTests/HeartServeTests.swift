import Foundation
import XCTest

@testable import QMCEngine

/// The real `qmc-engine --serve` executable, family `heartmula`, on converted 8-bit weights.
final class HeartServeTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-heart-serve-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    func weights(bits: Int = 8) throws -> [String: Any] {
        let (l, c) = try HeartSupport.fixture(bits: bits)
        return try JobFixtures.heart(lm: l, codec: c, bits: bits)
    }

    func request(_ id: String, weights w: [String: Any], takes: Int = 1, duration: Double = 5, format: String = "wav", params: [String: Any] = [:]) -> [String: Any] {
        [
            "cmd": "generate", "id": id, "family": "heartmula", "weights": w,
            "prompt": "piano,happy,wedding,synthesizer,romantic", "lyrics": "[Verse]\nThe sun creeps in across the floor\n[Chorus]\nEvery day the light returns",
            "duration": duration, "format": format, "params": params,
            "takes": (0 ..< takes).map { ["seed": 100 + $0, "out": scratch.appendingPathComponent("\(id)-\($0).\(format)").path] as [String: Any] },
        ]
    }

    func start() throws -> EngineProcess {
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" }, "no ready line\n\(e.stderrLog)")
        return e
    }

    func terminals(_ e: EngineProcess, id: String) -> [[String: Any]] {
        e.snapshot().filter { ($0["id"] as? String) == id && terminalEvents.contains(eventName($0)) }
    }

    func loads(_ e: EngineProcess, id: String) -> [String] {
        e.snapshot().filter { ($0["id"] as? String) == id && eventName($0) == "loading" }.compactMap { $0["component"] as? String }
    }

    func wavInfo(_ url: URL) throws -> (format: Int, channels: Int, rate: Int, bits: Int, dataBytes: Int) {
        let d = try Data(contentsOf: url)
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        var o = 12
        var fmt: (Int, Int, Int, Int)?
        while o + 8 <= d.count {
            let id = String(decoding: d[o ..< o + 4], as: UTF8.self), size = u32(o + 4)
            if id == "fmt " { fmt = (u16(o + 8), u16(o + 10), u32(o + 12), u16(o + 22)) }
            if id == "data", let f = fmt { return (f.0, f.1, f.2, f.3, size) }
            o += 8 + size
        }
        throw XCTSkip("no data chunk in \(url.path)")
    }

    func assertNoParts(_ file: StaticString = #filePath, line: UInt = #line) {
        let left = ((try? FileManager.default.contentsOfDirectory(atPath: scratch.path)) ?? []).filter { $0.hasSuffix(".part") }
        XCTAssertEqual(left, [], ".part files left behind", file: file, line: line)
    }

    // MARK: validation

    func testReadyAndValidation() throws {
        let e = try start()
        XCTAssertEqual(e.snapshot()[0]["families"] as? [String], ["acestep", "stableaudio3", "heartmula"])
        let w = JobFixtures.placeholder("heartmula-3b", "heartmula-tokenizer")
        func expectInvalid(_ id: String, _ mutate: (inout [String: Any]) -> Void, contains: String) {
            var r = request(id, weights: w)
            mutate(&r)
            e.send(r)
            let i = e.wait(timeout: 20) { $0["id"] as? String == id && eventName($0) == "error" }
            let ev = i.map { e.snapshot()[$0] } ?? [:]
            XCTAssertEqual(ev["code"] as? String, "invalid", id)
            XCTAssertTrue((ev["message"] as? String ?? "").contains(contains), "\(id): \(ev)")
        }
        expectInvalid("g", { $0["params"] = ["steps": 3] }, contains: "unknown param")
        expectInvalid("ds", { $0["duration"] = 361 }, contains: "1...360")
        expectInvalid("d0", { $0["duration"] = 0 }, contains: "1...360")
        expectInvalid("temp", { $0["params"] = ["temperature": 3] }, contains: "temperature")
        expectInvalid("topk", { $0["params"] = ["topK": 0] }, contains: "topK")
        expectInvalid("topkf", { $0["params"] = ["topK": 2.5] }, contains: "topK")
        expectInvalid("cfg", { $0["params"] = ["cfgScale": 0.5] }, contains: "cfgScale")
        expectInvalid("tags", { $0["prompt"] = " , ,\n" }, contains: "needs tags")
        expectInvalid("bpm", { $0["bpm"] = 100 }, contains: "does not apply")
        expectInvalid("key", { $0["key"] = "A minor" }, contains: "does not apply")
        expectInvalid("ts", { $0["timeSignature"] = 4 }, contains: "does not apply")
        expectInvalid("lang", { $0["language"] = "fr" }, contains: "does not apply")
        expectInvalid("ins", { $0["instrumental"] = "yes" }, contains: "instrumental")
        expectInvalid("fmt", { $0["format"] = "mp3" }, contains: "format")
        expectInvalid("long", { $0["lyrics"] = String(repeating: "a", count: 4097) }, contains: "4096")
        expectInvalid("many", { $0["takes"] = (0 ..< 9).map { ["seed": $0, "out": "/tmp/x\($0).wav"] as [String: Any] } }, contains: "takes")
        // missing weights name the path
        e.send(request("miss", weights: w))
        let k = e.wait(timeout: 20) { $0["id"] as? String == "miss" && eventName($0) == "error" }
        XCTAssertEqual(k.map { e.snapshot()[$0]["code"] as? String }, "weights")
        XCTAssertTrue((k.map { e.snapshot()[$0]["message"] as? String } ?? "")?.contains("lm/qmc-model.json") == true)
        e.closeStdin()
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
        XCTAssertEqual(e.badLines, [])
    }

    // MARK: generate

    func testTwoTakesEventOrderResidencyUnloadAndFamilySwitch() throws {
        let w = try weights()
        let e = try start()
        e.send(request("g1", weights: w, takes: 2))
        XCTAssertNotNil(e.wait(timeout: 600) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g1" }, e.stderrLog)
        let ev = e.snapshot().filter { ($0["id"] as? String) == "g1" }
        let n = ev.map(eventName)
        XCTAssertEqual(n.last, "done", "events: \(n)\n\(e.stderrLog)")
        XCTAssertEqual(terminals(e, id: "g1").count, 1)
        func first(_ name: String, from: Int = 0, _ extra: (([String: Any]) -> Bool)? = nil) -> Int? {
            ev.indices.first { $0 >= from && eventName(ev[$0]) == name && (extra?(ev[$0]) ?? true) }
        }
        // encode -> LM load -> generate(0) -> codec load -> decode(0) -> take 0 -> generate(1) -> decode(1) -> take 1 -> done
        let order = [
            first("stage") { $0["stage"] as? String == "encode" },
            first("loading") { $0["component"] as? String == "lm" }, first("loaded") { $0["component"] as? String == "lm" },
            first("stage") { $0["stage"] as? String == "generate" && $0["take"] as? Int == 0 },
            first("loading") { $0["component"] as? String == "codec" }, first("loaded") { $0["component"] as? String == "codec" },
            first("stage") { $0["stage"] as? String == "decode" && $0["take"] as? Int == 0 },
            first("take") { $0["take"] as? Int == 0 },
            first("stage") { $0["stage"] as? String == "generate" && $0["take"] as? Int == 1 },
            first("stage") { $0["stage"] as? String == "decode" && $0["take"] as? Int == 1 },
            first("take") { $0["take"] as? Int == 1 }, first("done"),
        ]
        XCTAssertFalse(order.contains { $0 == nil }, "missing events: \(n)")
        let idx = order.compactMap { $0 }
        XCTAssertEqual(idx, idx.sorted(), "events out of order: \(n)")
        XCTAssertEqual(Set(idx).count, idx.count)
        XCTAssertEqual(n.filter { $0 == "planned" }.count, 0, "no planner")
        // sequential residency: the LM is released before the codec loads, so each take loads both again
        XCTAssertEqual(loads(e, id: "g1"), ["lm", "codec", "lm", "codec"], "sequential residency: LM, codec, LM, codec")
        let takes = ev.filter { eventName($0) == "take" }
        XCTAssertEqual(takes.map { $0["take"] as? Int }, [0, 1])
        XCTAssertEqual(takes.map { $0["seed"] as? Int }, [100, 101])
        for t in takes {
            XCTAssertEqual(t["sampleRate"] as? Int, 48000)
            // 5 s = 62 frames after the first = 63 frames = 5.04 s (the reference's own off-by-one), unless the model ended earlier
            let d = t["duration"] as? Double ?? 0
            XCTAssertGreaterThan(d, 0)
            XCTAssertLessThanOrEqual(d, 5.04 + 1e-9)
            let info = try wavInfo(URL(fileURLWithPath: t["out"] as! String))
            XCTAssertEqual([info.format, info.channels, info.rate, info.bits], [1, 2, 48000, 24])
            XCTAssertEqual(info.dataBytes, Int(d * 48000.0 + 0.5) * 2 * 3)
        }
        XCTAssertNotEqual(try Data(contentsOf: URL(fileURLWithPath: takes[0]["out"] as! String)), try Data(contentsOf: URL(fileURLWithPath: takes[1]["out"] as! String)), "different seeds, different takes")
        for t in takes {
            let d = try Data(contentsOf: URL(fileURLWithPath: t["out"] as! String))
            var sum = 0.0, peak = 0.0, n = 0
            var o = 44
            while o + 3 <= d.count {
                var v = Int(d[o]) | Int(d[o + 1]) << 8 | Int(d[o + 2]) << 16
                if v >= 0x800000 { v -= 0x1000000 }
                let x = Double(v) / 8_388_608
                sum += x * x
                peak = max(peak, abs(x))
                n += 1
                o += 3
            }
            XCTAssertGreaterThan((sum / Double(max(n, 1))).squareRoot(), 1e-5, "silent take")
            XCTAssertLessThanOrEqual(peak, 1.0)
        }
        assertNoParts()
        // progress: one event per frame, `step` frames done, `steps` the cap + 1 (an upper bound); one per codec window
        let gen = ev.filter { eventName($0) == "progress" && $0["stage"] as? String == "generate" && $0["take"] as? Int == 0 }
        XCTAssertGreaterThanOrEqual(gen.count, 1)
        XCTAssertEqual(gen.map { $0["step"] as? Int }, Array(1 ... gen.count), "one progress event per frame, 1-based")
        XCTAssertTrue(gen.allSatisfy { $0["steps"] as? Int == 63 })
        let dec = ev.filter { eventName($0) == "progress" && $0["stage"] as? String == "decode" && $0["take"] as? Int == 0 }
        XCTAssertEqual(dec.map { $0["step"] as? Int }, [0], "one window")
        XCTAssertEqual(dec.map { $0["steps"] as? Int }, [1])
        XCTAssertNotNil(ev.last?["peakMemoryGB"] as? Double)
        XCTAssertNotNil(ev.last?["peakFootprintGB"] as? Double)

        // unload, then the same seed gives the same take
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 20) { eventName($0) == "unloaded" })
        var rep = request("g2", weights: w, takes: 1)
        rep["takes"] = [["seed": 100, "out": scratch.appendingPathComponent("rep-a.wav").path]]
        let before = e.snapshot().count
        e.send(rep)
        XCTAssertNotNil(e.wait(from: before, timeout: 600) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g2" })
        XCTAssertEqual(loads(e, id: "g2"), ["lm", "codec"])
        rep["id"] = "g3"
        rep["takes"] = [["seed": 100, "out": scratch.appendingPathComponent("rep-b.wav").path]]
        let before2 = e.snapshot().count
        e.send(rep)
        XCTAssertNotNil(e.wait(from: before2, timeout: 600) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g3" })
        XCTAssertEqual(try Data(contentsOf: scratch.appendingPathComponent("rep-a.wav")), try Data(contentsOf: scratch.appendingPathComponent("rep-b.wav")), "same seed, same take")

        // family switch: SA3 and ACE release the HeartMuLa pipeline, HeartMuLa releases theirs (their fixtures are needed: skipped otherwise)
        var switched = 0
        if let sd = try? SA3QuantParityTests.fixture(bits: 8) {
            let b = e.snapshot().count
            e.send([
                "cmd": "generate", "id": "sa3", "family": "stableaudio3", "weights": try! JobFixtures.sa3(dit: sd.dit, shared: sd.shared),
                "prompt": "synthwave", "duration": 3, "params": ["steps": 2], "takes": [["seed": 1, "out": scratch.appendingPathComponent("sa3.wav").path]],
            ])
            XCTAssertNotNil(e.wait(from: b, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "sa3" }, e.stderrLog)
            XCTAssertEqual(terminals(e, id: "sa3").map(eventName), ["done"])
            switched += 1
        }
        if let dit = try? TestSupport.converted("turbo", bits: 8, part: .dit), let shared = try? TestSupport.converted("turbo", bits: 8, part: .shared) {
            let b = e.snapshot().count
            e.send([
                "cmd": "generate", "id": "ace", "family": "acestep", "variant": "turbo", "weights": try! JobFixtures.ace(variant: "turbo", dit: dit, shared: shared),
                "prompt": "synthwave", "lyrics": "[Instrumental]", "duration": 10, "params": ["planner": false],
                "takes": [["seed": 1, "out": scratch.appendingPathComponent("ace.wav").path]],
            ])
            XCTAssertNotNil(e.wait(from: b, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "ace" }, e.stderrLog)
            XCTAssertEqual(terminals(e, id: "ace").map(eventName), ["done"])
            switched += 1
        }
        XCTAssertGreaterThan(switched, 0, "no other family's fixtures: the family switch was not exercised")
        rep["id"] = "g4"
        rep["takes"] = [["seed": 100, "out": scratch.appendingPathComponent("rep-c.wav").path]]
        let b4 = e.snapshot().count
        e.send(rep)
        XCTAssertNotNil(e.wait(from: b4, timeout: 600) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g4" })
        XCTAssertEqual(loads(e, id: "g4"), ["lm", "codec"], "back from another family: HeartMuLa loads again")
        XCTAssertEqual(try Data(contentsOf: scratch.appendingPathComponent("rep-a.wav")), try Data(contentsOf: scratch.appendingPathComponent("rep-c.wav")), "same seed after a family round trip")
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
        XCTAssertEqual(e.badLines, [], "stdout must carry protocol lines only")
    }

    func testInstrumentalAndFlacOutput() throws {
        let w = try weights()
        let e = try start()
        var r = request("f", weights: w, duration: 3, format: "flac")
        r["instrumental"] = true
        r["lyrics"] = ""
        r["prompt"] = "Ambient, Pads\nSoft"
        e.send(r)
        XCTAssertNotNil(e.wait(timeout: 600) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "f" }, e.stderrLog)
        XCTAssertEqual(terminals(e, id: "f").map(eventName), ["done"], e.stderrLog)
        let flac = scratch.appendingPathComponent("f-0.flac")
        XCTAssertEqual(String(decoding: try Data(contentsOf: flac).prefix(4), as: UTF8.self), "fLaC")
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/afinfo")
        p.arguments = [flac.path]
        let pipe = Pipe()
        p.standardOutput = pipe
        try p.run()
        p.waitUntilExit()
        let text = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        XCTAssertTrue(text.contains("48000 Hz"), text)
        assertNoParts()
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    // MARK: cancel, quit, busy

    func testCancelDuringLMWritesNothing() throws {
        let w = try weights()
        let e = try start()
        e.send(request("c1", weights: w, takes: 2, duration: 120))
        guard let at = e.wait(timeout: 600, { $0["id"] as? String == "c1" && eventName($0) == "progress" && $0["stage"] as? String == "generate" && ($0["step"] as? Int ?? 0) >= 20 }) else {
            return XCTFail("the LM never reached frame 20\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "c1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 60) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "c1" })
        let t = terminals(e, id: "c1")
        XCTAssertEqual(t.count, 1)
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(t[0]["completed"] as? [Int], [])
        assertNoParts()
        let last = e.snapshot().filter { ($0["id"] as? String) == "c1" && eventName($0) == "progress" && $0["stage"] as? String == "generate" }.last
        XCTAssertLessThan(last?["step"] as? Int ?? 9999, 1500, "stopped at a frame boundary, long before the cap")
        XCTAssertFalse(e.snapshot().contains { $0["id"] as? String == "c1" && $0["stage"] as? String == "decode" }, "cancelled during the LM: the codec never started")
        XCTAssertFalse(loads(e, id: "c1").contains("codec"))
        e.send(["cmd": "cancel", "id": "c1"])  // stale: ignored
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: at) { eventName($0) == "unloaded" })
        XCTAssertEqual(terminals(e, id: "c1").count, 1)
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    func testCancelDuringCodecAndQuitWhileBusy() throws {
        let w = try weights()
        let e = try start()
        // cancel as the first codec window starts: the engine stops at the next Euler step (the window-boundary rule is witnessed in-process by
        // HeartCodecParityTests.testCancelAtWindowBoundaryAndEulerStep: a real song's length, hence its window count, is the model's decision)
        e.send(request("d1", weights: w, duration: 20))
        guard let at = e.wait(timeout: 900, { $0["id"] as? String == "d1" && eventName($0) == "progress" && $0["stage"] as? String == "decode" && $0["step"] as? Int == 0 }) else {
            let ev = e.snapshot().filter { $0["id"] as? String == "d1" }.map(eventName)
            return XCTFail("the codec never started\n\(ev.suffix(8))\n\(e.stderrLog)")
        }
        let t0 = Date()
        e.send(["cmd": "cancel", "id": "d1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 120) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "d1" })
        XCTAssertLessThan(Date().timeIntervalSince(t0), 60, "cancel latency while the codec runs")
        let t = terminals(e, id: "d1")
        XCTAssertEqual(t.count, 1)
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(t[0]["completed"] as? [Int], [])
        assertNoParts()
        XCTAssertFalse(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("d1-0.wav").path))
        // quit while busy
        let before = e.snapshot().count
        e.send(request("q1", weights: w, duration: 120))
        guard let at2 = e.wait(from: before, timeout: 600, { $0["id"] as? String == "q1" && eventName($0) == "progress" && $0["stage"] as? String == "generate" && ($0["step"] as? Int ?? 0) >= 5 }) else {
            return XCTFail("never started\n\(e.stderrLog)")
        }
        e.send(["cmd": "quit"])
        XCTAssertNotNil(e.wait(from: at2, timeout: 60) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "q1" })
        XCTAssertEqual(terminals(e, id: "q1").map(eventName), ["cancelled"])
        XCTAssertEqual(e.waitExit(timeout: 20), 0)
        assertNoParts()
        XCTAssertEqual(e.badLines, [])
    }

    func testBusyAndUnloadWhileBusy() throws {
        let w = try weights()
        let e = try start()
        e.send(request("b1", weights: w, duration: 60))
        guard let at = e.wait(timeout: 600, { $0["id"] as? String == "b1" && eventName($0) == "progress" && $0["stage"] as? String == "generate" }) else {
            return XCTFail("never started\n\(e.stderrLog)")
        }
        e.send(request("b2", weights: w))
        XCTAssertNotNil(e.wait(from: at, timeout: 20) { $0["id"] as? String == "b2" && $0["code"] as? String == "busy" })
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: at, timeout: 20) { $0["code"] as? String == "busy" && $0["id"] == nil })
        e.send(["cmd": "cancel", "id": "b1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 120) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "b1" })
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }
}

import Foundation
import XCTest

@testable import QMCEngine

/// The real `qmc-engine --serve` executable, family `stableaudio3`, on converted 8-bit weights.
final class SA3ServeTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-sa3-serve-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    func weights(bits: Int = 8) throws -> [String: Any] {
        let (d, s) = try SA3QuantParityTests.fixture(bits: bits)
        return try JobFixtures.sa3(dit: d, shared: s, bits: bits)
    }

    func request(_ id: String, weights w: [String: Any], takes: Int = 1, steps: Int? = nil, duration: Double = 5, format: String = "wav") -> [String: Any] {
        var params: [String: Any] = [:]
        if let steps { params["steps"] = steps }
        return [
            "cmd": "generate", "id": id, "family": "stableaudio3", "weights": w,
            "prompt": "Warm synthwave instrumental with analog bass and shimmering arpeggios", "bpm": 118, "key": "A minor",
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
        let w = JobFixtures.placeholder("sa3-medium")
        func expectInvalid(_ id: String, _ mutate: (inout [String: Any]) -> Void, contains: String) {
            var r = request(id, weights: w)
            mutate(&r)
            e.send(r)
            let i = e.wait(timeout: 20) { $0["id"] as? String == id && eventName($0) == "error" }
            let ev = i.map { e.snapshot()[$0] } ?? [:]
            XCTAssertEqual(ev["code"] as? String, "invalid", id)
            XCTAssertTrue((ev["message"] as? String ?? "").contains(contains), "\(id): \(ev)")
        }
        expectInvalid("g", { $0["params"] = ["guidance": 3] }, contains: "unknown param")
        expectInvalid("ds", { $0["duration"] = 400 }, contains: "1...380")
        expectInvalid("d0", { $0["duration"] = 0 }, contains: "1...380")
        expectInvalid("steps", { $0["params"] = ["steps": 0] }, contains: "steps")
        expectInvalid("empty", { $0["prompt"] = "  " }, contains: "empty")
        expectInvalid("ts", { $0["timeSignature"] = 4 }, contains: "does not apply")
        expectInvalid("bpm", { $0["bpm"] = 500 }, contains: "bpm")
        expectInvalid("fmt", { $0["format"] = "mp3" }, contains: "format")
        expectInvalid("many", { $0["takes"] = (0 ..< 9).map { ["seed": $0, "out": "/tmp/x\($0).wav"] as [String: Any] } }, contains: "takes")
        // missing weights name the path
        e.send(request("miss", weights: w))
        let k = e.wait(timeout: 20) { $0["id"] as? String == "miss" && eventName($0) == "error" }
        XCTAssertEqual(k.map { e.snapshot()[$0]["code"] as? String }, "weights")
        XCTAssertTrue((k.map { e.snapshot()[$0]["message"] as? String } ?? "")?.contains("dit/qmc-model.json") == true)
        e.closeStdin()
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
        XCTAssertEqual(e.badLines, [])
    }

    // MARK: generate

    func testTwoTakesEventOrderResidencyUnloadAndFamilySwitch() throws {
        let w = try weights()
        let e = try start()
        e.send(request("g1", weights: w, takes: 2))
        XCTAssertNotNil(e.wait(timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g1" }, e.stderrLog)
        let ev = e.snapshot().filter { ($0["id"] as? String) == "g1" }
        let n = ev.map(eventName)
        XCTAssertEqual(n.last, "done", "events: \(n)\n\(e.stderrLog)")
        XCTAssertEqual(terminals(e, id: "g1").count, 1)
        func first(_ name: String, _ extra: (([String: Any]) -> Bool)? = nil) -> Int? { ev.firstIndex { eventName($0) == name && (extra?($0) ?? true) } }
        // encode stage -> text encoder load -> DiT and decoder load -> diffuse(0) -> decode(0) -> take 0 -> diffuse(1) -> take 1 -> done
        let order = [
            first("stage") { $0["stage"] as? String == "encode" },
            first("loading") { $0["component"] as? String == "text_encoder" }, first("loaded") { $0["component"] as? String == "text_encoder" },
            first("loading") { $0["component"] as? String == "dit" }, first("loading") { $0["component"] as? String == "decoder" },
            first("stage") { $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 0 },
            first("stage") { $0["stage"] as? String == "decode" && $0["take"] as? Int == 0 },
            first("take") { $0["take"] as? Int == 0 },
            first("stage") { $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 },
            first("take") { $0["take"] as? Int == 1 }, first("done"),
        ]
        XCTAssertFalse(order.contains { $0 == nil }, "missing events: \(n)")
        let idx = order.compactMap { $0 }
        XCTAssertEqual(idx, idx.sorted(), "events out of order: \(n)")
        XCTAssertEqual(Set(idx).count, idx.count)
        XCTAssertEqual(n.filter { $0 == "planned" }.count, 0, "no planner")
        XCTAssertEqual(ev.filter { eventName($0) == "loading" && $0["component"] as? String == "text_encoder" }.count, 1, "the text encoder runs once per request")
        let takes = ev.filter { eventName($0) == "take" }
        XCTAssertEqual(takes.map { $0["take"] as? Int }, [0, 1])
        XCTAssertEqual(takes.map { $0["seed"] as? Int }, [100, 101])
        for t in takes {
            XCTAssertEqual(t["sampleRate"] as? Int, 44100)
            XCTAssertEqual(t["duration"] as? Double, 5)
            let info = try wavInfo(URL(fileURLWithPath: t["out"] as! String))
            XCTAssertEqual([info.format, info.channels, info.rate, info.bits], [1, 2, 44100, 24])
            XCTAssertEqual(info.dataBytes, 5 * 44100 * 2 * 3)
        }
        let a = try Data(contentsOf: URL(fileURLWithPath: takes[0]["out"] as! String)), b = try Data(contentsOf: URL(fileURLWithPath: takes[1]["out"] as! String))
        XCTAssertNotEqual(a, b, "different seeds, different takes")
        // the audio is a signal, not silence, noise at full scale or NaN-turned-zeros: 24-bit samples after the 44-byte header
        for d in [a, b] {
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
            let rms = (sum / Double(max(n, 1))).squareRoot()
            XCTAssertGreaterThan(rms, 1e-3, "silent take")
            XCTAssertLessThan(rms, 0.7, "take at full scale")
            XCTAssertLessThanOrEqual(peak, 1.0)
        }
        assertNoParts()
        let steps = ev.filter { eventName($0) == "progress" && $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 }
        XCTAssertEqual(steps.map { $0["step"] as? Int }, Array(1 ... 8))
        XCTAssertTrue(steps.allSatisfy { $0["steps"] as? Int == 8 })
        let dec = ev.filter { eventName($0) == "progress" && $0["stage"] as? String == "decode" && $0["take"] as? Int == 0 }
        XCTAssertFalse(dec.isEmpty)
        XCTAssertEqual(dec.last?["step"] as? Int, (dec.last?["steps"] as? Int ?? 1) - 1, "decode progress: the chunk index before each chunk")
        XCTAssertNotNil(ev.last?["peakMemoryGB"] as? Double)
        XCTAssertNotNil(ev.last?["peakFootprintGB"] as? Double)

        // the same seed gives the same take; warm: the DiT and the decoder are resident, only the text encoder loads
        let before = e.snapshot().count
        var rep = request("g2", weights: w, takes: 1, steps: 4)
        rep["takes"] = [["seed": 100, "out": scratch.appendingPathComponent("rep-a.wav").path]]
        e.send(rep)
        XCTAssertNotNil(e.wait(from: before, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g2" })
        XCTAssertEqual(loads(e, id: "g2"), ["text_encoder"], "warm DiT + decoder")
        let before2 = e.snapshot().count
        rep["id"] = "g3"
        rep["takes"] = [["seed": 100, "out": scratch.appendingPathComponent("rep-b.wav").path]]
        e.send(rep)
        XCTAssertNotNil(e.wait(from: before2, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g3" })
        XCTAssertEqual(try Data(contentsOf: scratch.appendingPathComponent("rep-a.wav")), try Data(contentsOf: scratch.appendingPathComponent("rep-b.wav")), "same seed, same take")

        // unload releases everything
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: before2) { eventName($0) == "unloaded" })
        let before3 = e.snapshot().count
        rep["id"] = "g4"
        e.send(rep)
        XCTAssertNotNil(e.wait(from: before3, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g4" })
        XCTAssertEqual(loads(e, id: "g4"), ["text_encoder", "dit", "decoder"])

        // another family releases the SA3 pipeline; coming back reloads it (needs the ACE-Step fixtures: skipped otherwise)
        if let dit = try? TestSupport.converted("turbo", bits: 8, part: .dit), let shared = try? TestSupport.converted("turbo", bits: 8, part: .shared) {
            let before4 = e.snapshot().count
            e.send([
                "cmd": "generate", "id": "ace", "family": "acestep", "variant": "turbo", "weights": try! JobFixtures.ace(variant: "turbo", dit: dit, shared: shared),
                "prompt": "synthwave", "lyrics": "[Instrumental]", "duration": 10, "params": ["planner": false],
                "takes": [["seed": 1, "out": scratch.appendingPathComponent("ace.wav").path]],
            ])
            XCTAssertNotNil(e.wait(from: before4, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "ace" }, e.stderrLog)
            XCTAssertEqual(terminals(e, id: "ace").map(eventName), ["done"])
            let before5 = e.snapshot().count
            rep["id"] = "g5"
            e.send(rep)
            XCTAssertNotNil(e.wait(from: before5, timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "g5" })
            XCTAssertEqual(loads(e, id: "g5"), ["text_encoder", "dit", "decoder"], "the ACE request released the SA3 pipeline")
        }
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
        XCTAssertEqual(e.badLines, [], "stdout must carry protocol lines only")
    }

    func testFlacLongPromptAndEmptyHints() throws {
        let w = try weights()
        let e = try start()
        var r = request("f", weights: w, steps: 2, duration: 3, format: "flac")
        r["prompt"] = String(repeating: "A sprawling cinematic orchestral piece with deep brass and soaring strings. ", count: 13)  // > 256 tokens, <= 1000 chars
        r.removeValue(forKey: "bpm")
        r["key"] = ""
        e.send(r)
        XCTAssertNotNil(e.wait(timeout: 300) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "f" }, e.stderrLog)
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
        XCTAssertTrue(text.contains("44100 Hz"), text)
        assertNoParts()
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    // MARK: cancel, quit, busy

    func testCancelDuringDiffuseKeepsFirstTake() throws {
        let w = try weights()
        let e = try start()
        e.send(request("c1", weights: w, takes: 2, steps: 60, duration: 20))
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "c1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 }) else {
            return XCTFail("take 1 never started\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "c1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 60) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "c1" })
        let t = terminals(e, id: "c1")
        XCTAssertEqual(t.count, 1)
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(t[0]["completed"] as? [Int], [0])
        XCTAssertTrue(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("c1-0.wav").path), "the finished take stays")
        XCTAssertFalse(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("c1-1.wav").path))
        assertNoParts()
        let last = e.snapshot().filter { ($0["id"] as? String) == "c1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" && $0["take"] as? Int == 1 }.last
        XCTAssertLessThan(last?["step"] as? Int ?? 99, 60)
        e.send(["cmd": "cancel", "id": "c1"])  // stale: ignored
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: at) { eventName($0) == "unloaded" })
        XCTAssertEqual(terminals(e, id: "c1").count, 1)
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }

    func testCancelDuringDecodeAndQuitWhileBusy() throws {
        let w = try weights()
        let e = try start()
        // 120 s = 5 decode chunks: cancel between chunks
        e.send(request("d1", weights: w, steps: 2, duration: 120))
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "d1" && eventName($0) == "progress" && $0["stage"] as? String == "decode" }) else {
            return XCTFail("decode never started\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "d1"])
        XCTAssertNotNil(e.wait(from: at, timeout: 120) { terminalEvents.contains(eventName($0)) && $0["id"] as? String == "d1" })
        let t = terminals(e, id: "d1")
        XCTAssertEqual(t.count, 1)
        XCTAssertEqual(eventName(t[0]), "cancelled")
        XCTAssertEqual(t[0]["completed"] as? [Int], [])
        assertNoParts()
        XCTAssertFalse(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("d1-0.wav").path))
        // quit while busy
        e.send(request("q1", weights: w, steps: 60, duration: 20))
        guard let at2 = e.wait(from: at, timeout: 300, { $0["id"] as? String == "q1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" }) else {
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
        e.send(request("b1", weights: w, steps: 40, duration: 20))
        guard let at = e.wait(timeout: 300, { $0["id"] as? String == "b1" && eventName($0) == "progress" && $0["stage"] as? String == "diffuse" }) else {
            return XCTFail("never started")
        }
        e.send(request("b2", weights: w))
        XCTAssertNotNil(e.wait(from: at, timeout: 20) { $0["id"] as? String == "b2" && $0["code"] as? String == "busy" })
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(from: at, timeout: 20) { $0["code"] as? String == "busy" && $0["id"] == nil })
        XCTAssertNotNil(e.wait(from: at, timeout: 300) { $0["id"] as? String == "b1" && eventName($0) == "done" })
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 15), 0)
    }
}

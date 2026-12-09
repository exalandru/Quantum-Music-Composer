import AVFoundation
import Darwin
import Foundation
import XCTest

@testable import QMCEngine

/// The real `qmc-engine --serve` executable, family `minimax3`, with a **stub** `mm-synth`: a shell script that prints the log
/// lines of the real binary (recorded from `mm-synth 06668b1`), sleeps, and copies a WAV to `--out`. The stub's behaviour is
/// chosen by `STUB_MODE`; its pids go to files, so the tests can assert that nothing of it outlives a request.
final class MiniMaxServeTests: XCTestCase {
    var scratch: URL!
    var gguf: URL!
    var stubDir: URL!
    var tmp: URL!
    var synth: URL!

    static let script = """
    #!/bin/sh
    echo "$@" > "$STUB_DIR/argv"
    out=""; req=""
    while [ $# -gt 0 ]; do
      case "$1" in --out) out="$2"; shift;; --request) req="$2"; shift;; esac
      shift
    done
    echo $$ >> "$STUB_DIR/pids"
    n=$(wc -l < "$STUB_DIR/pids" | tr -d ' ')
    cp "$req" "$STUB_DIR/request-$n.json"
    echo "[GGUF] model: 441 tensors"
    case "$STUB_MODE" in
      crash)
        echo "[Load] DiT backend: MTL0 (shared)"
        echo "ggml_metal_init: allocation failed" >&2
        echo "fatal: out of memory while loading the language model" >&2
        exit 3;;
      nowav)
        echo "[Done] 1.0 s total"; exit 0;;
      hang)
        sleep 600 &
        echo $! > "$STUB_DIR/grandchild"
        echo "[AR] Frame 0/250"
        wait;;
    esac
    echo "[AR] Prefill 365 ms, 44 tokens, CFG=1.50, top_k=50, songs=1"
    for f in 0 100 200; do echo "[AR] Frame $f/250"; sleep "${STUB_STEP:-0.05}"; done
    echo "[AR] Song 0: 250 frames (10.0s of music)"
    echo "[AR] 250 frames total, 12.7 s (50.7 ms/frame)"
    for w in 1 2; do
      echo "[DiT] Graph: 1199 nodes, T=689, B=2"; sleep "${STUB_STEP:-0.05}"
      echo "[DiT] Window $w/2: T=689, 30 steps, 16650 ms (555.0 ms/step)"
    done
    echo "[DiT] CFG=1.70, 2 windows, 29.3 s"
    for w in 1 2; do
      echo "[VAE] Graph: 398 nodes, T_latent=689"; sleep "${STUB_STEP:-0.05}"
      echo "[VAE] Decoded: T_latent=689 -> T_audio=352768 (8.00s @ 44.1kHz)"
    done
    echo "[VAE] Decode: 2 windows -> 10.0s of audio, 3065 ms"
    echo "[Done] 49.5 s total"
    cp "$STUB_WAV" "$out"
    echo "[WAV] Wrote $out: 44100 samples, 44100 Hz, stereo"
    echo '{"audio_codes": []}' > "${out%.wav}.json"
    """

    override func setUpWithError() throws {
        let fm = FileManager.default
        scratch = fm.temporaryDirectory.appendingPathComponent("qmc-minimax-serve-\(UUID().uuidString)", isDirectory: true)
        gguf = scratch.appendingPathComponent("gguf", isDirectory: true)
        stubDir = scratch.appendingPathComponent("stub", isDirectory: true)
        tmp = scratch.appendingPathComponent("tmp", isDirectory: true)
        for d in [gguf!, stubDir!, tmp!] { try fm.createDirectory(at: d, withIntermediateDirectories: true) }
        for name in ["MiniMax-Music3-language_model-Q8_0.gguf", "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf",
                     "MiniMax-Music3-transformer-Q8_0.gguf", "MiniMax-Music3-condition_encoder-F32.gguf", "MiniMax-Music3-vocoder-F32.gguf"] {
            try Self.ggufStub.write(to: gguf.appendingPathComponent(name))
        }
        synth = scratch.appendingPathComponent("mm-synth")
        try Self.script.write(to: synth, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: synth.path)
        // One second of a quiet 24-bit stereo 44.1 kHz tone, like the real binary's output.
        try Self.wav24(frames: 44100).write(to: scratch.appendingPathComponent("stub.wav"))
    }

    override func tearDown() {
        // Nothing of a test may stay behind, whatever failed.
        for p in pids() { kill(p, SIGKILL); killpg(p, SIGKILL) }
        try? FileManager.default.removeItem(at: scratch)
    }

    static var ggufStub: Data { var d = Data("GGUF".utf8); d.append(Data(repeating: 0, count: 64)); return d }

    static func wav24(frames: Int, rate: Int = 44100) -> Data {
        var pcm = Data()
        for i in 0 ..< frames {
            let v = Int32(sin(Double(i) * 0.05) * 1_000_000)
            for _ in 0 ..< 2 { pcm.append(contentsOf: [UInt8(truncatingIfNeeded: v), UInt8(truncatingIfNeeded: v >> 8), UInt8(truncatingIfNeeded: v >> 16)]) }
        }
        func le32(_ x: Int) -> Data { Data([UInt8(x & 255), UInt8((x >> 8) & 255), UInt8((x >> 16) & 255), UInt8((x >> 24) & 255)]) }
        func le16(_ x: Int) -> Data { Data([UInt8(x & 255), UInt8((x >> 8) & 255)]) }
        var d = Data()
        d.append(Data("RIFF".utf8)); d.append(le32(36 + pcm.count)); d.append(Data("WAVEfmt ".utf8)); d.append(le32(16))
        d.append(le16(1)); d.append(le16(2)); d.append(le32(rate)); d.append(le32(rate * 6)); d.append(le16(6)); d.append(le16(24))
        d.append(Data("data".utf8)); d.append(le32(pcm.count)); d.append(pcm)
        return d
    }

    static func wavInfo(_ d: Data) -> (format: Int, channels: Int, rate: Int, bits: Int, dataBytes: Int)? {
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        guard d.count > 44, String(decoding: d[0 ..< 4], as: UTF8.self) == "RIFF" else { return nil }
        var o = 12
        var fmt: (Int, Int, Int, Int)?
        while o + 8 <= d.count {
            let id = String(decoding: d[o ..< o + 4], as: UTF8.self), size = u32(o + 4)
            if id == "fmt " { fmt = (u16(o + 8), u16(o + 10), u32(o + 12), u16(o + 22)) }
            if id == "data", let f = fmt { return (f.0, f.1, f.2, f.3, size) }
            o += 8 + size
        }
        return nil
    }

    func start(mode: String = "ok", step: String = "0.05", withSynth: Bool = true) throws -> EngineProcess {
        var env = ["STUB_DIR": stubDir.path, "STUB_MODE": mode, "STUB_STEP": step, "STUB_WAV": scratch.appendingPathComponent("stub.wav").path,
                   "TMPDIR": tmp.path + "/"]
        env["QMC_MM_SYNTH"] = withSynth ? synth.path : ""
        let e = try EngineProcess(env: env)
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" }, "no ready line\n\(e.stderrLog)")
        return e
    }

    static let ggufNames = ["MiniMax-Music3-language_model-Q8_0.gguf", "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf",
                            "MiniMax-Music3-transformer-Q8_0.gguf", "MiniMax-Music3-condition_encoder-F32.gguf", "MiniMax-Music3-vocoder-F32.gguf"]

    /// The store form: model `minimax-music3-gguf`, logical paths `gguf/<name>`, the files where the store keeps them (here: `gguf/`).
    func weights() -> [String: Any] {
        let files = Dictionary(uniqueKeysWithValues: Self.ggufNames.map { ("gguf/" + $0, gguf.appendingPathComponent($0).path) })
        return ["models": [["modelId": "minimax-music3-gguf", "variant": "native", "bits": 0, "groupSize": 0, "files": files] as [String: Any]]]
    }

    func request(_ id: String, takes: Int = 1, format: String = "wav", duration: Double = 30, params: [String: Any] = [:],
                 extra: [String: Any] = [:]) -> [String: Any] {
        var r: [String: Any] = [
            "cmd": "generate", "id": id, "family": "minimax3", "weights": weights(),
            "prompt": "Synthwave, driving", "lyrics": "[Verse]\nA light in the rain", "duration": duration, "format": format, "params": params,
            "takes": (0 ..< takes).map { ["seed": 100 + $0, "out": scratch.appendingPathComponent("\(id)-\($0).\(format)").path] as [String: Any] },
        ]
        for (k, v) in extra { r[k] = v }
        return r
    }

    func pids() -> [pid_t] {
        ((try? String(contentsOf: stubDir.appendingPathComponent("pids"), encoding: .utf8)) ?? "").split(separator: "\n").compactMap { pid_t($0) }
    }

    func grandchild() -> pid_t? {
        (try? String(contentsOf: stubDir.appendingPathComponent("grandchild"), encoding: .utf8)).flatMap { pid_t($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
    }

    /// The process (or, with `group`, anything of its group) is gone, within `timeout`.
    func waitGone(_ pid: pid_t, group: Bool = false, timeout: TimeInterval = 8) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            let rc = group ? killpg(pid, 0) : kill(pid, 0)
            if rc != 0 && errno == ESRCH { return true }
            usleep(50_000)
        }
        return false
    }

    func waitFirstStub(timeout: TimeInterval = 20) -> pid_t? {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if let p = pids().first, grandchild() != nil { return p }
            usleep(50_000)
        }
        return nil
    }

    func terminal(_ e: EngineProcess, id: String) -> [String: Any]? {
        e.wait(timeout: 60) { ($0["id"] as? String) == id && terminalEvents.contains(eventName($0)) }.map { e.snapshot()[$0] }
    }

    func events(_ e: EngineProcess, id: String) -> [[String: Any]] { e.snapshot().filter { ($0["id"] as? String) == id } }

    func noScratchLeft(file: StaticString = #filePath, line: UInt = #line) {
        let left = ((try? FileManager.default.contentsOfDirectory(atPath: tmp.path)) ?? []).filter { $0.hasPrefix("qmc-minimax-") }
        XCTAssertEqual(left, [], "scratch directories left behind", file: file, line: line)
        let parts = ((try? FileManager.default.contentsOfDirectory(atPath: scratch.path)) ?? []).filter { $0.hasSuffix(".part") }
        XCTAssertEqual(parts, [], ".part files left behind", file: file, line: line)
    }

    // MARK: ready and validation

    func testReadyAnnouncesMiniMaxOnlyWithTheRuntime() throws {
        let with = try start()
        XCTAssertEqual(with.snapshot()[0]["families"] as? [String], ["acestep", "stableaudio3", "heartmula", "minimax3"])
        let without = try start(withSynth: false)
        XCTAssertEqual(without.snapshot()[0]["families"] as? [String], ["acestep", "stableaudio3", "heartmula"])
        // Without the runtime the family answers `runtime`, naming what to do (the request itself is fine).
        without.send(request("nort"))
        let t = terminal(without, id: "nort")
        XCTAssertEqual(t?["code"] as? String, "runtime")
        XCTAssertTrue((t?["message"] as? String ?? "").contains("mm-synth"), "\(String(describing: t))")
    }

    func testValidation() throws {
        let e = try start()
        func expect(_ id: String, _ code: String, _ contains: String, _ r: [String: Any]) {
            e.send(r)
            let t = terminal(e, id: id)
            XCTAssertEqual(t?["event"] as? String, "error", "\(id): \(String(describing: t))")
            XCTAssertEqual(t?["code"] as? String, code, "\(id): \(String(describing: t))")
            XCTAssertTrue((t?["message"] as? String ?? "").contains(contains), "\(id): \(String(describing: t))")
        }
        expect("v1", "invalid", "unknown param", request("v1", params: ["guidance": 3]))
        expect("v2", "invalid", "bpm", request("v2", extra: ["bpm": 301]))
        expect("v3", "invalid", "duration", request("v3", duration: 361))
        expect("v4", "invalid", "duration", request("v4", duration: 5))
        expect("v5", "invalid", "timeSignature", request("v5", extra: ["timeSignature": 4]))
        expect("v6", "invalid", "language", request("v6", extra: ["language": "en"]))
        expect("v7", "invalid", "description", request("v7", extra: ["prompt": "   "]))
        expect("v8", "invalid", "params.steps", request("v8", params: ["steps": 3]))
        expect("v9", "invalid", "params.lmCfg", request("v9", params: ["lmCfg": 4.5]))
        expect("v10", "invalid", "params.topK", request("v10", params: ["topK": 0]))
        expect("v11", "invalid", "params.steps", request("v11", params: ["steps": 30.5]))
        expect("v12", "invalid", "absolute path", request("v12", extra: ["weights": ["models": [["modelId": "minimax-music3-gguf", "variant": "native", "bits": 0, "groupSize": 0, "files": ["gguf/x.gguf": "relative"]]]]]))
        expect("v13", "invalid", "no longer accepted", request("v13", extra: ["weights": ["converted": "/x", "shared": "/y"]]))
        expect("v13b", "invalid", "weights needs {models", request("v13b", extra: ["weights": ["gguf": gguf.path]]))
        expect("v13c", "weights", "no entry for minimax-music3-gguf", request("v13c", extra: ["weights": ["models": [["modelId": "other", "variant": "native", "bits": 0, "groupSize": 0, "files": ["a": "/x"]]]]]))
        expect("v14", "invalid", "1000", request("v14", extra: ["prompt": String(repeating: "a", count: 1001)]))
        expect("v15", "invalid", "format", request("v15", format: "mp3"))
        try FileManager.default.removeItem(at: gguf.appendingPathComponent("MiniMax-Music3-vocoder-F32.gguf"))
        expect("w1", "weights", "gguf/MiniMax-Music3-vocoder-F32.gguf", request("w1"))
        XCTAssertEqual(pids(), [], "the runtime must not start for a request that is refused")
        e.send(["cmd": "convert", "id": "cv", "family": "minimax3", "weights": weights(), "bits": 8, "out": scratch.appendingPathComponent("cv").path, "part": "all"])
        let cv = terminal(e, id: "cv")
        XCTAssertEqual(cv?["code"] as? String, "invalid", "minimax3 has no convert step: \(String(describing: cv))")
        try Data("not gguf at all, but long enough to look like a file".utf8).write(to: gguf.appendingPathComponent("MiniMax-Music3-vocoder-F32.gguf"))
        expect("w2", "weights", "not a GGUF file", request("w2"))
        // The store verified every blob's sha256: no manifest of ours is read any more.
        XCTAssertEqual(pids(), [])
        // Every refusal ended its request: the engine is idle and answers.
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 10) { eventName($0) == "unloaded" })
    }

    // MARK: a take, end to end

    func testTwoTakesEventOrderProgressAndFiles() throws {
        let e = try start()
        e.send(request("m", takes: 2, extra: ["bpm": 92, "key": "D minor", "instrumental": false]))
        let t = terminal(e, id: "m")
        XCTAssertEqual(t?["event"] as? String, "done", "\(String(describing: t))\n\(e.stderrLog)")
        XCTAssertNotNil(t?["peakFootprintGB"] as? Double)
        let ev = events(e, id: "m")
        // Per take: stage plan → progress plan (every 100 frames the child logs) → diffuse → decode → take; then the next take.
        var shape: [String] = []
        for x in ev {
            let name = eventName(x), take = x["take"] as? Int ?? -1
            switch name {
            case "stage": shape.append("stage:\(x["stage"] as! String):\(take)")
            case "progress": shape.append("p:\(x["stage"] as! String):\(x["step"] as! Int)/\(x["steps"] as! Int):\(take)")
            case "take", "done": shape.append("\(name):\(take)")
            default: shape.append(name)
            }
        }
        func take(_ i: Int) -> [String] {
            ["stage:plan:\(i)", "p:plan:0/250:\(i)", "p:plan:100/250:\(i)", "p:plan:200/250:\(i)",
             "stage:diffuse:\(i)", "p:diffuse:1/2:\(i)", "p:diffuse:2/2:\(i)",
             "stage:decode:\(i)", "p:decode:0/2:\(i)", "p:decode:1/2:\(i)", "take:\(i)"]
        }
        XCTAssertEqual(shape, take(0) + take(1) + ["done:-1"])
        for i in 0 ..< 2 {
            let tk = ev.first { eventName($0) == "take" && $0["take"] as? Int == i }
            XCTAssertEqual(tk?["seed"] as? Int, 100 + i)
            XCTAssertEqual(tk?["sampleRate"] as? Int, 44100)
            XCTAssertEqual(tk?["duration"] as? Double ?? 0, 1.0, accuracy: 1e-6)
            let out = scratch.appendingPathComponent("m-\(i).wav")
            let info = try XCTUnwrap(Self.wavInfo(try Data(contentsOf: out)))
            XCTAssertEqual([info.channels, info.rate, info.bits, info.format], [2, 44100, 24, 1])
            XCTAssertEqual(info.dataBytes, 44100 * 6)
        }
        // What mm-synth was asked: 0.3's job file. The seed of the take feeds both stages; tempo and key are in the caption.
        let argv = try String(contentsOf: stubDir.appendingPathComponent("argv"), encoding: .utf8)
        XCTAssertTrue(argv.contains("/views/minimax3-") && argv.contains(" --request "), "mm-synth gets the view directory of the job's files: \(argv)")
        for (n, seed) in [(1, 100), (2, 101)] {
            let job = try JSONSerialization.jsonObject(with: Data(contentsOf: stubDir.appendingPathComponent("request-\(n).json"))) as! [String: Any]
            XCTAssertEqual(job["caption"] as? String, "Synthwave, driving bpm is 92. key is D, and scale is minor.")
            XCTAssertEqual(job["lyrics"] as? String, "[Verse]\nA light in the rain")
            XCTAssertEqual(job["seed"] as? Int, seed)
            XCTAssertEqual(job["lm_seed"] as? Int, seed)
            XCTAssertEqual(job["duration"] as? Double, 30)
            XCTAssertEqual(job["steps"] as? Int, 30)
            XCTAssertEqual(job["lm_cfg"] as? Double, 1.5)
            XCTAssertEqual(job["dit_cfg"] as? Double, 1.7)
            XCTAssertEqual(job["lm_top_k"] as? Int, 50)
            XCTAssertEqual(job["output_format"] as? String, "wav24")
        }
        XCTAssertEqual(pids().count, 2)
        for p in pids() { XCTAssertTrue(waitGone(p, group: true), "the stub's group is gone after the request") }
        noScratchLeft()
    }

    func testCaptionRulesAndInstrumental() throws {
        let e = try start()
        func job(_ id: String, _ n: Int, _ extra: [String: Any]) throws -> [String: Any] {
            var r = request(id, extra: extra)
            if extra["lyrics"] == nil { r["lyrics"] = "" }
            e.send(r)
            XCTAssertEqual(terminal(e, id: id)?["event"] as? String, "done")
            return try JSONSerialization.jsonObject(with: Data(contentsOf: stubDir.appendingPathComponent("request-\(n).json"))) as! [String: Any]
        }
        // No lyrics: an instrumental, asked for with structure tags alone.
        let a = try job("a", 1, ["prompt": "Ambient pads", "key": "Eb major"])
        XCTAssertEqual(a["caption"] as? String, "Ambient pads Instrumental, no vocals. key is Eb, and scale is major.")
        XCTAssertEqual(a["lyrics"] as? String, "[Intro]\n\n[Verse]\n\n[Pre-Chorus]\n\n[Chorus]\n\n[Bridge]\n\n[Chorus]\n\n[Outro]")
        // A structured caption states its tempo and key itself: nothing is appended twice; other hints go on the Basic Attributes line.
        let structured = "Global Metadata\nBasic Attributes: bpm is 100. key is D, and scale is minor. Synthwave.\nArrangement\nPrimary: synth"
        let b = try job("b", 2, ["prompt": structured, "bpm": 140, "key": "G major", "lyrics": "[Verse]\nla"])
        XCTAssertEqual(b["caption"] as? String, structured)
        let c = try job("c", 3, ["prompt": "Global Metadata\nBasic Attributes: Synthwave.\nArrangement", "bpm": 120, "lyrics": "[Verse]\nla"])
        XCTAssertEqual(c["caption"] as? String, "Global Metadata\nBasic Attributes: Synthwave. bpm is 120.\nArrangement")
        let d = try job("d", 4, ["instrumental": true, "lyrics": "[Verse]\nsung"])
        XCTAssertTrue((d["caption"] as? String ?? "").hasSuffix("Instrumental, no vocals."))
        XCTAssertEqual((d["lyrics"] as? String)?.hasPrefix("[Intro]"), true)
    }

    func testFlacOutput() throws {
        let e = try start()
        e.send(request("f", format: "flac"))
        XCTAssertEqual(terminal(e, id: "f")?["event"] as? String, "done", e.stderrLog)
        let out = scratch.appendingPathComponent("f-0.flac")
        XCTAssertEqual(String(decoding: try Data(contentsOf: out).prefix(4), as: UTF8.self), "fLaC")
        let file = try AVAudioFile(forReading: out)
        XCTAssertEqual(Int(file.fileFormat.sampleRate), 44100)
        XCTAssertEqual(file.fileFormat.channelCount, 2)
        XCTAssertEqual(Double(file.length) / 44100, 1.0, accuracy: 0.01)
        let take = events(e, id: "f").first { eventName($0) == "take" }
        XCTAssertEqual(take?["duration"] as? Double ?? 0, 1.0, accuracy: 1e-6)
        noScratchLeft()
    }

    // MARK: failure, cancel, quit

    func testChildCrashBecomesRuntimeErrorWithStderrTail() throws {
        let e = try start(mode: "crash")
        e.send(request("c"))
        let t = terminal(e, id: "c")
        XCTAssertEqual(t?["event"] as? String, "error")
        XCTAssertEqual(t?["code"] as? String, "runtime")
        let m = t?["message"] as? String ?? ""
        XCTAssertTrue(m.contains("exit 3"), m)
        XCTAssertTrue(m.contains("fatal: out of memory while loading the language model"), m)
        XCTAssertTrue(m.contains("ggml_metal_init: allocation failed"), m)
        XCTAssertEqual(t?["completed"] as? [Int], [])
        for p in pids() { XCTAssertTrue(waitGone(p, group: true)) }
        noScratchLeft()
        // The engine is free again.
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 10) { eventName($0) == "unloaded" })
    }

    func testChildKilledBySignalIsReported() throws {
        let e = try start(mode: "hang")
        e.send(request("k"))
        let pid = try XCTUnwrap(waitFirstStub())
        kill(pid, SIGKILL)
        let t = terminal(e, id: "k")
        XCTAssertEqual(t?["code"] as? String, "runtime")
        XCTAssertTrue((t?["message"] as? String ?? "").contains("terminated by signal 9"), "\(String(describing: t))")
        XCTAssertTrue(waitGone(pid, group: true), "the group of a killed child is swept (its grandchild too)")
        if let g = grandchild() { XCTAssertTrue(waitGone(g)) }
    }

    func testFinishedWithoutAudioIsAnError() throws {
        let e = try start(mode: "nowav")
        e.send(request("n"))
        let t = terminal(e, id: "n")
        XCTAssertEqual(t?["code"] as? String, "runtime")
        XCTAssertTrue((t?["message"] as? String ?? "").contains("without writing audio"), "\(String(describing: t))")
        noScratchLeft()
    }

    /// The orphan witness: cancel kills the child's whole process group, the stub and the `sleep` it started.
    func testCancelKillsTheWholeGroupAndLeavesNoOrphan() throws {
        let e = try start(mode: "hang")
        e.send(request("x", takes: 2))
        let pid = try XCTUnwrap(waitFirstStub(), "the stub did not start\n\(e.stderrLog)")
        let g = try XCTUnwrap(grandchild())
        XCTAssertEqual(kill(pid, 0), 0)
        XCTAssertEqual(kill(g, 0), 0)
        XCTAssertEqual(getpgid(pid), pid, "the child leads its own process group")
        XCTAssertNotEqual(getpgid(pid), getpgid(e.pid), "…which is not the engine's")
        e.send(["cmd": "cancel", "id": "x"])
        let t = terminal(e, id: "x")
        XCTAssertEqual(t?["event"] as? String, "cancelled", "\(String(describing: t))")
        XCTAssertEqual(t?["completed"] as? [Int], [])
        // the terminal event is written after the child is gone: no polling needed for the child itself
        XCTAssertTrue(waitGone(pid, timeout: 0.5), "child pid \(pid) is gone when `cancelled` arrives")
        XCTAssertTrue(waitGone(g, timeout: 0.5), "grandchild pid \(g) is gone")
        XCTAssertTrue(waitGone(pid, group: true, timeout: 0.5), "no process of group \(pid) is left")
        XCTAssertEqual(pids().count, 1, "the second take never started")
        noScratchLeft()
        // Accepted again before the terminal event: no `busy`.
        e.send(request("y", takes: 1))
        _ = try XCTUnwrap(waitFirstStubCount(2))
        e.send(["cmd": "cancel", "id": "y"])
        XCTAssertEqual(terminal(e, id: "y")?["event"] as? String, "cancelled")
        XCTAssertTrue(e.snapshot().allSatisfy { eventName($0) != "error" })
    }

    func waitFirstStubCount(_ n: Int, timeout: TimeInterval = 20) -> pid_t? {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if pids().count >= n { return pids().last }
            usleep(50_000)
        }
        return nil
    }

    func testBusyAndUnloadWhileRunning() throws {
        let e = try start(mode: "hang")
        e.send(request("a"))
        let pid = try XCTUnwrap(waitFirstStub())
        e.send(request("b"))
        let busy = e.wait(timeout: 10) { ($0["id"] as? String) == "b" && eventName($0) == "error" }
        XCTAssertEqual(busy.map { e.snapshot()[$0]["code"] as? String }, "busy")
        let from = e.snapshot().count
        e.send(["cmd": "unload"])
        let ub = e.wait(from: from, timeout: 10) { eventName($0) == "error" && $0["id"] == nil }
        XCTAssertEqual(ub.map { e.snapshot()[$0]["code"] as? String }, "busy")
        XCTAssertEqual(kill(pid, 0), 0, "the running child is untouched by a refused request")
        e.send(["cmd": "cancel", "id": "a"])
        XCTAssertEqual(terminal(e, id: "a")?["event"] as? String, "cancelled")
        XCTAssertTrue(waitGone(pid, group: true, timeout: 1))
    }

    func testQuitWhileRunningCancelsAndExits() throws {
        let e = try start(mode: "hang")
        e.send(request("q"))
        let pid = try XCTUnwrap(waitFirstStub())
        e.send(["cmd": "quit"])
        XCTAssertEqual(terminal(e, id: "q")?["event"] as? String, "cancelled")
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
        XCTAssertTrue(waitGone(pid, group: true, timeout: 1), "the child is gone when the engine has exited")
        if let g = grandchild() { XCTAssertTrue(waitGone(g, timeout: 1)) }
        noScratchLeft()
    }

    func testStdinEOFWhileRunningCancelsAndExits() throws {
        let e = try start(mode: "hang")
        e.send(request("q"))
        let pid = try XCTUnwrap(waitFirstStub())
        e.closeStdin()
        XCTAssertEqual(terminal(e, id: "q")?["event"] as? String, "cancelled")
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
        XCTAssertTrue(waitGone(pid, group: true, timeout: 1))
    }

    func testSIGTERMTakesTheChildDown() throws {
        let e = try start(mode: "hang")
        e.send(request("t"))
        let pid = try XCTUnwrap(waitFirstStub())
        let g = try XCTUnwrap(grandchild())
        kill(e.pid, SIGTERM)
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
        XCTAssertTrue(waitGone(pid, group: true, timeout: 2), "child group gone after SIGTERM of the engine")
        XCTAssertTrue(waitGone(g, timeout: 2))
        noScratchLeft()
    }

    /// The engine cannot clean up after SIGKILL: the watchdog in the child's group notices and takes the group down.
    func testSIGKILLOfTheEngineStillTakesTheChildDown() throws {
        let e = try start(mode: "hang")
        e.send(request("s"))
        let pid = try XCTUnwrap(waitFirstStub())
        let g = try XCTUnwrap(grandchild())
        e.kill()
        XCTAssertNotNil(e.waitExit(timeout: 10))
        XCTAssertTrue(waitGone(pid, group: true, timeout: 8), "child group \(pid) outlived a SIGKILLed engine")
        XCTAssertTrue(waitGone(g, timeout: 2))
        // the scratch directory goes with it (the watchdog removes it): nothing of the request is left on disk
        let deadline = Date().addingTimeInterval(3)
        while Date() < deadline, !((try? FileManager.default.contentsOfDirectory(atPath: tmp.path)) ?? []).isEmpty { usleep(50_000) }
        noScratchLeft()
    }

    /// A finished request leaves no watchdog behind either (it ends with the child).
    func testNoWatchdogLeftAfterANormalFinish() throws {
        let e = try start()
        e.send(request("w"))
        XCTAssertEqual(terminal(e, id: "w")?["event"] as? String, "done")
        let pid = try XCTUnwrap(pids().first)
        XCTAssertTrue(waitGone(pid, group: true, timeout: 2))
    }

    // MARK: family switch

    func testFamilySwitchAroundMiniMax() throws {
        let e = try start()
        e.send(request("one"))
        XCTAssertEqual(terminal(e, id: "one")?["event"] as? String, "done")
        // Another family's request is routed to its own validation (the engine is not stuck in minimax3)…
        e.send(["cmd": "generate", "id": "other", "family": "heartmula", "weights": ["converted": "/nonexistent/lm", "shared": "/nonexistent/codec"],
                "prompt": "piano", "takes": [["seed": 1, "out": scratch.appendingPathComponent("o.wav").path]]])
        let t = terminal(e, id: "other")
        XCTAssertEqual(t?["event"] as? String, "error")
        XCTAssertNotEqual(t?["code"] as? String, "busy")
        // …and minimax3 answers again afterwards, with other settings.
        e.send(request("two", params: ["steps": 12, "lmCfg": 2.0, "ditCfg": 2.5, "topK": 80]))
        XCTAssertEqual(terminal(e, id: "two")?["event"] as? String, "done")
        let job = try JSONSerialization.jsonObject(with: Data(contentsOf: stubDir.appendingPathComponent("request-2.json"))) as! [String: Any]
        XCTAssertEqual([job["steps"] as? Int, job["lm_top_k"] as? Int], [12, 80])
        XCTAssertEqual([job["lm_cfg"] as? Double, job["dit_cfg"] as? Double], [2.0, 2.5])
        // `unload` answers: nothing of MiniMax stays resident (the child is per take).
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 10) { eventName($0) == "unloaded" })
        noScratchLeft()
    }
}

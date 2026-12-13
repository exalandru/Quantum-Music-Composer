import AVFoundation
import Darwin
import Foundation
import XCTest

@testable import QMCEngine

/// The real `qmc-engine --serve` executable, family `minimax3` (the engine's own MLX pipeline). The protocol rules need no weights; the real-weight
/// tests use the converted q8 folders (`QMC_MINIMAX_CONVERTED`, default $QUANTUM_DEV_DATA/QMC/converted/minimax3; the store's files are the same bytes) and skip without them.
final class MiniMaxServeTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-minimax-serve-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    func start() throws -> EngineProcess {
        let e = try EngineProcess(env: [:])
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" }, "no ready line\n\(e.stderrLog)")
        return e
    }

    /// A store-shaped `weights` of the converted q8 folders (shared parts from the same folder).
    func realWeights() throws -> [String: Any] {
        let root = MiniMaxQuantTests.converted.appendingPathComponent("q8", isDirectory: true)
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("vocoder/qmc-model.json").path) else { throw XCTSkip("no converted q8 under \(root.path)") }
        var files: [String: String] = [:]
        for part in ["lm", "dit", "depth", "cond", "vocoder", "tokenizer"] {
            for (k, u) in try ModelFiles(directory: root.appendingPathComponent(part), prefix: part + "/").map { files[k] = u.path }
        }
        return JobFixtures.models([JobFixtures.entry(MiniMaxWeightLayout.modelId, bits: 8, files: files)])
    }

    func placeholderWeights() -> [String: Any] {
        JobFixtures.models([JobFixtures.entry(MiniMaxWeightLayout.modelId, bits: 8, files: ["lm/config.json": "/nonexistent/lm/config.json"])])
    }

    func request(_ id: String, weights: [String: Any]? = nil, takes: Int = 1, format: String = "wav", duration: Double = 10, params: [String: Any] = [:],
                 extra: [String: Any] = [:]) -> [String: Any] {
        var r: [String: Any] = [
            "cmd": "generate", "id": id, "family": "minimax3", "weights": weights ?? placeholderWeights(),
            "prompt": "Synthwave, driving", "lyrics": "[Verse]\nA light in the rain", "duration": duration, "format": format, "params": params,
            "takes": (0 ..< takes).map { ["seed": 100 + $0, "out": scratch.appendingPathComponent("\(id)-\($0).\(format)").path] as [String: Any] },
        ]
        for (k, v) in extra { r[k] = v }
        return r
    }

    func terminal(_ e: EngineProcess, id: String, timeout: TimeInterval = 60) -> [String: Any]? {
        e.wait(timeout: timeout) { ($0["id"] as? String) == id && terminalEvents.contains(eventName($0)) }.map { e.snapshot()[$0] }
    }

    func events(_ e: EngineProcess, id: String) -> [[String: Any]] { e.snapshot().filter { ($0["id"] as? String) == id } }

    func noPartLeft(file: StaticString = #filePath, line: UInt = #line) {
        let parts = ((try? FileManager.default.contentsOfDirectory(atPath: scratch.path)) ?? []).filter { $0.hasSuffix(".part") }
        XCTAssertEqual(parts, [], ".part files left behind", file: file, line: line)
    }

    // MARK: ready and validation (no weights)

    func testReadyAnnouncesMiniMax() throws {
        let e = try start()
        XCTAssertEqual(e.snapshot()[0]["families"] as? [String], ["acestep", "stableaudio3", "heartmula", "minimax3"])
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
        expect("v12", "invalid", "absolute path", request("v12", weights: ["models": [["modelId": "minimax-music3", "variant": "q8", "bits": 8, "groupSize": 64, "files": ["lm/config.json": "relative"]]]]))
        expect("v13", "invalid", "no longer accepted", request("v13", weights: ["converted": "/x", "shared": "/y"]))
        expect("v13b", "invalid", "weights needs {models", request("v13b", weights: ["gguf": "/x"]))
        expect("v13c", "weights", "no entry for minimax-music3", request("v13c", weights: ["models": [["modelId": "other", "variant": "q8", "bits": 8, "groupSize": 64, "files": ["a": "/x"]]]]))
        expect("v14", "invalid", "4600", request("v14", extra: ["prompt": String(repeating: "a", count: 4601)]))
        expect("v15", "invalid", "format", request("v15", format: "mp3"))
        expect("w1", "weights", "lm/qmc-model.json", request("w1"))  // a file the job does not name: the LOGICAL path is in the message
        expect("w2", "weights", "not on disk", request("w2", weights: JobFixtures.models([JobFixtures.entry("minimax-music3", bits: 8, files: ["lm/qmc-model.json": "/nonexistent/qmc.json"])])))
        // Raw form: a folder without the official layout
        expect("w3", "weights", "weights directory missing", request("w3", weights: ["snapshot": scratch.path]))
        e.send(["cmd": "convert", "id": "cv", "family": "minimax3", "weights": placeholderWeights(), "bits": 8, "out": scratch.appendingPathComponent("cv").path, "part": "all"])
        XCTAssertEqual(terminal(e, id: "cv")?["code"] as? String, "invalid", "convert is not a --serve request")
        // Every refusal ended its request: the engine is idle and answers.
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 10) { eventName($0) == "unloaded" })
        noPartLeft()
    }

    // MARK: caption rules (QMC 0.3, ported)

    func testCaptionRulesAndInstrumental() {
        // No lyrics: an instrumental, asked for with structure tags alone.
        XCTAssertEqual(MiniMax.captionWithHints(prompt: "Ambient pads", bpm: nil, key: "Eb major", instrumental: true), "Ambient pads Instrumental, no vocals. key is Eb, and scale is major.")
        XCTAssertEqual(MiniMax.instrumentalLyrics, "[Intro]\n\n[Verse]\n\n[Pre-Chorus]\n\n[Chorus]\n\n[Bridge]\n\n[Chorus]\n\n[Outro]")
        // A structured caption states its tempo and key itself: nothing is appended twice; other hints go on the Basic Attributes line.
        let structured = "Global Metadata\nBasic Attributes: bpm is 100. key is D, and scale is minor. Synthwave.\nArrangement\nPrimary: synth"
        XCTAssertEqual(MiniMax.captionWithHints(prompt: structured, bpm: 140, key: "G major", instrumental: false), structured)
        XCTAssertEqual(
            MiniMax.captionWithHints(prompt: "Global Metadata\nBasic Attributes: Synthwave.\nArrangement", bpm: 120, key: nil, instrumental: false),
            "Global Metadata\nBasic Attributes: Synthwave. bpm is 120.\nArrangement")
        XCTAssertTrue(MiniMax.captionWithHints(prompt: "x", bpm: nil, key: nil, instrumental: true).hasSuffix("Instrumental, no vocals."))
    }

    // MARK: real weights (converted q8)

    func testRealTakeEventOrderOutputAndFlac() throws {
        let w = try realWeights()
        let e = try start()
        e.send(request("m", weights: w, takes: 2, duration: 10, params: ["steps": 6], extra: ["bpm": 92, "key": "D minor"]))
        let t = terminal(e, id: "m", timeout: 400)
        XCTAssertEqual(t?["event"] as? String, "done", "\(String(describing: t))\n\(e.stderrLog)")
        XCTAssertGreaterThan(t?["peakMemoryGB"] as? Double ?? 0, 1)
        XCTAssertGreaterThan(t?["peakFootprintGB"] as? Double ?? 0, 1)
        let ev = events(e, id: "m")
        // per take: stage plan, stage diffuse, stage decode, take, in this order
        for take in 0 ..< 2 {
            let seq = ev.filter { ($0["take"] as? Int) == take }.compactMap { x -> String? in
                let n = eventName(x)
                return n == "stage" ? "stage:" + (x["stage"] as! String) : n == "take" ? "take" : nil
            }
            XCTAssertEqual(seq, ["stage:plan", "stage:diffuse", "stage:decode", "take"], "take \(take)")
        }
        XCTAssertEqual(ev.filter { eventName($0) == "take" }.count, 2)
        // progress is monotone per stage and ends at its total
        for stage in ["plan", "diffuse", "decode"] {
            let p = ev.filter { eventName($0) == "progress" && ($0["stage"] as? String) == stage && ($0["take"] as? Int) == 0 }
            let steps = p.compactMap { $0["step"] as? Int }
            XCTAssertFalse(steps.isEmpty, stage)
            XCTAssertEqual(steps, steps.sorted(), "\(stage) progress must not go back")
            XCTAssertEqual(steps.last, p.last?["steps"] as? Int, "\(stage) ends at its total")
        }
        XCTAssertEqual(Array(ev.filter { eventName($0) == "loading" }.compactMap { $0["component"] as? String }.prefix(3)), ["language_model", "diffusion_transformer", "vocoder"])
        for i in 0 ..< 2 {
            let d = try Data(contentsOf: scratch.appendingPathComponent("m-\(i).wav"))
            let h = try XCTUnwrap(Self.wavInfo(d))
            XCTAssertEqual(h.channels, 2); XCTAssertEqual(h.rate, 44100); XCTAssertEqual(h.bits, 24)
            let seconds = Double(h.dataBytes / 6) / 44100
            XCTAssertEqual(seconds, 10.0, accuracy: 0.1)
            // it is audio: finite samples, not silent, inside [-1, 1], not a constant (AudioSanity; its own tests need no weights)
            let samples = try XCTUnwrap(AudioSanity.decodePCMWAV(d), "m-\(i).wav is not a 24-bit PCM WAV")
            XCTAssertEqual(samples.count, h.dataBytes / 3, "every sample was decoded")
            XCTAssertEqual(AudioSanity.problems(samples), [], "m-\(i).wav: \(AudioSanity.measure(samples))")
            let take = ev.first { eventName($0) == "take" && ($0["take"] as? Int) == i }
            XCTAssertEqual(take?["sampleRate"] as? Int, 44100)
            XCTAssertEqual(take?["duration"] as? Double ?? 0, seconds, accuracy: 0.01)
        }
        // different seeds, different songs
        XCTAssertNotEqual(try Data(contentsOf: scratch.appendingPathComponent("m-0.wav")), try Data(contentsOf: scratch.appendingPathComponent("m-1.wav")))
        // the same request twice writes the same bytes (a seed reproduces a take on this engine)
        e.send(request("m2", weights: w, takes: 1, duration: 10, params: ["steps": 6], extra: ["bpm": 92, "key": "D minor"]))
        XCTAssertEqual(terminal(e, id: "m2", timeout: 400)?["event"] as? String, "done")
        XCTAssertEqual(try Data(contentsOf: scratch.appendingPathComponent("m2-0.wav")), try Data(contentsOf: scratch.appendingPathComponent("m-0.wav")), "seed 100 twice")
        // flac
        e.send(request("f", weights: w, format: "flac", duration: 10, params: ["steps": 4]))
        XCTAssertEqual(terminal(e, id: "f", timeout: 400)?["event"] as? String, "done", e.stderrLog)
        let flac = scratch.appendingPathComponent("f-0.flac")
        XCTAssertEqual(String(decoding: try Data(contentsOf: flac).prefix(4), as: UTF8.self), "fLaC")
        let file = try AVAudioFile(forReading: flac)
        XCTAssertEqual(Int(file.fileFormat.sampleRate), 44100)
        XCTAssertEqual(file.fileFormat.channelCount, 2)
        XCTAssertEqual(Double(file.length) / 44100, 10.0, accuracy: 0.1)
        let flacSamples = try AudioSanity.decodeFile(flac)
        XCTAssertEqual(AudioSanity.problems(flacSamples), [], "f-0.flac: \(AudioSanity.measure(flacSamples))")
        noPartLeft()
    }

    /// Cancel at each stage: the request ends `cancelled`, nothing is written, the engine takes the next request; `quit` while running exits 0.
    func testCancelInEveryStageLeavesNothing() throws {
        let w = try realWeights()
        let e = try start()
        for (i, stage) in ["plan", "diffuse", "decode"].enumerated() {
            let id = "c\(i)"
            e.send(request(id, weights: w, duration: 10, params: ["steps": 30]))
            let marker: ([String: Any]) -> Bool = {
                guard ($0["id"] as? String) == id else { return false }
                if stage == "decode" { return eventName($0) == "loaded" && ($0["component"] as? String) == "vocoder" }
                return eventName($0) == "progress" && ($0["stage"] as? String) == stage && ($0["step"] as? Int ?? 0) > 0
            }
            XCTAssertNotNil(e.wait(timeout: 200, marker), "no \(stage) progress\n\(e.stderrLog)")
            e.send(["cmd": "cancel", "id": id])
            let t = terminal(e, id: id, timeout: 120)
            XCTAssertEqual(t?["event"] as? String, "cancelled", "\(stage): \(String(describing: t))")
            XCTAssertEqual(t?["completed"] as? [Int], [])
            XCTAssertFalse(FileManager.default.fileExists(atPath: scratch.appendingPathComponent("\(id)-0.wav").path))
            noPartLeft()
        }
        e.send(request("q", weights: w, duration: 10))
        XCTAssertNotNil(e.wait(timeout: 200) { ($0["id"] as? String) == "q" && eventName($0) == "progress" })
        e.send(["cmd": "quit"])
        XCTAssertEqual(terminal(e, id: "q", timeout: 120)?["event"] as? String, "cancelled")
        XCTAssertEqual(e.waitExit(timeout: 30), 0)
        noPartLeft()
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
}

import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Locations and helpers of the HeartMuLa tests (goldens from tools/goldens/heartmula_capture.py).
enum HeartSupport {
    static let goldens = URL(fileURLWithPath: TestSupport.env["QMC_HEART_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QMC/goldens/heartmula", isDirectory: true)

    static func golden(_ name: String) throws -> [String: MLXArray] {
        let url = goldens.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("golden \(name) missing in \(goldens.path); run tools/goldens/heartmula_capture.py")
        }
        return try loadSafetensors(url)
    }

    static func json(_ name: String) throws -> Any {
        let url = goldens.appendingPathComponent(name)
        guard let d = try? Data(contentsOf: url) else { throw XCTSkip("golden \(name) missing in \(goldens.path)") }
        return try JSONSerialization.jsonObject(with: d)
    }

    static func snapshot(_ repo: String, _ hint: String) throws -> URL {
        guard let s = TestSupport.snapshot(repo) else { throw XCTSkip("\(repo) not downloaded under \(TestSupport.hub.path) (\(hint))") }
        return s
    }

    static func mulaSnapshot() throws -> URL { try snapshot("HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "tools/goldens/fetch-heartmula.sh") }
    static func codecSnapshot() throws -> URL { try snapshot("HeartMuLa/HeartCodec-oss-20260123", "tools/goldens/fetch-heartmula.sh") }
    static func genSnapshot() throws -> URL { try snapshot("HeartMuLa/HeartMuLaGen", "tools/goldens/fetch-heartmula.sh") }

    static func mulaModel(weightDType: DType, compute: DType) throws -> HeartMuLaModel {
        let dir = try mulaSnapshot()
        try HeartConfig.validateMula(dir.appendingPathComponent("config.json"))
        return try HeartMuLaModel(files: try validateSafetensors(in: dir), weightDType: weightDType, compute: compute)
    }

    static func codecModel(weightDType: DType = .float32) throws -> HeartCodec {
        let dir = try codecSnapshot()
        try HeartConfig.validateCodec(dir.appendingPathComponent("config.json"))
        return try HeartCodec(files: try validateSafetensors(in: dir), weightDType: weightDType)
    }

    /// Converted fixtures (`QMC_CONVERTED` or $QUANTUM_DEV_DATA/QMC/converted): `fixtures/heart-<bits>/{lm,codec}`, converted once from the
    /// raw snapshots and reused by every test (and the next run).
    static func fixture(bits: Int) throws -> (lm: URL, codec: URL) {
        let root = URL(fileURLWithPath: TestSupport.env["QMC_CONVERTED"] ?? "$QUANTUM_DEV_DATA/QMC/converted", isDirectory: true)
        let dir = root.appendingPathComponent("fixtures/heart-\(bits)")
        let (l, c) = (dir.appendingPathComponent("lm"), dir.appendingPathComponent("codec"))
        if !FileManager.default.fileExists(atPath: l.appendingPathComponent(QMCModelManifest.fileName).path) {
            let free = (try? FileManager.default.attributesOfFileSystem(forPath: root.deletingLastPathComponent().path)[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
            if free < 60_000_000_000 { throw XCTSkip("less than 60 GB free on the converted volume") }
            try FileManager.default.createDirectory(at: dir.deletingLastPathComponent(), withIntermediateDirectories: true)
            let r = try HeartConverter.convert(HeartConvertRequest(mula: try mulaSnapshot(), codec: try codecSnapshot(), gen: try genSnapshot(), bits: bits, out: dir, part: .all))
            print("CONVERT heartmula \(bits) bit: \(r.bytes) bytes in \(String(format: "%.1f", r.seconds)) s, MLX peak \(String(format: "%.2f", r.peakMemoryGB)) GB")
        }
        return (l, c)
    }

    /// The prompt of the generation golden, tokenized.
    static func goldenPrompt() async throws -> (HeartPrompt, [String: Any]) {
        let meta = try XCTUnwrap(json("lm_meta.json") as? [String: Any])
        let tok = try await HeartTokenizer(directory: try genSnapshot())
        return (tok.prompt(tags: meta["tags"] as! String, lyrics: meta["lyrics"] as! String), meta)
    }

    /// Teacher-forced run over the golden's codes with the recorded draws: returns the trace of `frames` frames.
    static func teacherForce(
        _ model: HeartMuLaModel, prompt: HeartPrompt, golden g: [String: MLXArray], frames: Int, replaySampling: Bool = false
    ) throws -> (HeartTrace, HeartGeneration) {
        let codes = g["codes"]!.asType(.int32)  // [F, 8]
        let host = codes.asArray(Int32.self)
        let random = HeartRandom(seed: 1)
        random.exponentialOverride = { f in g["q"]![f] }
        if !replaySampling { random.tokenOverride = { f, cb in host[f * 8 + cb] } }
        let trace = HeartTrace()
        let gen = try model.generate(prompt: prompt, maxFrames: frames - 1, sampling: HeartSampling(), random: random, trace: trace)
        return (trace, gen)
    }
}

final class HeartParityTests: XCTestCase {
    override func setUpWithError() throws { TestSupport.configureMetal() }

    // MARK: tokenizer

    func testPromptTokensEqualReference() async throws {
        let cases = try XCTUnwrap(HeartSupport.json("tokenizer.json") as? [String: [String: Any]])
        let tok = try await HeartTokenizer(directory: try HeartSupport.genSnapshot())
        for (name, c) in cases.sorted(by: { $0.key < $1.key }) {
            let p = tok.prompt(tags: c["tags"] as! String, lyrics: c["lyrics"] as! String)
            XCTAssertEqual(p.text.map(Int.init), c["tokens"] as! [Int], "prompt \(name)")
            XCTAssertEqual(p.muqIndex, c["muq_idx"] as! Int, "muq index \(name)")
            XCTAssertEqual(p.length, c["length"] as! Int, "length \(name)")
        }
    }

    func testNormalizeTagsAsQMC03() {
        XCTAssertEqual(Heart.normalizeTags(" Synthwave ,, nostalgic\ndriving ,", instrumental: false), "Synthwave,nostalgic,driving")
        XCTAssertEqual(Heart.normalizeTags("pop", instrumental: true), "pop,instrumental")
        XCTAssertEqual(Heart.normalizeTags("pop, Instrumental", instrumental: true), "pop,Instrumental")
        XCTAssertEqual(Heart.normalizeTags("", instrumental: false), "")
        XCTAssertEqual(Heart.maxFrames(seconds: 120), 1500)
    }

    // MARK: LM, fp32 weights and compute (tight)

    func testLMFP32TeacherForcedSamplerAndEOS() async throws {
        let g = try HeartSupport.golden("lm.safetensors")
        let model = try HeartSupport.mulaModel(weightDType: .float32, compute: .float32)
        let (prompt, _) = try await HeartSupport.goldenPrompt()
        XCTAssertEqual(prompt.text, g["prompt_tokens"]![0..., 8].asArray(Int32.self), "prompt column")

        // teacher-forced with the recorded draws: every logit of every frame
        let (trace, gen) = try HeartSupport.teacherForce(model, prompt: prompt, golden: g, frames: 24)
        XCTAssertEqual(gen.frames, 24)
        XCTAssertFalse(gen.endedOnEOS)
        let tol = 1.5e-5
        let guided = stacked(trace.guided, axis: 0), c0 = stacked(trace.c0Raw, axis: 0), last = stacked(trace.lastH, axis: 0), ci = stacked(trace.ciRaw, axis: 0)
        TestSupport.check("heart.lm.guided_logits_24x8", guided, g["guided"]!, tolRel: tol)
        TestSupport.check("heart.lm.c0_raw_cond_uncond", c0, g["c0_raw"]!, tolRel: tol)
        TestSupport.check("heart.lm.last_hidden", last, g["last_h"]!, tolRel: tol)
        TestSupport.check("heart.lm.ci_raw_cb1-7", ci, g["ci_raw"]!, tolRel: tol)
        // frame 0 alone (prefill: the 45-token prompt through both CFG branches)
        TestSupport.check("heart.lm.prefill_guided", guided[0], g["guided"]![0], tolRel: tol)

        // CFG combination: the recorded raw rows combined by the sampler's function equal the recorded guided logits
        let raw = g["c0_raw"]!  // [F, 2, V]
        let combined = HeartSampler.guided(raw[3], cfg: 3.0)
        TestSupport.check("heart.cfg.combination_c0", combined, g["guided"]![3, 0].reshaped([1, -1]), tolRel: 1e-6)

        // the sampler: golden guided logits + recorded exponential draws give the recorded token, at every position
        var wrong = 0
        let codes = g["codes"]!.asArray(Int32.self)
        for f in 0 ..< 24 {
            for cb in 0 ..< 8 {
                let t = HeartSampler.topK(g["guided"]![f, cb].reshaped([1, -1]), topK: 50, temperature: 1, q: g["q"]![f, cb].reshaped([1, -1]))
                if t.item(Int32.self) != codes[f * 8 + cb] { wrong += 1 }
            }
        }
        XCTAssertEqual(wrong, 0, "sample_topk replay: tokens differing from the reference")

        // free-running with the recorded draws only: the Swift logits choose the tokens
        let (_, free) = try HeartSupport.teacherForce(model, prompt: prompt, golden: g, frames: 24, replaySampling: true)
        let freeCodes = free.codes.asArray(Int32.self)  // [8, F]
        var diff = 0
        for f in 0 ..< free.frames { for cb in 0 ..< 8 where freeCodes[cb * free.frames + f] != codes[f * 8 + cb] { diff += 1 } }
        print("PARITY heart.lm.free_running_tokens frames=\(free.frames) differing=\(diff)")
        XCTAssertEqual(free.frames, 24)
        XCTAssertEqual(diff, 0, "free-running generation with the recorded exponential draws")

        // the end-token rule: frame 5 carries an id >= 8193 -> the song is the 5 frames before it
        let e = try HeartSupport.golden("lm_eos.safetensors")
        let forced = e["forced"]!.asArray(Int32.self)
        let random = HeartRandom(seed: 2)
        random.exponentialOverride = { f in g["q"]![f] }
        random.tokenOverride = { f, cb in f * 8 + cb < forced.count ? forced[f * 8 + cb] : nil }
        let eos = try model.generate(prompt: prompt, maxFrames: 11, sampling: HeartSampling(), random: random)
        XCTAssertTrue(eos.endedOnEOS)
        XCTAssertEqual(eos.frames, e["frames"]!.dim(1), "frames kept before the end token")
        XCTAssertEqual(eos.codes.asArray(Int32.self), e["frames"]!.asArray(Int32.self))
        // and the cap: no end token -> 1 prefill frame + maxFrames
        let capped = try model.generate(prompt: prompt, maxFrames: 3, sampling: HeartSampling(), random: { let r = HeartRandom(seed: 3); r.exponentialOverride = { f in g["q"]![f] }; r.tokenOverride = { f, cb in codes[f * 8 + cb] }; return r }())
        XCTAssertEqual(capped.frames, 4)
        XCTAssertFalse(capped.endedOnEOS)
    }

    // MARK: LM, bf16

    /// bf16 weights and compute against the fp32 reference; the yardstick is the reference's own bf16 run (lm_bf16) against its fp32.
    func testLMBF16AgainstReferenceBF16Distance() async throws {
        let g = try HeartSupport.golden("lm.safetensors"), b = try HeartSupport.golden("lm_bf16.safetensors")
        let model = try HeartSupport.mulaModel(weightDType: .bfloat16, compute: .bfloat16)
        let (prompt, _) = try await HeartSupport.goldenPrompt()
        let (trace, _) = try HeartSupport.teacherForce(model, prompt: prompt, golden: g, frames: 24)
        let mine: [(String, MLXArray, String)] = [
            ("guided", stacked(trace.guided, axis: 0), "guided"), ("c0_raw", stacked(trace.c0Raw, axis: 0), "c0_raw"),
            ("ci_raw", stacked(trace.ciRaw, axis: 0), "ci_raw"), ("last_h", stacked(trace.lastH, axis: 0), "last_h"),
        ]
        for (name, a, key) in mine {
            let swift = TestSupport.rel(a, g[key]!).relL2
            let yard = TestSupport.rel(b[key]!, g[key]!).relL2
            let vsRef = TestSupport.rel(a, b[key]!).relL2
            print("PARITY heart.lm.bf16.\(name)\tswiftVsFP32=\(String(format: "%.3e", swift))\treferenceBF16VsFP32=\(String(format: "%.3e", yard))\tswiftVsReferenceBF16=\(String(format: "%.3e", vsRef))")
            XCTAssertLessThanOrEqual(swift, 1.5 * yard, "\(name): bf16 Swift distance to fp32 vs 1.5 x the reference's own bf16 distance")
        }
    }
}

final class HeartCodecParityTests: XCTestCase {
    override func setUpWithError() throws { TestSupport.configureMetal() }

    func testCodecBlocksAndFullDecode() throws {
        let g = try HeartSupport.golden("codec.safetensors")
        let codec = try HeartSupport.codecModel()
        let tol = 1e-5

        // RVQ dequantisation and the condition projection
        let codes60 = g["rvq.codes"]!.reshaped([1, 8, 60])
        let rvq = codec.rvq(codes60)
        TestSupport.check("heart.codec.rvq_dequant", rvq, g["rvq.out"]!, tolRel: 1e-6)
        TestSupport.check("heart.codec.cond_feature_emb", codec.condEmb(rvq), g["rvq.cond"]!, tolRel: 1e-6)

        // the estimator on the recorded inputs: step 1 and 6 of window 0 (no in-context) and window 1 (104 in-context latents)
        for w in 0 ... 1 {
            for s in [1, 6] {
                let inp = g["w\(w).est\(s).in"]!, t = g["w\(w).est\(s).t"]!
                let o = codec.estimator(inp, t: t[0].item(Float.self))
                TestSupport.check("heart.codec.estimator_w\(w)_step\(s)", o, g["w\(w).est\(s).out"]!, tolRel: 2e-5)
            }
        }

        // the SQ-Codec decoder on window 0's recorded latents (recorded input = channel halves as batch, channels first)
        let sqIn = g["sq0.in"]!.transposed(0, 2, 1)  // [2, T, 128]
        let wav = codec.sq.decode(sqIn)
        TestSupport.check("heart.codec.sq_decoder_w0", wav, g["sq0.out"]!.reshaped([2, -1]), tolRel: tol)

        // one window with the recorded noise, window 1 with the recorded true latents (in-context)
        for w in 0 ... 1 {
            let c = g["w\(w).codes"]!
            let L = Int(g["w\(w).incontext_length"]![0].item(Int32.self))
            let lat = try codec.solveWindow(codes: c, trueLatents: g["w\(w).true_latents"]!, incontextLength: L, noise: g["w\(w).noise"]!)
            TestSupport.check("heart.codec.solve_window\(w)_incontext\(L)", lat, g["w\(w).latents"]!, tolRel: 2e-5)
        }

        // SQ-Codec + crossfade + cut over the reference's own latents of both windows: the stitching is exact
        let stitched = codec.assemble(latents: [g["w0.latents"]!, g["w1.latents"]!], frames: 600)
        XCTAssertEqual(stitched.shape, g["audio"]!.shape)
        TestSupport.check("heart.codec.assemble_golden_latents", stitched, g["audio"]!, tolRel: 5e-6)
        let lo = HeartWindows.hopSamples, hi = HeartWindows.windowSamples
        TestSupport.check("heart.codec.crossfade_region", stitched[0..., lo ..< hi], g["audio"]![0..., lo ..< hi], tolRel: 5e-6)

        // full decode of the fixed codes: 600 frames -> 2 windows, chained in-context, crossfade, cut. The SQ-Codec rounds its input to a 1/9 grid
        // (`torch.round(9 x)`): a latent that lands within ~1e-5 of a tie flips one grid step and moves ~10 samples by up to 8e-3. This
        // fixture has exactly one such flip in 380,928 latents (window 1, counted below), which is why the end-to-end bound is not 1e-5.
        var mine: [MLXArray] = []
        let audio = try codec.detokenize(codes: g["codes"]!, noise: { w in g["w\(w).noise"]! }, latentsOut: { _, l in mine.append(l) })
        XCTAssertEqual(audio.shape, g["audio"]!.shape)
        var flips = 0
        for w in 0 ... 1 { flips += (round(9 * mine[w]) .!= round(9 * g["w\(w).latents"]!)).asType(.int32).sum().item(Int.self) }
        print("PARITY heart.codec.grid_flips=\(flips) of \(2 * mine[0].size)")
        XCTAssertLessThanOrEqual(flips, 2, "grid flips between the Swift and the reference latents")
        TestSupport.check("heart.codec.full_decode_2windows", audio, g["audio"]!, tolRel: 1e-3)
    }

    /// Cancellation seams of the codec: before every window and before every Euler step; nothing is returned for a cancelled song.
    func testCancelAtWindowBoundaryAndEulerStep() throws {
        let g = try HeartSupport.golden("codec.safetensors")
        let codec = try HeartSupport.codecModel()
        struct Stop: Error {}
        // at the boundary of window 1: window 0 was solved (10 Euler steps), window 1 not even started
        var windows: [Int] = [], steps: [[Int]] = [[], []]
        XCTAssertThrowsError(try codec.detokenize(
            codes: g["codes"]!, noise: { w in g["w\(w).noise"]! },
            window: { w, n in
                XCTAssertEqual(n, 2)
                windows.append(w)
                if w == 1 { throw Stop() }
            }, step: { w, s in steps[w].append(s) })
        ) { XCTAssertTrue($0 is Stop) }
        XCTAssertEqual(windows, [0, 1])
        XCTAssertEqual(steps[0], Array(1 ... 10))
        XCTAssertEqual(steps[1], [])
        // inside a window: stopped before Euler step 4 of window 0
        var seen: [Int] = []
        XCTAssertThrowsError(try codec.detokenize(
            codes: g["codes"]!, noise: { w in g["w\(w).noise"]! }, step: { _, s in
                seen.append(s)
                if s == 4 { throw Stop() }
            })
        ) { XCTAssertTrue($0 is Stop) }
        XCTAssertEqual(seen, [1, 2, 3, 4])
    }

    func testWindowing() {
        XCTAssertEqual(HeartWindows.minFrames, 372)
        XCTAssertEqual(HeartWindows.hopFrames, 320)
        XCTAssertEqual(HeartWindows.windowSamples, 1_428_480)
        XCTAssertEqual(HeartWindows.overlapSamples, 199_680)
        XCTAssertEqual(HeartWindows.paddedIndices(frames: 600).count, 692)
        XCTAssertEqual(HeartWindows.windowCount(frames: 600), 2)
        XCTAssertEqual(HeartWindows.windowCount(frames: 100), 1)
        XCTAssertEqual(HeartWindows.windowCount(frames: 372), 1)
        XCTAssertEqual(HeartWindows.windowCount(frames: 373), 2)
        XCTAssertEqual(HeartWindows.windowCount(frames: 1500), 5)
        XCTAssertEqual(Array(HeartWindows.paddedIndices(frames: 5).prefix(12)), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1])
        XCTAssertEqual(HeartCodec.timeSpan(10).count, 11)
        XCTAssertEqual(HeartCodec.timeSpan(10)[10], 1)
    }
}

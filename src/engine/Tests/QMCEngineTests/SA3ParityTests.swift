import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Locations and helpers of the Stable Audio 3 tests (goldens from tools/goldens/sa3_medium_capture.py).
enum SA3Support {
    static let goldens = URL(fileURLWithPath: TestSupport.env["QMC_SA3_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QMC/goldens/sa3-medium", isDirectory: true)

    static func golden(_ name: String) throws -> [String: MLXArray] {
        let url = goldens.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("golden \(name) missing in \(goldens.path); run tools/goldens/sa3_medium_capture.py")
        }
        return try loadArrays(url: url)
    }

    static func snapshot() throws -> URL {
        guard let s = TestSupport.snapshot("stabilityai/stable-audio-3-medium") else {
            throw XCTSkip("stabilityai/stable-audio-3-medium not downloaded under \(TestSupport.hub.path) (tools/goldens/fetch-sa3.sh)")
        }
        return s
    }

    static func rawLayout(_ dtype: DType = .float32) throws -> SA3WeightLayout { .raw(snapshot: try snapshot(), weightDType: dtype) }

    /// Converted fixtures (`QMC_CONVERTED` or $QUANTUM_DEV_DATA/QMC/converted): `fixtures/sa3-<bits>/{dit,shared}`.
    static func fixture(bits: Int) throws -> (dit: URL, shared: URL) {
        let root = URL(fileURLWithPath: TestSupport.env["QMC_CONVERTED"] ?? "$QUANTUM_DEV_DATA/QMC/converted", isDirectory: true)
        let dir = root.appendingPathComponent("fixtures/sa3-\(bits)")
        let (d, s) = (dir.appendingPathComponent("dit"), dir.appendingPathComponent("shared"))
        guard FileManager.default.fileExists(atPath: d.appendingPathComponent(QMCModelManifest.fileName).path) else {
            throw XCTSkip("converted fixture \(dir.path) missing (run qmc-engine convert --family stableaudio3 ...)")
        }
        return (d, s)
    }

    /// Latent `[1, 256, T]` of a golden step input etc.
    static func caseInfo(_ name: String) throws -> (steps: Int, tl: Int, valid: Int) {
        let g = try golden("\(name).safetensors")
        let sig = g["sigmas"]!
        return (sig.dim(1) - 1, g["noise.init"]!.dim(2), Int(hostFloats(g["padding_mask"]!).reduce(0, +)))
    }

    static func ditCondition(_ dit: SA3DiT, _ g: [String: MLXArray]) -> SA3DiTCondition {
        dit.condition(cross: g["cross_attn_cond"]!, global: g["global_cond"]!)
    }

    static func tolCheck(_ block: String, _ a: MLXArray, _ b: MLXArray, tolRel: Double, file: StaticString = #filePath, line: UInt = #line) {
        TestSupport.check(block, a, b, tolRel: tolRel, file: file, line: line)
    }
}

final class SA3ParityTests: XCTestCase {
    override func setUpWithError() throws { TestSupport.configureMetal() }

    // MARK: tokenizer + text encoder + conditioner

    func testTokenizerIdsEqualHF() async throws {
        let url = SA3Support.goldens.appendingPathComponent("tokenizer.json")
        guard let data = try? Data(contentsOf: url) else { throw XCTSkip("tokenizer golden missing") }
        let cases = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        let tok = try await SA3Tokenizer(directory: try SA3Support.rawLayout().tokenizerDirectory)
        for c in cases {
            let p = c["prompt"] as! String
            let (ids, mask) = tok.encode(p)
            XCTAssertEqual(ids, (c["ids"] as! [Int]).map(Int32.init), "ids of \(p.prefix(30))")
            XCTAssertEqual(mask, (c["mask"] as! [Int]).map(Int32.init), "mask of \(p.prefix(30))")
        }
    }

    func testT5GemmaEncoder() throws {
        let t5 = try SA3Support.golden("t5.safetensors"), t32 = try SA3Support.golden("t5_fp32.safetensors")
        let layout = try SA3Support.rawLayout()
        let w = try Weights(files: layout.textFiles, drop: { !$0.hasPrefix(SA3TextEncoder.prefix) })
        let enc = try SA3TextEncoder(w, dtype: .bfloat16)
        let ids = t5["t5.ids"]![0 ..< 1], mask = t5["t5.mask"]![0 ..< 1]
        let n = Int(hostFloats(mask.asType(.float32)).reduce(0, +))
        let out = enc(ids: ids, mask: mask, dtype: .float32)
        eval(out)
        // fp32 compute on the checkpoint's bf16 weights vs the same weights upcast in torch: real tokens only (padded rows are free)
        let ref32 = t32["t5.hidden_fp32"]![0 ..< 1]
        SA3Support.tolCheck("T5Gemma fp32 compute vs torch fp32 (12 real tokens)", out[0..., ..<n, 0...], ref32[0..., ..<n, 0...], tolRel: 1e-5)
        SA3Support.tolCheck("T5Gemma fp32 compute vs torch fp32 (all 256 positions)", out, ref32, tolRel: 1e-5)
        // the reference runs this in bf16: its own distance to fp32 is the yardstick for the bf16 judgement
        let ref16 = t5["t5.hidden"]![0 ..< 1]
        let torchBF16 = TestSupport.rel(ref16[0..., ..<n, 0...], ref32[0..., ..<n, 0...])
        let swiftVsBF16 = TestSupport.rel(out[0..., ..<n, 0...], ref16[0..., ..<n, 0...])
        TestSupport.log("T5Gemma torch bf16 vs torch fp32 (yardstick)", torchBF16, tolRel: 0)
        TestSupport.log("T5Gemma swift fp32 vs torch bf16 (the reference's own dtype)", swiftVsBF16, tolRel: 1.5 * torchBF16.relL2)
        XCTAssertLessThanOrEqual(swiftVsBF16.relL2, 1.5 * torchBF16.relL2 + 1e-9)
        // bf16 compute
        let o16 = enc(ids: ids, mask: mask, dtype: .bfloat16)
        let s16 = TestSupport.rel(o16[0..., ..<n, 0...], ref32[0..., ..<n, 0...])
        TestSupport.log("T5Gemma swift bf16 compute vs torch fp32", s16, tolRel: 1.5 * torchBF16.relL2)
        XCTAssertLessThanOrEqual(s16.relL2, 1.5 * torchBF16.relL2 + 1e-9)
    }

    func testConditionerPaddingAndSeconds() throws {
        let t5 = try SA3Support.golden("t5.safetensors")
        let cond = try SA3Pipeline.Conditioner(files: try SA3Support.rawLayout().ditFiles)
        SA3Support.tolCheck("padding_embedding", cond.padding, t5["t5.padding_embedding"]!, tolRel: 1e-9)
        let secs: [Float] = [8, 0, 384, 400, 59.5]
        let ref = t5["seconds.embed"]!  // [5, 1, 768]
        for (i, s) in secs.enumerated() {
            SA3Support.tolCheck("seconds_total \(s)", cond.seconds(s), ref[i ..< (i + 1)], tolRel: 2e-6)
        }
    }

    // MARK: schedule

    func testScheduleEqualsReference() throws {
        let g = try SA3Support.golden("a.safetensors")
        let ref = hostFloats(g["sigmas"]!)
        let mine = SA3Sampler.sigmas(steps: 8)
        XCTAssertEqual(mine.count, ref.count)
        var worst: Float = 0
        for (a, b) in zip(mine, ref) { worst = max(worst, abs(a - b)) }
        print("PARITY schedule\tmaxAbs=\(worst)")
        XCTAssertLessThan(worst, 1e-6)
        XCTAssertEqual(mine.first, 1)
        XCTAssertEqual(mine.last, 0)
        XCTAssertEqual(SA3.latentLength(seconds: 8), 152)
        XCTAssertEqual(SA3.latentLength(seconds: 3), 98)
        XCTAssertEqual(SA3.validLength(seconds: 8, latentLength: 152), 151)
        XCTAssertEqual(SA3.validLength(seconds: 3, latentLength: 98), 97)
        XCTAssertEqual(SA3.latentLength(seconds: 380), 4096)
    }

    func testExpoFrequencyTable() throws {
        // the embedded table is torch's; the Float32 recomputation on the host may differ in the last bit of `expf` only
        let mine = sa3ExpoFrequenciesRecomputed(), table = sa3ExpoFrequencies
        var worstUlp: Float = 0
        for (a, b) in zip(mine, table) { worstUlp = max(worstUlp, abs(a - b) / b.ulp) }
        print("PARITY expo frequency table recomputed vs embedded: worst \(worstUlp) ulp")
        XCTAssertLessThanOrEqual(worstUlp, 16)  // the exponent argument's own rounding: informational, the table is the contract
        XCTAssertEqual(table.count, 128)
        XCTAssertEqual(table[0], 0.5)
        XCTAssertEqual(table[127], 10000, accuracy: 0.02)
        let f = sa3ExpoFourier(1)
        XCTAssertEqual(f.count, 256)
        XCTAssertEqual(f[0], Foundation.cosf(0.5 * 2 * sa3Pi), accuracy: 1e-6)
        XCTAssertEqual(sa3Pi.bitPattern, 0x40490FDB)
    }

    // MARK: DiT

    func testDiTVelocityAndSolve() throws {
        for name in ["a", "b"] {
            let g = try SA3Support.golden("\(name).safetensors")
            let info = try SA3Support.caseInfo(name)
            let dit = try SA3DiT.load(files: try SA3Support.rawLayout().ditFiles, weightDType: .float32, precision: .fp32)
            let cond = SA3Support.ditCondition(dit, g)
            let sig = SA3Sampler.sigmas(steps: info.steps)
            // one velocity at each of the 8 recorded (x, t): the golden's own trajectory
            for i in 0 ..< info.steps {
                var taps: [Int: MLXArray] = [:]
                let x = g["dit.step\(i).x"]!
                let t = hostFloats(g["dit.step\(i).t"]!)[0]
                let v = dit.velocity(x, t: t, condition: cond, valid: info.valid, hiddenTap: { l, h in if i == 0, [0, 1, 11, 23].contains(l) { taps[l] = h } })
                eval(v)
                SA3Support.tolCheck("DiT[\(name)] velocity step \(i) (t=\(t))", v, g["dit.step\(i).out"]!, tolRel: 2e-5)
                if i == 0 {
                    for l in [0, 1, 11, 23] { SA3Support.tolCheck("DiT[\(name)] hidden after layer \(l)", taps[l]!, g["layer\(l)"]!, tolRel: 5e-6) }
                }
            }
            // the sampler: noise fed from the record, every step compared with the golden trajectory
            let x = try SA3Sampler.pingPong(
                dit: dit, condition: cond, noise: g["noise.init"]!, sigmas: sig, valid: info.valid, noise: { g["noise.step\($0)"]! },
                onStep: { i, n, xi in
                    if i + 1 < n { SA3Support.tolCheck("sampler[\(name)] x after step \(i)", xi, g["dit.step\(i + 1).x"]!, tolRel: 1e-4) }
                })
            SA3Support.tolCheck("sampler[\(name)] final latents", x, g["latents"]!, tolRel: 1e-4)
            _ = sig
        }
    }

    /// bf16 compute is judged against the reference's own bf16 distance (torch, bf16 DiT, same inputs): bf16 is chaotic for the
    /// final latents (the reference's solve moves by 11 % / 4.7 %), so two bf16 implementations cannot agree with each other.
    func testDiTBF16AgainstTheReferencesOwnBF16Distance() throws {
        let layout = try SA3Support.rawLayout(.bfloat16)
        let dit = try SA3DiT.load(files: layout.ditFiles, weightDType: .bfloat16, precision: .bf16)
        for name in ["a", "b"] {
            let g = try SA3Support.golden("\(name).safetensors")
            guard let t = try? SA3Support.golden("\(name).bf16.safetensors") else { throw XCTSkip("bf16 golden missing (sa3_medium_capture.py bf16)") }
            let info = try SA3Support.caseInfo(name)
            let cond = SA3Support.ditCondition(dit, g)
            for i in [0, 3, 7] {
                let v = dit.velocity(g["dit.step\(i).x"]!, t: hostFloats(g["dit.step\(i).t"]!)[0], condition: cond, valid: info.valid)
                let torch = TestSupport.rel(t["dit.step\(i).out"]!, g["dit.step\(i).out"]!).relL2
                let swift = TestSupport.rel(v, g["dit.step\(i).out"]!)
                TestSupport.log("DiT[\(name)] bf16 velocity step \(i): swift vs fp32 ref (torch bf16 vs fp32 = \(String(format: "%.3e", torch)))", swift, tolRel: 1.5 * torch)
                XCTAssertLessThanOrEqual(swift.relL2, 1.5 * torch)
            }
            let x = try SA3Sampler.pingPong(
                dit: dit, condition: cond, noise: g["noise.init"]!, sigmas: SA3Sampler.sigmas(steps: info.steps), valid: info.valid, noise: { g["noise.step\($0)"]! })
            let torch = TestSupport.rel(t["latents"]!, g["latents"]!).relL2
            let swift = TestSupport.rel(x, g["latents"]!)
            TestSupport.log("DiT[\(name)] bf16 solve final latents: swift vs fp32 ref (torch bf16 vs fp32 = \(String(format: "%.3e", torch)))", swift, tolRel: 1.5 * torch)
            XCTAssertLessThanOrEqual(swift.relL2, 1.5 * torch)
        }
    }

    // MARK: decoder

    func testSAMEDecoderChunksAndAudio() throws {
        for name in ["a", "b"] {
            let g = try SA3Support.golden("\(name).safetensors")
            let dec = try SAMEDecoder.load(files: try SA3Support.rawLayout().decoderFiles, weightDType: .float32, precision: .fp32)
            var chunks = 0
            while g["chunk\(chunks).in"] != nil { chunks += 1 }
            XCTAssertGreaterThan(chunks, 0)
            for c in 0 ..< chunks {
                var taps: [Int: MLXArray] = [:]
                let out = dec.decode(g["chunk\(c).in"]!, bottleneckNoise: g["noise.chunk\(c).bottleneck"]!, tokenNoise: g["noise.chunk\(c).tokens"]!, hiddenTap: { i, h in taps[i] = h })
                eval(out)
                _ = taps
                SA3Support.tolCheck("SAME-L[\(name)] chunk \(c) (latents \(g["chunk\(c).in"]!.dim(2)))", out, g["chunk\(c).out"]!, tolRel: 2e-5)
            }
            // chunk stitching + valid-region zeroing + clamp + truncation == the reference's audio
            let info = try SA3Support.caseInfo(name)
            let n = g["latents"]!.dim(2)
            let audio = try dec.decodeChunked(
                g["latents"]!,
                noise: { c, bottleneck, _ in bottleneck ? g["noise.chunk\(c).bottleneck"]! : g["noise.chunk\(c).tokens"]! })
            let ref = g["audio"]!  // [1, 2, N]
            let fin = SA3Pipeline.finish(audio, seconds: name == "a" ? 8 : 3, valid: info.valid)  // [1, N, 2]
            SA3Support.tolCheck("audio[\(name)] chunked decode + finish (\(n) latents, \(chunks) chunks)", fin.transposed(0, 2, 1), ref, tolRel: 2e-5)
        }
    }

    // MARK: end to end

    /// Tokenizer -> T5Gemma (fp32 compute; the reference runs bf16) -> conditioning -> DiT -> decoder -> post-processing, with the
    /// reference's recorded random draws injected. The only difference to the reference left is the T5 dtype, so the distance is held
    /// to a bound derived from the distance a bf16 T5 itself makes (measured below), not to the 1e-5 of the single blocks.
    func testEndToEndWithInjectedNoise() async throws {
        for (name, prompt, seconds, bound) in [
            ("a", "Warm analog synthwave instrumental for a night drive: pulsing bassline, gated-reverb drums, soaring lead, 118 BPM, A minor", 8.0, 0.0),
            ("b", "solo upright bass, slow jazz ballad", 3.0, 0.0),
        ] {
            let g = try SA3Support.golden("\(name).safetensors")
            let pipe = SA3Pipeline(layout: try SA3Support.rawLayout(), precision: .fp32)
            var req = SA3Request(prompt: prompt, duration: seconds)
            req.seed = 1
            let prepared = try await pipe.prepare(req)
            // conditioning vs the reference's (bf16 T5): the real tokens carry the bf16 rounding of the reference
            SA3Support.tolCheck("conditioning[\(name)] cross-attention condition vs the reference's (bf16 T5)", prepared.cross, g["cross_attn_cond"]!, tolRel: 8e-2)
            SA3Support.tolCheck("conditioning[\(name)] global condition", prepared.global, g["global_cond"]!, tolRel: 2e-6)
            let noise = SA3NoiseOverrides(
                initial: g["noise.init"]!, step: { g["noise.step\($0)"]! },
                decode: { c, bottleneck in g["noise.chunk\(c).\(bottleneck ? "bottleneck" : "tokens")"]! })
            let r = try pipe.render(prepared, seed: 1, noise: noise)
            // the reference run again with its T5 upcast to fp32 (capture script `t5fp32`): the same computation as this pipeline
            let t = try SA3Support.golden("\(name).t5fp32.safetensors")
            let ref = t["audio"]!.transposed(0, 2, 1)  // [1, N, 2]
            XCTAssertEqual(r.audio.shape, ref.shape)
            let d = TestSupport.rel(r.audio, ref)
            TestSupport.log("end to end[\(name)] audio vs the reference run with T5 fp32", d, tolRel: 1e-3)
            let l = TestSupport.rel(r.latents, t["latents"]!)
            TestSupport.log("end to end[\(name)] latents vs the reference run with T5 fp32", l, tolRel: 1e-3)
            XCTAssertLessThanOrEqual(d.relL2, 1e-3)
            XCTAssertLessThanOrEqual(l.relL2, 1e-3)
            // and the reference's own T5-dtype sensitivity, for scale (bf16 vs fp32 T5, the whole pipeline)
            let own = TestSupport.rel(g["audio"]!.transposed(0, 2, 1), ref)
            TestSupport.log("end to end[\(name)] the reference's own bf16-vs-fp32 T5 audio distance (yardstick)", own, tolRel: 0)
        }
    }
}

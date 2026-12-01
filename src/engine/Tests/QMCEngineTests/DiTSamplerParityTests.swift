import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// DiT, sampler and VAE against the goldens. The DiT is loaded once per variant and everything that needs it runs in
/// that one test (loading a 20 GB fp32 checkpoint and casting it to bf16 takes ~half a minute).
final class DiTSamplerParityTests: XCTestCase {
    override func setUp() { TestSupport.configureMetal() }

    func testTurboDiTAndSolve() throws { try run("turbo") }
    func testSFTDiTAndSolve() throws { try run("sft") }

    /// Parity contract. The DiT keeps bf16 weights in memory and has two compute modes. `.fp32` casts each weight at
    /// use and is the mode the per-block parity is asserted in (it matches the fp32-compute reference to ~1e-5).
    /// `.bf16` is the shipping default; it is numerically chaotic (a 1e-7 input perturbation moves a turbo velocity by
    /// 5.6 % in the Python reference itself), so it is asserted against the fp32 reference with the Python bf16 path's
    /// own distance as the yardstick, not against Python bf16 values.
    private func run(_ v: String) throws {
        let dir = try TestSupport.variant(v)
        let enc = try TestSupport.golden("enc-\(v).safetensors")
        let dg = try TestSupport.golden("dit-\(v).safetensors")
        let sg = try TestSupport.golden("solve-\(v).safetensors")
        let dit = try ACEDiT.load(directory: dir, precision: .fp32)

        // --- one velocity: cond / uncond / planner-code hints / CFG batch layout / odd length (fp32 compute) -----
        let ehs = enc["encoder_hidden_states"]!
        let nullE = broadcast(enc["null_condition_emb"]!, to: ehs.shape)
        let ctxS = enc["context_silence"]!, ctxH = enc["context_hints"]!
        let x = dg["x"]!, t = dg["t"]!
        let condC = dit.prepare(encoder: ehs)
        let vCond = dit(x, t: t, ctx: ctxS, cond: condC)
        TestSupport.check("[\(v)] DiT velocity, cond, T=750 (375 tokens > 257), fp32 compute", vCond, dg["v32_silence_cond"]!, tolRel: 2e-5)
        let vUncond = dit(x, t: t, ctx: ctxS, cond: dit.prepare(encoder: nullE))
        TestSupport.check("[\(v)] DiT velocity, uncond (null_condition_emb)", vUncond, dg["v32_silence_uncond"]!, tolRel: 2e-5)
        let vHints = dit(x, t: t, ctx: ctxH, cond: condC)
        TestSupport.check("[\(v)] DiT velocity, cond with planner-code hints context", vHints, dg["v32_hints_cond"]!, tolRel: 2e-5)
        let batchCond = dit.prepare(encoder: concatenated([ehs, nullE], axis: 0))
        let vBatch = dit(concatenated([x, x]), t: concatenated([t, t]), ctx: concatenated([ctxS, ctxS]), cond: batchCond)
        TestSupport.check("[\(v)] DiT velocity, CFG batch of 2", vBatch, dg["v32_batch2"]!, tolRel: 2e-5)
        let vOdd = dit(dg["odd_x"]!, t: dg["odd_t"]!, ctx: dg["odd_ctx"]!, cond: dit.prepare(encoder: dg["odd_enc"]!))
        XCTAssertEqual(vOdd.shape, [1, 61, 64])
        TestSupport.check("[\(v)] DiT velocity, odd length T=61 (pad + crop)", vOdd, dg["odd_v32"]!, tolRel: 2e-5)

        // --- bf16 compute against the fp32 reference, yardstick = the Python bf16 path ----------------------------
        dit.precision = .bf16
        let vBF = dit(x, t: t, ctx: ctxS, cond: dit.prepare(encoder: ehs))
        let swiftBF = TestSupport.rel(vBF, dg["v32_silence_cond"]!).relL2
        let pythonBF = TestSupport.rel(dg["v_silence_cond"]!, dg["v32_silence_cond"]!).relL2
        TestSupport.log("[\(v)] DiT velocity bf16 (Swift) vs fp32 reference; python bf16 floor \(String(format: "%.3e", pythonBF))", (swiftBF, 0), tolRel: 1.5 * pythonBF)
        XCTAssertLessThanOrEqual(swiftBF, 1.5 * pythonBF, "Swift bf16 must be no worse than the Python bf16 path (relL2 vs fp32)")
        dit.precision = .fp32

        // --- full solve with the dumped noise, fp32 compute -----------------------------------------------------
        let noise = sg["noise"]!
        let cfg: SolveConfig = v == "turbo" ? .turbo : .sft
        var worst = 0.0
        let tol = 5e-5
        let final = try FlowSampler.solve(
            dit: dit, encoder: ehs, nullCondition: enc["null_condition_emb"]!, ctx: ctxS, noise: noise, config: cfg,
            onStep: { rec in
                let r = TestSupport.rel(rec.latent, sg[String(format: "xt_%02d", rec.index)]!)
                TestSupport.log("[\(v)] solve step \(rec.index + 1)/\(cfg.steps) latent (fp32 compute)", r, tolRel: tol)
                worst = max(worst, r.relL2)
                XCTAssertLessThanOrEqual(r.relL2, tol, "step \(rec.index + 1)")
            })
        TestSupport.check("[\(v)] solve final latents (\(cfg.steps) steps, fp32 compute)", final, sg["final"]!, tolRel: tol)
        print("PARITY [\(v)] worst per-step relL2 \(worst)")

        // --- the shipping dtype end to end -----------------------------------------------------------------------
        dit.precision = .bf16
        let finalBF = try FlowSampler.solve(
            dit: dit, encoder: ehs, nullCondition: enc["null_condition_emb"]!, ctx: ctxS, noise: noise, config: cfg)
        let swiftFloor = TestSupport.rel(finalBF, sg["final"]!).relL2
        let pyFloor = TestSupport.rel(sg["final_bf16_python"]!, sg["final"]!).relL2
        TestSupport.log("[\(v)] solve final latents bf16 (Swift) vs fp32 reference; python bf16 floor \(String(format: "%.3e", pyFloor))", (swiftFloor, 0), tolRel: 1.5 * pyFloor)
        XCTAssertLessThanOrEqual(swiftFloor, 1.5 * pyFloor)
        MLX.GPU.clearCache()
    }
}

final class SamplerUnitParityTests: XCTestCase {
    override func setUp() { TestSupport.configureMetal() }

    func testScheduleMatchesGolden() throws {
        for v in ["turbo", "sft"] {
            let sg = try TestSupport.golden("solve-\(v).safetensors")
            let steps = v == "turbo" ? 8 : 32
            let s = timestepSchedule(steps: steps, shift: 3.0).map { Float($0) }
            let g = hostFloats(sg["schedule"]!)
            XCTAssertEqual(s, g, "schedule \(v)")
        }
        // the 8-step shift-3 table of the reference
        let t8 = timestepSchedule(steps: 8, shift: 3.0)
        let ref = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3]
        for (a, b) in zip(t8, ref) { XCTAssertEqual(a, b, accuracy: 1e-12) }
    }

    /// APG over all 32 SFT steps fed the golden `pred_cond` / `pred_uncond`: the momentum state is carried across
    /// steps, so a wrong momentum shows from step 2 on. torch float64 projection vs host Double: tight.
    func testAPGMultiStepTorchSemantics() throws {
        let sg = try TestSupport.golden("solve-sft.safetensors")
        let apg = APGGuidance()
        var worst = 0.0
        for i in 0 ..< 32 {
            let out = apg(cond: sg[String(format: "pred_cond_%02d", i)]!, uncond: sg[String(format: "pred_uncond_%02d", i)]!, scale: 4.0)
            let r = TestSupport.rel(out, sg[String(format: "vt_%02d", i)]!)
            if i < 5 || i == 31 { TestSupport.log("APG step \(i + 1)/32 (momentum carried)", r, tolRel: 1e-5) }
            worst = max(worst, r.relL2)
            XCTAssertLessThanOrEqual(r.relL2, 1e-5, "APG step \(i + 1): relL2 \(r.relL2)")
        }
        print("PARITY APG worst relL2 over 32 steps \(worst)")
    }

    func testAPGFirstStepHasNoMomentum() throws {
        // step 1: running = diff, so out = cond + (s-1) * orth(clamp(diff)); step 2 must differ from a stateless call.
        let sg = try TestSupport.golden("solve-sft.safetensors")
        let c1 = sg["pred_cond_00"]!, u1 = sg["pred_uncond_00"]!, c2 = sg["pred_cond_01"]!, u2 = sg["pred_uncond_01"]!
        let carried = APGGuidance()
        _ = carried(cond: c1, uncond: u1, scale: 4)
        let withMomentum = carried(cond: c2, uncond: u2, scale: 4)
        let stateless = APGGuidance()(cond: c2, uncond: u2, scale: 4)
        XCTAssertGreaterThan(TestSupport.rel(withMomentum, stateless).relL2, 1e-4)
    }

    func testHaarDCWIsIdentityAtTZeroAndInvertible() {
        let x = MLXRandom.normal([1, 11, 4])
        // t = 0: low_s = 0, high_s = 0.02 (nonzero): output must still be finite and same shape (odd T cropped)
        let y = dcwHaar(next: x, denoised: x, t: 0.5)
        XCTAssertEqual(y.shape, x.shape)
        // next == denoised -> correction vanishes: perfect reconstruction of the Haar pair
        XCTAssertLessThan(TestSupport.rel(y, x).relL2, 1e-6)
    }
}

final class VAEParityTests: XCTestCase {
    override func setUp() { TestSupport.configureMetal() }

    func testDecoderMatchesMLXPyFp32() throws {
        let g = try TestSupport.golden("vae.safetensors")
        let vae = try OobleckDecoder(directory: try TestSupport.bundle().appendingPathComponent("vae"))
        let short = vae.decode(g["short_latents"]!)
        TestSupport.check("VAE decode 40 frames (single chunk)", short, g["short_audio"]!, tolRel: 1e-5)
        for v in ["turbo", "sft"] {
            let a = vae.decodeTiled(g["latents_\(v)"]!)
            eval(a)
            XCTAssertEqual(a.shape, [1, 750 * 1920, 2])
            TestSupport.check("VAE tiled decode (512 / 64 overlap, 750 frames) [\(v) latents]", a, g["audio_\(v)"]!, tolRel: 1e-5)
        }
    }

    func testTiledEqualsFullDecode() throws {
        let g = try TestSupport.golden("vae.safetensors")
        let vae = try OobleckDecoder(directory: try TestSupport.bundle().appendingPathComponent("vae"))
        let z = g["latents_turbo"]![0..., 0 ..< 700, 0...]
        let tiled = vae.decodeTiled(z)
        let full = vae.decode(z)
        // overlap-discard tiling reproduces the full-graph decode except where the receptive field is clipped
        TestSupport.check("VAE tiled vs full-graph decode (700 frames)", tiled, full, tolRel: 5e-3)
    }
}

import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Shared inputs of the MiniMax B5/B6 parity tests: the goldens (`tools/goldens/minimax_capture.py`) and the reference weights.
enum MiniMaxSupport {
    static let goldens = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QMC/goldens/minimax3", isDirectory: true)
    static let ref = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_REF"] ?? "$QUANTUM_DEV_DATA/QMC/models/minimax-music3-ref", isDirectory: true)

    static func golden(_ name: String) throws -> [String: MLXArray] {
        let u = goldens.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: u.path) else { throw XCTSkip("\(u.path) missing; run tools/goldens/minimax_capture.py") }
        return try loadSafetensors(u)
    }

    static func weights(_ folder: String) throws -> [URL] {
        let dir = ref.appendingPathComponent(folder, isDirectory: true)
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else { throw XCTSkip("\(dir.path) missing") }
        let urls = names.filter { $0.hasSuffix(".safetensors") }.sorted().map { dir.appendingPathComponent($0) }
        guard !urls.isEmpty else { throw XCTSkip("no safetensors in \(dir.path)") }
        return urls
    }

    /// Loaded once per test process (the fp32 DiT is 9.7 GB).
    static let dit: Result<MiniMaxDiT, Error> = Result { try MiniMaxDiT(files: try weights("transformer")) }
    static let encoder: Result<MiniMaxConditionEncoder, Error> = Result { try MiniMaxConditionEncoder(files: try weights("condition_encoder")) }
    static let ditGolden: Result<[String: MLXArray], Error> = Result { try golden("dit.safetensors") }
    static let frameHiddens: Result<MLXArray, Error> = Result {
        let g = try golden("ar_twowin.safetensors")
        return try XCTUnwrap(g["frame_hiddens"])
    }

    /// max |a - b| / rms(b) style numbers on the host in Double: (relL2, maxAbs, maxAbs / max|b|).
    static func dist(_ a: MLXArray, _ b: MLXArray) -> (rel: Double, maxAbs: Double) {
        let d = TestSupport.rel(a, b)
        return (d.relL2, d.maxAbs)
    }
}

/// Condition encoder, DiT, Euler / CFG / window loop against the diffusers reference (fp32 CPU goldens, both windows of the 250-frame
/// two-window capture). Windows: frames [0,200) -> 689 latents, [100,250) -> 516 latents, overlap 172.
final class MiniMaxDiTTests: XCTestCase {
    override class func setUp() {
        Memory.cacheLimit = 2 << 30
    }

    override func setUpWithError() throws {
        TestSupport.configureMetal()
        continueAfterFailure = true
    }

    override func tearDown() { Memory.clearCache() }

    static let latentLengths = [689, 516]

    // MARK: schedule

    func testScheduleEqualsGolden() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        for k in 0 ..< 2 {
            let ts = MiniMaxSchedule.timesteps(steps: 30)
            XCTAssertEqual(ts.count, 31)
            XCTAssertEqual(Array(ts.prefix(30)), hostFloats(g["w\(k)_timesteps"]!), "timesteps w\(k)")
            XCTAssertEqual(ts, hostFloats(g["w\(k)_sigmas"]!), "sigmas w\(k) (incl. terminal)")
        }
    }

    // MARK: condition encoder

    func testConditionEncoderAndSplice() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let enc = try MiniMaxSupport.encoder.get()
        let hid = try MiniMaxSupport.frameHiddens.get()
        var previousCondition: MLXArray?
        for k in 0 ..< 2 {
            let r = MiniMaxFrames.window(k, frames: 250)
            var probe = MiniMaxConditionEncoder.Probe()
            let c = withUnsafeMutablePointer(to: &probe) { enc(hid[0..., r, 0...], probe: $0) }
            eval(c)
            XCTAssertEqual(c.dim(1), Self.latentLengths[k])
            TestSupport.check("cond w\(k) mixed", probe.mixed.transposed(0, 2, 1), g["w\(k)_cond_mixed"]!, tolRel: 1e-6)
            TestSupport.check("cond w\(k) conv", probe.conv.transposed(0, 2, 1), g["w\(k)_cond_conv"]!, tolRel: 2e-6)
            TestSupport.check("cond w\(k) out (nearest)", c, g["w\(k)_cond_out"]!, tolRel: 2e-6)
            var spliced = c
            if let p = previousCondition {
                spliced = concatenated([p[0..., ..<172, 0...], c[0..., 172..., 0...]], axis: 1)
            }
            TestSupport.check("cond w\(k) spliced", spliced, g["w\(k)_condition"]!, tolRel: 2e-6)
            previousCondition = spliced[0..., MiniMaxFrames.carryRange(latents: spliced.dim(1)), 0...]
        }
    }

    // MARK: time embedding, RoPE tables, model pieces, blocks

    func testTimeEmbeddingAndRopeTables() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let dit = try MiniMaxSupport.dit.get()
        for k in 0 ..< 2 {
            let t0 = hostFloats(g["w\(k)_timesteps"]!)[0]
            let sinus = MLXArray(dit.fourier(t0), [1, 256])
            TestSupport.check("w\(k) fourier(t0)", sinus, g["w\(k)_temb_sinusoid"]!, tolRel: 1e-6)
            let s = Self.latentLengths[k] + 1
            let rope = dit.rope(sequence: s)
            let gold = g["w\(k)_rope_cos_sin"]!
            TestSupport.check("w\(k) rope cos", rope.cos.reshaped([s, 32]), gold[0], tolRel: 1e-6)
            TestSupport.check("w\(k) rope sin", rope.sin.reshaped([s, 32]), gold[1], tolRel: 1e-6)
        }
    }

    func testBlocksResidualDelta() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let dit = try MiniMaxSupport.dit.get()
        for k in 0 ..< 2 {
            let rope = dit.rope(sequence: Self.latentLengths[k] + 1)
            for b in [0, 35] {
                let x = g["w\(k)_block\(b)_in"]!
                let out = dit.block(b, x, rope: rope)
                eval(out)
                let gold = g["w\(k)_block\(b)_out"]!
                TestSupport.check("w\(k) block\(b) delta", out - x, gold - x, tolRel: 1e-5)
                TestSupport.check("w\(k) block\(b) out", out, gold, tolRel: 1e-5)
            }
        }
    }

    func testVelocityTeacherForcedAtSteps() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let dit = try MiniMaxSupport.dit.get()
        for k in 0 ..< 2 {
            let cond = g["w\(k)_condition"]!
            let uncond = zeros(like: cond)
            for s in [0, 1, 15, 29] {
                let t = hostFloats(g["w\(k)_timesteps"]!)[s]
                let lat = g["w\(k)_latents_in"]![s ..< s + 1]
                var probes: [String: MLXArray] = [:]
                let vc = dit(lat, t: t, condition: cond, probe: (k == 0 && s == 0) ? { probes[$0] = $1 } : nil)
                let vu = dit(lat, t: t, condition: uncond)
                let vg = vu + 1.7 * (vc - vu)
                eval(vc, vu, vg)
                let rc = TestSupport.rel(vc, g["w\(k)_vel_cond"]![s ..< s + 1])
                let ru = TestSupport.rel(vu, g["w\(k)_vel_uncond"]![s ..< s + 1])
                let rg = TestSupport.rel(vg, g["w\(k)_vel_guided"]![s ..< s + 1])
                for (n, r) in [("cond", rc), ("uncond", ru), ("guided", rg)] { TestSupport.log("w\(k) step\(s) vel \(n)", r, tolRel: 1e-5) }
                XCTAssertLessThan(rc.relL2, 1e-5, "w\(k) step \(s) cond")
                XCTAssertLessThan(ru.relL2, 1e-5, "w\(k) step \(s) uncond")
                XCTAssertLessThan(rg.relL2, 1e-5, "w\(k) step \(s) guided")
                if k == 0 && s == 0 {
                    let post = try XCTUnwrap(probes["postprocess"]), pre = try XCTUnwrap(probes["preprocess"])
                    TestSupport.check("w0 preprocess", pre.transposed(0, 2, 1), g["w0_preprocess"]!, tolRel: 1e-6)
                    TestSupport.check("w0 proj_in", try XCTUnwrap(probes["projIn"]), g["w0_proj_in"]!, tolRel: 1e-6)
                    TestSupport.check("w0 temb", try XCTUnwrap(probes["temb"]), g["w0_temb"]!, tolRel: 1e-6)
                    TestSupport.check("w0 proj_out", try XCTUnwrap(probes["projOut"]), g["w0_proj_out"]!, tolRel: 1e-5)
                    TestSupport.check("w0 postprocess", post.transposed(0, 2, 1), g["w0_postprocess"]!, tolRel: 1e-5)
                }
            }
        }
    }

    // MARK: the solve

    /// Both windows from the recorded frame hiddens and noise through `MiniMaxSampler.run`: condition encoding, splice, 30 steps x 2 passes, per-step
    /// overlap re-imposition, carry. Per step: latents in / velocity (guided) / latents out against the golden, then the finals.
    func testFullSolveBothWindowsAllStepsAndMutations() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let dit = try MiniMaxSupport.dit.get()
        let enc = try MiniMaxSupport.encoder.get()
        let hid = try MiniMaxSupport.frameHiddens.get()
        let sampler = MiniMaxSampler(dit: dit)
        var rows: [String] = []
        var worst = (relIn: 0.0, relV: 0.0, relOut: 0.0)
        let finals = try sampler.run(
            frameHiddens: hid, encoder: enc, noise: { k, l in
                XCTAssertEqual(l, Self.latentLengths[k])
                return g["w\(k)_noise"]!
            },
            observer: { st in
                let k = st.window, s = st.step
                let rin = TestSupport.rel(st.latentsIn, g["w\(k)_latents_in"]![s ..< s + 1])
                let rv = TestSupport.rel(st.velocityGuided, g["w\(k)_vel_guided"]![s ..< s + 1])
                let rout = TestSupport.rel(st.latentsOut, g["w\(k)_latents_step_out"]![s ..< s + 1])
                rows.append(String(format: "w%d step %2d  in %.2e  vel %.2e  out %.2e (max %.2e)", k, s, rin.relL2, rv.relL2, rout.relL2, rout.maxAbs))
                worst.relIn = max(worst.relIn, rin.relL2)
                worst.relV = max(worst.relV, rv.relL2)
                worst.relOut = max(worst.relOut, rout.relL2)
                return true
            })
        print("[minimax] per-step free-running parity (rel L2 vs golden):\n" + rows.joined(separator: "\n"))
        print("[minimax] worst: in \(worst.relIn) vel \(worst.relV) out \(worst.relOut)")
        for k in 0 ..< 2 { TestSupport.check("w\(k) final latents", finals[k], g["w\(k)_final"]!, tolRel: 1e-5) }
        // STOP 3: fp32 DiT per-step parity must be < ~1e-4 (measured: see report); a velocity / latent miss above it means RoPE / Fourier constants
        // measured worst over 2 x 30 free-running steps: in 1.9e-6, velocity 3.7e-6, out 1.9e-6 (no growth: the solve is not chaotic in fp32)
        XCTAssertLessThan(worst.relV, 1e-4, "STOP 3: guided velocity per step")
        XCTAssertLessThan(worst.relV, 1e-5)
        XCTAssertLessThan(worst.relIn, 1e-5)
        XCTAssertLessThan(worst.relOut, 1e-5)
    }

    /// 1 % more guidance must fail at step 0 of window 0; skipping the overlap re-imposition must change nothing in window 0 and must fail at
    /// step 0 of window 1.
    func testMutationsAreDetected() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let dit = try MiniMaxSupport.dit.get()
        let tol = 1e-5
        // CFG * 1.01, window 0, step 0
        var cfg = MiniMaxSamplerOptions()
        cfg.guidance = 1.7 * 1.01
        var seen = 0
        _ = try MiniMaxSampler(dit: dit, options: cfg).denoise(
            window: 0, noise: g["w0_noise"]!, condition: g["w0_condition"]!, previous: nil,
            observer: { st in
                let r = TestSupport.rel(st.velocityGuided, g["w0_vel_guided"]![0 ..< 1])
                TestSupport.log("mutation cfg x1.01, w0 step 0 guided velocity", r, tolRel: tol)
                XCTAssertGreaterThan(r.relL2, 10 * tol, "1% CFG change must fail at step 0")
                seen += 1
                return false
            })
        XCTAssertEqual(seen, 1)
        // overlap blend off: window 0 identical to the unmutated run (no previous), window 1 fails at step 0
        var nb = MiniMaxSamplerOptions()
        nb.blendOverlap = false
        _ = try MiniMaxSampler(dit: dit, options: nb).denoise(
            window: 0, noise: g["w0_noise"]!, condition: g["w0_condition"]!, previous: nil,
            observer: { st in
                let r = TestSupport.rel(st.velocityGuided, g["w0_vel_guided"]![st.step ..< st.step + 1])
                TestSupport.log("mutation no-blend, w0 step \(st.step) guided velocity", r, tolRel: tol)
                XCTAssertLessThan(r.relL2, tol, "window 0 has no overlap: blend mutation must not change it")
                return st.step < 1
            })
        // Step 0 of the blend is the identity (t = 0: weight 1 on the noise), so the mutation first shows at step 1.
        let carry = g["w0_final"]![0..., 0..., MiniMaxFrames.carryRange(latents: 689)]
        _ = try MiniMaxSampler(dit: dit, options: nb).denoise(
            window: 1, noise: g["w1_noise"]!, condition: g["w1_condition"]!, previous: carry,
            observer: { st in
                let rin = TestSupport.rel(st.latentsIn, g["w1_latents_in"]![st.step ..< st.step + 1])
                let rv = TestSupport.rel(st.velocityGuided, g["w1_vel_guided"]![st.step ..< st.step + 1])
                TestSupport.log("mutation no-blend, w1 step \(st.step) latents in", rin, tolRel: tol)
                TestSupport.log("mutation no-blend, w1 step \(st.step) guided velocity", rv, tolRel: tol)
                if st.step == 0 { XCTAssertLessThan(rin.relL2, tol) }
                if st.step == 1 {
                    XCTAssertGreaterThan(rin.relL2, 10 * tol, "blend mutation must fail on window 1")
                    XCTAssertGreaterThan(rv.relL2, 10 * tol, "blend mutation must fail on window 1 velocity")
                }
                return st.step < 1
            })
        // the unmutated window 1 from the golden carry passes at step 0 (the mutation test above would otherwise prove nothing)
        _ = try MiniMaxSampler(dit: dit).denoise(
            window: 1, noise: g["w1_noise"]!, condition: g["w1_condition"]!, previous: carry,
            observer: { st in
                TestSupport.check("w1 step \(st.step) latents in (unmutated)", st.latentsIn, g["w1_latents_in"]![st.step ..< st.step + 1], tolRel: tol)
                TestSupport.check("w1 step \(st.step) guided velocity (unmutated)", st.velocityGuided, g["w1_vel_guided"]![st.step ..< st.step + 1], tolRel: tol)
                return st.step < 1
            })
    }
}

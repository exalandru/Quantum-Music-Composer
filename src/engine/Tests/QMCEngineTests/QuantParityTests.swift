import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Quantized weights (MLX affine, group 64, 8 and 6 bits, written by `QMCConverter`) against the references of P1:
/// the DiT against the bf16-weight fp32-compute DiT, the planner against the torch fp32 logits, the condition side
/// against the fp32 goldens. Every line is written to the parity log as `QPARITY ...`; the bounds are in `QuantBounds` and
/// derive from the measured numbers (rule in PORT-NOTES.md, "Quantized weights").
enum QuantBounds {
    /// bound = 1.5 x the relL2 measured for that variant and bit width, rounded up to two significant digits (the factor the P1
    /// tests use for the bf16 yardsticks). Measured: velocity / solve relL2 vs the bf16-weight fp32-compute DiT.
    ///   turbo 8: 0.0894 / 0.0634   turbo 6: 0.2150 / 0.3244   sft 8: 0.0165 / 0.0896   sft 6: 0.0496 / 0.1261
    static let dit: [String: (velocity: Double, solve: Double)] = [
        "turbo8": (0.14, 0.096), "turbo6": (0.33, 0.49), "sft8": (0.025, 0.14), "sft6": (0.075, 0.19),
    ]
    /// planner logits, worst relL2 over the 5 teacher-forced blocks (bf16 compute, vs torch fp32): measured 3.898e-2 (8), 1.175e-1 (6);
    /// the unquantized bf16 network measures 2.16e-2.
    static let planner: [Int: Double] = [8: 0.059, 6: 0.18]
    /// argmax agreement on the three peaked blocks (phase-1 head and generation rows, phase-2 head: 192 rows) where the unquantized
    /// bf16 network agrees on 191: measured 186 (8) and 179 (6); the bound allows 6 rows less / 7 rows less. The phase-2 code
    /// blocks are near-ties over 64000 codes (the unquantized bf16 network itself agrees on 28/64 and 13/64): reported, not asserted.
    static let plannerArgmax: [Int: Int] = [8: 180, 6: 172]
    /// Condition side vs the fp32 goldens: packed `encoder_hidden_states` measured 7.70e-3 (8) / 2.34e-2 (6); detokenizer hints from
    /// 150 codes 3.28e-3 / 9.20e-3.
    static let condition: [Int: Double] = [8: 0.012, 6: 0.036]
    static let hints: [Int: Double] = [8: 0.005, 6: 0.014]
    /// The text encoder is stored unquantized: the converted copy must match the raw one (fp32 compute, same bf16 weights).
    static let textEncoder = 2e-5
}

final class QuantParityTests: XCTestCase {
    override func setUp() { TestSupport.configureMetal() }

    static func logQ(_ line: String) {
        print("QPARITY " + line)
        if let p = TestSupport.env["QMC_QPARITY_LOG"], let h = FileHandle(forWritingAtPath: p) ?? { FileManager.default.createFile(atPath: p, contents: nil); return FileHandle(forWritingAtPath: p) }() {
            h.seekToEndOfFile()
            h.write((line + "\n").data(using: .utf8)!)
            try? h.close()
        }
    }

    func testDiTTurbo() throws { try runDiT("turbo") }
    func testDiTSFT() throws { try runDiT("sft") }

    /// One velocity (cond, T=750, golden inputs) and the full golden solve (noise from the golden, 8 / 32 steps with CFG+APG for
    /// SFT), reference = the raw checkpoint at bf16 weights and fp32 compute.
    private func runDiT(_ v: String) throws {
        let enc = try TestSupport.golden("enc-\(v).safetensors")
        let dg = try TestSupport.golden("dit-\(v).safetensors")
        let sg = try TestSupport.golden("solve-\(v).safetensors")
        let ehs = enc["encoder_hidden_states"]!, ctx = enc["context_silence"]!
        let x = dg["x"]!, t = dg["t"]!
        let cfg: SolveConfig = v == "turbo" ? .turbo : .sft
        let noise = sg["noise"]!

        func run(_ dit: ACEDiT) throws -> (v: MLXArray, final: MLXArray) {
            let vel = dit(x, t: t, ctx: ctx, cond: dit.prepare(encoder: ehs))
            let fin = try FlowSampler.solve(dit: dit, encoder: ehs, nullCondition: enc["null_condition_emb"]!, ctx: ctx, noise: noise, config: cfg)
            eval(vel, fin)
            return (vel, fin)
        }
        var ref: (v: MLXArray, final: MLXArray)
        do {
            let dit = try ACEDiT.load(directory: try TestSupport.variant(v), precision: .fp32)
            ref = try run(dit)
        }
        MLX.Memory.clearCache()
        var prev = (0.0, 0.0)
        for bits in [8, 6] {
            let dir = try TestSupport.converted(v, bits: bits, part: .dit)
            let dit = try ACEDiT.load(directory: dir, precision: .fp32)
            let got = try run(dit)
            let rv = TestSupport.rel(got.v, ref.v), rf = TestSupport.rel(got.final, ref.final)
            // quantized weights occupy a fraction of the bf16 ones
            Self.logQ(String(format: "DiT %@ %d-bit velocity relL2=%.4e maxAbs=%.3e | solve(%d steps) final latents relL2=%.4e maxAbs=%.3e", v, bits, rv.relL2, rv.maxAbs, cfg.steps, rf.relL2, rf.maxAbs))
            let (bv, bs) = QuantBounds.dit["\(v)\(bits)"]!
            XCTAssertLessThanOrEqual(rv.relL2, bv, "[\(v)] \(bits)-bit velocity")
            XCTAssertLessThanOrEqual(rf.relL2, bs, "[\(v)] \(bits)-bit solve")
            if bits == 6 {
                // fewer bits must cost accuracy: the test would otherwise pass for a loader that ignored the bit width
                XCTAssertGreaterThan(rv.relL2, prev.0, "[\(v)] 6-bit velocity should be further from the reference than 8-bit")
                XCTAssertGreaterThan(rf.relL2, prev.1 * 0.5)
            }
            prev = (rv.relL2, rf.relL2)
            MLX.Memory.clearCache()
        }
    }

    /// Text encoder, condition encoder (packed `encoder_hidden_states`) and detokenizer hints from the converted shared part.
    func testConditionSide() throws {
        let gold = try TestSupport.golden("enc-turbo.safetensors")
        let text = try TestSupport.golden("text.safetensors")
        let tokens = try TestSupport.golden("tokens.safetensors")
        let silence = try TestSupport.silenceLatent(try TestSupport.variant("turbo"))
        for bits in [8, 6] {
            let shared = try TestSupport.converted("turbo", bits: bits, part: .shared)
            let dit = try TestSupport.converted("turbo", bits: bits, part: .dit)
            let te = try Qwen3TextEncoder(directory: shared.appendingPathComponent("text_encoder"))
            let hidden = te.hiddenStates(tokens["text_ids"]!)
            let rt = TestSupport.rel(hidden, text["text_hidden"]!)
            let cfg = try ACEConfig.load(dit.appendingPathComponent("config.json"))
            let files = try QMCModelManifest.read(from: shared).files.map(\.name).filter { $0.hasPrefix("condition/") }.map { shared.appendingPathComponent($0) }
            let w = try Weights(files: files)
            let ce = try ConditionEncoder(w, cfg: cfg)
            let packed = ce(textHidden: text["text_hidden"]!, lyricEmbeds: text["lyric_embeds"]!, refer: silence[0..., 0 ..< 750, 0...])
            let rp = TestSupport.rel(packed, gold["encoder_hidden_states"]!)
            let det = try Detokenizer(w, cfg: cfg)
            let codes = hostFloats(gold["codes"]!).map { Int32($0) }
            let hints = det(codes: codes)[0..., 0 ..< 750, 0...]
            let rh = TestSupport.rel(hints, gold["lm_hints"]!)
            Self.logQ(String(format: "condition %d-bit: Qwen3 text last_hidden_state (stored exact) relL2=%.4e | packed encoder_hidden_states relL2=%.4e | detokenizer hints (150 codes) relL2=%.4e", bits, rt.relL2, rp.relL2, rh.relL2))
            XCTAssertLessThanOrEqual(rt.relL2, QuantBounds.textEncoder, "the text encoder is not quantized")
            XCTAssertLessThanOrEqual(rp.relL2, QuantBounds.condition[bits]!, "\(bits)-bit condition encoders")
            XCTAssertLessThanOrEqual(rh.relL2, QuantBounds.hints[bits]!, "\(bits)-bit detokenizer hints")
            MLX.Memory.clearCache()
        }
    }

    /// Teacher-forced planner logits (5 blocks x 64 positions x 217204), bf16 compute as shipped, vs the torch fp32 reference.
    func testPlannerLogits() throws {
        let g = try TestSupport.golden("planner-logits.safetensors")
        // unquantized bf16 yardstick (same network, same compute dtype)
        var bf16Distance: [String: Double] = [:]
        for k in ["p1_head", "p1_gen", "p2c_head", "p2c_gen", "p2u_gen"] { bf16Distance[k] = TestSupport.rel(g["\(k)_bf16"]!, g["\(k)_f32"]!).relL2 }
        Self.logQ("planner unquantized bf16 vs fp32 (mlx-lm, golden): " + bf16Distance.sorted { $0.key < $1.key }.map { "\($0.key)=\(String(format: "%.3e", $0.value))" }.joined(separator: " "))
        for bits in [8, 6] {
            let shared = try TestSupport.converted("turbo", bits: bits, part: .shared)
            let net = try PlannerModel(directory: shared.appendingPathComponent("planner"), precision: .bf16)
            var worst = 0.0, agree = 0, rows = 0, peakedAgree = 0
            var parts: [String] = []
            for (name, head) in [("p1", true), ("p2c", true), ("p2u", false)] {
                let ids = g["\(name)_ids"]!.reshaped(1, -1)
                let plen = PlannerFixtures.ints(g["\(name)_plen"]!)[0]
                let logits = net.logits(ids)[0]
                eval(logits)
                let blocks: [(String, MLXArray)] = (head ? [("head", logits[0 ..< 64])] : []) + [("gen", logits[(plen - 1) ..< (plen + 63)])]
                for (part, got) in blocks {
                    let ref = g["\(name)_\(part)_f32"]!
                    let r = TestSupport.rel(got, ref)
                    let a = zip(PlannerFixtures.ints(MLX.argMax(got, axis: -1)), PlannerFixtures.ints(MLX.argMax(ref, axis: -1))).filter { $0 == $1 }.count
                    worst = max(worst, r.relL2)
                    agree += a
                    if part == "head" || name == "p1" { peakedAgree += a }
                    rows += 64
                    parts.append(String(format: "%@_%@ relL2=%.3e argmax=%d/64", name, part, r.relL2, a))
                }
            }
            Self.logQ("planner \(bits)-bit: " + parts.joined(separator: " | ") + String(format: " | worst relL2=%.3e argmax %d/%d", worst, agree, rows))
            Self.logQ("planner \(bits)-bit: argmax agreement on the peaked blocks \(peakedAgree)/192")
            XCTAssertLessThanOrEqual(worst, QuantBounds.planner[bits]!, "\(bits)-bit planner logits")
            XCTAssertGreaterThanOrEqual(peakedAgree, QuantBounds.plannerArgmax[bits]!, "\(bits)-bit planner argmax agreement (peaked blocks)")
            MLX.Memory.clearCache()
        }
    }
}

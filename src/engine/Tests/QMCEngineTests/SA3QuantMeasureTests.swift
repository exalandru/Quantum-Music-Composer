import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// P6a measurements behind the quantization rules (`SA3QuantRules`): every candidate module quantized in memory at 8 and 6 bits
/// from the raw checkpoint, run through the same loaders the converted directories use, and compared with the fp32 goldens.
/// Gated (`QMC_SA3_MEASURE=1`): the results are the table in PORT-NOTES.md.
final class SA3QuantMeasureTests: XCTestCase {
    override func setUpWithError() throws {
        TestSupport.configureMetal()
        guard TestSupport.env["QMC_SA3_MEASURE"] == "1" else { throw XCTSkip("measurement run: set QMC_SA3_MEASURE=1") }
    }

    /// `tensors` with every selected Linear weight replaced by (packed, scales, biases) at `bits`.
    static func quantize(_ w: Weights, bits: Int, select: (String, [Int]) -> Bool) -> Weights {
        var t = w.tensors
        for (k, v) in w.tensors where select(k, v.shape) {
            let (wq, sc, bi) = quantized(v.asType(.bfloat16), groupSize: QuantRules.groupSize, bits: bits)
            let base = String(k.dropLast(".weight".count))
            t[k] = wq
            t[base + ".scales"] = sc.asType(.bfloat16)
            t[base + ".biases"] = bi!.asType(.bfloat16)
        }
        eval(Array(t.values))
        return Weights(t)
    }

    func testDiTCandidates() throws {
        let layout = try SA3Support.rawLayout()
        let raw = try Weights(files: layout.ditFiles, drop: { !$0.hasPrefix("model.model.") })
        for name in ["a"] {
            let g = try SA3Support.golden("\(name).safetensors")
            let info = try SA3Support.caseInfo(name)
            // bf16 weights, fp32 compute: what rounding the big Linears alone does
            for (label, w) in [
                ("bf16 weights", Self.quantize(raw, bits: 8, select: { _, _ in false })),
                ("8 bit", Self.quantize(raw, bits: 8, select: SA3QuantRules.dit)),
                ("6 bit", Self.quantize(raw, bits: 6, select: SA3QuantRules.dit)),
                ("4 bit", Self.quantize(raw, bits: 4, select: SA3QuantRules.dit)),
            ] {
                let dit = try SA3DiT(w, weightDType: label == "bf16 weights" ? .bfloat16 : .bfloat16, precision: .fp32)
                let cond = SA3Support.ditCondition(dit, g)
                let v0 = dit.velocity(g["dit.step0.x"]!, t: 1, condition: cond, valid: info.valid)
                let v3 = dit.velocity(g["dit.step3.x"]!, t: hostFloats(g["dit.step3.t"]!)[0], condition: cond, valid: info.valid)
                let x = try SA3Sampler.pingPong(
                    dit: dit, condition: cond, noise: g["noise.init"]!, sigmas: SA3Sampler.sigmas(steps: info.steps), valid: info.valid, noise: { g["noise.step\($0)"]! })
                let r0 = TestSupport.rel(v0, g["dit.step0.out"]!), r3 = TestSupport.rel(v3, g["dit.step3.out"]!), rs = TestSupport.rel(x, g["latents"]!)
                print(String(format: "MEASURE dit[%@] %@: velocity step0 %.3e step3 %.3e solve %.3e", name, label, r0.relL2, r3.relL2, rs.relL2))
            }
        }
    }

    func testTextEncoderCandidates() throws {
        let t5 = try SA3Support.golden("t5.safetensors"), t32 = try SA3Support.golden("t5_fp32.safetensors")
        let layout = try SA3Support.rawLayout()
        let raw = try Weights(files: layout.textFiles, drop: { !$0.hasPrefix(SA3TextEncoder.prefix) })
        let ids = t5["t5.ids"]![0 ..< 1], mask = t5["t5.mask"]![0 ..< 1]
        let n = Int(hostFloats(mask.asType(.float32)).reduce(0, +))
        let ref = t32["t5.hidden_fp32"]![0 ..< 1]
        for (label, bits) in [("bf16", 0), ("8 bit", 8), ("6 bit", 6), ("4 bit", 4)] {
            let w = bits == 0 ? raw : Self.quantize(raw, bits: bits, select: SA3QuantRules.text)
            let enc = try SA3TextEncoder(w, dtype: .bfloat16)
            let out = enc(ids: ids, mask: mask, dtype: .float32)
            let r = TestSupport.rel(out[0..., ..<n, 0...], ref[0..., ..<n, 0...])
            print(String(format: "MEASURE t5gemma %@: relL2 vs torch fp32 %.3e (torch bf16 = 1.902e-02)", label, r.relL2))
        }
    }

    func testDecoderCandidates() throws {
        let layout = try SA3Support.rawLayout()
        let raw = try Weights(files: layout.decoderFiles, drop: { !($0.hasPrefix(SAMEDecoder.prefix) || $0 == "pretransform.model.bottleneck.running_std") })
        let g = try SA3Support.golden("a.safetensors")
        for (label, bits) in [("fp32", 0), ("bf16", -1), ("8 bit", 8), ("6 bit", 6), ("4 bit", 4)] {
            let w = bits > 0 ? Self.quantize(raw, bits: bits, select: SA3QuantRules.decoderLinear) : raw
            let dec = try SAMEDecoder(w, weightDType: bits == -1 ? .bfloat16 : (bits > 0 ? .bfloat16 : .float32), precision: .fp32)
            let out = dec.decode(g["chunk0.in"]!, bottleneckNoise: g["noise.chunk0.bottleneck"]!, tokenNoise: g["noise.chunk0.tokens"]!)
            let r = TestSupport.rel(out, g["chunk0.out"]!)
            print(String(format: "MEASURE same-l %@: chunk 0 relL2 %.3e", label, r.relL2))
        }
    }
}

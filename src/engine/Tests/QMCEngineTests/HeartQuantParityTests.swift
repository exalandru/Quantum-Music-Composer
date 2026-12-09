import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Converted directories (the product path) against the fp32 goldens. Bounds are 1.5 x the measured relL2 of that bit width, rounded up to two
/// significant digits (PORT-NOTES "P7a"; measured by `HeartQuantMeasureTests`, QMC_HEART_MEASURE=1).
final class HeartQuantParityTests: XCTestCase {
    override func setUpWithError() throws { TestSupport.configureMetal() }

    /// bits -> (guided, c0 logits, cb1-7 logits, last hidden): measured 8 bit 2.450e-2 / 8.568e-3 / 1.017e-2 / 1.242e-2,
    /// 6 bit 3.975e-2 / 1.702e-2 / 2.323e-2 / 2.767e-2.
    static let bounds: [Int: (guided: Double, c0: Double, ci: Double, last: Double)] = [
        8: (3.7e-2, 1.3e-2, 1.6e-2, 1.9e-2),
        6: (6.0e-2, 2.6e-2, 3.5e-2, 4.2e-2),
    ]

    /// The product layout of converted fixtures: the store job form built from their directories, then `HeartWeightLayout.job`.
    static func layout(lm: URL, codec: URL) throws -> HeartWeightLayout {
        let bits = try QMCModelManifest.read(from: lm).bits
        return try HeartWeightLayout.job(JobFixtures.jobWeights(JobFixtures.heart(lm: lm, codec: codec, bits: bits)))
    }

    func measure(bits: Int) async throws -> [String: Double] {
        let g = try HeartSupport.golden("lm.safetensors")
        let (lm, codec) = try HeartSupport.fixture(bits: bits)
        let layout = try Self.layout(lm: lm, codec: codec)
        XCTAssertEqual(layout.bits, bits)
        let model = try HeartMuLaModel(files: layout.lmFiles, weightDType: .bfloat16, compute: .bfloat16)
        // the prompt through the tokenizer the converted directory carries
        let meta = try XCTUnwrap(HeartSupport.json("lm_meta.json") as? [String: Any])
        let prompt = try HeartTokenizer(files: layout.tokenizer).prompt(tags: meta["tags"] as! String, lyrics: meta["lyrics"] as! String)
        let (trace, _) = try HeartSupport.teacherForce(model, prompt: prompt, golden: g, frames: 24)
        let r = [
            "guided": TestSupport.rel(stacked(trace.guided, axis: 0), g["guided"]!).relL2,
            "c0": TestSupport.rel(stacked(trace.c0Raw, axis: 0), g["c0_raw"]!).relL2,
            "ci": TestSupport.rel(stacked(trace.ciRaw, axis: 0), g["ci_raw"]!).relL2,
            "last": TestSupport.rel(stacked(trace.lastH, axis: 0), g["last_h"]!).relL2,
        ]
        print("PARITY heart.lm.quant\(bits)\t" + r.sorted { $0.key < $1.key }.map { "\($0.key)=\(String(format: "%.3e", $0.value))" }.joined(separator: "\t"))
        return r
    }

    func testConvertedLMAgainstFP32GoldensAndSixBitIsFurtherThanEight() async throws {
        let r8 = try await measure(bits: 8), r6 = try await measure(bits: 6)
        for (bits, r) in [(8, r8), (6, r6)] {
            let b = Self.bounds[bits]!
            XCTAssertLessThanOrEqual(r["guided"]!, b.guided, "\(bits) bit guided logits")
            XCTAssertLessThanOrEqual(r["c0"]!, b.c0, "\(bits) bit codebook-0 logits")
            XCTAssertLessThanOrEqual(r["ci"]!, b.ci, "\(bits) bit codebook 1-7 logits")
            XCTAssertLessThanOrEqual(r["last"]!, b.last, "\(bits) bit last hidden")
        }
        // a loader that ignored the bit width, or a converter that wrote 6 bits as 8, would pass the bounds above
        for k in ["guided", "c0", "ci", "last"] { XCTAssertGreaterThan(r6[k]!, r8[k]!, "6 bit must sit further from the reference than 8 bit: \(k)") }
    }

    /// The converted codec is the raw one with the weight norms folded and the encoder dropped: same estimator, same SQ-Codec.
    func testConvertedCodecEqualsRawCodec() throws {
        let g = try HeartSupport.golden("codec.safetensors")
        let (lm, codecDir) = try HeartSupport.fixture(bits: 8)
        let layout = try Self.layout(lm: lm, codec: codecDir)
        let codec = try HeartCodec(files: layout.codecFiles, weightDType: .float32)
        let raw = try HeartSupport.codecModel()
        for s in [1, 6] {
            let a = codec.estimator(g["w1.est\(s).in"]!, t: g["w1.est\(s).t"]![0].item(Float.self))
            let b = raw.estimator(g["w1.est\(s).in"]!, t: g["w1.est\(s).t"]![0].item(Float.self))
            XCTAssertEqual(TestSupport.rel(a, b).maxAbs, 0, "estimator step \(s)")
        }
        let x = g["sq0.in"]!.transposed(0, 2, 1)
        XCTAssertEqual(TestSupport.rel(codec.sq.decode(x), raw.sq.decode(x)).maxAbs, 0, "SQ decoder")
        XCTAssertEqual(TestSupport.rel(codec.rvq(g["rvq.codes"]!.reshaped([1, 8, 60])), g["rvq.out"]!).relL2 < 1e-6, true)
    }

    /// P7c. The converted codec is stored fp32 and must be *loaded* fp32 whatever the LM's bits: a layout rule that derived the codec dtype from
    /// the LM precision (the pre-0.6.1 `bits > 0 ? .bfloat16`) rounded every estimator weight to bf16 and passed every other test, because they
    /// all asked for `.float32` explicitly. This one takes the dtype from the product path (`HeartWeightLayout.job`) and asserts the
    /// loaded weights and the decode: latents within the fp32 bound of P7a (2e-5) and at most 2 grid flips (bf16 storage: 3,000+ flips).
    func testConvertedCodecIsLoadedAtItsStoredFP32AndDecodesLikeTheRawSnapshot() throws {
        let g = try HeartSupport.golden("codec.safetensors")
        for bits in [8, 6] {
            let (lm, codecDir) = try HeartSupport.fixture(bits: bits)
            let layout = try Self.layout(lm: lm, codec: codecDir)
            XCTAssertEqual(layout.bits, bits)
            XCTAssertEqual(layout.codecWeightDType, .float32, "\(bits)-bit LM")
            let codec = try HeartCodec(files: layout.codecFiles, weightDType: layout.codecWeightDType)
            XCTAssertEqual(codec.estimator.blocks[0].q.weight.dtype, .float32, "estimator attention weight, \(bits)-bit LM")
            XCTAssertEqual(codec.estimator.blocks2[0].down.weight.dtype, .float32)
            XCTAssertEqual(codec.estimator.projIn.lin.weight.dtype, .float32)
            XCTAssertEqual(codec.condEmb.weight.dtype, .float32)
            var mine: [MLXArray] = []
            let audio = try codec.detokenize(codes: g["codes"]!, noise: { w in g["w\(w).noise"]! }, latentsOut: { _, l in mine.append(l) })
            var flips = 0
            for w in 0 ... 1 {
                TestSupport.check("heart.converted_codec.latents_w\(w)_\(bits)", mine[w], g["w\(w).latents"]!, tolRel: 2e-5)
                flips += (round(9 * mine[w]) .!= round(9 * g["w\(w).latents"]!)).asType(.int32).sum().item(Int.self)
            }
            XCTAssertLessThanOrEqual(flips, 2, "grid flips of the converted codec against the reference latents")
            TestSupport.check("heart.converted_codec.full_decode_\(bits)", audio, g["audio"]!, tolRel: 1e-3)
        }
    }

    /// One codec pairs with any LM precision; a codec of the old format (stamped with an LM's bits) is refused.
    func testOneCodecPairsWithEveryLMAndAnOldCodecManifestIsRefused() throws {
        let (lm8, codec) = try HeartSupport.fixture(bits: 8)
        let (lm6, _) = try HeartSupport.fixture(bits: 6)
        XCTAssertEqual(try Self.layout(lm: lm6, codec: codec).bits, 6)
        XCTAssertEqual(try Self.layout(lm: lm8, codec: codec).bits, 8)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-heart-oldcodec-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        var m = try QMCModelManifest.read(from: codec)
        m.bits = 8
        m.estimatorDType = nil
        try m.write(to: scratch)
        XCTAssertThrowsError(try Self.layout(lm: lm8, codec: scratch)) { e in
            guard case QMCError.weights(let msg) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(msg.contains("estimatorDType"), msg)
        }
    }
}

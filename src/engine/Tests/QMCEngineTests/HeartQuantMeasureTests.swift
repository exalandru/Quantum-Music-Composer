import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Opt-in (`QMC_HEART_MEASURE=1`): the measurements behind the convert rules of PORT-NOTES "P7a". Every candidate is converted into a scratch
/// directory (`QMC_HEART_SCRATCH`, default $QUANTUM_DEV_DATA/QMC/converted/scratch), measured against the fp32 goldens and deleted.
final class HeartQuantMeasureTests: XCTestCase {
    override func setUpWithError() throws {
        TestSupport.configureMetal()
        guard TestSupport.env["QMC_HEART_MEASURE"] == "1" else { throw XCTSkip("set QMC_HEART_MEASURE=1 to run the convert-rule measurements") }
    }

    static var scratch: URL {
        URL(fileURLWithPath: TestSupport.env["QMC_HEART_SCRATCH"] ?? "$QUANTUM_DEV_DATA/QMC/converted/scratch", isDirectory: true)
    }

    static func log(_ line: String) {
        print("MEASURE " + line)
        let path = TestSupport.repoRoot.appendingPathComponent("build/agents/p7a/measure.tsv").path
        if let h = FileHandle(forWritingAtPath: path) ?? { FileManager.default.createFile(atPath: path, contents: nil); return FileHandle(forWritingAtPath: path) }() {
            h.seekToEndOfFile()
            h.write((line + "\n").data(using: .utf8)!)
            try? h.close()
        }
    }

    func convertPart(_ part: HeartPart, bits: Int, rules: HeartRules, name: String) throws -> (URL, ConvertResult) {
        let out = Self.scratch.appendingPathComponent(name)
        try? FileManager.default.removeItem(at: out)
        try FileManager.default.createDirectory(at: Self.scratch, withIntermediateDirectories: true)
        var r = HeartConvertRequest(
            mula: try HeartSupport.mulaSnapshot(), codec: try HeartSupport.codecSnapshot(), gen: try HeartSupport.genSnapshot(), bits: bits, out: out, part: part)
        r.rules = rules
        let res = try HeartConverter.convert(r)
        return (out, res)
    }

    func testLMRules() async throws {
        let g = try HeartSupport.golden("lm.safetensors"), b = try HeartSupport.golden("lm_bf16.safetensors")
        let (prompt, _) = try await HeartSupport.goldenPrompt()
        let keys = [("guided", "guided"), ("c0_raw", "c0_raw"), ("ci_raw", "ci_raw"), ("last_h", "last_h")]
        for k in ["guided", "c0_raw", "ci_raw"] {
            Self.log("lm\treference-bf16\t\(k)\t\(String(format: "%.3e", TestSupport.rel(b[k]!, g[k]!).relL2))")
        }
        var base = HeartRules(), withProj = base, withHeads = base, all = base
        withProj.quantizeProjection = true
        withHeads.quantizeHeads = true
        all.quantizeProjection = true
        all.quantizeHeads = true
        base.quantizeProjection = false
        let cases: [(String, Int, HeartRules)] = [
            ("layers", 8, base), ("layers+projection", 8, withProj), ("layers+heads", 8, withHeads), ("layers+projection+heads", 8, all),
            ("layers", 6, base), ("layers+heads", 6, withHeads),
        ]
        for (label, bits, rules) in cases {
            let (dir, res) = try convertPart(.lm, bits: bits, rules: rules, name: "m-lm-\(bits)-\(label.replacingOccurrences(of: "+", with: "_"))")
            let files = try QMCModelManifest.read(from: dir).files.map { dir.appendingPathComponent($0.name) }
            let model = try HeartMuLaModel(files: files, weightDType: .bfloat16, compute: .bfloat16)
            let (trace, _) = try HeartSupport.teacherForce(model, prompt: prompt, golden: g, frames: 24)
            let mine = ["guided": stacked(trace.guided, axis: 0), "c0_raw": stacked(trace.c0Raw, axis: 0), "ci_raw": stacked(trace.ciRaw, axis: 0), "last_h": stacked(trace.lastH, axis: 0)]
            var line = "lm\t\(bits) bit\t\(label)\tbytes=\(res.bytes)\tconvert=\(String(format: "%.1f", res.seconds))s"
            for (k, _) in keys { line += "\t\(k)=\(String(format: "%.3e", TestSupport.rel(mine[k]!, g[k]!).relL2))" }
            // argmax agreement of the sampled rows (peaked ones only matter; reported for all)
            let am = (mine["guided"]!.argMax(axis: -1) .== g["guided"]!.argMax(axis: -1)).asType(.float32).mean().item(Float.self)
            line += "\targmax=\(String(format: "%.3f", am))"
            Self.log(line)
            try? FileManager.default.removeItem(at: dir)
        }
    }

    func testCodecRules() throws {
        let g = try HeartSupport.golden("codec.safetensors")
        let lp = try? HeartSupport.golden("codec_lowprec.safetensors")
        if let lp {
            for name in ["bf16", "fp16"] {
                for w in 0 ... 1 {
                    for s in [1, 6] { Self.log("codec\treference-\(name)\test_w\(w)_step\(s)\t\(String(format: "%.3e", TestSupport.rel(lp["\(name).w\(w).est\(s).out"]!, g["w\(w).est\(s).out"]!).relL2))") }
                    Self.log("codec\treference-\(name)\tlatents_w\(w)\t\(String(format: "%.3e", TestSupport.rel(lp["\(name).w\(w).latents"]!, g["w\(w).latents"]!).relL2))")
                }
                Self.log("codec\treference-\(name)\tsq_w0\t\(String(format: "%.3e", TestSupport.rel(lp["\(name).sq0.out"]!.reshaped([2, -1]), g["sq0.out"]!.reshaped([2, -1])).relL2))")
            }
        }
        var f32 = HeartRules(), b16 = HeartRules(), q8 = HeartRules()
        b16.estimatorBF16 = true
        q8.quantizeEstimator = true
        q8.estimatorBF16 = true
        f32.estimatorBF16 = false
        let cases: [(String, Int, HeartRules, DType, DType)] = [
            ("estimator fp32 stored, fp32 compute", 8, f32, .float32, .float32),
            ("estimator bf16 stored, fp32 compute", 8, b16, .bfloat16, .float32),
            ("estimator bf16 stored, bf16 compute", 8, b16, .bfloat16, .bfloat16),
            ("estimator Linears 8 bit, fp32 compute", 8, q8, .bfloat16, .float32),
            ("estimator Linears 6 bit, fp32 compute", 6, q8, .bfloat16, .float32),
        ]
        for (label, bits, rules, store, compute) in cases {
            let (dir, res) = try convertPart(.codec, bits: bits, rules: rules, name: "m-codec-\(bits)-\(abs(label.hashValue))")
            let files = try QMCModelManifest.read(from: dir).files.map { dir.appendingPathComponent($0.name) }
            let codec = try HeartCodec(files: files, weightDType: store, compute: compute)
            var line = "codec\t\(label)\tbytes=\(res.bytes)\tconvert=\(String(format: "%.1f", res.seconds))s"
            let dt = compute
            for w in 0 ... 1 {
                for s in [1, 6] {
                    let o = codec.estimator(g["w\(w).est\(s).in"]!.asType(dt), t: g["w\(w).est\(s).t"]![0].item(Float.self))
                    line += "\test_w\(w)_s\(s)=\(String(format: "%.3e", TestSupport.rel(o, g["w\(w).est\(s).out"]!).relL2))"
                }
            }
            var lats: [MLXArray] = []
            for w in 0 ... 1 {
                let c = g["w\(w).codes"]!
                let L = Int(g["w\(w).incontext_length"]![0].item(Int32.self))
                let lat = try codec.solveWindow(codes: c, trueLatents: g["w\(w).true_latents"]!, incontextLength: L, noise: g["w\(w).noise"]!)
                lats.append(lat)
                line += "\tlatents_w\(w)=\(String(format: "%.3e", TestSupport.rel(lat, g["w\(w).latents"]!).relL2))"
                line += "\tgridFlips_w\(w)=\((round(9 * lat) .!= round(9 * g["w\(w).latents"]!)).asType(.int32).sum().item(Int.self))"
            }
            let audio = codec.assemble(latents: lats, frames: 600)
            line += "\taudio=\(String(format: "%.3e", TestSupport.rel(audio, g["audio"]!).relL2))"
            Self.log(line)
            try? FileManager.default.removeItem(at: dir)
        }
    }
}

import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// MiniMax Music 3: product precisions. (1) bf16 compute of the DiT against the reference's own bf16-vs-fp32 yardstick; (2) the quantization rules
/// measured per module (LM layers, depth layers, DiT blocks) at q8/q6/q4 against the CPU fp32 goldens, with weight-only error (fp32 compute) and
/// product error (bf16 compute) next to the yardstick of `bf16.safetensors` (the reference's own bf16 rounding of that module); (3) the published
/// parity bounds; (4) the converter == quantizing at load.
///
/// Inputs: the converted folders `<QMC_MINIMAX_CONVERTED>/{q8,q6,q4}/{lm,depth,dit,...}` (`qmc-engine convert --family minimax3`), the raw reference
/// folder (QMC_MINIMAX_REF) and the goldens (QMC_MINIMAX_GOLDENS). Absent inputs skip with the reason.
final class MiniMaxQuantTests: XCTestCase {
    static let converted = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_CONVERTED"] ?? "$QUANTUM_DEV_DATA/QMC/converted/minimax3", isDirectory: true)

    override class func setUp() { Memory.cacheLimit = 2 << 30 }
    override func setUpWithError() throws {
        TestSupport.configureMetal()
        continueAfterFailure = true
    }
    override func tearDown() { Memory.clearCache() }

    // MARK: helpers

    struct Dist { var rel: Double, maxAbs: Double, rms: Double }

    static func dist(_ a: MLXArray, _ b: MLXArray) -> Dist {
        precondition(a.shape == b.shape, "shape \(a.shape) vs \(b.shape)")
        let x = a.asType(.float32), y = b.asType(.float32), d = x - y
        let n = Float(x.size)
        let num = (d * d).sum(), den = (y * y).sum(), mx = abs(d).max()
        eval(num, den, mx)
        let nu = Double(num.item(Float.self)), de = Double(den.item(Float.self))
        return Dist(rel: (nu / max(de, 1e-30)).squareRoot(), maxAbs: Double(mx.item(Float.self)), rms: (nu / Double(n)).squareRoot())
    }

    static func meta(_ name: String) throws -> [String: Any] {
        let m = MiniMaxSupport.goldens.appendingPathComponent(name + "_meta.json")
        guard FileManager.default.fileExists(atPath: m.path) else { throw XCTSkip("\(m.path) missing") }
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: m)) as? [String: Any])
    }

    static func yard() throws -> [String: [String: Double]] {
        try XCTUnwrap(try meta("bf16")["distances_bf16_vs_fp32"] as? [String: [String: Double]])
    }

    /// The variants whose converted folder exists.
    static func variants(_ need: String = "lm") throws -> [String] {
        let v = ["q8", "q6", "q4"].filter { FileManager.default.fileExists(atPath: converted.appendingPathComponent("\($0)/\(need)/qmc-model.json").path) }
        guard !v.isEmpty else { throw XCTSkip("no converted \(need)/ under \(converted.path) (qmc-engine convert --family minimax3)") }
        if let only = ProcessInfo.processInfo.environment["QMC_MINIMAX_VARIANTS"] { return v.filter { only.split(separator: ",").map(String.init).contains($0) } }
        return v
    }

    /// The folders of the shared parts (depth, cond, vocoder, tokenizer) are the q8 conversion's: identical for every variant.
    static let sharedParts: Set<String> = ["depth", "cond", "vocoder", "tokenizer"]
    static func part(_ variant: String, _ name: String) -> URL {
        converted.appendingPathComponent("\(sharedParts.contains(name) ? "q8" : variant)/\(name)", isDirectory: true)
    }

    static func shards(_ dir: URL) throws -> [URL] { try safetensorsShards(in: dir) }

    static func report(_ s: String) {
        print("[mm-quant] " + s)
        if let p = ProcessInfo.processInfo.environment["QMC_MINIMAX_MEASURE_LOG"], let h = FileHandle(forWritingAtPath: p) ?? { FileManager.default.createFile(atPath: p, contents: nil); return FileHandle(forWritingAtPath: p) }() {
            h.seekToEndOfFile(); h.write(Data((s + "\n").utf8)); try? h.close()
        }
    }

    // MARK: teacher-forced runs (the inputs are the goldens', so only the module under test differs)

    /// LM: prefill + n decode steps fed with the golden codes. Returns hidden `[n, 2, 4096]` and the logits `[n, 2, 16385]`.
    static func lmTeacherForced(_ lm: MiniMaxGlobalLM, _ g: [String: MLXArray], n: Int) -> (hidden: MLXArray, logits: MLXArray) {
        let ids = g["text_ids"]!.asType(.int32), len = ids.dim(1)
        let caches = lm.newCaches(batch: 2, capacity: len + n + 1)
        let dec = MiniMaxDepthDecoder.embedOnlyFeedback(lm: lm)
        var last = lm.forward(lm.embedTokens(ids), caches: caches)[0..., len - 1, 0...]
        var lasts: [MLXArray] = [], logs: [MLXArray] = []
        for it in 0 ..< n {
            lasts.append(last.asType(.float32))
            logs.append(lm.logits(last))
            let codes = g["codes"]![it].asType(.int32)
            last = lm.forward(dec(codes), caches: caches)[0..., 0, 0...]
            if it % 8 == 7 { eval(lasts + logs + [last]) }
        }
        return (stacked(lasts, axis: 0), stacked(logs, axis: 0))
    }

    /// Depth decoder fed with the golden global hidden and codes: logits `[n, 7, 2, 1024]`, hidden `[n, 7, 2, 4096]`.
    static func depthTeacherForced(_ dec: MiniMaxDepthDecoder, table: MLXArray, _ g: [String: MLXArray], n: Int) -> (hidden: MLXArray, logits: MLXArray) {
        let embed: (MLXArray) -> MLXArray = { take(table, $0.asType(.int32), axis: 0).asType(dec.compute) }
        var dl: [MLXArray] = [], dh: [MLXArray] = []
        for it in 0 ..< n {
            let last = g["last_hidden"]![it], codes = g["codes"]![it].asType(.int32)
            var seq = [dec.project(last).expandedDimensions(axis: 1), dec.project(embed(broadcast(codes[0 ..< 1] + Int32(MiniMaxAR.audioCodeOffset), to: [2]))).expandedDimensions(axis: 1)]
            var hl: [MLXArray] = [], hh: [MLXArray] = []
            for i in 1 ... 7 {
                let full = dec.forward(concatenated(seq, axis: 1))
                let h = full[0..., full.dim(1) - 1, 0...]
                hh.append(h.asType(.float32))
                hl.append(dec.head(i, h))
                if i < 7 { seq.append(dec.project(dec.embedResidual(broadcast(codes[i ..< (i + 1)], to: [2]), codebook: i)).expandedDimensions(axis: 1)) }
            }
            dl.append(stacked(hl, axis: 0)); dh.append(stacked(hh, axis: 0))
            if it % 8 == 7 { eval(dl + dh) }
        }
        return (stacked(dh, axis: 0), stacked(dl, axis: 0))
    }

    // MARK: DiT velocity at the yardstick's steps

    static let ditSteps = [0, 15, 29]

    /// `[(yardstick key, ours, golden)]`: cond / uncond velocities of both windows at steps 0, 15, 29, from the golden latents and condition.
    static func ditVelocities(_ dit: MiniMaxDiT, _ g: [String: MLXArray]) -> [(key: String, ours: MLXArray, gold: MLXArray)] {
        var out: [(String, MLXArray, MLXArray)] = []
        for k in 0 ..< 2 {
            let cond = g["w\(k)_condition"]!
            let ts = hostFloats(g["w\(k)_timesteps"]!)
            for s in ditSteps {
                let lat = g["w\(k)_latents_in"]![s ..< s + 1]
                let vc = dit(lat, t: ts[s], condition: cond), vu = dit(lat, t: ts[s], condition: zeros(like: cond))
                eval(vc, vu)
                out.append(("dit_w\(k)_s\(s)_vel_cond", vc, g["w\(k)_vel_cond"]![s ..< s + 1]))
                out.append(("dit_w\(k)_s\(s)_vel_uncond", vu, g["w\(k)_vel_uncond"]![s ..< s + 1]))
            }
        }
        return out
    }

    // MARK: (1) bf16 compute of the DiT on the raw weights

    func testDiTBF16ComputeWithinYardstick() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let yard = try Self.yard()
        let dit = try MiniMaxDiT(files: try MiniMaxSupport.weights("transformer"), compute: .bfloat16)
        var worst = 0.0
        for (key, ours, gold) in Self.ditVelocities(dit, g) {
            let d = Self.dist(ours, gold), y = yard[key]!
            worst = max(worst, d.rms / y["rms"]!)
            Self.report("dit bf16-compute \(key): rms \(d.rms) max \(d.maxAbs) | reference bf16 rms \(y["rms"]!) max \(y["max_abs"]!) | ratio \(d.rms / y["rms"]!)")
            XCTAssertLessThanOrEqual(d.rms, 1.5 * y["rms"]!, "\(key): bf16 rms distance to fp32 exceeds 1.5x the reference's own")
            XCTAssertLessThanOrEqual(d.maxAbs, 1.5 * y["max_abs"]!, "\(key): bf16 max-abs distance exceeds 1.5x the reference's own")
        }
        Self.report("dit bf16-compute worst rms ratio to the yardstick: \(worst); footprint peak \(lifetimePeakFootprintGB()) GB")
    }

    // MARK: (2) measurements of the quantization rules

    /// Quantized Linears at fp32 compute (weight error alone) and at bf16 compute (the product) against the yardstick.
    func testMeasureLM() throws {
        let (g, _) = (try MiniMaxSupport.golden("ar_twowin.safetensors"), 0)
        let (b, yard) = (try MiniMaxSupport.golden("bf16.safetensors"), try Self.yard())
        let n = 24
        for v in try Self.variants("lm") {
            let dir = Self.part(v, "lm")
            for compute in [DType.float32, .bfloat16] {
                try autoreleasepool {
                    let lm = try MiniMaxGlobalLM(config: MiniMaxLMConfig.load(dir.appendingPathComponent("config.json")), files: try Self.shards(dir), compute: compute)
                    let r = Self.lmTeacherForced(lm, g, n: n)
                    for (name, mine, fp32, ref) in [("lm_last_hidden", r.hidden, g["last_hidden"]![0 ..< n], b["lm_last_hidden"]!), ("lm_logits", r.logits, g["global_logits"]![0 ..< n], b["lm_logits"]!)] {
                        let d = Self.dist(mine, fp32), rb = Self.dist(ref, fp32)
                        Self.report("LM \(v) \(compute == .float32 ? "fp32" : "bf16")-compute \(name): rms \(d.rms) max \(d.maxAbs) | reference bf16 rms \(rb.rms) max \(rb.maxAbs) | yard meta \(yard[name]!["rms"]!) | ratio \(d.rms / rb.rms)")
                    }
                }
                Memory.clearCache()
            }
        }
    }

    func testMeasureDepth() throws {
        let g = try MiniMaxSupport.golden("ar_twowin.safetensors")
        let b = try MiniMaxSupport.golden("bf16.safetensors"), yard = try Self.yard()
        let n = 24
        let table = try MiniMaxGlobalLM.loadEmbedTable(directory: MiniMaxSupport.ref.appendingPathComponent("language_model"))
        // the reference's own depth bf16 distances were measured on the chained run (LM hidden in), ours on the golden hidden: both are teacher-forced
        for v in ["q8"] {
            let dir = Self.part(v, "depth")
            for compute in [DType.float32, .bfloat16] {
                try autoreleasepool {
                    let dec = try MiniMaxDepthDecoder(files: try Self.shards(dir), compute: compute)
                    let r = Self.depthTeacherForced(dec, table: table, g, n: n)
                    for (name, mine, fp32, ref) in [("depth_hidden", r.hidden, g["depth_hidden"]![0 ..< n], b["depth_hidden"]!), ("depth_logits", r.logits, g["depth_logits"]![0 ..< n], b["depth_logits"]!)] {
                        let d = Self.dist(mine, fp32), rb = Self.dist(ref, fp32)
                        Self.report("depth \(v) \(compute == .float32 ? "fp32" : "bf16")-compute \(name): rms \(d.rms) max \(d.maxAbs) | reference bf16 rms \(rb.rms) max \(rb.maxAbs) | yard meta \(yard[name]!["rms"]!) | ratio \(d.rms / rb.rms)")
                    }
                }
                Memory.clearCache()
            }
        }
    }

    func testMeasureDiT() throws {
        let g = try MiniMaxSupport.ditGolden.get()
        let yard = try Self.yard()
        for v in try Self.variants("dit") {
            let files = try Self.shards(Self.part(v, "dit"))
            for compute in [DType.float32, .bfloat16] {
                try autoreleasepool {
                    let dit = try MiniMaxDiT(files: files, compute: compute)
                    var sum = 0.0, worst = 0.0, cnt = 0.0
                    for (key, ours, gold) in Self.ditVelocities(dit, g) {
                        let d = Self.dist(ours, gold), y = yard[key]!
                        sum += d.rms / y["rms"]!; worst = max(worst, d.rms / y["rms"]!); cnt += 1
                        Self.report("DiT \(v) \(compute == .float32 ? "fp32" : "bf16")-compute \(key): rms \(d.rms) max \(d.maxAbs) | reference bf16 rms \(y["rms"]!) max \(y["max_abs"]!) | ratio \(d.rms / y["rms"]!)")
                    }
                    Self.report("DiT \(v) \(compute == .float32 ? "fp32" : "bf16")-compute: mean rms ratio to the yardstick \(sum / cnt), worst \(worst)")
                }
                Memory.clearCache()
            }
        }
    }
}


// MARK: - (3) the published parity bounds, (4) converter == quantizing at load

extension MiniMaxQuantTests {
    /// Measured at the first GPU run of this converter (bf16 product compute, quantized weights, vs the CPU fp32 goldens; rms of the difference).
    /// Bound = 1.5x the measurement. The reference's own bf16 rounding of the same module, for scale: LM hidden 0.0195 / logits 0.0538,
    /// depth hidden 0.0081 / logits 0.0543, DiT velocity 0.019-0.042.
    struct Measured {
        var lmHidden: Double, lmLogits: Double
        var ditS0: Double, ditS15: Double, ditS29: Double  // worst rms over cond / uncond and both windows at that step
    }
    static let measured: [String: Measured] = [
        "q8": Measured(lmHidden: 0.029388, lmLogits: 0.079472, ditS0: 0.022772, ditS15: 0.042522, ditS29: 0.037923),
        "q6": Measured(lmHidden: 0.063903, lmLogits: 0.162443, ditS0: 0.025651, ditS15: 0.053053, ditS29: 0.045686),
        // q4: the DiT stays at 6 bits (`MiniMaxRules.ditMinBits`): its numbers are q6's; measured at 4 bits: 0.0534 / 0.1378 / 0.1164
        "q4": Measured(lmHidden: 0.211499, lmLogits: 0.437466, ditS0: 0.025651, ditS15: 0.053053, ditS29: 0.045686),
    ]
    /// The depth decoder is q8 in every variant (bf16 compute): hidden / logits.
    static let measuredDepth = (hidden: 0.005623, logits: 0.018249)

    func testQuantizedParityBounds() throws {
        let g = try MiniMaxSupport.golden("ar_twowin.safetensors"), dg = try MiniMaxSupport.ditGolden.get()
        let n = 24
        for v in try Self.variants("lm") {
            let m = try XCTUnwrap(Self.measured[v])
            try autoreleasepool {
                let dir = Self.part(v, "lm")
                let lm = try MiniMaxGlobalLM(config: MiniMaxLMConfig.load(dir.appendingPathComponent("config.json")), files: try Self.shards(dir), compute: .bfloat16)
                let r = Self.lmTeacherForced(lm, g, n: n)
                let h = Self.dist(r.hidden, g["last_hidden"]![0 ..< n]), l = Self.dist(r.logits, g["global_logits"]![0 ..< n])
                Self.report("parity \(v) LM hidden rms \(h.rms) (bound \(1.5 * m.lmHidden)), logits rms \(l.rms) (bound \(1.5 * m.lmLogits))")
                XCTAssertLessThanOrEqual(h.rms, 1.5 * m.lmHidden, "\(v) LM hidden")
                XCTAssertLessThanOrEqual(l.rms, 1.5 * m.lmLogits, "\(v) LM logits")
            }
            Memory.clearCache()
            try autoreleasepool {
                let dit = try MiniMaxDiT(files: try Self.shards(Self.part(v, "dit")), compute: .bfloat16)
                for (key, ours, gold) in Self.ditVelocities(dit, dg) {
                    let d = Self.dist(ours, gold)
                    let bound = 1.5 * (key.contains("_s0_") ? m.ditS0 : key.contains("_s15_") ? m.ditS15 : m.ditS29)
                    XCTAssertLessThanOrEqual(d.rms, bound, "\(v) \(key): rms \(d.rms)")
                }
            }
            Memory.clearCache()
        }
        guard !(try Self.variants("lm")).isEmpty, FileManager.default.fileExists(atPath: Self.part("q8", "depth").path) else { return }
        let table = try MiniMaxGlobalLM.loadEmbedTable(directory: MiniMaxSupport.ref.appendingPathComponent("language_model"))
        let dec = try MiniMaxDepthDecoder(files: try Self.shards(Self.part("q8", "depth")), compute: .bfloat16)
        let r = Self.depthTeacherForced(dec, table: table, g, n: n)
        let h = Self.dist(r.hidden, g["depth_hidden"]![0 ..< n]), l = Self.dist(r.logits, g["depth_logits"]![0 ..< n])
        Self.report("parity depth q8 hidden rms \(h.rms) logits rms \(l.rms)")
        XCTAssertLessThanOrEqual(h.rms, 1.5 * Self.measuredDepth.hidden, "depth hidden")
        XCTAssertLessThanOrEqual(l.rms, 1.5 * Self.measuredDepth.logits, "depth logits")
    }

    // MARK: converter == quantizing at load

    /// `(raw tensor, converted tensor)` of one name: the converted one from whichever shard its folder's manifest says holds it.
    static func converted(_ variant: String, _ part: String, _ name: String) throws -> MLXArray {
        let dir = Self.part(variant, part)
        let man = try QMCModelManifest.read(from: dir)
        let e = try XCTUnwrap(man.tensors.first { $0.name == name }, "\(part)/qmc-model.json lists no \(name)")
        return try XCTUnwrap(try loadSafetensors(dir.appendingPathComponent(e.file))[name])
    }

    static func raw(_ folder: String, _ name: String) throws -> MLXArray {
        for f in try MiniMaxSupport.weights(folder) {
            if let t = try loadSafetensors(f)[name] { return t }
        }
        throw XCTSkip("\(name) not found in \(folder)")
    }

    func testConverterEqualsQuantizeAtLoad() throws {
        for v in try Self.variants("lm") {
            let bits = Int(v.dropFirst())!
            let cases: [(part: String, folder: String, name: String, bits: Int)] = [
                ("lm", "language_model", "model.layers.0.self_attn.q_proj.weight", bits),
                ("lm", "language_model", "model.layers.35.mlp.down_proj.weight", bits),
                ("dit", "transformer", "transformer_blocks.0.ff_in.weight", max(bits, 6)),
                ("dit", "transformer", "transformer_blocks.35.attn.to_out.0.weight", max(bits, 6)),
                ("depth", "rvq_depth_decoder", "layers.2.gate_proj.weight", max(bits, 8)),
            ]
            for c in cases {
                let raw = try Self.raw(c.folder, c.name)
                let (wq, sc, bi) = quantized(raw, groupSize: QuantRules.groupSize, bits: c.bits)
                let base = String(c.name.dropLast(".weight".count))
                let got = (try Self.converted(v, c.part, c.name), try Self.converted(v, c.part, base + ".scales"), try Self.converted(v, c.part, base + ".biases"))
                XCTAssertEqual(got.0.dtype, .uint32)
                XCTAssertEqual(got.1.dtype, .bfloat16)
                XCTAssertTrue(MLX.all(got.0 .== wq).item(Bool.self), "\(v) \(c.name): packed weights differ from quantizing at load")
                XCTAssertTrue(MLX.all(got.1 .== sc.asType(.bfloat16)).item(Bool.self), "\(v) \(c.name): scales")
                XCTAssertTrue(MLX.all(got.2 .== bi!.asType(.bfloat16)).item(Bool.self), "\(v) \(c.name): biases")
                // and one product through each: identical
                let x = MLXRandom.normal([3, raw.dim(1)], key: MLXRandom.key(7)).asType(.bfloat16)
                let a = quantizedMM(x, wq, scales: sc.asType(.bfloat16), biases: bi!.asType(.bfloat16), transpose: true, groupSize: 64, bits: c.bits)
                let b = quantizedMM(x, got.0, scales: got.1, biases: got.2, transpose: true, groupSize: 64, bits: c.bits)
                XCTAssertTrue(MLX.all(a .== b).item(Bool.self), "\(v) \(c.name): product")
            }
            // what is not quantized is the source's bytes (cast to the part's storage dtype), and lm_head is exactly the sampler's rows
            let emb = try Self.converted(v, "lm", "model.embed_tokens.weight"), rawEmb = try Self.raw("language_model", "model.embed_tokens.weight")
            XCTAssertTrue(MLX.all(emb .== rawEmb).item(Bool.self), "\(v) embedding")
            let head = try Self.converted(v, "lm", "lm_head.weight"), rawHead = try Self.raw("language_model", "lm_head.weight")
            XCTAssertEqual(head.shape, [MiniMaxAR.allowedIDs.count, MiniMaxAR.hidden])
            XCTAssertTrue(MLX.all(head .== take(rawHead, MLXArray(MiniMaxAR.allowedIDs), axis: 0)).item(Bool.self), "\(v) lm_head rows")
            let nrm = try Self.converted(v, "lm", "model.layers.5.self_attn.q_norm.weight"), rawNrm = try Self.raw("language_model", "model.layers.5.self_attn.q_norm.weight")
            XCTAssertTrue(MLX.all(nrm .== rawNrm).item(Bool.self), "\(v) q_norm")
            let tb = try Self.converted(v, "dit", "transformer_blocks.3.norm1.bias"), rawTb = try Self.raw("transformer", "transformer_blocks.3.norm1.bias")
            XCTAssertEqual(tb.dtype, .float32)
            XCTAssertTrue(MLX.all(tb .== rawTb).item(Bool.self), "\(v) DiT norm bias stays fp32")
            let te = try Self.converted(v, "dit", "time_embed.linear_1.weight"), rawTe = try Self.raw("transformer", "time_embed.linear_1.weight")
            XCTAssertTrue(MLX.all(te .== rawTe).item(Bool.self), "\(v) time embedding stays as it is")
        }
        // shared parts are byte copies in fp32
        if FileManager.default.fileExists(atPath: Self.part("q8", "vocoder").path) {
            let a = try Self.converted("q8", "vocoder", "conv_out.weight_v"), b = try Self.raw("vocoder", "conv_out.weight_v")
            XCTAssertTrue(MLX.all(a .== b).item(Bool.self))
            let c = try Self.converted("q8", "cond", "proj.weight"), d = try Self.raw("condition_encoder", "proj.weight")
            XCTAssertTrue(MLX.all(c .== d).item(Bool.self))
        }
    }

    func testManifestsListEveryTensorOnce() throws {
        for v in try Self.variants("lm") {
            for part in ["lm", "dit"] {
                let dir = Self.part(v, part)
                let man = try QMCModelManifest.read(from: dir)
                XCTAssertEqual(man.family, "minimax3")
                XCTAssertEqual(man.part, part)
                XCTAssertEqual(man.bits, part == "dit" ? max(Int(v.dropFirst())!, 6) : Int(v.dropFirst())!)
                var keys: [String] = []
                for f in man.files {
                    let h = try SafetensorsHeader.read(dir.appendingPathComponent(f.name))
                    keys += h.entries.map(\.name)
                    XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(f.name).path)[.size] as? Int, f.bytes)
                }
                XCTAssertEqual(Set(keys).count, keys.count, "\(v)/\(part): a tensor in two shards")
                XCTAssertEqual(Set(keys), Set(man.tensors.map(\.name)))
            }
        }
    }

    /// The store form: a job built from the converted folders loads through `MiniMaxWeightLayout.job`; a wrong bits value or a missing part is refused.
    func testJobLayoutFromConvertedFolders() throws {
        guard FileManager.default.fileExists(atPath: Self.part("q8", "vocoder").path) else { throw XCTSkip("no shared parts") }
        for v in try Self.variants("lm") {
            let bits = Int(v.dropFirst())!
            var files: [String: String] = [:]
            for part in ["lm", "dit", "depth", "cond", "vocoder", "tokenizer"] {
                for (k, u) in try ModelFiles(directory: Self.part(v, part), prefix: part + "/").map { files[k] = u.path }
            }
            func job(bits b: Int, drop: String? = nil) throws -> JobWeights {
                var f = files
                if let d = drop { f = f.filter { !$0.key.hasPrefix(d) } }
                return try JobFixtures.jobWeights(JobFixtures.models([JobFixtures.entry(MiniMaxWeightLayout.modelId, bits: b, files: f)]))
            }
            let layout = try MiniMaxWeightLayout.job(try job(bits: bits))
            XCTAssertEqual(layout.lmBits, bits)
            XCTAssertEqual(layout.ditBits, max(bits, 6))
            XCTAssertEqual(layout.depthBits, 8)
            XCTAssertThrowsError(try MiniMaxWeightLayout.job(try job(bits: bits == 8 ? 6 : 8)), "\(v): bits that do not match the parts")
            XCTAssertThrowsError(try MiniMaxWeightLayout.job(try job(bits: bits, drop: "vocoder/")), "\(v): a missing part")
        }
    }
}

extension MiniMaxDepthDecoder {
    /// The feedback embedding of a frame (`_embed_audio_frame`) for the LM's teacher-forced run, with only the residual-code table of the LM folder.
    /// Only the table of the raw depth folder is needed: loaded once per process.
    static let rawTable: MLXArray? = {
        let f = try? safetensorsShards(in: MiniMaxSupport.ref.appendingPathComponent("rvq_depth_decoder", isDirectory: true))
        guard let url = f?.first, let t = try? loadSafetensors(url)["audio_embeddings.weight"] else { return nil }
        eval(t)
        return t
    }()

    /// `codes [8]` -> the batch-2 feedback `[2, 1, 4096]` from the LM's token embedding and the raw residual table.
    static func embedOnlyFeedback(lm: MiniMaxGlobalLM) -> (MLXArray) -> MLXArray {
        let table = rawTable!
        return { codes in
            let sem = lm.embedTokens(codes[0 ..< 1] + Int32(MiniMaxAR.audioCodeOffset))  // [1, 4096]
            let offsets = MLXArray((0 ..< MiniMaxAR.codebooks - 1).map { Int32($0 * MiniMaxAR.audioVocab) })
            let res = take(table, codes[1...] + offsets, axis: 0).asType(.float32).sum(axis: 0, keepDims: true)  // [1, 4096]
            let f = ((sem.asType(.float32) + res) * MLXArray(MiniMaxDepthDecoder.feedbackScale)).asType(lm.compute)
            return broadcast(f.reshaped([1, 1, MiniMaxAR.hidden]), to: [2, 1, MiniMaxAR.hidden])
        }
    }
}

import Foundation
import MLX
import MLXNN

/// Compute precision of the DiT. Weights are held in bf16 either way (the fp32 option casts each weight to fp32 at
/// use, which reproduces the shipping MLX-py numerics: bf16-origin weights, fp32 activations).
public enum DiTPrecision {
    case bf16, fp32
    var dtype: DType { self == .bf16 ? .bfloat16 : .float32 }
}

/// Condition tensors that are constant across a whole solve: the 2048 -> 2560 embedded encoder states and every
/// layer's cross-attention K/V (the reference caches them after step 0 when there is no CFG; here they are always
/// computed once, which is numerically identical).
public struct DiTCondition {
    let keys: [MLXArray]
    let values: [MLXArray]
}

final class TimestepEmbedding {
    let l1: Lin, l2: Lin, proj: Lin
    let freqs: MLXArray

    init(_ w: Weights, _ p: String) throws {
        // fp32 always: the timestep path is the one place the reference keeps full precision.
        l1 = try Lin(w, p + ".linear_1", bias: true, dtype: .float32)
        l2 = try Lin(w, p + ".linear_2", bias: true, dtype: .float32)
        proj = try Lin(w, p + ".time_proj", bias: true, dtype: .float32)
        let half = 128
        var f = [Float](repeating: 0, count: half)
        for i in 0 ..< half { f[i] = Float(Foundation.exp(-Foundation.log(10000.0) * Double(i) / Double(half))) }
        freqs = MLXArray(f)
    }

    /// `t` `[B]` fp32 -> (temb `[B, D]`, proj `[B, 6, D]`).
    func callAsFunction(_ t: MLXArray) -> (MLXArray, MLXArray) {
        let args = (t * Float(1000)).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
        let emb = concatenated([cos(args), sin(args)], axis: -1)
        let temb = l2(silu(l1(emb)))
        let p = proj(silu(temb))
        return (temb, p.reshaped([p.dim(0), 6, -1]))
    }
}

final class DiTLayer {
    let sliding: Bool
    let table: MLXArray  // [1, 6, D]
    let selfNorm: RMS, crossNorm: RMS, mlpNorm: RMS
    let sq: Lin, sk: Lin, sv: Lin, so: Lin
    let sqn: RMS, skn: RMS
    let cq: Lin, ck: Lin, cv: Lin, co: Lin
    let cqn: RMS, ckn: RMS
    let gate: Lin, up: Lin, down: Lin
    let heads: Int, kvHeads: Int, headDim: Int

    init(_ w: Weights, _ p: String, type: String, cfg: ACEConfig, dtype: DType) throws {
        sliding = type == "sliding_attention"
        table = try w.take(p + ".scale_shift_table", dtype: dtype)
        let eps = cfg.rmsNormEps
        selfNorm = try RMS(w, p + ".self_attn_norm.weight", eps: eps, dtype: dtype)
        crossNorm = try RMS(w, p + ".cross_attn_norm.weight", eps: eps, dtype: dtype)
        mlpNorm = try RMS(w, p + ".mlp_norm.weight", eps: eps, dtype: dtype)
        sq = try Lin(w, p + ".self_attn.q_proj", bias: false, dtype: dtype)
        sk = try Lin(w, p + ".self_attn.k_proj", bias: false, dtype: dtype)
        sv = try Lin(w, p + ".self_attn.v_proj", bias: false, dtype: dtype)
        so = try Lin(w, p + ".self_attn.o_proj", bias: false, dtype: dtype)
        sqn = try RMS(w, p + ".self_attn.q_norm.weight", eps: eps, dtype: dtype)
        skn = try RMS(w, p + ".self_attn.k_norm.weight", eps: eps, dtype: dtype)
        cq = try Lin(w, p + ".cross_attn.q_proj", bias: false, dtype: dtype)
        ck = try Lin(w, p + ".cross_attn.k_proj", bias: false, dtype: dtype)
        cv = try Lin(w, p + ".cross_attn.v_proj", bias: false, dtype: dtype)
        co = try Lin(w, p + ".cross_attn.o_proj", bias: false, dtype: dtype)
        cqn = try RMS(w, p + ".cross_attn.q_norm.weight", eps: eps, dtype: dtype)
        ckn = try RMS(w, p + ".cross_attn.k_norm.weight", eps: eps, dtype: dtype)
        gate = try Lin(w, p + ".mlp.gate_proj", bias: false, dtype: dtype)
        up = try Lin(w, p + ".mlp.up_proj", bias: false, dtype: dtype)
        down = try Lin(w, p + ".mlp.down_proj", bias: false, dtype: dtype)
        heads = cfg.numAttentionHeads
        kvHeads = cfg.numKeyValueHeads
        headDim = cfg.headDim
    }

    /// Cross-attention K/V for an embedded condition `e` `[B, Le, D]`.
    func crossKV(_ e: MLXArray) -> (MLXArray, MLXArray) {
        let (b, le) = (e.dim(0), e.dim(1))
        let k = ckn(ck(e).reshaped([b, le, kvHeads, headDim])).transposed(0, 2, 1, 3)
        let v = cv(e).reshaped([b, le, kvHeads, headDim]).transposed(0, 2, 1, 3)
        return (repeatKV(k, rep: heads / kvHeads), repeatKV(v, rep: heads / kvHeads))
    }

    func callAsFunction(
        _ x: MLXArray, proj: MLXArray, cos: MLXArray, sin: MLXArray, slideMask: MLXArray?, ck: MLXArray, cv: MLXArray
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let parts = split(table.asType(x.dtype) + proj, parts: 6, axis: 1)
        let (shift, scale, g, cshift, cscale, cg) = (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5])
        var n = selfNorm(x) * (1 + scale) + shift
        var q = sqn(sq(n).reshaped([b, l, heads, headDim])).transposed(0, 2, 1, 3)
        var k = skn(sk(n).reshaped([b, l, kvHeads, headDim])).transposed(0, 2, 1, 3)
        let v = sv(n).reshaped([b, l, kvHeads, headDim]).transposed(0, 2, 1, 3)
        q = applyRope(q, cos: cos, sin: sin)
        k = applyRope(k, cos: cos, sin: sin)
        let rep = heads / kvHeads
        var a = MLXFast.scaledDotProductAttention(
            queries: q, keys: repeatKV(k, rep: rep), values: repeatKV(v, rep: rep),
            scale: 1.0 / Float(headDim).squareRoot(), mask: (sliding ? slideMask : nil).map { .array($0) } ?? .none)
        var h = x + so(a.transposed(0, 2, 1, 3).reshaped([b, l, heads * headDim])) * g
        n = crossNorm(h)
        let cqq = cqn(cq(n).reshaped([b, l, heads, headDim])).transposed(0, 2, 1, 3)
        a = MLXFast.scaledDotProductAttention(
            queries: cqq, keys: ck, values: cv, scale: 1.0 / Float(headDim).squareRoot(), mask: .none)
        h = h + co(a.transposed(0, 2, 1, 3).reshaped([b, l, heads * headDim]))
        n = mlpNorm(h) * (1 + cscale) + cshift
        return h + down(silu(gate(n)) * up(n)) * cg
    }
}

/// The XL DiT decoder (32 layers, hidden 2560, GQA 32/8, sliding/full alternation, AdaLN, cross-attention to the
/// packed condition). Dtype contract: see tools/goldens/acestep_xl_capture.py (docstring) and PORT-NOTES.md.
public final class ACEDiT {
    public let cfg: ACEConfig
    public var precision: DiTPrecision
    let timeT: TimestepEmbedding, timeR: TimestepEmbedding
    let projInW: MLXArray, projInB: MLXArray  // MLX conv layout [out, K, in]
    let condEmbed: Lin
    let layers: [DiTLayer]
    let normOut: RMS
    let outTable: MLXArray  // [1, 2, D]
    let projOutW: MLXArray, projOutB: MLXArray  // [out, K, in] for convTransposed1d

    public init(weights w: Weights, cfg: ACEConfig, precision: DiTPrecision = .fp32) throws {
        self.cfg = cfg
        self.precision = precision
        let dt = DType.bfloat16  // weights stay bf16 in memory
        timeT = try TimestepEmbedding(w, "decoder.time_embed")
        timeR = try TimestepEmbedding(w, "decoder.time_embed_r")
        projInW = try w.take("decoder.proj_in.1.weight", dtype: dt).swappedAxes(1, 2)
        projInB = try w.take("decoder.proj_in.1.bias", dtype: dt)
        condEmbed = try Lin(w, "decoder.condition_embedder", bias: true, dtype: dt)
        var ls: [DiTLayer] = []
        for i in 0 ..< cfg.numHiddenLayers {
            ls.append(try DiTLayer(w, "decoder.layers.\(i)", type: cfg.layerTypes[i], cfg: cfg, dtype: dt))
        }
        layers = ls
        normOut = try RMS(w, "decoder.norm_out.weight", eps: cfg.rmsNormEps, dtype: dt)
        outTable = try w.take("decoder.scale_shift_table", dtype: dt)
        projOutW = try w.take("decoder.proj_out.1.weight", dtype: dt).transposed(1, 2, 0)
        projOutB = try w.take("decoder.proj_out.1.bias", dtype: dt)
    }

    /// Loads the `decoder.*` tensors of a checkpoint directory (shards read lazily, cast to bf16, evaluated).
    public static func load(directory: URL, precision: DiTPrecision = .fp32) throws -> ACEDiT {
        try load(files: try ModelFiles(directory: directory, recursive: false), precision: precision)
    }

    /// `files`: the dit part keyed relative to it (`config.json`, `model-0000N.safetensors`). `bits` / `groupSize` are the job's (bits 0 = unchecked).
    public static func load(files: ModelFiles, precision: DiTPrecision = .fp32, bits: Int = 0, groupSize: Int = QuantRules.groupSize) throws -> ACEDiT {
        let cfg = try ACEConfig.load(try files.url("config.json"))
        let w = try Weights(
            files: try files.requiredURLs(under: "", suffix: ".safetensors"), keepPrefix: "decoder.", castFloats: .bfloat16,
            keepNative: { $0.hasPrefix("decoder.time_embed") }, groupSize: groupSize, expectBits: bits > 0 ? bits : nil, model: "dit")
        let dit = try ACEDiT(weights: w, cfg: cfg, precision: precision)
        eval(dit.allArrays())
        return dit
    }

    func allArrays() -> [MLXArray] {
        var a: [MLXArray] = [projInW, projInB, outTable, projOutW, projOutB, normOut.weight] + condEmbed.arrays
        for l in layers {
            a.append(l.table)
            for lin in [l.sq, l.sk, l.sv, l.so, l.cq, l.ck, l.cv, l.co, l.gate, l.up, l.down] { a += lin.arrays }
        }
        return a
    }

    /// Embeds the encoder states and computes every layer's cross-attention K/V.
    public func prepare(encoder enc: MLXArray) -> DiTCondition {
        let e = condEmbed(enc.asType(precision.dtype))
        var ks: [MLXArray] = [], vs: [MLXArray] = []
        for l in layers {
            let (k, v) = l.crossKV(e)
            ks.append(k)
            vs.append(v)
        }
        return DiTCondition(keys: ks, values: vs)
    }

    /// Velocity. `x` `[B, T, 64]`, `ctx` `[B, T, 128]`, `t` `[B]`, all fp32; returns fp32 `[B, T, 64]`.
    /// `cond` is built by `prepare` for the same batch layout.
    public func callAsFunction(_ x: MLXArray, t: MLXArray, ctx: MLXArray, cond: DiTCondition) -> MLXArray {
        let dt = precision.dtype
        let b = x.dim(0)
        let (tembT, projT) = timeT(t)
        let (tembR, projR) = timeR(t - t)
        let temb = (tembT + tembR).asType(dt)
        let proj = (projT + projR).asType(dt)
        var h = concatenated([ctx.asType(dt), x.asType(dt)], axis: -1)
        let t0 = h.dim(1)
        if t0 % cfg.patchSize != 0 {
            h = concatenated([h, MLXArray.zeros([b, cfg.patchSize - t0 % cfg.patchSize, h.dim(2)], dtype: dt)], axis: 1)
        }
        h = conv1d(h, projInW, stride: cfg.patchSize, padding: 0) + projInB
        let l = h.dim(1)
        let (cosT, sinT) = ropeTables(length: l, headDim: cfg.headDim, base: cfg.ropeTheta)
        let slide = slidingWindowMask(length: l, window: cfg.slidingWindow, dtype: dt)
        for (i, layer) in layers.enumerated() {
            h = layer(h, proj: proj, cos: cosT, sin: sinT, slideMask: slide, ck: cond.keys[i], cv: cond.values[i])
        }
        let ss = split(outTable.asType(dt) + temb.expandedDimensions(axis: 1), parts: 2, axis: 1)
        h = normOut(h) * (1 + ss[1]) + ss[0]
        h = convTransposed1d(h, projOutW, stride: cfg.patchSize, padding: 0) + projOutB
        return h[0..., ..<t0, 0...].asType(.float32)
    }
}

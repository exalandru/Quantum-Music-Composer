import Foundation
import MLX
import MLXNN

/// Everything the DiT needs from the prompt that is constant over a solve: the 257-token cross-attention condition (T5 tokens with
/// the learned padding embedding + the seconds-total token) and the global condition, both already projected, plus every layer's
/// cross-attention K/V.
public struct SA3DiTCondition {
    let global: MLXArray  // [1, 1536] (to_global_embed(seconds_total))
    let keys: [MLXArray]  // per layer [1, 24, 257, 64]: k, k_diff stacked on axis 1 -> [1, 48, 257, 64]
    let values: [MLXArray]  // per layer [1, 48, 257, 64] (v twice)
}

final class SA3DiTLayer {
    let preNorm: RMS, crossNorm: RMS, ffNorm: RMS
    let qkv: Lin, out: Lin
    let sqn: RMS, skn: RMS
    let cq: Lin, ckv: Lin, cout: Lin
    let cqn: RMS, ckn: RMS
    let ff0: Lin, ff2: Lin
    let scaleShiftGate: MLXArray  // [9216]
    /// `to_local_embed(zeros)`: the inpainting inputs are zero for text2audio, so the MLP collapses to a constant vector.
    let localEmb: MLXArray  // [1, 1, 1536]

    init(_ w: Weights, _ p: String, dtype: DType) throws {
        preNorm = try RMS(w, p + "pre_norm.gamma", eps: 1e-5, dtype: .float32)
        crossNorm = try RMS(w, p + "cross_attend_norm.gamma", eps: 1e-5, dtype: .float32)
        ffNorm = try RMS(w, p + "ff_norm.gamma", eps: 1e-5, dtype: .float32)
        qkv = try Lin(w, p + "self_attn.to_qkv", bias: false, dtype: dtype)
        out = try Lin(w, p + "self_attn.to_out", bias: false, dtype: dtype)
        sqn = try RMS(w, p + "self_attn.q_norm.gamma", eps: 1e-6, dtype: .float32)
        skn = try RMS(w, p + "self_attn.k_norm.gamma", eps: 1e-6, dtype: .float32)
        cq = try Lin(w, p + "cross_attn.to_q", bias: false, dtype: dtype)
        ckv = try Lin(w, p + "cross_attn.to_kv", bias: false, dtype: dtype)
        cout = try Lin(w, p + "cross_attn.to_out", bias: false, dtype: dtype)
        cqn = try RMS(w, p + "cross_attn.q_norm.gamma", eps: 1e-6, dtype: .float32)
        ckn = try RMS(w, p + "cross_attn.k_norm.gamma", eps: 1e-6, dtype: .float32)
        ff0 = try Lin(w, p + "ff.ff.0.proj", bias: true, dtype: dtype, biasDType: .float32)
        ff2 = try Lin(w, p + "ff.ff.2", bias: true, dtype: dtype, biasDType: .float32)
        scaleShiftGate = try w.take(p + "to_scale_shift_gate", dtype: .float32)
        // to_local_embed: Linear(257, 1536) -> SiLU -> Linear(1536, 1536); the inpainting inputs are zero for text2audio, so the
        // MLP collapses to a constant vector: the converter stores it (`local_embed_const`), the raw checkpoint computes it here.
        if w.has(p + "local_embed_const") {
            localEmb = try w.take(p + "local_embed_const", dtype: .float32).reshaped([1, 1, -1])
        } else {
            let l0 = try w.take(p + "to_local_embed.0.bias", dtype: .float32)
            _ = try w.take(p + "to_local_embed.0.weight")
            let l2 = try Lin(w, p + "to_local_embed.2", bias: true, dtype: .float32)
            localEmb = l2(silu(l0.reshaped([1, 1, -1])))
        }
        eval(localEmb)
    }

    var arrays: [MLXArray] {
        var a = qkv.arrays + out.arrays + cq.arrays + ckv.arrays + cout.arrays + ff0.arrays + ff2.arrays
        a += [preNorm.weight, crossNorm.weight, ffNorm.weight, sqn.weight, skn.weight, cqn.weight, ckn.weight, scaleShiftGate, localEmb]
        return a
    }

    /// Cross-attention K / K_diff / V of the (projected) condition `c` `[1, Lc, 1536]`: `[1, 48, Lc, 64]` x2.
    func crossKV(_ c: MLXArray) -> (MLXArray, MLXArray) {
        let (b, lc) = (c.dim(0), c.dim(1))
        let parts = split(ckv(c), parts: 3, axis: -1)
        func heads(_ t: MLXArray) -> MLXArray { t.reshaped([b, lc, SA3.heads, SA3.headDim]).transposed(0, 2, 1, 3) }
        let k = ckn(heads(parts[0])), kd = ckn(heads(parts[1]))
        let v = heads(parts[2])
        return (concatenated([k, kd], axis: 1), concatenated([v, v], axis: 1))
    }

    /// `x` `[1, L, 1536]` (memory tokens first), `g` the layer's `[1, 9216]` global condition, `latentMask` `[1, L, 1]` (0 on the memory
    /// tokens) and `valueMask` `[1, 1, L, 1]` (0 on padded positions: the reference zeroes their V).
    func callAsFunction(
        _ x: MLXArray, g: MLXArray, ck: MLXArray, cv: MLXArray, cos: MLXArray, sin: MLXArray, latentMask: MLXArray, valueMask: MLXArray?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let ss = split((scaleShiftGate.asType(g.dtype) + g).reshaped([b, 1, -1]), parts: 6, axis: -1)
        let (scaleSelf, shiftSelf, gateSelf, scaleFF, shiftFF, gateFF) = (ss[0], ss[1], ss[2], ss[3], ss[4], ss[5])
        // self-attention: differential, fused q k v q_diff k_diff, qk RMSNorm, partial RoPE
        var h = preNorm(x) * (1 + scaleSelf) + shiftSelf
        let p = split(qkv(h), parts: 5, axis: -1)
        func heads(_ t: MLXArray) -> MLXArray { t.reshaped([b, l, SA3.heads, SA3.headDim]).transposed(0, 2, 1, 3) }
        let q = sa3ApplyRope(sqn(heads(p[0])), cos: cos, sin: sin), k = sa3ApplyRope(skn(heads(p[1])), cos: cos, sin: sin)
        var v = heads(p[2])
        let qd = sa3ApplyRope(sqn(heads(p[3])), cos: cos, sin: sin), kd = sa3ApplyRope(skn(heads(p[4])), cos: cos, sin: sin)
        if let m = valueMask { v = v * m.asType(v.dtype) }
        let scale = Float(1.0 / Double(SA3.headDim).squareRoot())
        var a = MLXFast.scaledDotProductAttention(
            queries: concatenated([q, qd], axis: 1), keys: concatenated([k, kd], axis: 1), values: concatenated([v, v], axis: 1), scale: scale, mask: .none)
        var halves = split(a, parts: 2, axis: 1)
        a = halves[0] - halves[1]
        h = out(a.transposed(0, 2, 1, 3).reshaped([b, l, SA3.embedDim]))
        var y = x + h * sigmoid(1 - gateSelf)
        // cross-attention to the 257 condition tokens
        let n = crossNorm(y)
        let cqp = split(cq(n), parts: 2, axis: -1)
        let cqs = concatenated([cqn(heads(cqp[0])), cqn(heads(cqp[1]))], axis: 1)
        a = MLXFast.scaledDotProductAttention(queries: cqs, keys: ck, values: cv, scale: scale, mask: .none)
        halves = split(a, parts: 2, axis: 1)
        a = halves[0] - halves[1]
        y = y + cout(a.transposed(0, 2, 1, 3).reshaped([b, l, SA3.embedDim]))
        // local conditioning (constant for text2audio; absent on the memory tokens)
        y = y + localEmb.asType(y.dtype) * latentMask.asType(y.dtype)
        // gated feed-forward: proj -> (value, gate) -> value * silu(gate) -> proj
        h = ffNorm(y) * (1 + scaleFF) + shiftFF
        let vg = split(ff0(h), parts: 2, axis: -1)
        h = ff2(vg[0] * silu(vg[1]))
        return y + h * sigmoid(1 - gateFF)
    }
}

/// The SA3 Medium DiT (1.45 B): `rf_denoiser`, 24 blocks, 64 memory tokens, adaLN global conditioning from `seconds_total` + timestep.
public final class SA3DiT {
    let dtype: DType
    public var precision: DiTPrecision
    let preprocess: Lin, postprocess: Lin
    let condEmbed0: Lin, condEmbed2: Lin, globalEmbed0: Lin, globalEmbed2: Lin
    let timeEmbed0: Lin, timeEmbed2: Lin
    let projectIn: Lin, projectOut: Lin
    let gce0: Lin, gce2: Lin
    let memory: MLXArray
    let invFreq: [Float]
    let layers: [SA3DiTLayer]

    /// `dtype`: how the unquantized weights are held (bf16 in converted directories, fp32 for the raw checkpoint).
    public init(_ w: Weights, weightDType dtype: DType, precision: DiTPrecision) throws {
        self.dtype = dtype
        self.precision = precision
        let p = "model.model."
        preprocess = try sa3Conv1x1(w, p + "preprocess_conv.weight", dtype: .float32)
        postprocess = try sa3Conv1x1(w, p + "postprocess_conv.weight", dtype: .float32)
        condEmbed0 = try Lin(w, p + "to_cond_embed.0", bias: false, dtype: dtype)
        condEmbed2 = try Lin(w, p + "to_cond_embed.2", bias: false, dtype: dtype)
        globalEmbed0 = try Lin(w, p + "to_global_embed.0", bias: false, dtype: dtype)
        globalEmbed2 = try Lin(w, p + "to_global_embed.2", bias: false, dtype: dtype)
        timeEmbed0 = try Lin(w, p + "to_timestep_embed.0", bias: true, dtype: .float32)
        timeEmbed2 = try Lin(w, p + "to_timestep_embed.2", bias: true, dtype: .float32)
        let t = p + "transformer."
        projectIn = try Lin(w, t + "project_in", bias: false, dtype: .float32)
        projectOut = try Lin(w, t + "project_out", bias: false, dtype: .float32)
        gce0 = try Lin(w, t + "global_cond_embedder.0", bias: true, dtype: dtype, biasDType: .float32)
        gce2 = try Lin(w, t + "global_cond_embedder.2", bias: true, dtype: dtype, biasDType: .float32)
        memory = try w.take(t + "memory_tokens", dtype: .float32)
        invFreq = hostFloats(try w.take(t + "rotary_pos_emb.inv_freq", dtype: .float32))
        var ls: [SA3DiTLayer] = []
        for i in 0 ..< SA3.depth { ls.append(try SA3DiTLayer(w, "\(t)layers.\(i).", dtype: dtype)) }
        layers = ls
        var all = preprocess.arrays + postprocess.arrays + condEmbed0.arrays + condEmbed2.arrays + globalEmbed0.arrays + globalEmbed2.arrays
        all += timeEmbed0.arrays + timeEmbed2.arrays + projectIn.arrays + projectOut.arrays + gce0.arrays + gce2.arrays + [memory]
        for l in ls { all += l.arrays }
        eval(all)
    }

    /// `bits` / `groupSize` are the job's (bits 0 = unchecked).
    public static func load(files: [URL], weightDType: DType, precision: DiTPrecision, groupSize: Int = QuantRules.groupSize, bits: Int = 0) throws -> SA3DiT {
        let w = try Weights(files: files, drop: { !$0.hasPrefix("model.model.") }, groupSize: groupSize, expectBits: bits > 0 ? bits : nil, model: "dit")
        return try SA3DiT(w, weightDType: weightDType, precision: precision)
    }

    var computeDType: DType { precision.dtype }

    /// The projected conditions of one prompt: `cross` `[1, 257, 768]`, `global` `[1, 768]`.
    public func condition(cross: MLXArray, global: MLXArray) -> SA3DiTCondition {
        let d = computeDType
        let c = condEmbed2(silu(condEmbed0(cross.asType(d))))
        let g = globalEmbed2(silu(globalEmbed0(global.asType(d))))
        var ks: [MLXArray] = [], vs: [MLXArray] = []
        for l in layers {
            let (k, v) = l.crossKV(c)
            ks.append(k)
            vs.append(v)
        }
        eval(ks + vs + [g])
        return SA3DiTCondition(global: g, keys: ks, values: vs)
    }

    /// One velocity: `x` `[1, 256, T]` (the latent), `t` the noise level, `valid` the number of non-padded latent positions
    /// (nil = all). Returns `[1, 256, T]` in the compute dtype.
    public func velocity(_ x: MLXArray, t: Float, condition c: SA3DiTCondition, valid: Int? = nil, hiddenTap: ((Int, MLXArray) -> Void)? = nil) -> MLXArray {
        let d = computeDType
        let tl = x.dim(2)
        let l = tl + SA3.memoryTokens
        // timestep embedding (host features), added to the global embedding
        let feats = MLXArray(sa3ExpoFourier(t)).reshaped([1, -1]).asType(d)
        let te = timeEmbed2(silu(timeEmbed0(feats)))
        let g = gce2(silu(gce0(c.global + te)))
        // input: x + preprocess(x), channels last
        let xl = x.transposed(0, 2, 1).asType(d)
        var h = projectIn(preprocess(xl) + xl)
        h = concatenated([memory.asType(d).reshaped([1, SA3.memoryTokens, -1]), h], axis: 1)
        let rt = sa3RopeTables(length: l, invFreq: invFreq)
        let latentMask = concatenated([MLXArray.zeros([1, SA3.memoryTokens, 1]), MLXArray.ones([1, tl, 1])], axis: 1)
        var valueMask: MLXArray?
        if let v = valid, v < tl {
            valueMask = concatenated([MLXArray.ones([1, SA3.memoryTokens]), MLXArray.ones([1, v]), MLXArray.zeros([1, tl - v])], axis: 1).reshaped([1, 1, l, 1])
        }
        for (i, layer) in layers.enumerated() {
            h = layer(h, g: g, ck: c.keys[i], cv: c.values[i], cos: rt.cos, sin: rt.sin, latentMask: latentMask, valueMask: valueMask)
            hiddenTap?(i, h)
        }
        h = projectOut(h[0..., SA3.memoryTokens..., 0...])
        h = postprocess(h) + h
        return h.transposed(0, 2, 1)
    }
}

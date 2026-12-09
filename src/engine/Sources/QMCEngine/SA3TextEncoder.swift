import Foundation
import MLX
import MLXNN
import Tokenizers

/// The T5Gemma-b-b-ul2 encoder (12 layers, 768, 12 heads of 64, GeGLU 2048, Gemma RMSNorm `x * (1 + w)`, RoPE 1e4,
/// attention-logit softcap 50, bidirectional, key padding mask), as `transformers`' `T5GemmaEncoderModel.last_hidden_state`.
/// Weights are bf16 on disk. The reference runs them in bf16; here the compute dtype is the activation dtype (`fp32` default).
public final class SA3TextEncoder {
    struct Layer {
        let q: Lin, k: Lin, v: Lin, o: Lin
        let preAttn: MLXArray, postAttn: MLXArray, preFF: MLXArray, postFF: MLXArray
        let gate: Lin, up: Lin, down: Lin
    }

    static let hidden = 768, heads = 12, headDim = 64, layerCount = 12
    static let eps: Float = 1e-6
    static let softcap: Float = 50
    static let prefix = "model.encoder."

    let embed: MLXArray  // [256000, 768]
    let normWeight: MLXArray
    let layers: [Layer]
    let cos: MLXArray, sin: MLXArray

    /// `dtype`: how unquantized weights are held (bf16 as shipped, or fp32).
    public init(_ w: Weights, dtype: DType) throws {
        let p = Self.prefix
        embed = try w.take(p + "embed_tokens.weight", dtype: dtype)
        normWeight = try w.take(p + "norm.weight", dtype: .float32)
        var ls: [Layer] = []
        for i in 0 ..< Self.layerCount {
            let l = "\(p)layers.\(i)."
            ls.append(Layer(
                q: try Lin(w, l + "self_attn.q_proj", bias: false, dtype: dtype), k: try Lin(w, l + "self_attn.k_proj", bias: false, dtype: dtype),
                v: try Lin(w, l + "self_attn.v_proj", bias: false, dtype: dtype), o: try Lin(w, l + "self_attn.o_proj", bias: false, dtype: dtype),
                preAttn: try w.take(l + "pre_self_attn_layernorm.weight", dtype: .float32), postAttn: try w.take(l + "post_self_attn_layernorm.weight", dtype: .float32),
                preFF: try w.take(l + "pre_feedforward_layernorm.weight", dtype: .float32), postFF: try w.take(l + "post_feedforward_layernorm.weight", dtype: .float32),
                gate: try Lin(w, l + "mlp.gate_proj", bias: false, dtype: dtype), up: try Lin(w, l + "mlp.up_proj", bias: false, dtype: dtype),
                down: try Lin(w, l + "mlp.down_proj", bias: false, dtype: dtype)))
        }
        layers = ls
        let t = ropeTables(length: SA3.promptTokens, headDim: Self.headDim, base: 10000)
        cos = t.cos
        sin = t.sin
        var all = [embed, normWeight]
        for l in ls { all += l.q.arrays + l.k.arrays + l.v.arrays + l.o.arrays + l.gate.arrays + l.up.arrays + l.down.arrays + [l.preAttn, l.postAttn, l.preFF, l.postFF] }
        eval(all)
    }

    /// Gemma RMSNorm: normalize in fp32, scale by `1 + w`, cast back.
    static func gemmaNorm(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let n = x32 * rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + eps)
        return (n * (1 + w)).asType(x.dtype)
    }

    /// `ids` `[1, L]` int32, `mask` `[1, L]` (1 = real token) -> `[1, L, 768]` after the final norm. `dtype` is the compute dtype.
    public func callAsFunction(ids: MLXArray, mask: MLXArray, dtype: DType = .float32) -> MLXArray {
        let (b, l) = (ids.dim(0), ids.dim(1))
        var x = embed[ids].asType(dtype)
        x = x * MLXArray(Float(Self.hidden).squareRoot()).asType(dtype)
        let addMask = ((1 - mask.asType(.float32)) * Float(-1e9)).reshaped([b, 1, 1, l])
        let cs = cos[0..., 0..., ..<l, 0...], sn = sin[0..., 0..., ..<l, 0...]
        let scale = Float(1.0 / Double(64).squareRoot())
        for ly in layers {
            var h = Self.gemmaNorm(x, ly.preAttn)
            var q = ly.q(h).reshaped([b, l, Self.heads, Self.headDim]).transposed(0, 2, 1, 3)
            var k = ly.k(h).reshaped([b, l, Self.heads, Self.headDim]).transposed(0, 2, 1, 3)
            let v = ly.v(h).reshaped([b, l, Self.heads, Self.headDim]).transposed(0, 2, 1, 3)
            q = applyRope(q, cos: cs, sin: sn)
            k = applyRope(k, cos: cs, sin: sn)
            // eager attention with logit softcapping (the fused SDPA has no softcap)
            var s = matmul(q.asType(.float32), k.asType(.float32).transposed(0, 1, 3, 2)) * scale
            s = tanh(s / Self.softcap) * Self.softcap + addMask
            let p = softmax(s, axis: -1).asType(v.dtype)
            let a = matmul(p, v).transposed(0, 2, 1, 3).reshaped([b, l, Self.heads * Self.headDim])
            h = Self.gemmaNorm(ly.o(a), ly.postAttn)
            x = x + h
            h = Self.gemmaNorm(x, ly.preFF)
            h = ly.down(geluApproximate(ly.gate(h)) * ly.up(h))
            x = x + Self.gemmaNorm(h, ly.postFF)
        }
        return Self.gemmaNorm(x, normWeight)
    }
}

/// The tokenizer of the prompt conditioner: `max_length` 256, truncated, padded with id 0, no special tokens (as the reference).
public struct SA3Tokenizer {
    let tok: any Tokenizer
    /// `files`: `tokenizer.json` and `tokenizer_config.json`, keyed by those names.
    public init(files: ModelFiles) throws { tok = try TokenizerLoading.tokenizer(files) }
    public init(directory: URL) throws { try self.init(files: try ModelFiles(directory: directory, recursive: false)) }

    /// `(ids, mask)`, both `[256]`.
    public func encode(_ prompt: String) -> (ids: [Int32], mask: [Int32]) {
        var ids = tok.encode(text: prompt, addSpecialTokens: false).prefix(SA3.promptTokens).map(Int32.init)
        let n = ids.count
        ids += [Int32](repeating: 0, count: SA3.promptTokens - n)
        return (ids, (0 ..< SA3.promptTokens).map { $0 < n ? 1 : 0 })
    }
}

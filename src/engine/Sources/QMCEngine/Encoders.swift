import Foundation
import MLX
import MLXNN

// MARK: - Qwen3-style transformer block (text encoder, lyric/timbre encoders, FSQ detokenizer)

public enum AttnMask {
    case none
    case causal
    case array(MLXArray)

    var mode: MLXFast.ScaledDotProductAttentionMaskMode {
        switch self {
        case .none: return .none
        case .causal: return .causal
        case .array(let a): return .array(a)
        }
    }
}

/// `AceStepEncoderLayer` / `Qwen3DecoderLayer`: pre-norm GQA attention with per-head q/k RMSNorm and rotate-half
/// RoPE, then a SwiGLU MLP. The same weights layout serves Qwen3-Embedding and the ACE-Step encoder layers.
public final class Qwen3Block {
    let inNorm: RMS, postNorm: RMS, qNorm: RMS, kNorm: RMS
    let q: Lin, k: Lin, v: Lin, o: Lin
    let gate: Lin, up: Lin, down: Lin
    let heads: Int, kvHeads: Int, headDim: Int

    public init(_ w: Weights, _ p: String, heads: Int, kvHeads: Int, headDim: Int, eps: Float, dtype: DType) throws {
        inNorm = try RMS(w, p + ".input_layernorm.weight", eps: eps, dtype: dtype)
        postNorm = try RMS(w, p + ".post_attention_layernorm.weight", eps: eps, dtype: dtype)
        qNorm = try RMS(w, p + ".self_attn.q_norm.weight", eps: eps, dtype: dtype)
        kNorm = try RMS(w, p + ".self_attn.k_norm.weight", eps: eps, dtype: dtype)
        q = try Lin(w, p + ".self_attn.q_proj", bias: false, dtype: dtype)
        k = try Lin(w, p + ".self_attn.k_proj", bias: false, dtype: dtype)
        v = try Lin(w, p + ".self_attn.v_proj", bias: false, dtype: dtype)
        o = try Lin(w, p + ".self_attn.o_proj", bias: false, dtype: dtype)
        gate = try Lin(w, p + ".mlp.gate_proj", bias: false, dtype: dtype)
        up = try Lin(w, p + ".mlp.up_proj", bias: false, dtype: dtype)
        down = try Lin(w, p + ".mlp.down_proj", bias: false, dtype: dtype)
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = headDim
    }

    public func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray, mask: AttnMask) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let n = inNorm(x)
        var qq = qNorm(q(n).reshaped([b, l, heads, headDim])).transposed(0, 2, 1, 3)
        var kk = kNorm(k(n).reshaped([b, l, kvHeads, headDim])).transposed(0, 2, 1, 3)
        let vv = v(n).reshaped([b, l, kvHeads, headDim]).transposed(0, 2, 1, 3)
        qq = applyRope(qq, cos: cos, sin: sin)
        kk = applyRope(kk, cos: cos, sin: sin)
        let rep = heads / kvHeads
        let a = MLXFast.scaledDotProductAttention(
            queries: qq, keys: repeatKV(kk, rep: rep), values: repeatKV(vv, rep: rep),
            scale: 1.0 / Float(headDim).squareRoot(), mask: mask.mode)
        var h = x + o(a.transposed(0, 2, 1, 3).reshaped([b, l, heads * headDim]))
        let m = postNorm(h)
        h = h + down(silu(gate(m)) * up(m))
        return h
    }
}

// MARK: - Text encoder (Qwen3-Embedding-0.6B)

/// `Qwen3Model.forward(input_ids).last_hidden_state` (causal, final norm applied) and the bare embedding table used
/// for the lyrics. `dtype` is the compute dtype (fp32 matches the torch fp32 reference).
public final class Qwen3TextEncoder {
    let embed: MLXArray
    let blocks: [Qwen3Block]
    let norm: RMS
    let headDim = 128
    let theta = 1_000_000.0

    public convenience init(directory: URL, dtype: DType = .float32) throws {
        try self.init(files: try ModelFiles(directory: directory, recursive: false), dtype: dtype)
    }

    /// `files`: the text_encoder part keyed relative to it (`model-0000N.safetensors`).
    public init(files: ModelFiles, dtype: DType = .float32) throws {
        let w = try Weights(files: try files.requiredURLs(under: "", suffix: ".safetensors"))
        embed = try w.take("embed_tokens.weight", dtype: dtype)
        var bs: [Qwen3Block] = []
        for i in 0 ..< 28 {
            bs.append(try Qwen3Block(w, "layers.\(i)", heads: 16, kvHeads: 8, headDim: 128, eps: 1e-6, dtype: dtype))
        }
        blocks = bs
        norm = try RMS(w, "norm.weight", eps: 1e-6, dtype: dtype)
    }

    public func embedTokens(_ ids: MLXArray) -> MLXArray { embed[ids] }

    /// `ids` `[1, L]` int32 -> `[1, L, 1024]`.
    public func hiddenStates(_ ids: MLXArray) -> MLXArray {
        var h = embed[ids]
        let (c, s) = ropeTables(length: ids.dim(1), headDim: headDim, base: theta)
        for b in blocks { h = b(h, cos: c, sin: s, mask: .causal) }
        return norm(h)
    }
}

// MARK: - Condition encoder

/// Encoder stack of the ACE-Step conditioner (`AceStepLyricEncoder`, `AceStepTimbreEncoder`, detokenizer layers):
/// bidirectional, sliding/full alternation by layer index, window 128.
final class EncoderStack {
    let blocks: [Qwen3Block]
    let types: [String]
    let window: Int
    let useSliding: Bool
    let headDim: Int
    let theta: Double

    init(_ w: Weights, prefix: String, count: Int, cfg: ACEConfig, dtype: DType) throws {
        var bs: [Qwen3Block] = []
        for i in 0 ..< count {
            bs.append(try Qwen3Block(
                w, "\(prefix).layers.\(i)", heads: cfg.encoderNumAttentionHeads, kvHeads: cfg.encoderNumKeyValueHeads,
                headDim: cfg.headDim, eps: cfg.rmsNormEps, dtype: dtype))
        }
        blocks = bs
        types = Array(cfg.layerTypes.prefix(count))
        window = cfg.slidingWindow
        useSliding = cfg.useSlidingWindow
        headDim = cfg.headDim
        theta = cfg.ropeTheta
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let l = x.dim(1)
        let (c, s) = ropeTables(length: l, headDim: headDim, base: theta)
        // A window of 128 on either side covers every pair when L <= window + 1: no mask needed.
        let slide: AttnMask = (useSliding && l > window + 1)
            ? .array(slidingWindowMask(length: l, window: window, dtype: x.dtype)) : .none
        var h = x
        for (i, b) in blocks.enumerated() {
            h = b(h, cos: c, sin: s, mask: types[i] == "sliding_attention" ? slide : .none)
        }
        return h
    }
}

/// `AceStepConditionEncoder`: text projector + lyric encoder + timbre encoder, packed as
/// `[lyric | timbre | text]` along the sequence axis (`pack_sequences` twice; every mask is all ones for a single
/// request, so the stable sort is the identity).
public final class ConditionEncoder {
    let textProjector: Lin
    let lyricEmbed: Lin
    let lyricStack: EncoderStack
    let lyricNorm: RMS
    let timbreEmbed: Lin
    let timbreSpecial: MLXArray
    let timbreStack: EncoderStack
    let timbreNorm: RMS
    public let nullConditionEmbedding: MLXArray

    public init(_ w: Weights, cfg: ACEConfig, dtype: DType = .float32) throws {
        textProjector = try Lin(w, "encoder.text_projector", bias: false, dtype: dtype)
        lyricEmbed = try Lin(w, "encoder.lyric_encoder.embed_tokens", bias: true, dtype: dtype)
        lyricStack = try EncoderStack(w, prefix: "encoder.lyric_encoder", count: cfg.numLyricEncoderHiddenLayers, cfg: cfg, dtype: dtype)
        lyricNorm = try RMS(w, "encoder.lyric_encoder.norm.weight", eps: cfg.rmsNormEps, dtype: dtype)
        timbreEmbed = try Lin(w, "encoder.timbre_encoder.embed_tokens", bias: true, dtype: dtype)
        timbreSpecial = try w.take("encoder.timbre_encoder.special_token", dtype: dtype)
        timbreStack = try EncoderStack(w, prefix: "encoder.timbre_encoder", count: cfg.numTimbreEncoderHiddenLayers, cfg: cfg, dtype: dtype)
        timbreNorm = try RMS(w, "encoder.timbre_encoder.norm.weight", eps: cfg.rmsNormEps, dtype: dtype)
        nullConditionEmbedding = try w.take("null_condition_emb", dtype: dtype)
    }

    public func projectText(_ textHidden: MLXArray) -> MLXArray { textProjector(textHidden) }

    public func encodeLyrics(_ lyricEmbeds: MLXArray) -> MLXArray {
        lyricNorm(lyricStack(lyricEmbed(lyricEmbeds)))
    }

    /// `refer` `[1, T, 64]` (the silence latent for text2music) -> `[1, 1, 2048]`.
    public func encodeTimbre(_ refer: MLXArray) -> MLXArray {
        let e = timbreEmbed(refer)
        let x = concatenated([broadcast(timbreSpecial, to: [e.dim(0), 1, e.dim(2)]), e], axis: 1)
        let h = timbreNorm(timbreStack(x))
        return h[0..., 0 ..< 1, 0...]
    }

    public func callAsFunction(textHidden: MLXArray, lyricEmbeds: MLXArray, refer: MLXArray) -> MLXArray {
        concatenated([encodeLyrics(lyricEmbeds), encodeTimbre(refer), projectText(textHidden)], axis: 1)
    }
}

// MARK: - FSQ codes -> 25 Hz hints

/// Planner codes (5 Hz, 0 ..< 64000) -> `[1, 5N, 64]` latent hints: `ResidualFSQ.get_output_from_indices` (one
/// quantizer, levels [8,8,8,5,5,5]) then `AudioTokenDetokenizer`.
public final class Detokenizer {
    let levels: [Int]
    let projectOut: Lin
    let embed: Lin
    let special: MLXArray  // [1, 5, D]
    let stack: EncoderStack
    let norm: RMS
    let projOut: Lin
    let pool: Int

    public init(_ w: Weights, cfg: ACEConfig, dtype: DType = .float32) throws {
        levels = cfg.fsqInputLevels
        pool = cfg.poolWindowSize
        projectOut = try Lin(w, "tokenizer.quantizer.project_out", bias: true, dtype: dtype)
        embed = try Lin(w, "detokenizer.embed_tokens", bias: true, dtype: dtype)
        special = try w.take("detokenizer.special_tokens", dtype: dtype)
        stack = try EncoderStack(w, prefix: "detokenizer", count: cfg.numAttentionPoolerHiddenLayers, cfg: cfg, dtype: dtype)
        norm = try RMS(w, "detokenizer.norm.weight", eps: cfg.rmsNormEps, dtype: dtype)
        projOut = try Lin(w, "detokenizer.proj_out", bias: true, dtype: dtype)
    }

    /// FSQ digits for `codes` `[N]` -> quantized `[1, N, 2048]`.
    public func quantize(codes: [Int32]) -> MLXArray {
        var basis = [Int32](repeating: 1, count: levels.count)
        for i in 1 ..< levels.count { basis[i] = basis[i - 1] * Int32(levels[i - 1]) }
        var digits = [Float](repeating: 0, count: codes.count * levels.count)
        for (n, c) in codes.enumerated() {
            for j in 0 ..< levels.count {
                let level = (c / basis[j]) % Int32(levels[j])
                // ResidualFSQ builds its FSQ layers with preserve_symmetry=True: level * (2 / (L - 1)) - 1
                digits[n * levels.count + j] = Float(level) * (Float(2) / Float(levels[j] - 1)) - 1
            }
        }
        let x = MLXArray(digits, [1, codes.count, levels.count])
        return projectOut(x.asType(projectOut.weight.dtype))
    }

    /// `quantized` `[1, N, 2048]` -> `[1, N * 5, 64]`.
    public func callAsFunction(quantized: MLXArray) -> MLXArray {
        let n = quantized.dim(1)
        var x = embed(quantized)  // [1, N, D]
        x = broadcast(x.expandedDimensions(axis: 2), to: [1, n, pool, x.dim(2)])
        x = x + special.reshaped([1, 1, pool, special.dim(2)])
        x = x.reshaped([n, pool, x.dim(3)])  // (b t) p c
        x = stack(x)
        x = projOut(norm(x))  // [n, 5, 64]
        return x.reshaped([1, n * pool, x.dim(2)])
    }

    public func callAsFunction(codes: [Int32]) -> MLXArray {
        self(quantized: quantize(codes: codes))
    }
}

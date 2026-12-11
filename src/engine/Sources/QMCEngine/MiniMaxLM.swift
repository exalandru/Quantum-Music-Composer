import Foundation
import MLX
import MLXNN

// MiniMax Music 3 global language model: the stock Qwen3-8B of `language_model/` (diffusers @ dafe3733 drives it through
// `Qwen3ForCausalLM.model(inputs_embeds, past_key_values)` and `lm_head`, `encoders.py:208-330`), implemented on our own because the AR loop
//  - enters with EMBEDDINGS (the prompt, then a summed frame embedding), not token ids, at batch 2 (CFG rows [conditional, unconditional]),
//  - needs the post-final-norm hidden of the last position, and the head only on the 16 385 ids the sampler can ever see.
//
// Facts (the goldens decide, tests/MiniMaxARTests):
//  - 36 layers, hidden 4096, 32 query / 8 KV heads (GQA, kv-major grouping inside SDPA), head_dim 128, FFN 12288 SwiGLU, RMSNorm eps 1e-6.
//  - q_norm / k_norm: RMSNorm over head_dim on the heads, BEFORE RoPE.
//  - RoPE: non-interleaved NeoX (rotate-half), theta 1e6 from `rope_parameters`, no scaling; tables built on the host (see `ropeTables`).
//  - No bias anywhere, tie_word_embeddings false. Positions beyond `max_position_embeddings` (10 240) are untrained territory; the reference does not
//    cap them (the owner kept the reference limits: 5000 prompt tokens + 9000 frames), neither do we: the KV cache is sized prompt + frames.
//  - Weights stay in the checkpoint dtype (bf16) and are cast to the activation dtype at use (`Lin`): fp32 compute on bf16 bytes is bit-identical
//    to the reference's fp32 pipeline (which loads the same bf16 files into fp32) without holding a 34 GB copy.

/// Constants of the MiniMax Music 3 AR stage (`encoders.py:37-48`).
public enum MiniMaxAR {
    public static let audioCodeOffset = 151_675
    public static let semanticVocab = 16_384
    public static let eosID = 151_670
    public static let audioCFGToken = 151_654
    public static let codebooks = 8
    public static let audioVocab = 1024
    public static let hidden = 4096
    public static let cfgScale: Float = 1.5
    public static let cfgTopK = 50
    public static let samplerTopK = 50
    /// `max_position_embeddings` of the LM: what it was trained on (informational, not enforced).
    public static let trainedPositions = 10_240
    /// The ids the sampler can ever see: the 16 384 semantic codes, then EOS (the order of the goldens' `global_*` tensors).
    public static let allowedIDs: [Int32] = (0 ..< semanticVocab).map { Int32(audioCodeOffset + $0) } + [Int32(eosID)]
    /// Index of EOS inside `allowedIDs`.
    public static let eosIndex = semanticVocab
}

public struct MiniMaxLMConfig: Decodable {
    public let hiddenSize: Int, intermediateSize: Int, numHiddenLayers: Int, numAttentionHeads: Int, numKeyValueHeads: Int, headDim: Int
    public let rmsNormEps: Float, vocabSize: Int, tieWordEmbeddings: Bool, attentionBias: Bool
    public let ropeTheta: Double
    public let maxPositionEmbeddings: Int

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads", headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps", vocabSize = "vocab_size", tieWordEmbeddings = "tie_word_embeddings", attentionBias = "attention_bias"
        case ropeParameters = "rope_parameters", maxPositionEmbeddings = "max_position_embeddings", layerTypes = "layer_types"
        case slidingWindow = "sliding_window"
    }

    struct RopeParameters: Decodable {
        let ropeTheta: Double
        let ropeType: String
        enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta", ropeType = "rope_type" }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        tieWordEmbeddings = try c.decode(Bool.self, forKey: .tieWordEmbeddings)
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        let rp = try c.decode(RopeParameters.self, forKey: .ropeParameters)
        guard rp.ropeType == "default" else { throw QMCError.config("rope_type \(rp.ropeType): only the default (unscaled) RoPE is ported") }
        ropeTheta = rp.ropeTheta
        let types = try c.decode([String].self, forKey: .layerTypes)
        guard types.allSatisfy({ $0 == "full_attention" }) else { throw QMCError.config("layer_types: only full attention is ported") }
        if let w = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) { throw QMCError.config("sliding_window \(w) is not ported") }
    }

    public static func load(_ url: URL) throws -> MiniMaxLMConfig {
        let c = try JSONDecoder().decode(MiniMaxLMConfig.self, from: Data(contentsOf: url))
        guard c.hiddenSize == MiniMaxAR.hidden, c.numHiddenLayers == 36, c.numAttentionHeads == 32, c.numKeyValueHeads == 8, c.headDim == 128,
            c.intermediateSize == 12288, !c.tieWordEmbeddings, !c.attentionBias, c.ropeTheta == 1e6, c.rmsNormEps == 1e-6
        else { throw QMCError.config("language_model/config.json is not the MiniMax Music 3 Qwen3-8B shape") }
        return c
    }
}

/// Pre-allocated K/V store of one layer: `[batch, kvHeads, capacity, headDim]`, filled in place (no regrowth, unlike `HeartKVCache`).
public final class MiniMaxKVCache {
    private(set) var keys: MLXArray
    private(set) var values: MLXArray
    public private(set) var offset = 0
    public let capacity: Int

    init(batch: Int, kvHeads: Int, capacity: Int, headDim: Int, dtype: DType) {
        self.capacity = capacity
        keys = MLXArray.zeros([batch, kvHeads, capacity, headDim], dtype: dtype)
        values = MLXArray.zeros([batch, kvHeads, capacity, headDim], dtype: dtype)
    }

    func update(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        let t = k.dim(2), prev = offset
        precondition(prev + t <= capacity, "KV cache overflow: \(prev + t) > \(capacity)")
        keys[0..., 0..., prev ..< (prev + t), 0...] = k.asType(keys.dtype)
        values[0..., 0..., prev ..< (prev + t), 0...] = v.asType(values.dtype)
        offset = prev + t
        return (keys[0..., 0..., ..<offset, 0...], values[0..., 0..., ..<offset, 0...])
    }
}

public final class MiniMaxGlobalLM {
    struct Layer {
        let inputNorm: MLXArray, postNorm: MLXArray, qNorm: MLXArray, kNorm: MLXArray
        let q: Lin, k: Lin, v: Lin, o: Lin
        let gate: Lin, up: Lin, down: Lin
    }

    public let config: MiniMaxLMConfig
    /// Activation dtype (fp32 in the tight parity tests: the weights are cast at use; bf16 in the product until measured otherwise).
    public var compute: DType
    let embed: MLXArray  // [vocab, 4096] checkpoint dtype
    let layers: [Layer]
    let finalNorm: MLXArray
    /// `lm_head` restricted to `MiniMaxAR.allowedIDs`: [16385, 4096]. Everything else is masked to -inf by the reference, so the slice is exact.
    let head: Lin
    private var ropeCos: MLXArray, ropeSin: MLXArray
    private var ropeLength: Int
    /// TEST ONLY (mutation witness): interleaved-pair RoPE instead of the checkpoint's rotate-half.
    var ropeInterleaved = false

    /// `directory`: the raw `language_model/` folder (4 bf16 shards + config.json). Quantised Linears (`.scales` siblings) are honoured by `Lin`;
    /// the embedding and the head stay in the checkpoint dtype.
    public convenience init(directory: URL, compute: DType = .bfloat16) throws {
        try self.init(
            config: MiniMaxLMConfig.load(directory.appendingPathComponent("config.json")), files: safetensorsShards(in: directory), compute: compute)
    }

    public init(config c: MiniMaxLMConfig, files: [URL], compute: DType, groupSize: Int = QuantRules.groupSize) throws {
        config = c
        self.compute = compute
        let w = try Weights(files: files, groupSize: groupSize, model: "language_model")
        let wd = DType.bfloat16
        let p = "model."
        embed = try w.take(p + "embed_tokens.weight")
        var ls: [Layer] = []
        for i in 0 ..< c.numHiddenLayers {
            let q = "\(p)layers.\(i)."
            ls.append(Layer(
                inputNorm: try w.take(q + "input_layernorm.weight"), postNorm: try w.take(q + "post_attention_layernorm.weight"),
                qNorm: try w.take(q + "self_attn.q_norm.weight"), kNorm: try w.take(q + "self_attn.k_norm.weight"),
                q: try Lin(w, q + "self_attn.q_proj", bias: false, dtype: wd), k: try Lin(w, q + "self_attn.k_proj", bias: false, dtype: wd),
                v: try Lin(w, q + "self_attn.v_proj", bias: false, dtype: wd), o: try Lin(w, q + "self_attn.o_proj", bias: false, dtype: wd),
                gate: try Lin(w, q + "mlp.gate_proj", bias: false, dtype: wd), up: try Lin(w, q + "mlp.up_proj", bias: false, dtype: wd),
                down: try Lin(w, q + "mlp.down_proj", bias: false, dtype: wd)))
        }
        layers = ls
        finalNorm = try w.take(p + "norm.weight")
        if w.has("lm_head.scales") { throw QMCError.config("a quantised lm_head is not supported (the converter keeps the head in bf16)") }
        let full = try w.take("lm_head.weight")
        if full.dim(0) == MiniMaxAR.allowedIDs.count && full.dim(1) == MiniMaxAR.hidden {
            head = Lin(weight: full)  // already sliced by the converter (rows in `allowedIDs` order)
        } else {
            guard full.dim(0) >= MiniMaxAR.audioCodeOffset + MiniMaxAR.semanticVocab else { throw QMCError.shape("lm_head \(full.shape)") }
            head = Lin(weight: contiguous(take(full, MLXArray(MiniMaxAR.allowedIDs), axis: 0)))
        }
        (ropeCos, ropeSin) = ropeTables(length: 1, headDim: c.headDim, base: c.ropeTheta)
        ropeLength = 1
        var all = [embed, finalNorm] + head.arrays
        for l in ls {
            all += [l.inputNorm, l.postNorm, l.qNorm, l.kNorm]
            for lin in [l.q, l.k, l.v, l.o, l.gate, l.up, l.down] { all += lin.arrays }
        }
        eval(all)
    }

    /// Only the `embed_tokens` table of a raw `language_model/` folder (the depth decoder's semantic-code embedding needs it without the 17 GB LM).
    public static func loadEmbedTable(directory: URL) throws -> MLXArray {
        let idx = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("model.safetensors.index.json"))) as? [String: Any]
        guard let map = idx?["weight_map"] as? [String: String], let shard = map["model.embed_tokens.weight"] else { throw QMCError.missingWeight("model.embed_tokens.weight") }
        guard let t = try loadSafetensors(directory.appendingPathComponent(shard))["model.embed_tokens.weight"] else { throw QMCError.missingWeight("model.embed_tokens.weight") }
        eval(t)
        return t
    }

    // MARK: Embedding / head

    /// `embed_tokens`: ids (any shape) -> `[..., 4096]` in the activation dtype.
    public func embedTokens(_ ids: MLXArray) -> MLXArray {
        take(embed, ids.asType(.int32), axis: 0).asType(compute)
    }

    /// Logits over `MiniMaxAR.allowedIDs` for the last hidden `[B, 4096]` -> `[B, 16385]` fp32 (the reference's `lm_head(h).float()`).
    public func logits(_ lastHidden: MLXArray) -> MLXArray {
        head(lastHidden.asType(compute)).asType(.float32)
    }

    // MARK: Cache

    public func newCaches(batch: Int, capacity: Int) -> [MiniMaxKVCache] {
        ensureRope(capacity)
        return layers.map { _ in MiniMaxKVCache(batch: batch, kvHeads: config.numKeyValueHeads, capacity: capacity, headDim: config.headDim, dtype: compute) }
    }

    private func ensureRope(_ length: Int) {
        guard length > ropeLength else { return }
        (ropeCos, ropeSin) = ropeTables(length: length, headDim: config.headDim, base: config.ropeTheta)
        ropeLength = length
    }

    private func rope(_ x: MLXArray, start: Int) -> MLXArray {
        let l = x.dim(2)
        let c = ropeCos[0..., 0..., start ..< (start + l), 0...], s = ropeSin[0..., 0..., start ..< (start + l), 0...]
        if !ropeInterleaved { return applyRope(x, cos: c, sin: s) }
        let (b, h, d) = (x.dim(0), x.dim(1), x.dim(3))
        let xf = x.asType(.float32).reshaped([b, h, l, d / 2, 2])
        let ch = c[.ellipsis, ..<(d / 2)], sh = s[.ellipsis, ..<(d / 2)]
        let x0 = xf[.ellipsis, 0], x1 = xf[.ellipsis, 1]
        return stacked([x0 * ch - x1 * sh, x1 * ch + x0 * sh], axis: -1).reshaped([b, h, l, d]).asType(x.dtype)
    }

    private func rms(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: w.dtype == x.dtype ? w : w.asType(x.dtype), eps: config.rmsNormEps)
    }

    // MARK: Forward

    /// `inputs_embeds` `[B, L, 4096]` -> post-final-norm hidden `[B, L, 4096]`; K/V are appended to `caches` at their offset (prefill: L > 1 on
    /// an empty cache, decode: L = 1). `onLayer(i, x)` sees each layer's output (parity tests).
    public func forward(_ embeds: MLXArray, caches: [MiniMaxKVCache], onLayer: ((Int, MLXArray) -> Void)? = nil) -> MLXArray {
        let (b, l) = (embeds.dim(0), embeds.dim(1))
        let c = config, hd = c.headDim
        let start = caches[0].offset
        precondition(l == 1 || start == 0, "multi-token calls are prefill on an empty cache")
        ensureRope(start + l)
        let scale = 1 / Float(hd).squareRoot()
        var x = embeds.asType(compute)
        for (i, ly) in layers.enumerated() {
            let n = rms(x, ly.inputNorm)
            let q = rms(ly.q(n).reshaped([b, l, c.numAttentionHeads, hd]), ly.qNorm).transposed(0, 2, 1, 3)
            let k = rms(ly.k(n).reshaped([b, l, c.numKeyValueHeads, hd]), ly.kNorm).transposed(0, 2, 1, 3)
            let v = ly.v(n).reshaped([b, l, c.numKeyValueHeads, hd]).transposed(0, 2, 1, 3)
            let (ck, cv) = caches[i].update(rope(k, start: start), v)
            let a = MLXFast.scaledDotProductAttention(queries: rope(q, start: start), keys: ck, values: cv, scale: scale, mask: l > 1 ? .causal : .none)
            x = x + ly.o(a.transposed(0, 2, 1, 3).reshaped([b, l, c.numAttentionHeads * hd]))
            let m = rms(x, ly.postNorm)
            x = x + ly.down(silu(ly.gate(m)) * ly.up(m))
            onLayer?(i, x)
        }
        return rms(x, finalNorm)
    }
}

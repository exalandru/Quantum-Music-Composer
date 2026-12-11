import Foundation
import MLX
import MLXNN

// MiniMax Music 3 local LM = `rvq_depth_decoder` (diffusers @ dafe3733 `minimax_music3_rvq_depth_decoder.py:63-142`, driver `encoders.py:151-175`):
// 4 pre-norm blocks (16 heads x 256, causal full attention, SwiGLU 6144), learned position embedding, NO RoPE, NO cache (the whole <= 8-long sequence
// is re-run per codebook), a `projection` in front, 7 `audio_heads`, and the residual-code table `audio_embeddings` [7 x 1024, 4096]
// (code c of codebook i lives at row `(i - 1) * 1024 + c`).

public final class MiniMaxDepthDecoder {
    public static let layerCount = 4, heads = 16, headDim = 256
    struct Layer {
        let inputNorm: MLXArray, postNorm: MLXArray
        let q: Lin, k: Lin, v: Lin, o: Lin
        let gate: Lin, up: Lin, down: Lin
    }

    public var compute: DType
    let audioEmbeddings: MLXArray  // [7168, 4096]
    let projection: Lin
    let posEmbedding: MLXArray  // [16, 4096]
    let layers: [Layer]
    let norm: MLXArray
    let audioHeads: [Lin]
    /// TEST ONLY (mutation witness): the stride of the `(i - 1) * 1024` row offset of `audio_embeddings`.
    var residualOffsetStride = MiniMaxAR.audioVocab
    static let eps: Float = 1e-6

    /// `rvq_depth_decoder/diffusion_pytorch_model.safetensors`.
    public convenience init(directory: URL, compute: DType = .bfloat16) throws {
        try Self.validate(config: directory.appendingPathComponent("config.json"))
        try self.init(files: safetensorsShards(in: directory), compute: compute)
    }

    /// `rvq_depth_decoder/config.json` is the shape this port implements.
    public static func validate(config cfg: URL) throws {
        if let d = try? Data(contentsOf: cfg), let j = try JSONSerialization.jsonObject(with: d) as? [String: Any] {
            guard j["hidden_size"] as? Int == MiniMaxAR.hidden, j["num_layers"] as? Int == Self.layerCount, j["num_attention_heads"] as? Int == Self.heads,
                j["intermediate_size"] as? Int == 6144, j["audio_vocab_size"] as? Int == MiniMaxAR.audioVocab, j["num_codebooks"] as? Int == MiniMaxAR.codebooks,
                j["max_position_embeddings"] as? Int == 16
            else { throw QMCError.config("rvq_depth_decoder/config.json is not the MiniMax Music 3 depth decoder shape") }
        }
    }

    public init(files: [URL], compute: DType, groupSize: Int = QuantRules.groupSize) throws {
        self.compute = compute
        let w = try Weights(files: files, groupSize: groupSize, model: "rvq_depth_decoder")
        let wd = DType.bfloat16
        audioEmbeddings = try w.take("audio_embeddings.weight")
        projection = try Lin(w, "projection", bias: false, dtype: wd)
        posEmbedding = try w.take("pos_embedding.weight")
        var ls: [Layer] = []
        for i in 0 ..< Self.layerCount {
            let p = "layers.\(i)."
            ls.append(Layer(
                inputNorm: try w.take(p + "input_layernorm.weight"), postNorm: try w.take(p + "post_attention_layernorm.weight"),
                q: try Lin(w, p + "attn.to_q", bias: false, dtype: wd), k: try Lin(w, p + "attn.to_k", bias: false, dtype: wd),
                v: try Lin(w, p + "attn.to_v", bias: false, dtype: wd), o: try Lin(w, p + "attn.to_out", bias: false, dtype: wd),
                gate: try Lin(w, p + "gate_proj", bias: false, dtype: wd), up: try Lin(w, p + "up_proj", bias: false, dtype: wd),
                down: try Lin(w, p + "down_proj", bias: false, dtype: wd)))
        }
        layers = ls
        norm = try w.take("norm.weight")
        audioHeads = try (0 ..< MiniMaxAR.codebooks - 1).map { try Lin(w, "audio_heads.\($0)", bias: false, dtype: wd) }
        var all = [audioEmbeddings, posEmbedding, norm] + projection.arrays
        for l in ls {
            all += [l.inputNorm, l.postNorm]
            for lin in [l.q, l.k, l.v, l.o, l.gate, l.up, l.down] { all += lin.arrays }
        }
        for h in audioHeads { all += h.arrays }
        eval(all)
    }

    private func rms(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: w.dtype == x.dtype ? w : w.asType(x.dtype), eps: Self.eps)
    }

    /// `projection(x)`.
    public func project(_ x: MLXArray) -> MLXArray { projection(x.asType(compute)) }

    /// `audio_embeddings(code + (index - 1) * 1024)`: codes `[B]` of codebook `index` (1...7) -> `[B, 4096]`.
    public func embedResidual(_ codes: MLXArray, codebook index: Int) -> MLXArray {
        take(audioEmbeddings, codes.asType(.int32) + Int32((index - 1) * residualOffsetStride), axis: 0).asType(compute)
    }

    /// Residual-code embeddings of a whole frame: codes `[B, 7]` (codebooks 1...7) -> summed `[B, 1, 4096]`, accumulated in fp32 and rounded once.
    func embedResidualSum(_ codes: MLXArray) -> MLXArray {
        let offsets = MLXArray((0 ..< MiniMaxAR.codebooks - 1).map { Int32($0 * residualOffsetStride) })
        let e = take(audioEmbeddings, codes.asType(.int32) + offsets, axis: 0)  // [B, 7, D]
        return e.asType(.float32).sum(axis: 1, keepDims: true).asType(compute)
    }

    static let feedbackScale = Float(Foundation.pow(Double(MiniMaxAR.codebooks), -0.5))

    /// `_embed_audio_frame`: codes `[B, 8]` int32 (semantic code first, without the 151 675 offset) -> `[B, 1, 4096]`:
    /// `(embed_tokens(c0 + 151675) + sum_i audio_embeddings(c_i + (i-1)*1024)) * 8^-0.5`.
    public func embedFrame(_ codes: MLXArray, embedToken: (MLXArray) -> MLXArray) -> MLXArray {
        let sem = embedToken(codes[0..., 0 ..< 1].asType(.int32) + Int32(MiniMaxAR.audioCodeOffset))  // [B, 1, D]
        return (sem + embedResidualSum(codes[0..., 1...])) * MLXArray(Self.feedbackScale).asType(compute)
    }

    /// `rvq_depth_decoder(inputs_embeds)`: `[B, S, 4096]` (S <= 8) -> normalized hidden `[B, S, 4096]`.
    public func forward(_ inputs: MLXArray) -> MLXArray {
        let (b, s) = (inputs.dim(0), inputs.dim(1))
        let scale = 1 / Float(Self.headDim).squareRoot()
        var x = inputs.asType(compute) + posEmbedding[0 ..< s].asType(compute)
        for ly in layers {
            let n = rms(x, ly.inputNorm)
            func heads(_ t: MLXArray) -> MLXArray { t.reshaped([b, s, Self.heads, Self.headDim]).transposed(0, 2, 1, 3) }
            let a = MLXFast.scaledDotProductAttention(queries: heads(ly.q(n)), keys: heads(ly.k(n)), values: heads(ly.v(n)), scale: scale, mask: s > 1 ? .causal : .none)
            x = x + ly.o(a.transposed(0, 2, 1, 3).reshaped([b, s, MiniMaxAR.hidden]))
            let m = rms(x, ly.postNorm)
            x = x + ly.down(silu(ly.gate(m)) * ly.up(m))
        }
        return rms(x, norm)
    }

    /// `audio_heads[codebook - 1](h)` for `h` `[B, 4096]` -> `[B, 1024]`, fp32.
    public func head(_ codebook: Int, _ h: MLXArray) -> MLXArray { audioHeads[codebook - 1](h.asType(compute)).asType(.float32) }

    /// `_generate_depth_codes`: the 7 residual codes of one frame and the 7 conditional-row hidden states.
    /// `lastHidden` `[2, 4096]` (global LM hidden, rows [cond, uncond]); `semantic` `[1]` int32 code (id - 151 675); `embedToken` is the global
    /// LM's `embed_tokens`. Returns `codes` `[8]` int32 (semantic first) and `hidden` `[7, 4096]`; `trace` receives the per-step both-row tensors.
    public func generateCodes(
        lastHidden: MLXArray, semantic: MLXArray, embedToken: (MLXArray) -> MLXArray, cfgScale: Float, topK: Int, draws: (Int) -> MLXArray,
        trace: MiniMaxARTrace.DepthStep? = nil
    ) -> (codes: MLXArray, hidden: MLXArray) {
        let sem2 = broadcast(semantic.asType(.int32), to: [2])
        var seq = [project(lastHidden).expandedDimensions(axis: 1)]
        seq.append(project(embedToken(sem2 + Int32(MiniMaxAR.audioCodeOffset))).expandedDimensions(axis: 1))
        var codes = [semantic.asType(.int32).reshaped([1])]
        var hiddenParts: [MLXArray] = []
        for i in 1 ..< MiniMaxAR.codebooks {
            let full = forward(concatenated(seq, axis: 1))
            let h = full[0..., (full.dim(1) - 1), 0...]  // [2, 4096]
            hiddenParts.append(h[0 ..< 1])
            let logits = head(i, h)  // [2, 1024]
            let guided = MiniMaxARSampler.guided(logits, cfg: cfgScale)
            let code = MiniMaxARSampler.sample(guided, topK: topK, q: draws(i - 1))  // [1] int32
            codes.append(code)
            trace?.append(hidden: h, logits: logits, sequence: i == MiniMaxAR.codebooks - 1 ? concatenated(seq, axis: 1) : nil)
            if i < MiniMaxAR.codebooks - 1 {
                seq.append(project(embedResidual(broadcast(code, to: [2]), codebook: i)).expandedDimensions(axis: 1))
            }
        }
        return (concatenated(codes, axis: 0), concatenated(hiddenParts, axis: 0))
    }
}

// MARK: - Sampler

/// `_sample_top_k` and the CFG arithmetic of `SemanticGenerationStep` (`encoders.py:86-96, 313-330`). Row 0 is the conditional branch.
public enum MiniMaxARSampler {
    /// Depth CFG: `u + (c - u) * cfg` over a `[2, V]` fp32 pair -> `[1, V]`.
    public static func guided(_ logits: MLXArray, cfg: Float) -> MLXArray {
        let c = logits[0 ..< 1].asType(.float32), u = logits[1 ..< 2].asType(.float32)
        return u + (c - u) * cfg
    }

    /// Global CFG over the 16 385 allowed ids `[2, 16385]` -> `[1, 16385]`: `u + (c - u) * cfg`, then everything outside the CONDITIONAL row's
    /// top-`cfgTopK` -> -inf (the reference's `topk(conditional, 50)` threshold, `conditional < threshold`; ties at the threshold stay).
    /// `banEOS` (tests only, the `ar_twowin` capture) sets the EOS column of the sampler input to -inf after the restriction.
    public static func guidedGlobal(_ logits: MLXArray, cfg: Float, topK: Int, banEOS: Bool = false) -> MLXArray {
        let c = logits[0 ..< 1].asType(.float32)
        var g = guided(logits, cfg: cfg)
        let v = c.dim(-1)
        let thr = sorted(c, axis: -1)[.ellipsis, (v - topK) ..< (v - topK + 1)]
        g = MLX.where(c .< thr, MLXArray(-Float.infinity), g)
        if banEOS {
            let isEOS = (MLXArray(Int32(0) ..< Int32(v)) .== Int32(MiniMaxAR.eosIndex)).reshaped([1, v])
            g = MLX.where(isEOS, MLXArray(-Float.infinity), g)
        }
        return g
    }

    /// `_sample_top_k` with the multinomial replaced by the equivalent `argmax(probs / q)`, `q ~ Exp(1)` (recorded in the tests): `[1, V]` -> `[1]` int32.
    public static func sample(_ logits: MLXArray, topK: Int, q: MLXArray) -> MLXArray {
        var v = logits.asType(.float32)
        v = MLX.where(v .!= v, MLXArray(Float(-1e9)), v)  // nan -> -1e9
        v = MLX.where(v .== MLXArray(Float.infinity), MLXArray(Float(1e9)), v)
        v = MLX.where(v .== MLXArray(-Float.infinity), MLXArray(Float(-1e9)), v)
        let n = v.dim(-1), k = min(topK, n)
        let thr = sorted(v, axis: -1)[.ellipsis, (n - k) ..< (n - k + 1)]
        let masked = MLX.where(v .< thr, MLXArray(-Float.infinity), v)
        var probs = softmax(masked, axis: -1)
        probs = MLX.where(probs .!= probs, MLXArray(Float(0)), probs)
        probs = probs / maximum(probs.sum(axis: -1, keepDims: true), MLXArray(Float(1e-12)))
        return argMax(probs / q.reshaped([1, n]), axis: -1).asType(.int32)
    }
}

import Foundation
import MLX
import MLXNN

// HeartMuLa LM: the torchtune Llama-3.2 backbone (28 layers, 3072, GQA 24/8) and local decoder (3 layers, GQA 8/4) of
// `heartlib/heartmula/modeling_heartmula.py`, with KV caches, plus the frame loop (`generate_frame` + `HeartMuLaGenPipeline._forward`).
//
// Facts kept from torchtune 0.4 (the parity goldens decide, see PORT-NOTES "P7a"):
//  - RMSNorm: fp32 normalisation, scale `.scale`; eps 1e-5.
//  - RoPE: interleaved pairs (x[2i], x[2i+1]) with Llama-3 frequency scaling (factor 32, low 1, high 4, old context 8192); angles = position * theta
//    in fp32, tables built on the host (the GPU `pow` / `cos` are not reproducible, see ropeTables in Core.swift).
//  - GQA kv-major head grouping, SDPA scale 1/sqrt(head_dim), causal for the multi-token call, no mask for a cached single step.
//  - SwiGLU `w2(silu(w1 x) * w3 x)`.

// MARK: - Flavours and RoPE

struct HeartFlavor {
    let layers: Int, heads: Int, kvHeads: Int, dim: Int, hidden: Int, maxSeq: Int
    static let backbone = HeartFlavor(layers: 28, heads: 24, kvHeads: 8, dim: 3072, hidden: 8192, maxSeq: 8192)
    static let decoder = HeartFlavor(layers: 3, heads: 8, kvHeads: 4, dim: 3072, hidden: 8192, maxSeq: 8)
    static let ropeBase = 500_000.0, scaleFactor: Float = 32, normEps: Float = 1e-5
    var headDim: Int { dim / heads }

    /// `Llama3ScaledRoPE.rope_init` theta `[headDim / 2]`, fp32, torch's arithmetic step by step (`Tensor.__rtruediv__` is
    /// reciprocal-then-multiply in fp32).
    func theta() -> [Float] {
        let d = headDim
        let lowWavelen: Float = 8192 / 1, highWavelen: Float = 8192 / 4
        let twoPi = Float(2 * Double.pi)
        var out: [Float] = []
        for i in stride(from: 0, to: d, by: 2) {
            let freq: Float = 1 / Float(Foundation.pow(Self.ropeBase, Double(Float(i) / Float(d))))
            let wavelen = (1 / freq) * twoPi
            if wavelen < highWavelen {
                out.append(freq)
            } else if wavelen > lowWavelen {
                out.append(freq / Self.scaleFactor)
            } else {
                let smooth = ((1 / wavelen) * 8192 - 1) / (4 - 1)
                out.append((1 - smooth) * freq / Self.scaleFactor + smooth * freq)
            }
        }
        return out
    }
}

/// `cos` / `sin` of `position * theta` `[length, headDim / 2]`, fp32 (the product is rounded to fp32 first, as torch's einsum).
struct HeartRope {
    let cos: MLXArray, sin: MLXArray
    init(_ f: HeartFlavor, length: Int) {
        let th = f.theta(), half = th.count
        var c = [Float](repeating: 0, count: length * half), s = c
        for p in 0 ..< length {
            for k in 0 ..< half {
                let a = Float(p) * th[k]
                c[p * half + k] = Foundation.cosf(a)
                s[p * half + k] = Foundation.sinf(a)
            }
        }
        cos = MLXArray(c, [length, half])
        sin = MLXArray(s, [length, half])
    }

    /// `x` `[b, l, h, d]` at positions `start ..< start + l`.
    func apply(_ x: MLXArray, start: Int) -> MLXArray {
        let (b, l, h, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let c = cos[start ..< (start + l)].reshaped([1, l, 1, d / 2]), s = sin[start ..< (start + l)].reshaped([1, l, 1, d / 2])
        let xf = x.asType(.float32).reshaped([b, l, h, d / 2, 2])
        let x0 = xf[.ellipsis, 0], x1 = xf[.ellipsis, 1]
        return stacked([x0 * c - x1 * s, x1 * c + x0 * s], axis: -1).reshaped([b, l, h, d]).asType(x.dtype)
    }
}

// MARK: - KV cache

/// Append-only K/V store of one layer, grown in `step` slots (the idiom of mlx-swift-lm's `KVCacheSimple`).
final class HeartKVCache {
    private(set) var keys: MLXArray?
    private(set) var values: MLXArray?
    private(set) var offset = 0
    let step: Int
    init(step: Int = 512) { self.step = step }

    func update(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        let t = k.dim(2), prev = offset
        if keys == nil || prev + t > keys!.dim(2) {
            let needed = ((prev + t + step - 1) / step) * step
            let shape = [k.dim(0), k.dim(1), needed, k.dim(3)]
            let nk = MLXArray.zeros(shape, dtype: k.dtype), nv = MLXArray.zeros(shape, dtype: v.dtype)
            if let ok = keys, let ov = values, prev > 0 {
                nk[0..., 0..., ..<prev, 0...] = ok[0..., 0..., ..<prev, 0...]
                nv[0..., 0..., ..<prev, 0...] = ov[0..., 0..., ..<prev, 0...]
            }
            keys = nk
            values = nv
        }
        keys![0..., 0..., prev ..< (prev + t), 0...] = k
        values![0..., 0..., prev ..< (prev + t), 0...] = v
        offset = prev + t
        return (keys![0..., 0..., ..<offset, 0...], values![0..., 0..., ..<offset, 0...])
    }
}

// MARK: - Transformer

final class HeartLlama {
    struct Layer {
        let saNorm: MLXArray, mlpNorm: MLXArray
        let q: Lin, k: Lin, v: Lin, o: Lin
        let w1: Lin, w2: Lin, w3: Lin
    }

    let flavor: HeartFlavor
    let layers: [Layer]
    let norm: MLXArray
    let rope: HeartRope

    init(_ w: Weights, prefix: String, flavor f: HeartFlavor, ropeLength: Int, dtype: DType) throws {
        flavor = f
        var ls: [Layer] = []
        for i in 0 ..< f.layers {
            let p = "\(prefix).layers.\(i)."
            ls.append(Layer(
                saNorm: try w.take(p + "sa_norm.scale", dtype: dtype), mlpNorm: try w.take(p + "mlp_norm.scale", dtype: dtype),
                q: try Lin(w, p + "attn.q_proj", bias: false, dtype: dtype), k: try Lin(w, p + "attn.k_proj", bias: false, dtype: dtype),
                v: try Lin(w, p + "attn.v_proj", bias: false, dtype: dtype), o: try Lin(w, p + "attn.output_proj", bias: false, dtype: dtype),
                w1: try Lin(w, p + "mlp.w1", bias: false, dtype: dtype), w2: try Lin(w, p + "mlp.w2", bias: false, dtype: dtype),
                w3: try Lin(w, p + "mlp.w3", bias: false, dtype: dtype)))
        }
        layers = ls
        norm = try w.take("\(prefix).norm.scale", dtype: dtype)
        rope = HeartRope(f, length: ropeLength)
        var all = [norm]
        for l in ls { all += [l.saNorm, l.mlpNorm] + l.q.arrays + l.k.arrays + l.v.arrays + l.o.arrays + l.w1.arrays + l.w2.arrays + l.w3.arrays }
        eval(all)
    }

    func newCaches(step: Int = 512) -> [HeartKVCache] { layers.map { _ in HeartKVCache(step: step) } }

    private func rms(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: w.dtype == x.dtype ? w : w.asType(x.dtype), eps: HeartFlavor.normEps)
    }

    /// `h` `[B, L, D]` input embeddings -> post-norm hidden `[B, L, D]`.
    func callAsFunction(_ h: MLXArray, caches: [HeartKVCache]) -> MLXArray {
        let (b, l) = (h.dim(0), h.dim(1))
        let f = flavor, hd = f.headDim
        let scale = 1 / Float(hd).squareRoot()
        var x = h
        for (i, ly) in layers.enumerated() {
            let cache = caches[i]
            let start = cache.offset
            let n = rms(x, ly.saNorm)
            let q = rope.apply(ly.q(n).reshaped([b, l, f.heads, hd]), start: start).transposed(0, 2, 1, 3)
            let k = rope.apply(ly.k(n).reshaped([b, l, f.kvHeads, hd]), start: start).transposed(0, 2, 1, 3)
            let v = ly.v(n).reshaped([b, l, f.kvHeads, hd]).transposed(0, 2, 1, 3)
            let (ck, cv) = cache.update(k, v)
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: ck, values: cv, scale: scale, mask: l > 1 ? .causal : .none)
            x = x + ly.o(a.transposed(0, 2, 1, 3).reshaped([b, l, f.dim]))
            let m = rms(x, ly.mlpNorm)
            x = x + ly.w2(silu(ly.w1(m)) * ly.w3(m))
        }
        return rms(x, norm)
    }
}

// MARK: - Sampling

public struct HeartSampling {
    public var cfgScale = Heart.defaultCFG
    public var topK = Heart.defaultTopK
    public var temperature = Heart.defaultTemperature
    public init(cfgScale: Float = Heart.defaultCFG, topK: Int = Heart.defaultTopK, temperature: Float = Heart.defaultTemperature) {
        self.cfgScale = cfgScale
        self.topK = topK
        self.temperature = temperature
    }
}

/// The random draws of one song. The reference samples with `argmax(probs / q)`, `q ~ Exp(1)` drawn by torch; MLX's generator is a
/// different stream, so a seed does not reproduce a torch song (the parity tests inject the recorded draws and tokens).
public final class HeartRandom {
    var key: MLXArray
    /// `[8, audioVocab]` draws of frame `i` (tests).
    public var exponentialOverride: ((Int) -> MLXArray)?
    /// A token to use instead of sampling (tests): `(frame, codebook)`.
    public var tokenOverride: ((Int, Int) -> Int32?)?
    public init(seed: UInt64) { key = MLXRandom.key(seed) }

    func draws(frame: Int) -> MLXArray {
        if let o = exponentialOverride { return o(frame) }
        let (next, sub) = MLXRandom.split(key: key)
        key = next
        let u = MLXRandom.uniform(low: Float.leastNormalMagnitude, high: 1, [Heart.codebooks, Heart.audioVocab], key: sub)
        return -log(u)
    }
}

enum HeartSampler {
    /// `sample_topk`: `logits / temperature`, entries below the k-th largest -> -inf, log-softmax, softmax, `argmax(probs / q)`. `[1, V]` -> `[1]` int32.
    static func topK(_ logits: MLXArray, topK k: Int, temperature: Float, q: MLXArray) -> MLXArray {
        let l = logits.asType(.float32) / temperature
        let v = l.dim(-1), kk = min(max(k, 1), v)
        let kth = sorted(l, axis: -1)[.ellipsis, (v - kk) ..< (v - kk + 1)]
        let filtered = MLX.where(l .< kth, MLXArray(-Float.infinity), l)
        let lsm = filtered - logSumExp(filtered, axis: -1, keepDims: true)
        let probs = softmax(lsm, axis: -1)
        return argMax(probs / q, axis: -1).asType(.int32)
    }

    /// CFG: `uncond + (cond - uncond) * scale` over a `[2, V]` pair (cond row first); a single row passes through.
    static func guided(_ logits: MLXArray, cfg: Float) -> MLXArray {
        guard logits.dim(0) == 2, cfg > 1 else { return logits[0 ..< 1] }
        let cond = logits[0 ..< 1], uncond = logits[1 ..< 2]
        return uncond + (cond - uncond) * cfg
    }
}

// MARK: - Model

/// Records the tensors the parity tests compare (one entry per frame).
public final class HeartTrace {
    public var guided: [MLXArray] = []  // [8, V]
    public var c0Raw: [MLXArray] = []  // [B, V]
    public var lastH: [MLXArray] = []  // [B, D]
    public var ciRaw: [MLXArray] = []  // [7, B, V]
    public init() {}
}

public struct HeartGeneration {
    /// `[8, frames]` int32.
    public let codes: MLXArray
    public let frames: Int
    public let endedOnEOS: Bool
    public let prefillSeconds: Double
}

public final class HeartMuLaModel {
    let backbone: HeartLlama, decoder: HeartLlama
    let textEmb: MLXArray, audioEmb: MLXArray
    let uncond: MLXArray, muqBias: MLXArray
    let projection: Lin, codebook0: Lin
    let audioHeads: [Lin]
    /// Activation dtype (bf16 in the product, fp32 in the tight parity tests with fp32 weights).
    public let dtype: DType

    /// `weightDType`: how unquantized weights are held (fp32 in the official checkpoint, bf16 in converted directories).
    /// `bits` / `groupSize` are the job's (bits 0 = unchecked).
    public init(files: [URL], weightDType: DType, compute: DType, groupSize: Int = QuantRules.groupSize, bits: Int = 0) throws {
        dtype = compute
        let w = try Weights(
            files: files, castFloats: weightDType == .float32 ? nil : weightDType, groupSize: groupSize, expectBits: bits > 0 ? bits : nil, model: "lm")
        backbone = try HeartLlama(w, prefix: "backbone", flavor: .backbone, ropeLength: HeartFlavor.backbone.maxSeq, dtype: weightDType)
        decoder = try HeartLlama(w, prefix: "decoder", flavor: .decoder, ropeLength: HeartFlavor.decoder.maxSeq, dtype: weightDType)
        textEmb = try w.take("text_embeddings.weight", dtype: weightDType)
        audioEmb = try w.take("audio_embeddings.weight", dtype: weightDType)
        uncond = try w.take("unconditional_text_embedding.weight", dtype: weightDType).reshaped([-1])
        muqBias = try w.take("muq_linear.bias", dtype: weightDType)
        projection = try Lin(w, "projection", bias: false, dtype: weightDType)
        codebook0 = try Lin(w, "codebook0_head", bias: false, dtype: weightDType)
        var heads: [Lin] = []
        if w.has("audio_head") {
            // raw: one parameter [7, 3072, 8197] (`h @ audio_head[i]`); a Lin holds [out, in]
            let a = try w.take("audio_head", dtype: weightDType)
            for i in 0 ..< Heart.codebooks - 1 { heads.append(Lin(weight: contiguous(a[i].T))) }
        } else {
            for i in 0 ..< Heart.codebooks - 1 { heads.append(try Lin(w, "audio_heads.\(i)", bias: false, dtype: weightDType)) }
        }
        audioHeads = heads
        // the muq_linear weight only multiplies the zero vector the pipeline feeds, so only its bias reaches the prompt
        var all = [textEmb, audioEmb, uncond, muqBias] + projection.arrays + codebook0.arrays
        for h in heads { all += h.arrays }
        eval(all)
    }

    /// Prompt embedding `[B, L, D]`: row 0 the text embeddings with the MuQ slot replaced by `muq_linear(0)` (its bias), row 1 the
    /// unconditional embedding at every position (the CFG branch).
    func promptEmbedding(_ p: HeartPrompt, batch: Int) -> MLXArray {
        let n = p.length
        let cond = take(textEmb, MLXArray(p.text), axis: 0).asType(dtype)
        let isMuq = (MLXArray(Int32(0) ..< Int32(n)) .== Int32(p.muqIndex)).reshaped([n, 1])
        let row0 = MLX.where(isMuq, muqBias.asType(dtype).reshaped([1, -1]), cond)
        guard batch == 2 else { return row0.reshaped([1, n, -1]) }
        let row1 = broadcast(uncond.asType(dtype).reshaped([1, -1]), to: [n, Heart.dim])
        return stacked([row0, row1], axis: 0)
    }

    /// `[8]` codes -> `[1, 1, D]`: the sum of the eight audio embeddings (accumulated in fp32, rounded once).
    func frameEmbedding(_ codes: MLXArray) -> MLXArray {
        let offsets = MLXArray((0 ..< Heart.codebooks).map { Int32($0 * Heart.audioVocab) })
        let e = take(audioEmb, codes.asType(.int32) + offsets, axis: 0)
        return e.asType(.float32).sum(axis: 0).asType(dtype).reshaped([1, 1, -1])
    }

    func embedAudio(_ codebook: Int, _ token: MLXArray) -> MLXArray {
        take(audioEmb, token.asType(.int32) + Int32(codebook * Heart.audioVocab), axis: 0).asType(dtype)
    }

    /// One `generate_frame`. `h` is the prompt embedding (prefill) or the previous frame's embedding; returns the 8 codes `[8]` int32.
    func frame(
        _ h: MLXArray, caches: [HeartKVCache], sampling: HeartSampling, q: MLXArray, index: Int, random: HeartRandom, trace: HeartTrace?
    ) -> MLXArray {
        let b = h.dim(0)
        let hid = backbone(h, caches: caches)
        let lastH = hid[0..., (hid.dim(1) - 1) ..< hid.dim(1), 0...].squeezed(axis: 1)  // [B, D]
        let c0 = codebook0(lastH)  // [B, V]
        func pick(_ logits: MLXArray, _ cb: Int) -> MLXArray {
            if let t = random.tokenOverride?(index, cb) { return MLXArray([t]) }
            return HeartSampler.topK(logits, topK: sampling.topK, temperature: sampling.temperature, q: q[cb ..< (cb + 1)])
        }
        let g0 = HeartSampler.guided(c0, cfg: sampling.cfgScale)
        var codes = [pick(g0, 0)]
        var guided = [g0], ciRaw: [MLXArray] = []
        let dcaches = decoder.newCaches(step: 8)
        var cur = concatenated([lastH.expandedDimensions(axis: 1), embedAudio(0, broadcast(codes[0], to: [b])).expandedDimensions(axis: 1)], axis: 1)
        for i in 1 ..< Heart.codebooks {
            let dh = decoder(projection(cur), caches: dcaches)
            let li = audioHeads[i - 1](dh[0..., dh.dim(1) - 1, 0...])  // [B, V]
            let gi = HeartSampler.guided(li, cfg: sampling.cfgScale)
            let ci = pick(gi, i)
            guided.append(gi)
            ciRaw.append(li)
            codes.append(ci)
            cur = embedAudio(i, broadcast(ci, to: [b])).expandedDimensions(axis: 1)
        }
        if let t = trace {
            t.guided.append(concatenated(guided, axis: 0))
            t.c0Raw.append(c0)
            t.lastH.append(lastH)
            t.ciRaw.append(stacked(ciRaw, axis: 0))
        }
        return concatenated(codes, axis: 0)
    }

    /// `HeartMuLaGenPipeline._forward`: the first frame from the prompt, then up to `maxFrames` more; a frame whose first-row codes hold an
    /// id >= `audioEOS` ends the song and is dropped. `onFrame(i)` runs before each of the `maxFrames` steps and may throw (cancel).
    public func generate(
        prompt: HeartPrompt, maxFrames: Int, sampling: HeartSampling, random: HeartRandom, trace: HeartTrace? = nil,
        onFrame: ((Int) throws -> Void)? = nil
    ) throws -> HeartGeneration {
        let t0 = Date()
        let batch = sampling.cfgScale != 1 ? 2 : 1
        let caches = backbone.newCaches()
        var frames: [MLXArray] = []
        var code = frame(promptEmbedding(prompt, batch: batch), caches: caches, sampling: sampling, q: random.draws(frame: 0), index: 0, random: random, trace: trace)
        eval(code)
        let prefill = Date().timeIntervalSince(t0)
        frames.append(code)
        var ended = false
        for i in 0 ..< maxFrames {
            try onFrame?(i)
            let e = frameEmbedding(code)
            let next = frame(
                broadcast(e, to: [batch, 1, Heart.dim]), caches: caches, sampling: sampling, q: random.draws(frame: i + 1), index: i + 1, random: random, trace: trace)
            eval(next)
            if next.max().item(Int32.self) >= Int32(Heart.audioEOS) {
                ended = true
                break
            }
            code = next
            frames.append(code)
            if i % 128 == 127 { Memory.clearCache() }
        }
        let codes = stacked(frames, axis: 1)  // [8, F]
        eval(codes)
        return HeartGeneration(codes: codes, frames: frames.count, endedOnEOS: ended, prefillSeconds: prefill)
    }
}

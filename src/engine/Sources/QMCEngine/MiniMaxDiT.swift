import Foundation
import MLX

/// MiniMax Music 3 flow-matching DiT (diffusers @ dafe3733 `transformer_minimax_music3.py:24-242`), fp32 compute on the checkpoint's own
/// dtype. No cross-attention, no adaLN: the condition is concatenated to the latents along channels, the time embedding is one extra
/// leading token. Activations are `[B, S, C]`; the public interface takes and returns the reference's `[B, 128, L]` latents.
public final class MiniMaxDiT {
    public static let inChannels = 128, condDim = 2048, dim = 2048, heads = 32, headDim = 64, ffInner = 8192, layers = 36
    public static let rotaryDim = 32, rotaryTheta = 10_000.0, fourierDim = 256
    static let concatChannels = 2 * inChannels + condDim

    struct Block {
        let norm1W: MLXArray, norm1B: MLXArray, norm2W: MLXArray, norm2B: MLXArray
        let q: Lin, k: Lin, v: Lin, o: Lin
        let ffIn: Lin, ffOut: Lin

        init(_ w: Weights, _ i: Int, dtype d: DType) throws {
            let p = "transformer_blocks.\(i)."
            norm1W = try w.take(p + "norm1.weight", dtype: d)
            norm1B = try w.take(p + "norm1.bias", dtype: d)
            norm2W = try w.take(p + "norm2.weight", dtype: d)
            norm2B = try w.take(p + "norm2.bias", dtype: d)
            q = try Lin(w, p + "attn.to_q", bias: false, dtype: d)
            k = try Lin(w, p + "attn.to_k", bias: false, dtype: d)
            v = try Lin(w, p + "attn.to_v", bias: false, dtype: d)
            o = try Lin(w, p + "attn.to_out.0", bias: false, dtype: d)
            ffIn = try Lin(w, p + "ff_in", bias: true, dtype: d)
            ffOut = try Lin(w, p + "ff_out", bias: true, dtype: d)
        }

        var arrays: [MLXArray] {
            [norm1W, norm1B, norm2W, norm2B] + q.arrays + k.arrays + v.arrays + o.arrays + ffIn.arrays + ffOut.arrays
        }

        /// `x + attn(LN1(x))`, then `x + ff_out(value * miniMaxSilu(gate))` with `(value, gate) = ff_in(LN2(x)).chunk(2)`.
        func callAsFunction(_ x: MLXArray, rope: Rope) -> MLXArray {
            let b = x.dim(0), s = x.dim(1)
            let h = MLXFast.layerNorm(x, weight: norm1W, bias: norm1B, eps: 1e-5)
            func heads(_ a: MLXArray) -> MLXArray { a.reshaped([b, s, MiniMaxDiT.heads, MiniMaxDiT.headDim]).transposed(0, 2, 1, 3) }
            let qh = sa3ApplyRope(heads(q(h)), cos: rope.cos, sin: rope.sin)
            let kh = sa3ApplyRope(heads(k(h)), cos: rope.cos, sin: rope.sin)
            let a = MLXFast.scaledDotProductAttention(
                queries: qh, keys: kh, values: heads(v(h)), scale: 1 / Float(MiniMaxDiT.headDim).squareRoot(), mask: .none)
            let x1 = x + o(a.transposed(0, 2, 1, 3).reshaped([b, s, MiniMaxDiT.dim]))
            let ff = ffIn(MLXFast.layerNorm(x1, weight: norm2W, bias: norm2B, eps: 1e-5))
            let value = ff[.ellipsis, ..<MiniMaxDiT.ffInner], gate = ff[.ellipsis, MiniMaxDiT.ffInner...]
            return x1 + ffOut(value * miniMaxSilu(gate))
        }
    }

    /// Partial NeoX rotary tables `[1, 1, S, 32]` (cos, sin of `outer(pos, 1 / theta^(2k/32))`, duplicated).
    public struct Rope {
        public let cos: MLXArray, sin: MLXArray
    }

    /// Activation dtype of the blocks: fp32 (parity) or bf16 (product). The time embedding and the sampler's arithmetic stay fp32.
    public let compute: DType
    let timeFreq: [Float]  // time_proj.weight [128]
    let lin1: Lin, lin2: Lin  // time_embed (always fp32)
    let preprocess: Lin, projIn: Lin, projOut: Lin, postprocess: Lin
    let blocks: [Block]
    let invFreq: [Float]
    private var ropeCache: [Int: Rope] = [:]

    /// `files`: the two `transformer/diffusion_pytorch_model-0000N-of-00002.safetensors` shards (raw, fp32) or the converted `dit/` shards
    /// (quantized blocks, fp32 rest). Floats are cast to `compute` shard by shard, except the quantization scales / biases (bf16 as stored) and
    /// the time path (`time_proj`, `time_embed`), which stays fp32.
    public init(files: [URL], compute: DType = .float32, groupSize: Int = QuantRules.groupSize) throws {
        self.compute = compute
        let w = try Weights(
            files: files, castFloats: compute, 
            keepNative: { $0.hasSuffix(".scales") || $0.hasSuffix(".biases") || $0.hasPrefix("time_proj.") || $0.hasPrefix("time_embed.") }, 
            groupSize: groupSize, model: "transformer")
        timeFreq = hostFloats(try w.take("time_proj.weight", dtype: .float32).reshaped([Self.fourierDim / 2]))
        lin1 = try Lin(w, "time_embed.linear_1", bias: true, dtype: .float32)
        lin2 = try Lin(w, "time_embed.linear_2", bias: true, dtype: .float32)
        preprocess = try sa3Conv1x1(w, "preprocess_conv.weight", dtype: compute)
        projIn = try Lin(w, "proj_in", bias: false, dtype: compute)
        projOut = try Lin(w, "proj_out", bias: false, dtype: compute)
        postprocess = try sa3Conv1x1(w, "postprocess_conv.weight", dtype: compute)
        blocks = try (0 ..< Self.layers).map { try Block(w, $0, dtype: compute) }
        // 1.0 / (theta ** (arange(0, 32, 2).float() / 32)) in float32 (rotary embedding, no checkpoint buffer)
        invFreq = (0 ..< Self.rotaryDim / 2).map { k in
            Float(1.0 / Foundation.pow(Self.rotaryTheta, Double(2 * k) / Double(Self.rotaryDim)))
        }
        let extra = w.unused()
        guard extra.isEmpty else { throw QMCError.config("transformer: unexpected tensors \(extra)") }
        eval(lin1.arrays + lin2.arrays + preprocess.arrays + projIn.arrays + projOut.arrays + postprocess.arrays)
        eval(blocks.flatMap { $0.arrays })
    }

    public func rope(sequence s: Int) -> Rope {
        if let r = ropeCache[s] { return r }
        let t = sa3RopeTables(length: s, invFreq: invFreq)
        let r = Rope(cos: t.cos, sin: t.sin)
        eval([r.cos, r.sin])
        ropeCache[s] = r
        return r
    }

    /// `cat(cos(angles), sin(angles))`, `angles = 2 * pi * t @ w^T`, as torch computes them in fp32 (python `2.0 * math.pi` is a double
    /// that becomes one Float32 factor: `Float(2 * Double.pi)`, not `2 * Float.pi`).
    public func fourier(_ t: Float) -> [Float] {
        let tw = Float(2 * Double.pi) * t
        let half = timeFreq.count
        var out = [Float](repeating: 0, count: 2 * half)
        for i in 0 ..< half {
            let a = tw * timeFreq[i]
            out[i] = Foundation.cosf(a)
            out[half + i] = Foundation.sinf(a)
        }
        return out
    }

    /// One block on `[B, S, 2048]`.
    public func block(_ i: Int, _ x: MLXArray, rope: Rope) -> MLXArray { blocks[i](x, rope: rope) }

    /// Intermediates of one call (the two 1x1 convs before their residual add): `preprocess` `[B, L, 2304]`, `sinusoid` `[1, 256]`, `temb` `[1, 2048]`, `projIn` `[B, L, 2048]`,
    /// `projOut` `[B, L, 128]`, `postprocess` `[B, L, 128]`.
    public typealias Probe = (String, MLXArray) -> Void

    /// Velocity `[B, 128, L]` for latents `[B, 128, L]`, flow time `t` in `[0, 1)` (0 = noise) and condition `[B, L, 2048]` (zeros = the
    /// unconditional branch).
    public func callAsFunction(_ latents: MLXArray, t: Float, condition: MLXArray, probe: Probe? = nil) -> MLXArray {
        let b = latents.dim(0), l = latents.dim(2)
        let lat = latents.transposed(0, 2, 1).asType(compute)
        let x0 = concatenated([lat, zeros(like: lat), condition.asType(compute)], axis: -1)
        let pre = preprocess(x0)
        let x1 = pre + x0
        probe?("preprocess", pre)
        let sinus = MLXArray(fourier(t), [1, Self.fourierDim])
        let temb = lin2(miniMaxSilu(lin1(sinus))).asType(compute)
        probe?("sinusoid", sinus)
        probe?("temb", temb)
        let pin = projIn(x1)
        probe?("projIn", pin)
        var x = concatenated([broadcast(temb.reshaped([1, 1, Self.dim]), to: [b, 1, Self.dim]), pin], axis: 1)
        let r = rope(sequence: l + 1)
        for blk in blocks { x = blk(x, rope: r) }
        let pout = projOut(x[0..., 1...])
        probe?("projOut", pout)
        let postConv = postprocess(pout)
        let post = postConv + pout
        probe?("postprocess", postConv)
        return post.transposed(0, 2, 1).asType(.float32)
    }
}

/// `x * sigmoid(x)` (torch `F.silu`).
@inline(__always) func miniMaxSilu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

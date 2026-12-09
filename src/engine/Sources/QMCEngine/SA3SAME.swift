import Foundation
import MLX
import MLXNN

/// The SAME-L decoder: soft-norm bottleneck decode, `Linear(256 -> 1536)`, 12 differential-attention transformer blocks over
/// groups of 17 tokens (1 latent + 16 new tokens) with a +-17 sliding window, DyT norms, sinusoidal (`sin(pi x)`) gates in blocks
/// 5...11, then a 1x1 conv to 512 channels and the patched un-pretransform (x256) to stereo 44.1 kHz.
/// The reference is stochastic here (its `noise_regularize` and `mask_noise` are active in eval): the draws are inputs.
public final class SAMEDecoder {
    struct Block {
        let preNorm: DyT, ffNorm: DyT
        let qkv: Lin, out: Lin
        let qNorm: DyT, kNorm: DyT
        let ff0: Lin, ff2: Lin
        let sinusoidal: Bool
        let invFreq: [Float]
    }

    static let dim = 1536, blocksCount = 12, group = 17, perGroup = 16, outChannels = 512, window = 17
    let dtype: DType
    public var precision: DiTPrecision
    let runningStd: MLXArray
    let projectIn: Lin
    let newTokens: MLXArray  // [1, 1, 1536]
    let blocks: [Block]
    let mapping: Lin

    static let prefix = "pretransform.model.decoder."

    public init(_ w: Weights, weightDType dtype: DType, precision: DiTPrecision) throws {
        self.dtype = dtype
        self.precision = precision
        runningStd = try w.take("pretransform.model.bottleneck.running_std", dtype: .float32)
        let p = Self.prefix
        projectIn = try Lin(w, p + "layers.1", bias: true, dtype: .float32)
        let b = p + "layers.3."
        newTokens = try w.take(b + "new_tokens", dtype: .float32)
        // mapping: weight-norm Conv1d(1536, 512, 1): folded to one [512, 1536] matrix (the converter stores it folded)
        if w.has(b + "mapping.weight_g") {
            let folded = sa3FoldWeightNorm(g: try w.take(b + "mapping.weight_g"), v: try w.take(b + "mapping.weight_v"))
            mapping = Lin(weight: folded.reshaped([Self.outChannels, Self.dim]), bias: try w.take(b + "mapping.bias", dtype: .float32))
        } else {
            mapping = try Lin(w, b + "mapping", bias: true, dtype: .float32)
        }
        var bs: [Block] = []
        for i in 0 ..< Self.blocksCount {
            let t = "\(b)transformers.\(i)."
            bs.append(Block(
                preNorm: try DyT(w, t + "pre_norm", dtype: .float32), ffNorm: try DyT(w, t + "ff_norm", dtype: .float32),
                qkv: try Lin(w, t + "self_attn.to_qkv", bias: false, dtype: dtype), out: try Lin(w, t + "self_attn.to_out", bias: false, dtype: dtype),
                qNorm: try DyT(w, t + "self_attn.q_norm", dtype: .float32), kNorm: try DyT(w, t + "self_attn.k_norm", dtype: .float32),
                ff0: try Lin(w, t + "ff.ff.0.proj", bias: true, dtype: dtype, biasDType: .float32), ff2: try Lin(w, t + "ff.ff.2", bias: true, dtype: dtype, biasDType: .float32),
                sinusoidal: i >= 5, invFreq: hostFloats(try w.take(t + "rope.inv_freq", dtype: .float32))))
        }
        blocks = bs
        var all = [runningStd, newTokens] + projectIn.arrays + mapping.arrays
        for k in bs {
            all += k.qkv.arrays + k.out.arrays + k.ff0.arrays + k.ff2.arrays
            all += [k.preNorm.alpha, k.preNorm.gamma, k.preNorm.beta, k.ffNorm.alpha, k.ffNorm.gamma, k.ffNorm.beta]
            all += [k.qNorm.alpha, k.qNorm.gamma, k.qNorm.beta, k.kNorm.alpha, k.kNorm.gamma, k.kNorm.beta]
        }
        eval(all)
    }

    public static func load(files: [URL], weightDType: DType, precision: DiTPrecision, groupSize: Int = QuantRules.groupSize) throws -> SAMEDecoder {
        let w = try Weights(files: files, drop: { !($0.hasPrefix(prefix) || $0 == "pretransform.model.bottleneck.running_std") }, groupSize: groupSize)
        return try SAMEDecoder(w, weightDType: weightDType, precision: precision)
    }

    /// Additive `+-window` band mask `[1, 1, N, N]` (the reference's `flash_attn_sliding_window = (17, 17)`).
    static func bandMask(_ n: Int, dtype: DType) -> MLXArray {
        let i = MLXArray(Int32(0) ..< Int32(n))
        let dlt = abs(i.expandedDimensions(axis: 1) - i.expandedDimensions(axis: 0))
        return MLX.where(dlt .<= Int32(window), MLXArray(Float(0)), MLXArray(Float(-1e9))).asType(dtype).reshaped([1, 1, n, n])
    }

    /// `latents` `[1, 256, T]` -> `[1, 2, T * 4096]`. `bottleneckNoise` is `randn_like(latents)` (scaled inside), `tokenNoise` the standard-normal
    /// draw for the new tokens `[T, 16, 1536]` (scaled by `mask_noise`); nil = no noise.
    public func decode(_ latents: MLXArray, bottleneckNoise: MLXArray?, tokenNoise: MLXArray?, hiddenTap: ((Int, MLXArray) -> Void)? = nil) -> MLXArray {
        let d = precision.dtype
        let t = latents.dim(2)
        var z = latents.asType(.float32) * runningStd
        if let n = bottleneckNoise { z = z + n * runningStd * SA3.bottleneckNoise }
        var x = projectIn(z.transposed(0, 2, 1).asType(d))  // [1, T, 1536]
        // one latent token + 16 new tokens per group
        var nt = broadcast(newTokens.asType(d), to: [t, Self.perGroup, Self.dim])
        if let n = tokenNoise { nt = nt + n.asType(d) * SA3.decoderMaskNoise }
        let groups = concatenated([x.reshaped([t, 1, Self.dim]), nt], axis: 1)  // [T, 17, 1536]
        x = groups.reshaped([1, t * Self.group, Self.dim])
        let n = t * Self.group
        let mask = Self.bandMask(n, dtype: d)
        let scale = Float(1.0 / Double(SA3.headDim).squareRoot())
        for (bi, b) in blocks.enumerated() {
            let rt = sa3RopeTables(length: n, invFreq: b.invFreq)
            let h = b.preNorm(x)
            let p = split(b.qkv(h), parts: 5, axis: -1)
            func heads(_ a: MLXArray) -> MLXArray { a.reshaped([1, n, SA3.heads, SA3.headDim]).transposed(0, 2, 1, 3) }
            let q = sa3ApplyRope(b.qNorm(heads(p[0])), cos: rt.cos, sin: rt.sin), k = sa3ApplyRope(b.kNorm(heads(p[1])), cos: rt.cos, sin: rt.sin)
            let v = heads(p[2])
            let qd = sa3ApplyRope(b.qNorm(heads(p[3])), cos: rt.cos, sin: rt.sin), kd = sa3ApplyRope(b.kNorm(heads(p[4])), cos: rt.cos, sin: rt.sin)
            let a = MLXFast.scaledDotProductAttention(
                queries: concatenated([q, qd], axis: 1), keys: concatenated([k, kd], axis: 1), values: concatenated([v, v], axis: 1), scale: scale, mask: .array(mask))
            let hv = split(a, parts: 2, axis: 1)
            x = x + b.out((hv[0] - hv[1]).transposed(0, 2, 1, 3).reshaped([1, n, SA3.embedDim]))
            let vg = split(b.ff0(b.ffNorm(x)), parts: 2, axis: -1)
            let act = b.sinusoidal ? vg[0] * sin(vg[1] * Float(3.14159265359)) : vg[0] * silu(vg[1])
            x = x + b.ff2(act)
            hiddenTap?(bi, x)
        }
        // keep the 16 new tokens of every group, map 1536 -> 512, patched decode (c h) l -> c (l h)
        let kept = x.reshaped([t, Self.group, Self.dim])[0..., 1..., 0...].reshaped([1, t * Self.perGroup, Self.dim])
        let m = mapping(kept)  // [1, 16T, 512]
        let patches = m.reshaped([t * Self.perGroup, SA3.channels, 256]).transposed(1, 0, 2)  // [2, 16T, 256]
        return patches.reshaped([1, SA3.channels, t * Self.perGroup * 256])
    }

    /// The reference's `decode_audio(chunked=True)` for sequences of at least 128 latents (chunks of 128, hop 96, half of the overlap
    /// trimmed on inner edges, the last chunk anchored to the end), a single decode otherwise. `noise(i, shape)` draws chunk `i`'s
    /// bottleneck / token noise.
    public func decodeChunked(
        _ latents: MLXArray, noise: (_ chunk: Int, _ bottleneck: Bool, _ shape: [Int]) -> MLXArray?, onChunk: ((Int, Int) -> Void)? = nil,
        isCancelled: () -> Bool = { false }
    ) throws -> MLXArray {
        let total = latents.dim(2)
        let size = SA3.decodeChunk, overlap = SA3.decodeOverlap
        if total < size {
            onChunk?(0, 1)
            let a = decode(latents, bottleneckNoise: noise(0, true, [1, SA3.latentChannels, total]), tokenNoise: noise(0, false, [total, Self.perGroup, Self.dim]))
            eval(a)
            return a
        }
        let hop = size - overlap
        var starts = Array(stride(from: 0, through: total - size, by: hop))
        if starts.last! != total - size { starts.append(total - size) }
        let spl = SA3.samplesPerLatent
        var pieces: [MLXArray] = []
        for (i, s) in starts.enumerated() {
            if isCancelled() { throw QMCError.cancelled }
            onChunk?(i, starts.count)
            let chunk = decode(
                latents[0..., 0..., s ..< (s + size)], bottleneckNoise: noise(i, true, [1, SA3.latentChannels, size]), tokenNoise: noise(i, false, [size, Self.perGroup, Self.dim]))
            eval(chunk)
            let isFirst = i == 0, isLast = i == starts.count - 1
            let left = isFirst ? 0 : (overlap / 2) * spl
            let right = isLast ? size * spl : size * spl - (overlap / 2) * spl
            pieces.append(chunk[0..., 0..., left ..< right])
        }
        // pieces tile the output in order (the last one begins exactly where the previous one ended only when the anchor is not
        // overlapping more; otherwise the last chunk's range is clipped below)
        return try Self.stitch(pieces: pieces, starts: starts, total: total, size: size, overlap: overlap)
    }

    /// Puts the owned ranges back at their output positions, in order: where the last chunk (anchored to the end) overlaps the previous
    /// one by more than `overlap`, the later write wins, as in the reference's slice assignment.
    static func stitch(pieces: [MLXArray], starts: [Int], total: Int, size: Int, overlap: Int) throws -> MLXArray {
        let spl = SA3.samplesPerLatent
        var segs: [(begin: Int, arr: MLXArray)] = []
        var cursor = 0
        for (i, p) in pieces.enumerated() {
            let left = i == 0 ? 0 : (overlap / 2) * spl
            let begin = starts[i] * spl + left
            while cursor > begin, let last = segs.last {
                if last.begin >= begin {
                    segs.removeLast()
                    cursor = last.begin
                } else {
                    segs[segs.count - 1] = (last.begin, last.arr[0..., 0..., ..<(begin - last.begin)])
                    cursor = begin
                }
            }
            if begin > cursor { throw QMCError.shape("decode chunks leave a gap at \(cursor) ..< \(begin)") }
            segs.append((begin, p))
            cursor = begin + p.dim(2)
        }
        guard cursor == total * spl else { throw QMCError.shape("decode chunks cover \(cursor) samples, expected \(total * spl)") }
        return concatenated(segs.map(\.arr), axis: 2)
    }
}

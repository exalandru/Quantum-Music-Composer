import Foundation
import MLX
import MLXNN

// HeartCodec (HeartMuLa/HeartCodec-oss-20260123), decoding half: RVQ dequantisation (8 x 8192 codes) -> flow-matching Llama transformer
// (adaLN-single, 24 + 6 blocks, 10 Euler steps, CFG 1.25, 29.76 s windows with 104 latents of in-context carried across windows) ->
// SQ-Codec decoder (causal convolutions, 25 Hz latents -> 48 kHz stereo). Reference: heartlib/heartcodec/models/{flow_matching,transformer,
// sq_codec,decoder}.py @ 5858ca8. The checkpoint's `scalar_model.encoder.*` (84 M parameters) is not used for generation.
//
// Compute is fp32 (bf16 degrades the codec audibly, the authors' README). Activations are `[B, T, C]` (MLX's convolution layout); the checkpoint's
// torch convolution layouts are transposed when loaded.

// MARK: - Weight helpers

/// A convolution weight of the checkpoint, weight-norm folded when the pair `parametrizations.weight.original{0,1}` is present
/// (`w = g * v / ||v||`, norm over every axis but 0, fp32), else the plain `.weight`. torch layout.
func heartConvWeight(_ w: Weights, _ base: String) throws -> MLXArray {
    if w.has(base + ".parametrizations.weight.original0") {
        let g = try w.take(base + ".parametrizations.weight.original0"), v = try w.take(base + ".parametrizations.weight.original1")
        return sa3FoldWeightNorm(g: g, v: v)
    }
    return try w.take(base + ".weight", dtype: .float32)
}

// MARK: - Flow-matching estimator

final class HeartFlowEstimator {
    struct Block {
        let attnNorm: MLXArray, mlpNorm: MLXArray, table: MLXArray  // [dim], [dim], [6, dim]
        let q: Lin, k: Lin, v: Lin, o: Lin, gate: Lin, up: Lin, down: Lin
        let heads: Int, headDim: Int
    }

    struct Project {
        let conv: MLXArray  // [out, k, in]
        let bias: MLXArray
        let lin: Lin
        let scale: Float
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let c = conv1d(x, conv.asType(x.dtype), stride: 1, padding: conv.dim(1) / 2) + bias.asType(x.dtype)
            return lin(c * MLXArray(scale).asType(x.dtype))
        }
    }

    struct AdaLN {
        let l1: Lin, l2: Lin, mod: Lin
        /// `[B, 6 * dim]`, `[B, dim]` from the scalar timestep `t` (the sinusoid is built on the host in fp32 like torch).
        func callAsFunction(t: Float, batch: Int, dtype: DType) -> (MLXArray, MLXArray) {
            let s = MLXArray(heartTimestepSinusoid(t)).reshaped([1, 512]).asType(dtype)
            let e = l2(silu(l1(s)))  // [1, dim]
            let m = mod(silu(e))
            return (broadcast(m, to: [batch, m.dim(-1)]), broadcast(e, to: [batch, e.dim(-1)]))
        }
    }

    let projIn: Project, connection: Project, projOut: Project
    let blocks: [Block], blocks2: [Block]
    let table1: MLXArray, table2: MLXArray
    let ada1: AdaLN, ada2: AdaLN
    let dtype: DType
    private var ropeCache: [String: (MLXArray, MLXArray)] = [:]

    init(_ w: Weights, dtype: DType) throws {
        self.dtype = dtype
        let p = "flow_matching.estimator."
        func project(_ name: String) throws -> Project {
            let conv = try heartConvWeight(w, p + name + ".ffn_1")
            return Project(
                conv: conv.transposed(0, 2, 1), bias: try w.take(p + name + ".ffn_1.bias", dtype: dtype),
                lin: try Lin(w, p + name + ".ffn_2", bias: true, dtype: dtype), scale: Float(Foundation.pow(Double(conv.dim(2)), -0.5)))
        }
        func block(_ prefix: String, heads: Int, headDim: Int) throws -> Block {
            Block(
                attnNorm: try w.take(prefix + "attn_norm.weight", dtype: dtype), mlpNorm: try w.take(prefix + "mlp_norm.weight", dtype: dtype),
                table: try w.take(prefix + "scale_shift_table", dtype: dtype),
                q: try Lin(w, prefix + "attn.q_proj", bias: false, dtype: dtype), k: try Lin(w, prefix + "attn.k_proj", bias: false, dtype: dtype),
                v: try Lin(w, prefix + "attn.v_proj", bias: false, dtype: dtype), o: try Lin(w, prefix + "attn.o_proj", bias: false, dtype: dtype),
                gate: try Lin(w, prefix + "mlp.gate", bias: false, dtype: dtype), up: try Lin(w, prefix + "mlp.up", bias: false, dtype: dtype),
                down: try Lin(w, prefix + "mlp.down", bias: false, dtype: dtype), heads: heads, headDim: headDim)
        }
        func ada(_ name: String) throws -> AdaLN {
            AdaLN(
                l1: try Lin(w, p + name + ".emb.timestep_embedder.linear_1", bias: true, dtype: dtype),
                l2: try Lin(w, p + name + ".emb.timestep_embedder.linear_2", bias: true, dtype: dtype),
                mod: try Lin(w, p + name + ".linear", bias: true, dtype: dtype))
        }
        projIn = try project("proj_in")
        connection = try project("connection_proj")
        projOut = try project("proj_out")
        blocks = try (0 ..< 24).map { try block(p + "transformer_blocks.\($0).", heads: 24, headDim: 64) }
        blocks2 = try (0 ..< 6).map { try block(p + "transformer_blocks_2.\($0).", heads: 24, headDim: 128) }
        table1 = try w.take(p + "scale_shift_table", dtype: dtype)
        table2 = try w.take(p + "scale_shift_table_2", dtype: dtype)
        ada1 = try ada("adaln_single")
        ada2 = try ada("adaln_single_2")
        var all: [MLXArray] = [table1, table2]
        for pr in [projIn, connection, projOut] { all += [pr.conv, pr.bias] + pr.lin.arrays }
        for b in blocks + blocks2 { all += [b.attnNorm, b.mlpNorm, b.table] + b.q.arrays + b.k.arrays + b.v.arrays + b.o.arrays + b.gate.arrays + b.up.arrays + b.down.arrays }
        for a in [ada1, ada2] { all += a.l1.arrays + a.l2.arrays + a.mod.arrays }
        eval(all)
    }

    /// `RotaryEmbedding`: interleaved pairs, `inv_freq = 1 / 10000^(2i / d)` over the whole head, angles `position * inv_freq` in fp32.
    private func rope(_ length: Int, headDim: Int) -> (MLXArray, MLXArray) {
        let key = "\(length)x\(headDim)"
        if let r = ropeCache[key] { return r }
        let half = headDim / 2
        let inv = (0 ..< half).map { Float(1 / Foundation.pow(10_000.0, Double(Float(2 * $0) / Float(headDim)))) }
        var c = [Float](repeating: 0, count: length * half), s = c
        for p in 0 ..< length {
            for k in 0 ..< half {
                let a = Float(p) * inv[k]
                c[p * half + k] = Foundation.cosf(a)
                s[p * half + k] = Foundation.sinf(a)
            }
        }
        let r = (MLXArray(c, [1, 1, length, half]), MLXArray(s, [1, 1, length, half]))
        ropeCache[key] = r
        return r
    }

    private func rotate(_ x: MLXArray, _ cs: (MLXArray, MLXArray)) -> MLXArray {
        let (b, h, t, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let xp = x.reshaped([b, h, t, d / 2, 2])
        let x1 = xp[.ellipsis, 0], x2 = xp[.ellipsis, 1]
        return stacked([x1 * cs.0 - x2 * cs.1, x1 * cs.1 + x2 * cs.0], axis: -1).reshaped([b, h, t, d])
    }

    private func norm(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        // `weight * (x * rsqrt(mean(x^2) + eps))`, eps 1e-6
        MLXFast.rmsNorm(x, weight: w.asType(x.dtype), eps: 1e-6)
    }

    private func run(_ b: Block, _ x: MLXArray, mod: MLXArray) -> MLXArray {
        let (bs, t, d) = (x.dim(0), x.dim(1), x.dim(2))
        let m = b.table.asType(x.dtype).expandedDimensions(axis: 0) + mod.reshaped([bs, 6, d])
        let parts = split(m, parts: 6, axis: 1)  // each [B, 1, D]
        var h = norm(x, b.attnNorm) * (1 + parts[1]) + parts[0]
        let cs = rope(t, headDim: b.headDim)
        let q = rotate(b.q(h).reshaped([bs, t, b.heads, b.headDim]).transposed(0, 2, 1, 3), cs)
        let k = rotate(b.k(h).reshaped([bs, t, b.heads, b.headDim]).transposed(0, 2, 1, 3), cs)
        let v = b.v(h).reshaped([bs, t, b.heads, b.headDim]).transposed(0, 2, 1, 3)
        let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(b.headDim).squareRoot(), mask: .none)
        var y = x + parts[2] * b.o(a.transposed(0, 2, 1, 3).reshaped([bs, t, d]))
        h = norm(y, b.mlpNorm) * (1 + parts[4]) + parts[3]
        y = y + parts[5] * b.down(silu(b.gate(h)) * b.up(h))
        return y
    }

    /// `hidden` `[B, T, 1024]` = `[x ; incontext ; mu]`, scalar timestep -> velocity `[B, T, 256]`.
    func callAsFunction(_ hidden: MLXArray, t: Float) -> MLXArray {
        let bs = hidden.dim(0)
        var s = projIn(hidden)
        let (mod1, emb1) = ada1(t: t, batch: bs, dtype: s.dtype)
        for b in blocks { s = run(b, s, mod: mod1) }
        let ss = split(table1.asType(s.dtype).expandedDimensions(axis: 0) + emb1.expandedDimensions(axis: 1), parts: 2, axis: 1)
        s = MLXFast.layerNorm(s, weight: nil, bias: nil, eps: 1e-6) * (1 + ss[1]) + ss[0]
        var x = connection(concatenated([hidden, s], axis: -1))
        let (mod2, emb2) = ada2(t: t, batch: bs, dtype: x.dtype)
        for b in blocks2 { x = run(b, x, mod: mod2) }
        let ss2 = split(table2.asType(x.dtype).expandedDimensions(axis: 0) + emb2.expandedDimensions(axis: 1), parts: 2, axis: 1)
        x = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: 1e-6) * (1 + ss2[1]) + ss2[0]
        return projOut(x)
    }
}

/// `timestep_embedding(t, scale = 1000)`: `[cos ; sin]` of `t * exp(-ln(1e4) * i / 256) * 1000`, fp32 on the host (arguments up to 1000 rad).
func heartTimestepSinusoid(_ t: Float) -> [Float] {
    let half = 256
    let ln: Float = Float(Foundation.log(10_000.0))
    var out = [Float](repeating: 0, count: 2 * half)
    for i in 0 ..< half {
        let f = Foundation.expf((-ln * Float(i)) / Float(half))
        let a = (t * f) * 1000
        out[i] = Foundation.cosf(a)
        out[half + i] = Foundation.sinf(a)
    }
    return out
}

// MARK: - SQ-Codec decoder

struct HeartConv {
    let weight: MLXArray  // [out, k, in]
    let bias: MLXArray
    let left: Int, right: Int, dilation: Int
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xp = (left + right) > 0 ? padded(x, widths: [.init((0, 0)), .init((left, right)), .init((0, 0))]) : x
        return conv1d(xp, weight.asType(x.dtype), stride: 1, padding: 0, dilation: dilation) + bias.asType(x.dtype)
    }
}

struct HeartPReLU {
    let a: MLXArray
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLX.where(x .>= 0, x, a.asType(x.dtype) * x) }
}

final class HeartSQDecoder {
    struct Unit { let c1: HeartConv, c2: HeartConv, a1: HeartPReLU, a2: HeartPReLU }
    struct UpBlock {
        let weight: MLXArray  // [out, k, in]
        let bias: MLXArray
        let stride: Int
        let units: [Unit]
    }

    let pre: HeartConv
    let blocks: [UpBlock]
    let postConv: HeartConv, postAct: HeartPReLU
    let out: HeartConv

    init(_ w: Weights) throws {
        let p = "scalar_model.decoder."
        func conv(_ base: String, causal: Bool, dilation: Int = 1, weightNorm: Bool = true) throws -> HeartConv {
            let raw = weightNorm ? try heartConvWeight(w, base) : try w.take(base + ".weight", dtype: .float32)
            let k = raw.dim(2)
            let total = dilation * (k - 1)
            return HeartConv(
                weight: raw.transposed(0, 2, 1), bias: try w.take(base + ".bias", dtype: .float32),
                left: causal ? total : total / 2, right: causal ? 0 : total / 2, dilation: dilation)
        }
        func prelu(_ n: String) throws -> HeartPReLU { HeartPReLU(a: try w.take(n + ".weight", dtype: .float32)) }
        pre = try conv(p + "0", causal: false)
        let strides = [5, 4, 4, 4, 3]
        var bs: [UpBlock] = []
        for i in 0 ..< 5 {
            let b = p + "\(i + 1)."
            let up = try heartConvWeight(w, b + "up_conv.layer")  // ConvTranspose1d [in, out, k]
            var units: [Unit] = []
            for j in 0 ..< 5 {
                let u = b + "convs.\(j)."
                units.append(Unit(
                    c1: try conv(u + "conv1", causal: true, dilation: [1, 3, 5, 7, 9][j]), c2: try conv(u + "conv2", causal: true),
                    a1: try prelu(u + "activation1"), a2: try prelu(u + "activation2")))
            }
            bs.append(UpBlock(weight: up.transposed(1, 2, 0), bias: try w.take(b + "up_conv.layer.bias", dtype: .float32), stride: strides[i], units: units))
        }
        blocks = bs
        postConv = try conv(p + "6.conv", causal: true, weightNorm: false)
        postAct = try prelu(p + "6.activation")
        out = try conv(p + "7", causal: true)
        var all = pre.arrays + postConv.arrays + out.arrays + [postAct.a]
        for b in blocks {
            all += [b.weight, b.bias]
            for u in b.units { all += u.c1.arrays + u.c2.arrays + [u.a1.a, u.a2.a] }
        }
        eval(all)
    }

    /// Latents `[B, T, 128]` -> audio `[B, T * 1920]` (the latents are first rounded to the 1/9 grid, `torch.round` half to even).
    func decode(_ latents: MLXArray) -> MLXArray {
        var x = round(9 * latents) / 9
        x = pre(x)
        for b in blocks {
            let y = convTransposed1d(x, b.weight.asType(x.dtype), stride: b.stride, padding: 0) + b.bias.asType(x.dtype)
            x = y[0..., ..<(y.dim(1) - b.stride), 0...]  // causal: the last `stride` samples are dropped
            for u in b.units { x = u.a2(u.c2(u.a1(u.c1(x)))) + x }
        }
        let (bs, t, c) = (x.dim(0), x.dim(1), x.dim(2))
        x = broadcast(x.expandedDimensions(axis: 2), to: [bs, t, 2, c]).reshaped([bs, t * 2, c])  // every frame twice
        x = out(postAct(postConv(x)))
        return x.squeezed(axis: -1)
    }
}

extension HeartConv {
    var arrays: [MLXArray] { [weight, bias] }
}

// MARK: - Codec

public enum HeartWindows {
    public static let duration = 29.76
    public static let minFrames = Int(duration * 12.5)  // 372
    public static let hopFrames = minFrames / 93 * 80  // 320
    public static let overlapFrames = minFrames - hopFrames  // 52
    public static let overlapLatents = overlapFrames * 2  // 104
    public static let latentLength = Int(duration * 25)  // 744
    public static let windowSamples = Int(duration * 48_000)  // 1 428 480
    public static let hopSamples = windowSamples / 93 * 80  // 1 228 800
    public static let overlapSamples = windowSamples - hopSamples  // 199 680
    public static let steps = 10
    public static let guidance: Float = 1.25

    /// The reference's code-repeat rule: indices into the original `frames` for the padded sequence.
    public static func paddedIndices(frames f: Int) -> [Int] {
        var idx = Array(0 ..< f)
        if idx.count < minFrames {
            while idx.count < minFrames { idx += idx }
            idx = Array(idx.prefix(minFrames))
        }
        let n = idx.count
        if (n - overlapFrames) % hopFrames > 0 {
            let target = Int((Double(n - overlapFrames) / Double(hopFrames)).rounded(.up)) * hopFrames + overlapFrames
            while idx.count < target { idx += idx }
            idx = Array(idx.prefix(target))
        }
        return idx
    }

    public static func windowStarts(paddedLength n: Int) -> [Int] { Array(stride(from: 0, through: n - hopFrames, by: hopFrames)) }
    public static func windowCount(frames f: Int) -> Int { windowStarts(paddedLength: paddedIndices(frames: f).count).count }
    public static func targetSamples(frames f: Int) -> Int { Int(Double(f) / 12.5 * 48_000) }
}

/// The window stitcher: the float64 linear crossfade (numpy's `linspace(0, 1, overlap)`) of consecutive windows, then the cut.
struct HeartStitcher {
    var output: [[Float]] = [[], []]
    static let step = 1.0 / Double(HeartWindows.overlapSamples - 1)

    mutating func add(_ wav: MLXArray) {
        let ov = HeartWindows.overlapSamples
        for ch in 0 ..< 2 {
            let cur = wav[ch].asArray(Float.self)
            if output[ch].isEmpty { output[ch] = cur; continue }
            let base = output[ch].count - ov
            for i in 0 ..< ov {
                let fadeIn = i == ov - 1 ? 1.0 : Double(i) * Self.step
                output[ch][base + i] = Float(Double(output[ch][base + i]) * (1 - fadeIn) + Double(cur[i]) * fadeIn)
            }
            output[ch] += cur[ov...]
        }
    }

    func finish(frames f: Int) -> MLXArray {
        let n = min(HeartWindows.targetSamples(frames: f), output[0].count)
        return MLXArray(Array(output[0].prefix(n)) + Array(output[1].prefix(n)), [2, n])
    }
}

public final class HeartCodec {
    let codebooks: [MLXArray]  // 8 x [8192, 32]
    let projectOut: Lin
    let condEmb: Lin
    let estimator: HeartFlowEstimator
    let sq: HeartSQDecoder
    public let dtype: DType

    /// `weightDType`: how unquantized weights are held (fp32 as shipped, or bf16 / fp16 converted); compute is `compute` (fp32 by default).
    public init(files: [URL], weightDType: DType = .float32, compute: DType = .float32) throws {
        dtype = compute
        let w = try Weights(files: files, drop: { $0.hasPrefix("scalar_model.encoder.") })
        var cbs: [MLXArray] = []
        for i in 0 ..< 8 {
            if w.has("flow_matching.vq_embed.layers.\(i)._codebook.embed") {
                cbs.append(try w.take("flow_matching.vq_embed.layers.\(i)._codebook.embed", dtype: .float32).reshaped([8192, 32]))
            } else {
                cbs.append(try w.take("flow_matching.vq_embed.codebooks.\(i)", dtype: .float32))
            }
        }
        codebooks = cbs
        projectOut = try Lin(w, "flow_matching.vq_embed.project_out", bias: true, dtype: .float32)
        condEmb = try Lin(w, "flow_matching.cond_feature_emb", bias: true, dtype: weightDType)
        estimator = try HeartFlowEstimator(w, dtype: weightDType)
        sq = try HeartSQDecoder(w)
        eval(cbs + projectOut.arrays + condEmb.arrays)
    }

    /// `ResidualVQ.get_output_from_indices`: codes `[B, 8, T]` -> `[B, T, 512]` (the eight 32-d codebook entries summed, then `project_out`).
    public func rvq(_ codes: MLXArray) -> MLXArray {
        var acc: MLXArray?
        for q in 0 ..< 8 {
            let e = take(codebooks[q], codes[0..., q, 0...].asType(.int32), axis: 0)
            acc = acc.map { $0 + e } ?? e
        }
        return projectOut(acc!)
    }

    /// The window condition `mu` `[B, 2T, 512]`: `cond_feature_emb(rvq(codes))`, every frame twice (12.5 -> 25 Hz).
    public func condition(_ codes: MLXArray) -> MLXArray {
        let q = condEmb(rvq(codes).asType(dtype))
        let (b, t, d) = (q.dim(0), q.dim(1), q.dim(2))
        return broadcast(q.expandedDimensions(axis: 2), to: [b, t, 2, d]).reshaped([b, 2 * t, d])
    }

    /// `torch.linspace(0, 1, steps + 1)` in fp32 (symmetric: the second half counts back from the end).
    static func timeSpan(_ steps: Int) -> [Float] {
        let n = steps + 1
        let step = Float(1) / Float(n - 1)
        return (0 ..< n).map { $0 < n / 2 ? Float($0) * step : 1 - Float(n - 1 - $0) * step }
    }

    /// `inference_codes(scenario = "other_seg")` + `solve_euler`: codes `[1, 8, 372]`, `trueLatents` `[1, 744, 256]` (the in-context
    /// head is its first `incontextLength` frames), `noise` `[1, 744, 256]` -> latents `[1, 744, 256]`. `onStep(step)` runs before each step.
    public func solveWindow(
        codes: MLXArray, trueLatents: MLXArray, incontextLength L: Int, noise: MLXArray, steps: Int = HeartWindows.steps,
        guidance: Float = HeartWindows.guidance, onStep: ((Int) throws -> Void)? = nil
    ) throws -> MLXArray {
        let mu = condition(codes)
        let n = mu.dim(1)
        let idx = MLXArray(Int32(0) ..< Int32(n)).reshaped([1, n, 1])
        let ictx = trueLatents.asType(dtype) * (idx .< Int32(L)).asType(dtype)
        let z = noise.asType(dtype)
        let span = Self.timeSpan(steps)
        var t = span[0], dt = span[1] - span[0]
        var x = z
        let eps = Float(1.0 - 1e-6)
        for step in 1 ... steps {
            try onStep?(step)
            if L > 0 {
                let head = (1 - eps * t) * z[0..., ..<L, 0...] + t * ictx[0..., ..<L, 0...]
                x = concatenated([head, x[0..., L..., 0...]], axis: 1)
            }
            let v: MLXArray
            if guidance > 1 {
                let inp = concatenated([concatenated([x, x], axis: 0), concatenated([ictx, ictx], axis: 0), concatenated([MLXArray.zeros(like: mu), mu], axis: 0)], axis: 2)
                let o = estimator(inp, t: t)
                let vu = o[0 ..< 1], vc = o[1 ..< 2]
                v = vu + guidance * (vc - vu)
            } else {
                v = estimator(concatenated([x, ictx, mu], axis: 2), t: t)
            }
            x = x + dt * v
            t = t + dt
            if step < steps { dt = span[step + 1] - t }
            eval(x)
        }
        if L > 0 { x = concatenated([ictx[0..., ..<L, 0...], x[0..., L..., 0...]], axis: 1) }
        return x
    }

    /// One window's latents `[1, 744, 256]` -> stereo `[2, 1 428 480]`: the two 128-channel halves as a batch.
    public func decodeWindow(_ latents: MLXArray) -> MLXArray {
        let (t, d) = (latents.dim(1), latents.dim(2))
        let x = latents.reshaped([t, 2, d / 2]).transposed(1, 0, 2)  // [2, T, 128]
        let y = sq.decode(x)
        return y[0..., ..<min(y.dim(1), HeartWindows.windowSamples)]
    }

    /// `HeartCodecDecoder.detokenize`: codes `[8, F]` -> stereo audio `[2, F / 12.5 * 48000]` (fp32 on the host, linear crossfade between windows).
    /// `noise(window)` supplies the window's `[1, 744, 256]` draw (tests inject the reference's). `window(w, windows)` runs before each window.
    public func detokenize(
        codes: MLXArray, noise: ((Int) -> MLXArray)? = nil, seed: UInt64 = 0, window: ((Int, Int) throws -> Void)? = nil,
        step: ((Int, Int) throws -> Void)? = nil, latentsOut: ((Int, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        let f = codes.dim(1)
        let idx = HeartWindows.paddedIndices(frames: f)
        let padded = take(codes, MLXArray(idx.map { Int32($0) }), axis: 1).expandedDimensions(axis: 0)  // [1, 8, N]
        let starts = HeartWindows.windowStarts(paddedLength: idx.count)
        let L = HeartWindows.latentLength, keep = HeartWindows.overlapLatents
        var key = MLXRandom.key(seed)
        var previous: MLXArray?
        var stitch = HeartStitcher()
        for (w, s) in starts.enumerated() {
            try window?(w, starts.count)
            let c = padded[0..., 0..., s ..< (s + HeartWindows.minFrames)]
            var z: MLXArray
            if let n = noise {
                z = n(w)
            } else {
                let (next, sub) = MLXRandom.split(key: key)
                key = next
                z = MLXRandom.normal([1, L, 256], key: sub)
            }
            let lat: MLXArray
            if let prev = previous {
                let carry = prev[0..., (L - keep)..., 0...]
                let tl = concatenated([carry, MLXArray.zeros([1, L - keep, 256])], axis: 1)
                lat = try solveWindow(codes: c, trueLatents: tl, incontextLength: keep, noise: z, onStep: { try step?(w, $0) })
            } else {
                lat = try solveWindow(codes: c, trueLatents: MLXArray.zeros([1, L, 256]), incontextLength: 0, noise: z, onStep: { try step?(w, $0) })
            }
            eval(lat)
            latentsOut?(w, lat)
            previous = lat
            let wav = decodeWindow(lat).asType(.float32)
            eval(wav)
            stitch.add(wav)
            Memory.clearCache()
        }
        return stitch.finish(frames: f)
    }

    /// The SQ-Codec + stitching half on its own: per-window latents `[1, 744, 256]` -> audio (tests feed the reference's latents).
    public func assemble(latents: [MLXArray], frames f: Int) -> MLXArray {
        var stitch = HeartStitcher()
        for lat in latents {
            let wav = decodeWindow(lat).asType(.float32)
            eval(wav)
            stitch.add(wav)
            Memory.clearCache()
        }
        return stitch.finish(frames: f)
    }
}

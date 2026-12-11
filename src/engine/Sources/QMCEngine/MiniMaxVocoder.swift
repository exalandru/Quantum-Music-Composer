import Foundation
import MLX

/// MiniMax Music 3 Flow-VAE decoder, "vocoder" (diffusers @ dafe3733 `minimax_music3_vocoder.py:28-115`): a DAC-style decoder from the 128-channel
/// latents (two 64-channel streams = left / right, decoded as batch 2) to 44.1 kHz stereo, hop 512. Weight norm folded in fp32 at load
/// (ConvTranspose `weight_g` is per INPUT channel: the norm runs over every axis but 0 for both kinds of conv). Activations are NLC.
public final class MiniMaxVocoder {
    public static let hop = 512, sampleRate = 44_100, latentChannels = 128
    static let strides = [8, 8, 4, 2]
    static let dilations = [1, 3, 9]

    /// `x + sin^2(alpha x) / (alpha + 1e-9)`; alpha is used as stored (no exp, no beta).
    struct Snake {
        let alpha: MLXArray  // [C]
        let invAlpha: MLXArray
        init(_ w: Weights, _ p: String) throws {
            alpha = try w.take(p + ".alpha", dtype: .float32).reshaped([-1])
            invAlpha = reciprocal(alpha + 1e-9)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { x + invAlpha * square(sin(alpha * x)) }
    }

    struct Conv {
        let w: MLXArray, b: MLXArray  // [out, K, in]
        let padding: Int, dilation: Int
        init(_ w: Weights, _ p: String, padding: Int, dilation: Int = 1) throws {
            self.w = sa3FoldWeightNorm(g: try w.take(p + ".weight_g"), v: try w.take(p + ".weight_v")).swappedAxes(1, 2)
            b = try w.take(p + ".bias", dtype: .float32)
            self.padding = padding
            self.dilation = dilation
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { conv1d(x, w, padding: padding, dilation: dilation) + b }
    }

    struct ConvT {
        let w: MLXArray, b: MLXArray  // [out, K, in]
        let stride: Int, padding: Int
        init(_ w: Weights, _ p: String, stride: Int) throws {
            // torch [in, out, K], weight_g [in, 1, 1]
            self.w = sa3FoldWeightNorm(g: try w.take(p + ".weight_g"), v: try w.take(p + ".weight_v")).transposed(1, 2, 0)
            b = try w.take(p + ".bias", dtype: .float32)
            self.stride = stride
            padding = (stride + 1) / 2  // ceil(stride / 2)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { convTransposed1d(x, w, stride: stride, padding: padding) + b }
    }

    struct Residual {
        let s1: Snake, c1: Conv, s2: Snake, c2: Conv
        init(_ w: Weights, _ p: String, dilation: Int) throws {
            s1 = try Snake(w, p + ".snake1")
            c1 = try Conv(w, p + ".conv1", padding: 3 * dilation, dilation: dilation)  // (7 - 1) * d / 2
            s2 = try Snake(w, p + ".snake2")
            c2 = try Conv(w, p + ".conv2", padding: 0)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { x + c2(s2(c1(s1(x)))) }
        var arrays: [MLXArray] { [c1.w, c1.b, c2.w, c2.b, s1.alpha, s1.invAlpha, s2.alpha, s2.invAlpha] }
    }

    struct Block {
        let snake: Snake
        let up: ConvT
        let res: [Residual]
        init(_ w: Weights, _ p: String, stride: Int) throws {
            snake = try Snake(w, p + ".snake1")
            up = try ConvT(w, p + ".conv_t1", stride: stride)
            res = try dilations.enumerated().map { try Residual(w, "\(p).res_unit\($0.offset + 1)", dilation: $0.element) }
        }

        var arrays: [MLXArray] { [snake.alpha, snake.invAlpha, up.w, up.b] + res.flatMap { $0.arrays } }
    }

    let decInW: MLXArray, decInB: MLXArray  // [1024, 1, 64] 1x1 conv
    let convIn: Conv
    let blocks: [Block]
    let snakeOut: Snake
    let convOut: Conv

    /// `files`: `vocoder/diffusion_pytorch_model.safetensors`.
    public init(files: [URL]) throws {
        let w = try Weights(files: files, castFloats: .float32)
        decInW = try w.take("dec_in_proj.weight", dtype: .float32).swappedAxes(1, 2)
        decInB = try w.take("dec_in_proj.bias", dtype: .float32)
        convIn = try Conv(w, "conv_in", padding: 3)
        blocks = try Self.strides.enumerated().map { try Block(w, "blocks.\($0.offset)", stride: $0.element) }
        snakeOut = try Snake(w, "snake_out")
        convOut = try Conv(w, "conv_out", padding: 3)
        let extra = w.unused()
        guard extra.isEmpty else { throw QMCError.config("vocoder: unexpected tensors \(extra)") }
        eval([decInW, decInB, convIn.w, convIn.b, snakeOut.alpha, snakeOut.invAlpha, convOut.w, convOut.b] + blocks.flatMap { $0.arrays })
    }

    /// Probe names (channel-last `[2, T, C]`): `decInProj`, `convIn`, `block{i}ConvT`, `block{i}Res1`, `block{i}`, `snakeOut`, `convOut`.
    public typealias Probe = (String, MLXArray) -> Void

    /// Latents `[1, 128, L]` -> waveform `[1, 2, L * 512]` (tanh output, before the stitch clamp).
    public func decode(_ latents: MLXArray, probe: Probe? = nil) -> MLXArray {
        let b = latents.dim(0), l = latents.dim(2)
        // reshape(batch * 2, 64, L): channels 0-63 = left, 64-127 = right
        var h = latents.asType(.float32).reshaped([b * 2, Self.latentChannels / 2, l]).transposed(0, 2, 1)
        h = conv1d(h, decInW) + decInB
        probe?("decInProj", h)
        h = convIn(h)
        probe?("convIn", h)
        for (i, blk) in blocks.enumerated() {
            h = blk.up(blk.snake(h))
            probe?("block\(i)ConvT", h)
            for (j, r) in blk.res.enumerated() {
                h = r(h)
                if j == 0 { probe?("block\(i)Res1", h) }
            }
            probe?("block\(i)", h)
        }
        let s = snakeOut(h)
        probe?("snakeOut", s)
        let c = convOut(s)
        probe?("convOut", c)
        // [2b, T, 1] -> [b, 2, T]
        return tanh(c).reshaped([b, 2, c.dim(1)])
    }

    /// The reference's `decode` (decoders.py:59-95): per window crop the left 86 latents (windows > 0) and the right 258 (windows < last), concat, clamp.
    /// `windows`: the windows' latents `[1, 128, L_k]` as `MiniMaxSampler.run` returns them. Returns `[1, 2, N]`.
    public func decodeWindows(_ windows: [MLXArray], waveform: ((Int, MLXArray) throws -> Void)? = nil) rethrows -> MLXArray {
        var pieces: [MLXArray] = []
        for (k, z) in windows.enumerated() {
            let wave = decode(z)
            eval(wave)
            try waveform?(k, wave)
            let r = MiniMaxFrames.keptSamples(window: k, of: windows.count, latents: z.dim(2))
            pieces.append(wave[0..., 0..., r])
        }
        let all = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 2)
        let out = clip(all, min: -1, max: 1)
        eval(out)
        return out
    }
}

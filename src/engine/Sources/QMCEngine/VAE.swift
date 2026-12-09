import Foundation
import MLX

/// Oobleck (Stable-Audio-style) VAE decoder: 64-channel 25 Hz latents -> 48 kHz stereo. Weight norm is fused at load
/// (`g * v / (||v|| + 1e-9)` per output channel, in fp32 from the bf16 checkpoint), convolutions are NLC, the
/// compute dtype is fp32 (as the shipping path; the checkpoint is bf16).
public final class OobleckDecoder {
    struct Snake {
        let alpha: MLXArray, beta: MLXArray  // already exp()'d: [C]
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            x + reciprocal(beta + 1e-9) * MLX.pow(sin(alpha * x), 2)
        }
    }

    struct Conv {
        let w: MLXArray  // [out, K, in]
        let b: MLXArray?
        let stride: Int, padding: Int, dilation: Int
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let y = conv1d(x, w, stride: stride, padding: padding, dilation: dilation)
            return b.map { y + $0 } ?? y
        }
    }

    struct ConvT {
        let w: MLXArray  // [out, K, in]
        let b: MLXArray
        let stride: Int, padding: Int
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            convTransposed1d(x, w, stride: stride, padding: padding) + b
        }
    }

    struct Residual {
        let s1: Snake, c1: Conv, s2: Snake, c2: Conv
        func callAsFunction(_ x: MLXArray) -> MLXArray { x + c2(s2(c1(s1(x)))) }
    }

    struct Block {
        let snake: Snake
        let up: ConvT
        let res: [Residual]
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var h = up(snake(x))
            for r in res { h = r(h) }
            return h
        }
    }

    let conv1: Conv
    let blocks: [Block]
    let snake: Snake
    let conv2: Conv
    public static let hop = 1920
    public static let sampleRate = 48000

    static func fused(_ w: Weights, _ p: String, transposed: Bool) throws -> MLXArray {
        let g = try w.take(p + ".weight_g", dtype: .float32)
        let v = try w.take(p + ".weight_v", dtype: .float32)
        let flat = v.reshaped([v.dim(0), -1])
        let norm = sqrt(sum(flat * flat, axis: 1)).reshaped(g.shape)
        let fusedW = g * v / (norm + 1e-9)
        return transposed ? fusedW.transposed(1, 2, 0) : fusedW.swappedAxes(1, 2)
    }

    static func snake(_ w: Weights, _ p: String) throws -> Snake {
        let a = try w.take(p + ".alpha", dtype: .float32).reshaped([-1])
        let b = try w.take(p + ".beta", dtype: .float32).reshaped([-1])
        return Snake(alpha: exp(a), beta: exp(b))
    }

    static func conv(_ w: Weights, _ p: String, stride: Int = 1, padding: Int, dilation: Int = 1, bias: Bool = true) throws -> Conv {
        Conv(
            w: try fused(w, p, transposed: false), b: bias ? try w.take(p + ".bias", dtype: .float32) : nil,
            stride: stride, padding: padding, dilation: dilation)
    }

    /// `directory` is the bundle's `vae/` folder (`diffusion_pytorch_model.safetensors` + `config.json`).
    public convenience init(directory: URL) throws {
        try self.init(files: try ModelFiles(directory: directory, recursive: false))
    }

    /// `files`: the vae part keyed relative to it (`config.json`, `diffusion_pytorch_model-0000N.safetensors`).
    public init(files: ModelFiles) throws {
        struct Cfg: Decodable {
            let decoder_channels: Int
            let decoder_input_channels: Int
            let downsampling_ratios: [Int]
            let channel_multiples: [Int]
            let audio_channels: Int
        }
        let cfg = try JSONDecoder().decode(Cfg.self, from: Data(contentsOf: try files.url("config.json")))
        let w = try Weights(
            files: try files.requiredURLs(under: "", suffix: ".safetensors"), drop: { $0.hasPrefix("encoder.") })
        let ups = Array(cfg.downsampling_ratios.reversed())
        let cm = [1] + cfg.channel_multiples
        conv1 = try Self.conv(w, "decoder.conv1", padding: 3)
        var bs: [Block] = []
        for (i, s) in ups.enumerated() {
            let p = "decoder.block.\(i)"
            _ = cfg.decoder_channels * cm[ups.count - i]
            var res: [Residual] = []
            for (j, d) in [1, 3, 9].enumerated() {
                let rp = "\(p).res_unit\(j + 1)"
                res.append(Residual(
                    s1: try Self.snake(w, rp + ".snake1"), c1: try Self.conv(w, rp + ".conv1", padding: 3 * d, dilation: d),
                    s2: try Self.snake(w, rp + ".snake2"), c2: try Self.conv(w, rp + ".conv2", padding: 0)))
            }
            bs.append(Block(
                snake: try Self.snake(w, p + ".snake1"),
                up: ConvT(w: try Self.fused(w, p + ".conv_t1", transposed: true), b: try w.take(p + ".conv_t1.bias", dtype: .float32),
                          stride: s, padding: Int((Double(s) / 2).rounded(.up))),
                res: res))
        }
        blocks = bs
        snake = try Self.snake(w, "decoder.snake1")
        conv2 = try Self.conv(w, "decoder.conv2", padding: 3, bias: false)
        eval([conv1.w, conv2.w])
    }

    /// `[B, T, 64]` -> `[B, T * 1920, 2]`.
    public func decode(_ z: MLXArray) -> MLXArray {
        var h = conv1(z)
        for b in blocks { h = b(h) }
        return conv2(snake(h))
    }

    /// `_mlx_decode_single`: chunks of 512 frames, 64 frames of overlap on each side, overlap discarded.
    public func decodeTiled(_ z: MLXArray, chunk: Int = 512, overlap: Int = 64) -> MLXArray {
        try! decodeTiledChecked(z, chunk: chunk, overlap: overlap)
    }

    /// As `decodeTiled`; `onChunk(done, total)` runs before every chunk and may throw (cancellation).
    public func decodeTiledChecked(_ z: MLXArray, chunk: Int = 512, overlap: Int = 64, onChunk: ((Int, Int) throws -> Void)? = nil) throws -> MLXArray {
        let frames = z.dim(1)
        if frames <= chunk {
            try onChunk?(0, 1)
            return decode(z)
        }
        let stride = chunk - 2 * overlap
        let n = Int((Double(frames) / Double(stride)).rounded(.up))
        var parts: [MLXArray] = []
        var upsample: Double?
        for i in 0 ..< n {
            try onChunk?(i, n)
            let cs = i * stride
            let ce = min(cs + stride, frames)
            let ws = max(0, cs - overlap)
            let we = min(frames, ce + overlap)
            let a = decode(z[0..., ws ..< we, 0...])
            eval(a)
            if upsample == nil { upsample = Double(a.dim(1)) / Double(we - ws) }
            let ts = Int((Double(cs - ws) * upsample!).rounded(.toNearestOrEven))
            let te = Int((Double(we - ce) * upsample!).rounded(.toNearestOrEven))
            let end = te > 0 ? a.dim(1) - te : a.dim(1)
            let piece = a[0..., ts ..< end, 0...]
            eval(piece)
            parts.append(piece)
            if (i + 1) % 4 == 0 { MLX.GPU.clearCache() }
        }
        return concatenated(parts, axis: 1)
    }
}

// MARK: - WAV

public enum WAV {
    /// 24-bit PCM, interleaved, little endian; `samples` `[N, channels]` host floats in [-1, 1] (clipped, rounded to nearest).
    public static func write24(url: URL, samples: [Float], channels: Int, sampleRate: Int) throws {
        var data = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 2)) }
        let bytes = UInt32(samples.count * 3)
        data.reserveCapacity(44 + samples.count * 3)
        data.append(contentsOf: Array("RIFF".utf8)); u32(36 + bytes)
        data.append(contentsOf: Array("WAVE".utf8)); data.append(contentsOf: Array("fmt ".utf8))
        u32(16); u16(1); u16(UInt16(channels)); u32(UInt32(sampleRate))
        u32(UInt32(sampleRate * channels * 3)); u16(UInt16(channels * 3)); u16(24)
        data.append(contentsOf: Array("data".utf8)); u32(bytes)
        var pcm = [UInt8](repeating: 0, count: samples.count * 3)
        for (i, s) in samples.enumerated() {
            let v = Int32((max(-1, min(1, s)) * 8_388_607).rounded())
            pcm[i * 3] = UInt8(truncatingIfNeeded: v)
            pcm[i * 3 + 1] = UInt8(truncatingIfNeeded: v >> 8)
            pcm[i * 3 + 2] = UInt8(truncatingIfNeeded: v >> 16)
        }
        data.append(contentsOf: pcm)
        try data.write(to: url)
    }

    /// 32-bit float, interleaved (no quantization: the 16-bit noise floor hides the model's >10 kHz content).
    public static func writeFloat(url: URL, samples: [Float], channels: Int, sampleRate: Int) throws {
        var data = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 2)) }
        let bytes = UInt32(samples.count * 4)
        data.append(contentsOf: Array("RIFF".utf8)); u32(36 + bytes)
        data.append(contentsOf: Array("WAVE".utf8)); data.append(contentsOf: Array("fmt ".utf8))
        u32(16); u16(3); u16(UInt16(channels)); u32(UInt32(sampleRate))
        u32(UInt32(sampleRate * channels * 4)); u16(UInt16(channels * 4)); u16(32)
        data.append(contentsOf: Array("data".utf8)); u32(bytes)
        samples.withUnsafeBufferPointer { data.append(Data(buffer: $0)) }
        try data.write(to: url)
    }

    /// 16-bit PCM, interleaved, `samples` `[N, channels]` host floats in [-1, 1] (clipped).
    public static func write(url: URL, samples: [Float], channels: Int, sampleRate: Int) throws {
        var data = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 2)) }
        let bytes = UInt32(samples.count * 2)
        data.append(contentsOf: Array("RIFF".utf8)); u32(36 + bytes)
        data.append(contentsOf: Array("WAVE".utf8)); data.append(contentsOf: Array("fmt ".utf8))
        u32(16); u16(1); u16(UInt16(channels)); u32(UInt32(sampleRate))
        u32(UInt32(sampleRate * channels * 2)); u16(UInt16(channels * 2)); u16(16)
        data.append(contentsOf: Array("data".utf8)); u32(bytes)
        var pcm = [Int16](repeating: 0, count: samples.count)
        for (i, s) in samples.enumerated() { pcm[i] = Int16((max(-1, min(1, s)) * 32767).rounded()) }
        pcm.withUnsafeBufferPointer { data.append(Data(buffer: $0)) }
        try data.write(to: url)
    }
}

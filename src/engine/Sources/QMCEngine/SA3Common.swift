import Foundation
import MLX
import MLXNN

// Stable Audio 3 Medium (stabilityai/stable-audio-3-medium), ported from Stability's official `stable-audio-3`
// (PyTorch path, https://github.com/Stability-AI/stable-audio-3 @ 4007b6f): T5Gemma encoder -> DiT (rf_denoiser, 24 blocks of
// differential attention) -> ping-pong sampler -> SAME-L decoder. See PORT-NOTES.md ("P6a").

// MARK: - Constants of the Medium checkpoint (validated against model_config.json by `SA3Config`)

public enum SA3 {
    public static let sampleRate = 44100
    public static let channels = 2
    /// Samples per latent frame (SAME-L: 16 x patch 256).
    public static let samplesPerLatent = 4096
    public static let latentChannels = 256
    public static let embedDim = 1536
    public static let depth = 24
    public static let heads = 24
    public static let headDim = 64
    public static let ropeDims = 32
    public static let memoryTokens = 64
    public static let condTokenDim = 768
    public static let promptTokens = 256
    public static let secondsMax: Float = 384
    public static let headroomSeconds = 6.0
    /// The reference decodes in chunks of 128 latents with an overlap of 32 once the sequence has at least 128 latents.
    public static let decodeChunk = 128
    public static let decodeOverlap = 32
    public static let defaultSteps = 8
    public static let maxSeconds = 380.0
    /// `sample_size` of model_config.json: the reference never allocates more (380.4 s).
    public static let modelSampleSize = 16_777_216
    /// `mask_noise` of the SAME-L decoder (new tokens) and the 1e-3 `noise_regularize` of the soft-norm bottleneck.
    public static let decoderMaskNoise: Float = 0.1
    public static let bottleneckNoise: Float = 1e-3

    /// Latent frames the reference allocates for a request of `seconds` (the model's 6 s of headroom, aligned to 8192 samples).
    public static func latentLength(seconds: Double) -> Int {
        let target = Int((seconds + headroomSeconds) * Double(sampleRate))
        let ds = samplesPerLatent
        var samples = (target + ds - 1) / ds * ds
        let align = ds * 2  // chunk_size 32 / first stride 16
        samples = (samples + align - 1) / align * align
        return min(samples, modelSampleSize) / ds
    }

    /// `compute_effective_seq_len_from_conditioning` + headroom tokens, clamped to the sequence: positions >= this are padding.
    public static func validLength(seconds: Double, latentLength: Int) -> Int {
        let raw = Int((Double(Int(seconds * Double(sampleRate))) / Double(samplesPerLatent)).rounded(.up))
        let headroom = Int(headroomSeconds * Double(sampleRate) / Double(samplesPerLatent))
        return min(raw + headroom, latentLength)
    }
}

/// The numbers of `model_config.json` this port is written for; any other checkpoint is refused.
public struct SA3Config {
    public static func validate(_ url: URL) throws {
        guard let data = try? Data(contentsOf: url), let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let model = o["model"] as? [String: Any], let diff = model["diffusion"] as? [String: Any],
              let cfg = diff["config"] as? [String: Any]
        else { throw QMCError.weights("model_config.json missing or unreadable: \(url.path)") }
        func int(_ d: [String: Any], _ k: String) -> Int? { (d[k] as? NSNumber)?.intValue }
        guard (o["sample_rate"] as? NSNumber)?.intValue == SA3.sampleRate, int(cfg, "embed_dim") == SA3.embedDim, int(cfg, "depth") == SA3.depth,
              int(cfg, "num_heads") == SA3.heads, int(cfg, "num_memory_tokens") == SA3.memoryTokens, int(cfg, "io_channels") == SA3.latentChannels,
              int(cfg, "cond_token_dim") == SA3.condTokenDim, diff["diffusion_objective"] as? String == "rf_denoiser"
        else { throw QMCError.weights("model_config.json is not Stable Audio 3 Medium: \(url.path)") }
    }
}

// MARK: - Host-side helpers

/// The 128 frequencies of `ExpoFourierFeatures(256, 0.5, 10000)` exactly as torch's fp32 pipeline produces them
/// (`exp(linspace(0, 1, 128) * (ln 10000 - ln 0.5) + ln 0.5)`, every op rounded to Float32), as IEEE bit patterns. The exponent argument
/// reaches 9.9 where one ulp is 1e-6, so the table differs from the exact exponentials by up to 1.2e-6 relative, which `t * f * 2 pi`
/// (arguments up to 6e4) turns into radians: it has to be the reference's table, not a better one. (Test: `testExpoFrequencyTable`.)
let sa3ExpoFrequencyBits: [UInt32] = [
        0x3F000000, 0x3F0A6187, 0x3F159A95, 0x3F21BCA5, 0x3F2EDA9D, 0x3F3D08EB, 0x3F4C5DA6, 0x3F5CF0AC,
        0x3F6EDBD1, 0x3F811D7D, 0x3F8B962C, 0x3F96E842, 0x3FA32562, 0x3FB0609A, 0x3FBEAE8A, 0x3FCE2577,
        0x3FDEDD75, 0x3FF0F090, 0x40023D77, 0x400CCD82, 0x401838D7, 0x40249142, 0x4031EA00, 0x404057D7,
        0x404FF140, 0x4060CE88, 0x407309F2, 0x40835FF6, 0x408E078C, 0x40998C5B, 0x40A60051, 0x40B376D3,
        0x40C204D6, 0x40D1C10C, 0x40E2C3EF, 0x40F52806, 0x410484F7, 0x410F4455, 0x411AE2D5, 0x4127728F,
        0x41350718, 0x4143B592, 0x415394E0, 0x4164BDB8, 0x41774AD4, 0x4185AC8C, 0x419083E1, 0x419C3C49,
        0x41A8E80A, 0x41B69ADA, 0x41C56A15, 0x41D56CC7, 0x41E6BBE1, 0x41F97261, 0x4206D6B2, 0x4211C634,
        0x421D98BF, 0x422A60C5, 0x42383223, 0x42472264, 0x425748D2, 0x4268BE87, 0x427B9EC4, 0x42880370,
        0x42930B55, 0x429EF83F, 0x42ABDCC6, 0x42B9CCF6, 0x42C8DE88, 0x42D928FB, 0x42EAC5A2, 0x42FDCFF0,
        0x430932D0, 0x43145350, 0x43205AD3, 0x432D5C1C, 0x433B6B64, 0x434A9E91, 0x435B0D54, 0x436CD14A,
        0x43800308, 0x438A64CC, 0x43959E1D, 0x43A1C07A, 0x43AEDEBF, 0x43BD0D61, 0x43CC627C, 0x43DCF5EB,
        0x43EEE17A, 0x44012090, 0x440B997C, 0x4416EBD5, 0x44232942, 0x443064CB, 0x443EB30E, 0x444E2A56,
        0x445EE2BE, 0x4470F644, 0x4482408C, 0x448CD0D7, 0x44983C71, 0x44A49526, 0x44B1EE31, 0x44C05C5D,
        0x44CFF62F, 0x44E0D3DC, 0x44F30FB3, 0x45036316, 0x450E0AEE, 0x45199000, 0x45260440, 0x45337B10,
        0x45420966, 0x4551C5F6, 0x4562C95C, 0x45752DE0, 0x45848821, 0x458F47BC, 0x459AE680, 0x45A77686,
        0x45B50B5F, 0x45C3BA31, 0x45D399DC, 0x45E4C318, 0x45F750BE, 0x4605AFBD, 0x46108752, 0x461C4001,
]

/// `Float(Double.pi)`: Swift's `Float.pi` is rounded toward zero (3.1415925), torch's `math.pi` scalar becomes 3.1415927 in fp32.
let sa3Pi = Float(Double.pi)

let sa3ExpoFrequencies: [Float] = sa3ExpoFrequencyBits.map { Float(bitPattern: $0) }

/// `ExpoFourierFeatures(256, 0.5, 10000)` of one scalar as torch computes it in fp32 (`cos(t * f * 2 * pi)`, `sin(...)`, each
/// product rounded to Float32), on the host: the arguments reach 6e4, where a GPU `cos` / `sin` (fast math) is not accurate.
public func sa3ExpoFourier(_ t: Float) -> [Float] {
    let half = sa3ExpoFrequencies.count
    var out = [Float](repeating: 0, count: 2 * half)
    for i in 0 ..< half {
        let a = (t * sa3ExpoFrequencies[i]) * 2 * sa3Pi
        out[i] = Foundation.cosf(a)
        out[half + i] = Foundation.sinf(a)
    }
    return out
}

/// The same table computed op by op in Float32 on the host (what the reference's pipeline does; only `expf` may differ in the last bit).
func sa3ExpoFrequenciesRecomputed() -> [Float] {
    let half = 128
    let logMin = Float(Foundation.log(0.5)), span = Float(Foundation.log(10000.0) - Foundation.log(0.5))
    let step = 1.0 / Float(half - 1)
    return (0 ..< half).map { i in
        let ramp: Float = i < half / 2 ? Float(i) * step : 1.0 - Float(half - 1 - i) * step
        return Foundation.expf(ramp * span + logMin)
    }
}

/// `cos` / `sin` tables `[1, 1, length, 2 * invFreq.count]` (rotate-half layout) from the checkpoint's own `inv_freq` buffer.
func sa3RopeTables(length: Int, invFreq: [Float]) -> (cos: MLXArray, sin: MLXArray) {
    let half = invFreq.count, dim = 2 * half
    var c = [Float](repeating: 0, count: length * dim)
    var s = [Float](repeating: 0, count: length * dim)
    for p in 0 ..< length {
        for k in 0 ..< half {
            let f = Float(p) * invFreq[k]
            let cv = Foundation.cosf(f), sv = Foundation.sinf(f)
            c[p * dim + k] = cv
            c[p * dim + half + k] = cv
            s[p * dim + k] = sv
            s[p * dim + half + k] = sv
        }
    }
    return (MLXArray(c, [1, 1, length, dim]), MLXArray(s, [1, 1, length, dim]))
}

/// Partial rotary embedding: the first `cos.dim(-1)` of the head dimension is rotated, the rest passes through.
func sa3ApplyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let r = cos.dim(-1)
    if r == x.dim(-1) { return applyRope(x, cos: cos, sin: sin) }
    return concatenated([applyRope(x[.ellipsis, ..<r], cos: cos, sin: sin), x[.ellipsis, r...]], axis: -1)
}

/// Folds a `weight_norm` pair into one tensor: `w = g * v / ||v||` (the norm over every axis but 0), in fp32.
func sa3FoldWeightNorm(g: MLXArray, v: MLXArray) -> MLXArray {
    let v32 = v.asType(.float32), g32 = g.asType(.float32)
    let axes = Array(1 ..< v.ndim)
    let n = sqrt(sum(v32 * v32, axes: axes, keepDims: true))
    return g32 * v32 / n
}

/// `gamma * tanh(alpha * x) + beta` (SAME's DynamicTanh norm).
struct DyT {
    let alpha: MLXArray, gamma: MLXArray, beta: MLXArray
    init(_ w: Weights, _ p: String, dtype: DType) throws {
        alpha = try w.take(p + ".alpha", dtype: dtype)
        gamma = try w.take(p + ".gamma", dtype: dtype)
        beta = try w.take(p + ".beta", dtype: dtype)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let d = x.dtype
        return gamma.asType(d) * tanh(alpha.asType(d) * x) + beta.asType(d)
    }
}

/// A 1x1 `nn.Conv1d` weight `[out, in, 1]` used on `[B, T, C]` as a matrix product (no bias).
func sa3Conv1x1(_ w: Weights, _ key: String, dtype: DType) throws -> Lin {
    let k = try w.take(key, dtype: dtype)
    return Lin(weight: k.reshaped([k.dim(0), k.dim(1)]))
}

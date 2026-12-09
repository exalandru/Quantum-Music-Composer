import Darwin
import Foundation
import MLX

// MARK: - Errors

public enum QMCError: Error, CustomStringConvertible {
    case missingWeight(String)
    case shape(String)
    case config(String)
    case cancelled
    /// A weights file is missing, truncated or unreadable (the message names it). Protocol code `weights`.
    case weights(String)
    /// The request itself is wrong. Protocol code `invalid`.
    case invalid(String)

    public var description: String {
        switch self {
        case .weights(let m): return m
        case .invalid(let m): return m
        case .missingWeight(let k): return "weight missing: \(k)"
        case .shape(let m): return "shape: \(m)"
        case .config(let m): return "config: \(m)"
        case .cancelled: return "cancelled"
        }
    }
}

// MARK: - Weights

/// A checkpoint as name -> array, loaded from one or more safetensors files.
public final class Weights {
    public private(set) var tensors: [String: MLXArray]
    private var used = Set<String>()
    /// The quantization group size of this checkpoint's `.scales` tensors (the job's `groupSize`; 64 is what `qmc-engine convert` writes).
    public let groupSize: Int

    public init(_ tensors: [String: MLXArray], groupSize: Int = QuantRules.groupSize) {
        self.tensors = tensors
        self.groupSize = groupSize
    }

    /// `castFloats`: floating-point tensors are converted (and evaluated) shard by shard, so a 20 GB fp32 checkpoint
    /// never has more than one shard resident next to the converted result. `keepNative` exempts keys from the cast.
    /// `groupSize` is the job's; `expectBits` (the job's `bits`, product paths) makes the load refuse a job whose bits / group size do
    /// not match the loaded `.scales` shapes. Files are read by `loadSafetensors`, whatever they are named.
    public convenience init(
        files: [URL], keepPrefix: String? = nil, castFloats: DType? = nil, keepNative: (String) -> Bool = { _ in false },
        drop: (String) -> Bool = { _ in false }, groupSize: Int = QuantRules.groupSize, expectBits: Int? = nil, model: String = "weights"
    ) throws {
        var all: [String: MLXArray] = [:]
        for f in files {
            var converted: [String: MLXArray] = [:]
            for (k, v) in try loadSafetensors(f) where !drop(k) {
                if let p = keepPrefix, !k.hasPrefix(p) { continue }
                if let d = castFloats, !keepNative(k), v.dtype != d, v.dtype == .float32 || v.dtype == .bfloat16 || v.dtype == .float16 {
                    converted[k] = v.asType(d)
                } else {
                    converted[k] = v
                }
            }
            if castFloats != nil { eval(Array(converted.values)) }
            all.merge(converted) { $1 }
        }
        self.init(all, groupSize: groupSize)
        if let bits = expectBits { try verifyQuantization(bits: bits, groupSize: groupSize, model: model) }
    }

    public func has(_ key: String) -> Bool { tensors[key] != nil }

    public func take(_ key: String, dtype: DType? = nil) throws -> MLXArray {
        guard let a = tensors[key] else { throw QMCError.missingWeight(key) }
        used.insert(key)
        if let d = dtype, a.dtype != d { return a.asType(d) }
        return a
    }

    public func unused() -> [String] { tensors.keys.filter { !used.contains($0) }.sorted() }
}

/// All `model-0000x-of-0000y.safetensors` shards of a checkpoint directory.
public func safetensorsShards(in dir: URL) throws -> [URL] {
    let names = try FileManager.default.contentsOfDirectory(atPath: dir.path)
    return names.filter { $0.hasSuffix(".safetensors") }.sorted().map { dir.appendingPathComponent($0) }
}

// MARK: - Layers

/// `nn.Linear`: `addMM(bias, x, w.T)` when there is a bias (bit-matches mlx.nn.Linear), `matmul` otherwise.
/// With `castToInput` the stored weight is converted to the activation dtype at use, so bf16 weights can run in
/// fp32 compute (the shipping MLX-py numerics) without holding a second copy.
/// A weight with a sibling `<prefix>.scales` is MLX affine-quantized (group size = the checkpoint's `Weights.groupSize`; the bit width follows from the shapes):
/// `quantizedMM` then runs with the activation dtype, the packed weight is never expanded.
public struct Lin {
    public let weight: MLXArray  // [out, in]; packed uint32 [out, in * bits / 32] when quantized
    public let bias: MLXArray?
    public let scales: MLXArray?
    public let quantBiases: MLXArray?
    public let bits: Int
    /// Group size of the quantization (0 when not quantized).
    public let groupSize: Int

    public init(weight: MLXArray, bias: MLXArray? = nil) {
        self.weight = weight
        self.bias = bias
        scales = nil
        quantBiases = nil
        bits = 0
        groupSize = 0
    }

    public init(_ w: Weights, _ prefix: String, bias hasBias: Bool, dtype: DType, biasDType: DType? = nil) throws {
        if w.has(prefix + ".scales") {
            let packed = try w.take(prefix + ".weight")
            let sc = try w.take(prefix + ".scales")
            weight = packed
            scales = sc
            quantBiases = try w.take(prefix + ".biases")
            groupSize = w.groupSize
            let inDim = sc.dim(-1) * w.groupSize
            guard inDim > 0, (packed.dim(-1) * 32) % inDim == 0 else {
                throw QMCError.shape("\(prefix): packed \(packed.shape) does not fit scales \(sc.shape)")
            }
            bits = packed.dim(-1) * 32 / inDim
            guard [2, 3, 4, 5, 6, 8].contains(bits) else { throw QMCError.shape("\(prefix): \(bits) bits") }
        } else {
            weight = try w.take(prefix + ".weight", dtype: dtype)
            scales = nil
            quantBiases = nil
            bits = 0
            groupSize = 0
        }
        bias = hasBias ? try w.take(prefix + ".bias", dtype: biasDType ?? dtype) : nil
    }

    public var isQuantized: Bool { scales != nil }

    /// Every array that must be materialized when the layer is loaded.
    public var arrays: [MLXArray] { [weight] + (bias.map { [$0] } ?? []) + (scales.map { [$0] } ?? []) + (quantBiases.map { [$0] } ?? []) }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let sc = scales {
            let y = quantizedMM(x, weight, scales: sc, biases: quantBiases, transpose: true, groupSize: groupSize, bits: bits)
            if let b = bias { return y + (b.dtype == y.dtype ? b : b.asType(y.dtype)) }
            return y
        }
        let wt: MLXArray = (weight.dtype == x.dtype ? weight : weight.asType(x.dtype)).T
        if let b = bias {
            return addMM(b.dtype == x.dtype ? b : b.asType(x.dtype), x, wt)
        }
        return matmul(x, wt)
    }
}

/// RMSNorm over the last axis (`mx.fast.rms_norm`, which accumulates in fp32).
public struct RMS {
    public let weight: MLXArray
    public let eps: Float
    public init(_ w: Weights, _ key: String, eps: Float, dtype: DType) throws {
        weight = try w.take(key, dtype: dtype)
        self.eps = eps
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight.dtype == x.dtype ? weight : weight.asType(x.dtype), eps: eps)
    }
}

// MARK: - RoPE and masks

/// `cos`/`sin` tables `[1, 1, length, headDim]` (rotate-half layout). The inverse frequencies are computed on the
/// host in Double and rounded once to Float32: the GPU `pow` is not reproducible between mlx-swift's JIT kernels and
/// MLX's AOT metallib (see tools/goldens/acestep_xl_capture.py::rope_tables, which does the same).
public func ropeTables(length: Int, headDim: Int, base: Double) -> (cos: MLXArray, sin: MLXArray) {
    let half = headDim / 2
    var inv = [Float](repeating: 0, count: half)
    for k in 0 ..< half { inv[k] = Float(1.0 / Foundation.pow(base, Double(2 * k) / Double(headDim))) }
    var c = [Float](repeating: 0, count: length * headDim)
    var s = [Float](repeating: 0, count: length * headDim)
    for p in 0 ..< length {
        for k in 0 ..< half {
            let f = Float(p) * inv[k]  // float32 product, as numpy does in the capture script
            let cv = Float(Foundation.cos(Double(f))), sv = Float(Foundation.sin(Double(f)))
            c[p * headDim + k] = cv
            c[p * headDim + half + k] = cv
            s[p * headDim + k] = sv
            s[p * headDim + half + k] = sv
        }
    }
    return (MLXArray(c, [1, 1, length, headDim]), MLXArray(s, [1, 1, length, headDim]))
}

@inline(__always)
func rotateHalf(_ x: MLXArray) -> MLXArray {
    let h = x.dim(-1) / 2
    return concatenated([-x[.ellipsis, h...], x[.ellipsis, ..<h]], axis: -1)
}

/// Rotary embedding applied in fp32, result cast back to the input dtype.
func applyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let x32 = x.asType(.float32)
    return (x32 * cos + rotateHalf(x32) * sin).asType(x.dtype)
}

/// Additive bidirectional sliding-window mask `[1, 1, L, L]`: 0 where `|i - j| <= window`, `-1e9` elsewhere.
public func slidingWindowMask(length: Int, window: Int, dtype: DType) -> MLXArray {
    let idx = MLXArray(Int32(0) ..< Int32(length))
    let d = abs(idx.expandedDimensions(axis: 1) - idx.expandedDimensions(axis: 0))
    let m = MLX.where(d .<= Int32(window), MLXArray(Float(0)), MLXArray(Float(-1e9)))
    return m.asType(dtype).reshaped([1, 1, length, length])
}

/// `[B, n_kv, L, D] -> [B, n_kv * rep, L, D]` as the reference's `_repeat_kv`.
func repeatKV(_ x: MLXArray, rep: Int) -> MLXArray {
    if rep == 1 { return x }
    let (b, n, l, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    let e = x.expandedDimensions(axis: 2)
    return broadcast(e, to: [b, n, rep, l, d]).reshaped([b, n * rep, l, d])
}

// MARK: - Config

public struct ACEConfig: Decodable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let rmsNormEps: Float
    public let inChannels: Int
    public let audioAcousticHiddenDim: Int
    public let patchSize: Int
    public let slidingWindow: Int
    public let layerTypes: [String]
    public let ropeTheta: Double
    public let encoderHiddenSize: Int
    public let encoderIntermediateSize: Int
    public let encoderNumAttentionHeads: Int
    public let encoderNumKeyValueHeads: Int
    public let numLyricEncoderHiddenLayers: Int
    public let numTimbreEncoderHiddenLayers: Int
    public let numAttentionPoolerHiddenLayers: Int
    public let poolWindowSize: Int
    public let textHiddenDim: Int
    public let timbreHiddenDim: Int
    public let fsqInputLevels: [Int]
    public let isTurbo: Bool?
    public let useSlidingWindow: Bool

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads", headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps", inChannels = "in_channels", audioAcousticHiddenDim = "audio_acoustic_hidden_dim"
        case patchSize = "patch_size", slidingWindow = "sliding_window", layerTypes = "layer_types", ropeTheta = "rope_theta"
        case encoderHiddenSize = "encoder_hidden_size", encoderIntermediateSize = "encoder_intermediate_size"
        case encoderNumAttentionHeads = "encoder_num_attention_heads", encoderNumKeyValueHeads = "encoder_num_key_value_heads"
        case numLyricEncoderHiddenLayers = "num_lyric_encoder_hidden_layers"
        case numTimbreEncoderHiddenLayers = "num_timbre_encoder_hidden_layers"
        case numAttentionPoolerHiddenLayers = "num_attention_pooler_hidden_layers"
        case poolWindowSize = "pool_window_size", textHiddenDim = "text_hidden_dim", timbreHiddenDim = "timbre_hidden_dim"
        case fsqInputLevels = "fsq_input_levels", isTurbo = "is_turbo", useSlidingWindow = "use_sliding_window"
    }

    public static func load(_ url: URL) throws -> ACEConfig {
        try JSONDecoder().decode(ACEConfig.self, from: Data(contentsOf: url))
    }
}

// MARK: - Misc

/// Evaluates and returns a host Float array (used by tests and the bench).
public func hostFloats(_ a: MLXArray) -> [Float] {
    let f = a.asType(.float32)
    eval(f)
    return f.asArray(Float.self)
}

/// Points MLX at a `-fno-fast-math` metallib when one is given (tests and the bench use the goldens venv's):
/// SwiftPM compiles mlx-swift's metallib with fast math, upstream's CMake build does not.
public func configureMetalLibrary(path: String? = nil) {
    let env = ProcessInfo.processInfo.environment
    let candidate = path ?? env["QMC_MLX_METALLIB"]
    if let p = candidate, FileManager.default.fileExists(atPath: p) {
        GPU.metallib = URL(fileURLWithPath: p)
    }
}

/// The kernel's lifetime peak of this process's `phys_footprint` (what Activity Monitor calls memory), in GB. Unlike the MLX
/// peak it includes the mapped weights, the host buffers and everything else the process holds.
public func lifetimePeakFootprintGB() -> Double {
    var info = rusage_info_v4()
    let rc = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
    }
    return rc == 0 ? Double(info.ri_lifetime_max_phys_footprint) / 1e9 : 0
}

/// Current `phys_footprint` in GB.
public func currentFootprintGB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let rc = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return rc == KERN_SUCCESS ? Double(info.phys_footprint) / 1e9 : 0
}

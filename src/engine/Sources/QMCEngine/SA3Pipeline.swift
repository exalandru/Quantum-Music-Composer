import Foundation
import MLX
import MLXNN

// MARK: - Sampler

public enum SA3Sampler {
    /// The ping-pong schedule: `linspace(sigmaMax, 0, steps + 1)` warped by the sequence-length-independent `LogSNRShift`
    /// (`logsnr = 2 - t * (2 + 6.2)`, `t = sigmoid(-logsnr)`, endpoints kept exact), evaluated in Float32 op by op like torch.
    public static func sigmas(steps: Int, sigmaMax: Float = 1) -> [Float] {
        let n = steps + 1
        let step = (0 - sigmaMax) / Float(n - 1)
        var t = (0 ..< n).map { i -> Float in i < n / 2 ? sigmaMax + Float(i) * step : 0 - Float(n - 1 - i) * step }
        let start: Float = -6.2, end: Float = 2.0
        t = t.map { v in
            if v <= 0 { return 0 }
            if v >= 1 { return 1 }
            let logsnr = end - v * (end - start)
            return 1 / (1 + Foundation.expf(-(-logsnr)))
        }
        t[0] = sigmaMax
        return t
    }

    /// Ping-pong sampling (`sample_flow_pingpong`): `denoised = x - t * v(x, t)`, `x = (1 - t') * denoised + t' * noise`.
    /// `noise(i)` is the draw of step `i` (not asked for on the last step, where `t' = 0`).
    public static func pingPong(
        dit: SA3DiT, condition: SA3DiTCondition, noise x0: MLXArray, sigmas: [Float], valid: Int?, noise: (Int) -> MLXArray,
        onStep: ((Int, Int, MLXArray) throws -> Void)? = nil
    ) throws -> MLXArray {
        var x = x0.asType(.float32)
        let steps = sigmas.count - 1
        for i in 0 ..< steps {
            let (tc, tn) = (sigmas[i], sigmas[i + 1])
            let v = dit.velocity(x, t: tc, condition: condition, valid: valid).asType(.float32)
            let denoised = x - MLXArray(tc) * v
            if tn > 0 {
                x = MLXArray(1 - tn) * denoised + MLXArray(tn) * noise(i)
            } else {
                x = denoised
            }
            eval(x)
            try onStep?(i, steps, x)
        }
        return x
    }
}

/// The seeded streams of a take. One MLX stream per use, like the official MLX path: the initial noise from `key(seed)`, the ping-pong
/// noise from `key(seed + 1)` (one split per step), the decoder's draws from `key(seed + 2)`. They are not torch's streams: the same
/// seed gives other music than the PyTorch library does (the parity tests inject torch's recorded draws).
public final class SA3Noise {
    let seed: UInt64
    var stepKey: MLXArray
    var decodeKey: MLXArray
    public init(seed: UInt64) {
        self.seed = seed
        stepKey = MLXRandom.key(seed &+ 1)
        decodeKey = MLXRandom.key(seed &+ 2)
    }

    public func initial(latentLength: Int) -> MLXArray {
        MLXRandom.normal([1, SA3.latentChannels, latentLength], key: MLXRandom.key(seed))
    }

    public func step(_ shape: [Int]) -> MLXArray {
        let (next, sub) = MLXRandom.split(key: stepKey)
        stepKey = next
        return MLXRandom.normal(shape, key: sub)
    }

    public func decode(_ shape: [Int]) -> MLXArray {
        let (next, sub) = MLXRandom.split(key: decodeKey)
        decodeKey = next
        return MLXRandom.normal(shape, key: sub)
    }
}

// MARK: - Request / layout

public struct SA3Request {
    public var prompt: String
    /// Seconds of audio wanted (<= 380).
    public var duration: Double
    public var seed: UInt64 = 0
    public var steps = SA3.defaultSteps
    public init(prompt: String, duration: Double) {
        self.prompt = prompt
        self.duration = duration
    }
}

/// Where the weights of one pipeline live: the official snapshot `stabilityai/stable-audio-3-medium` (`raw`) or the two
/// directories `QMCConverter` wrote for it (`dit`, `shared`).
public struct SA3WeightLayout {
    public var config: URL
    /// Shards holding `model.model.*` and `conditioner.*`.
    public var ditFiles: [URL]
    /// Shards holding `pretransform.model.decoder.*` and the bottleneck's `running_std`.
    public var decoderFiles: [URL]
    /// T5Gemma encoder weights (`model.encoder.*`) and the directory with `tokenizer.json`.
    public var textFiles: [URL]
    public var tokenizerDirectory: URL
    /// How unquantized weights are held: bf16 in converted directories, fp32 in the official checkpoint.
    public var weightDType: DType
    public var bits = 0

    public static func raw(snapshot: URL, weightDType: DType = .float32) -> SA3WeightLayout {
        let t5 = snapshot.appendingPathComponent("t5gemma-b-b-ul2")
        let model = snapshot.appendingPathComponent("model.safetensors")
        return SA3WeightLayout(
            config: snapshot.appendingPathComponent("model_config.json"), ditFiles: [model], decoderFiles: [model],
            textFiles: [t5.appendingPathComponent("model.safetensors")], tokenizerDirectory: t5, weightDType: weightDType)
    }

    public func validateRaw() throws {
        try SA3Config.validate(config)
        for f in Set(ditFiles + decoderFiles + textFiles) { _ = try SafetensorsHeader.read(f) }
        guard FileManager.default.fileExists(atPath: tokenizerDirectory.appendingPathComponent("tokenizer.json").path) else {
            throw QMCError.weights("tokenizer.json missing: \(tokenizerDirectory.path)")
        }
    }

    public static func converted(dit: URL, shared: URL) throws -> SA3WeightLayout {
        let md = try QMCModelManifest.read(from: dit)
        let ms = try QMCModelManifest.read(from: shared)
        guard md.family == "stableaudio3", md.part == "dit", ms.family == "stableaudio3", ms.part == "shared" else {
            throw QMCError.weights("converted directories are not a stableaudio3 dit + shared pair: \(dit.path), \(shared.path)")
        }
        guard md.bits == ms.bits else { throw QMCError.weights("dit is \(md.bits)-bit but shared is \(ms.bits)-bit") }
        for (dir, m) in [(dit, md), (shared, ms)] {
            for f in m.files {
                let u = dir.appendingPathComponent(f.name)
                _ = try SafetensorsHeader.read(u)
                let size = (try? FileManager.default.attributesOfItem(atPath: u.path)[.size] as? NSNumber)?.intValue ?? -1
                if size != f.bytes { throw QMCError.weights("weights file has \(size) bytes, the manifest says \(f.bytes): \(u.path)") }
            }
        }
        func files(_ m: QMCModelManifest, _ dir: URL, _ prefix: String) -> [URL] {
            m.files.map(\.name).filter { $0.hasPrefix(prefix) && $0.hasSuffix(".safetensors") }.sorted().map { dir.appendingPathComponent($0) }
        }
        let ditF = files(md, dit, "model-"), dec = files(ms, shared, "decoder/"), txt = files(ms, shared, "text_encoder/")
        guard !ditF.isEmpty, !dec.isEmpty, !txt.isEmpty else { throw QMCError.weights("converted stableaudio3 directories are incomplete: \(dit.path), \(shared.path)") }
        return SA3WeightLayout(
            config: dit.appendingPathComponent("model_config.json"), ditFiles: ditF, decoderFiles: dec, textFiles: txt,
            tokenizerDirectory: shared.appendingPathComponent("text_encoder"), weightDType: .bfloat16, bits: md.bits)
    }
}

// MARK: - Pipeline

/// Everything one prompt produces once; each take only runs the DiT and the decoder on it.
public final class SA3Prepared {
    public let request: SA3Request
    let cross: MLXArray  // [1, 257, 768] fp32
    let global: MLXArray  // [1, 768] fp32
    var ditCondition: SA3DiTCondition?
    var timings = StageTimings()
    init(request: SA3Request, cross: MLXArray, global: MLXArray) {
        self.request = request
        self.cross = cross
        self.global = global
    }

    /// Latent frames and the number of non-padded ones the reference uses for this duration.
    public var latentLength: Int { SA3.latentLength(seconds: request.duration) }
    public var validLength: Int { SA3.validLength(seconds: request.duration, latentLength: latentLength) }
}

/// Text -> waveform for SA3 Medium: T5Gemma (released after encoding), DiT + SAME-L decoder (resident between requests).
public final class SA3Pipeline {
    public var layout: SA3WeightLayout
    public var precision: DiTPrecision
    public var keepResident = false
    var dit: SA3DiT?
    var decoder: SAMEDecoder?
    var tokenizer: SA3Tokenizer?

    public init(layout: SA3WeightLayout, precision: DiTPrecision = .fp32) {
        self.layout = layout
        self.precision = precision
    }

    static func now() -> Double { Date().timeIntervalSinceReferenceDate }
    public var hasResidentDiT: Bool { dit != nil }

    public func reconfigure(layout new: SA3WeightLayout) {
        if new.ditFiles != layout.ditFiles || new.bits != layout.bits { dit = nil }
        if new.decoderFiles != layout.decoderFiles || new.bits != layout.bits { decoder = nil }
        if new.tokenizerDirectory != layout.tokenizerDirectory { tokenizer = nil }
        layout = new
        MLX.Memory.clearCache()
    }

    public func unload() {
        dit = nil
        decoder = nil
        tokenizer = nil
        MLX.Memory.clearCache()
    }

    private func check(_ h: ACEHooks) throws { if h.isCancelled() { throw QMCError.cancelled } }

    /// The learned padding embedding, the seconds-total embedder and the conditioner tensors of the checkpoint.
    struct Conditioner {
        let padding: MLXArray  // [768]
        let secondsW: MLXArray  // [768, 256]
        let secondsB: MLXArray  // [768]
        init(files: [URL]) throws {
            let w = try Weights(files: files, drop: { !$0.hasPrefix("conditioner.") })
            padding = try w.take("conditioner.conditioners.prompt.padding_embedding", dtype: .float32)
            secondsW = try w.take("conditioner.conditioners.seconds_total.embedder.embedding.1.weight", dtype: .float32)
            secondsB = try w.take("conditioner.conditioners.seconds_total.embedder.embedding.1.bias", dtype: .float32)
            eval(padding, secondsW, secondsB)
        }

        /// `NumberConditioner`: clamp to [0, 384], normalise, expo Fourier features, Linear -> `[1, 1, 768]`.
        func seconds(_ s: Float) -> MLXArray {
            let n = min(max(s, 0), SA3.secondsMax) / SA3.secondsMax
            let f = MLXArray(sa3ExpoFourier(n)).reshaped([1, -1])
            return (matmul(f, secondsW.T) + secondsB).reshaped([1, 1, -1])
        }
    }

    /// Prompt -> cross-attention condition `[1, 257, 768]` and global condition `[1, 768]` (T5Gemma released afterwards).
    /// `t5Override` replaces the encoder output (tests).
    public func prepare(_ request: SA3Request, hooks: ACEHooks = ACEHooks(), t5Override: MLXArray? = nil) async throws -> SA3Prepared {
        guard request.duration > 0, request.duration <= SA3.maxSeconds else { throw QMCError.invalid("duration must be in (0, \(Int(SA3.maxSeconds))] seconds") }
        guard (1 ... 100).contains(request.steps) else { throw QMCError.invalid("steps must be 1...100") }
        try check(hooks)
        hooks.stage("encode", nil)
        let t0 = Self.now()
        hooks.loading("text_encoder")
        if tokenizer == nil { tokenizer = try await SA3Tokenizer(directory: layout.tokenizerDirectory) }
        let cond = try Conditioner(files: layout.ditFiles)
        let (ids, mask) = tokenizer!.encode(request.prompt)
        var prompt: MLXArray
        if t5Override == nil, mask.allSatisfy({ $0 == 0 }) {
            // an empty prompt: every position is replaced by the learned padding embedding, whatever the encoder says
            prompt = broadcast(cond.padding.reshaped([1, 1, -1]), to: [1, SA3.promptTokens, SA3.condTokenDim])
        } else {
            var hidden: MLXArray
            if let o = t5Override {
                hidden = o
            } else {
                let w = try Weights(files: layout.textFiles, drop: { !$0.hasPrefix(SA3TextEncoder.prefix) })
                let enc = try SA3TextEncoder(w, dtype: layout.weightDType)
                hidden = enc(ids: MLXArray(ids).reshaped([1, -1]), mask: MLXArray(mask).reshaped([1, -1]), dtype: precision.dtype)
            }
            let m = MLXArray(mask).reshaped([1, -1, 1]).asType(.bool)
            prompt = MLX.where(m, hidden.asType(.float32), cond.padding.reshaped([1, 1, -1]))
        }
        let sec = cond.seconds(Float(request.duration))
        let cross = concatenated([prompt, sec], axis: 1)
        let global = sec.reshaped([1, -1])
        eval(cross, global)
        MLX.Memory.clearCache()
        let p = SA3Prepared(request: request, cross: cross, global: global)
        p.timings.text = Self.now() - t0
        hooks.loaded("text_encoder", p.timings.text)
        return p
    }

    /// One DiT solve and one decode.
    public func render(
        _ prepared: SA3Prepared, seed: UInt64, take: Int? = nil, noise: SA3NoiseOverrides? = nil, hooks: ACEHooks = ACEHooks()
    ) throws -> (audio: MLXArray, latents: MLXArray, timings: StageTimings) {
        var tm = prepared.timings
        let request = prepared.request
        try check(hooks)
        var t0 = Self.now()
        if dit == nil {
            hooks.loading("dit")
            dit = try SA3DiT.load(files: layout.ditFiles, weightDType: layout.weightDType, precision: precision)
            tm.load = Self.now() - t0
            hooks.loaded("dit", tm.load)
        }
        let dit = self.dit!
        dit.precision = precision
        try check(hooks)
        if decoder == nil {
            hooks.loading("decoder")
            let tv = Self.now()
            decoder = try SAMEDecoder.load(files: layout.decoderFiles, weightDType: layout.weightDType, precision: precision)
            hooks.loaded("decoder", Self.now() - tv)
        }
        let decoder = self.decoder!
        decoder.precision = precision
        try check(hooks)
        if prepared.ditCondition == nil { prepared.ditCondition = dit.condition(cross: prepared.cross, global: prepared.global) }

        hooks.stage("diffuse", take)
        t0 = Self.now()
        let seeded = SA3Noise(seed: seed)
        let tl = prepared.latentLength, valid = prepared.validLength
        let x0 = noise?.initial ?? seeded.initial(latentLength: tl)
        let sig = SA3Sampler.sigmas(steps: request.steps)
        let latents = try SA3Sampler.pingPong(
            dit: dit, condition: prepared.ditCondition!, noise: x0, sigmas: sig, valid: valid,
            noise: { i in noise?.step?(i) ?? seeded.step([1, SA3.latentChannels, tl]) },
            onStep: { i, n, _ in
                hooks.progress("diffuse", take, i + 1, n)
                if hooks.isCancelled() { throw QMCError.cancelled }
            })
        tm.dit = Self.now() - t0
        MLX.Memory.clearCache()
        try check(hooks)

        hooks.stage("decode", take)
        t0 = Self.now()
        let audio = try decoder.decodeChunked(
            latents,
            noise: { chunk, bottleneck, shape in
                if let o = noise?.decode { return o(chunk, bottleneck) }
                return seeded.decode(shape)
            },
            onChunk: { i, n in hooks.progress("decode", take, i, n) }, isCancelled: hooks.isCancelled)
        let out = Self.finish(audio, seconds: request.duration, valid: valid)
        eval(out)
        tm.vae = Self.now() - t0
        tm.peakMemoryBytes = Memory.peakMemory
        if !keepResident { self.dit = nil; self.decoder = nil; MLX.Memory.clearCache() }
        return (out, latents, tm)
    }

    /// The reference's post-processing: audio past the valid region is zeroed, clamped to [-1, 1], cut to the duration; `[1, N, 2]`.
    static func finish(_ audio: MLXArray, seconds: Double, valid: Int) -> MLXArray {
        let n = audio.dim(2)
        let keep = min(valid * SA3.samplesPerLatent, n)
        var a = audio.asType(.float32)
        if keep < n { a = concatenated([a[0..., 0..., ..<keep], MLXArray.zeros([1, SA3.channels, n - keep])], axis: 2) }
        a = clip(a, min: -1, max: 1)
        let len = min(Int(seconds * Double(SA3.sampleRate)), n)
        return a[0..., 0..., ..<len].transposed(0, 2, 1)
    }

    public func generate(_ request: SA3Request, noise: SA3NoiseOverrides? = nil, t5Override: MLXArray? = nil) async throws -> (audio: MLXArray, latents: MLXArray, timings: StageTimings) {
        let prepared = try await prepare(request, t5Override: t5Override)
        return try render(prepared, seed: request.seed, noise: noise)
    }
}

/// Injected random draws (tests): the golden's recorded torch noise instead of the seeded MLX streams.
public struct SA3NoiseOverrides {
    public var initial: MLXArray?
    public var step: ((Int) -> MLXArray)?
    /// `(chunk, isBottleneck)` -> the standard-normal draw.
    public var decode: ((Int, Bool) -> MLXArray?)?
    public init(initial: MLXArray? = nil, step: ((Int) -> MLXArray)? = nil, decode: ((Int, Bool) -> MLXArray?)? = nil) {
        self.initial = initial
        self.step = step
        self.decode = decode
    }
}

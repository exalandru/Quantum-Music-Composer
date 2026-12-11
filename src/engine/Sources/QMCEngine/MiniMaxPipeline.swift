import Foundation
import MLX

// MiniMax Music 3 pipeline: description + lyrics -> 44.1 kHz stereo (diffusers @ dafe3733 modular pipeline: text_encoder -> semantic_generator ->
// prepare_chunks -> denoise -> decode). Three stages that never overlap in memory:
//   1. plan    the global LM (Qwen3-8B) + the depth decoder write `frame_hiddens` (25 Hz); both are released when it ends
//   2. diffuse the condition encoder + the DiT turn the hiddens into latents, window by window; the DiT is released when it ends
//   3. decode  the Flow-VAE decoder (the "vocoder") turns the latents into audio
// Between the stages only `frame_hiddens` (<= 9000 x 32768 bf16 = 590 MB) and the latents (<= 90 windows x 689 x 128 fp32) survive.
// The seed drives the sampling of the LM (Exp(1) draws) and the DiT noise (one MLX key per window); a seed does not reproduce a torch song.

public enum MiniMax {
    public static let maxSeconds = 360.0
    public static let sampleRate = MiniMaxVocoder.sampleRate
}

/// Where the weights live: the raw diffusers folders of `MiniMaxAI/MiniMax-Music3` (`raw`) or the file maps of a store job (`job`, the converted layout).
public struct MiniMaxWeightLayout: Equatable {
    public var lmFiles: [URL], lmConfig: URL
    public var depthFiles: [URL], depthConfig: URL
    public var ditFiles: [URL]
    public var condFiles: [URL]
    public var vocoderFiles: [URL]
    /// `tokenizer/tokenizer.json` + `tokenizer/tokenizer_config.json`, keyed by those logical paths.
    public var tokenizer: ModelFiles
    /// Quantization bits of the three quantizable parts (0 = stored as is); the group size is shared.
    public var lmBits = 0, depthBits = 0, ditBits = 0
    public var groupSize = QuantRules.groupSize

    /// The store model of this family.
    public static let modelId = "minimax-music3"

    /// The official snapshot (`language_model/`, `rvq_depth_decoder/`, `transformer/`, `condition_encoder/`, `vocoder/`, `tokenizer/`).
    public static func raw(snapshot: URL) throws -> MiniMaxWeightLayout {
        func files(_ d: String) throws -> [URL] { try validateSafetensors(in: snapshot.appendingPathComponent(d, isDirectory: true)) }
        func one(_ d: String) throws -> URL {
            let f = try files(d)
            guard f.count == 1 else { throw QMCError.weights("\(d): expected one safetensors file, found \(f.count)") }
            return f[0]
        }
        let tok = try ModelFiles(directory: snapshot.appendingPathComponent("tokenizer", isDirectory: true), prefix: "tokenizer/", recursive: false)
        return MiniMaxWeightLayout(
            lmFiles: try files("language_model"), lmConfig: snapshot.appendingPathComponent("language_model/config.json"),
            depthFiles: [try one("rvq_depth_decoder")], depthConfig: snapshot.appendingPathComponent("rvq_depth_decoder/config.json"),
            ditFiles: try files("transformer"), condFiles: [try one("condition_encoder")], vocoderFiles: [try one("vocoder")], tokenizer: tok)
    }

    /// The store form: one model `minimax-music3` whose logical paths are `lm/…`, `depth/…`, `dit/…`, `cond/…`, `vocoder/…`, `tokenizer/…`.
    public static func job(_ weights: JobWeights) throws -> MiniMaxWeightLayout {
        let m = try weights.model(modelId)
        func manifest(_ part: String) throws -> QMCModelManifest {
            let mf = try QMCModelManifest.read(file: try m.files.url("\(part)/qmc-model.json"))
            guard mf.family == "minimax3", mf.part == part else { throw QMCError.weights("\(modelId): \(part)/qmc-model.json is not a minimax3 \(part) part") }
            return mf
        }
        var bits: [String: Int] = [:]
        for part in ["lm", "depth", "dit"] {
            let mf = try manifest(part)
            // a part the rules keep unquantized says so (bits 0); the depth decoder is never below 8 bits and the DiT never below 6 (`MiniMaxRules.depthMinBits`, `ditMinBits`); the rest carries the variant's bits
            let allowed = part == "depth" ? [0, max(m.bits, 8)] : part == "dit" ? [0, max(m.bits, 6)] : [0, m.bits]
            guard allowed.contains(mf.bits) else { throw QMCError.weights("\(modelId): the job says \(m.bits)-bit, \(part)/qmc-model.json says \(mf.bits)-bit") }
            bits[part] = mf.bits
        }
        for part in ["cond", "vocoder"] {
            let mf = try manifest(part)
            guard mf.bits == 0 else { throw QMCError.weights("\(modelId): \(part)/qmc-model.json is quantized (\(mf.bits)-bit); the engine expects fp32") }
        }
        return MiniMaxWeightLayout(
            lmFiles: try m.files.requiredURLs(under: "lm/", suffix: ".safetensors"), lmConfig: try m.files.url("lm/config.json"),
            depthFiles: try m.files.requiredURLs(under: "depth/", suffix: ".safetensors"), depthConfig: try m.files.url("depth/config.json"),
            ditFiles: try m.files.requiredURLs(under: "dit/", suffix: ".safetensors"),
            condFiles: try m.files.requiredURLs(under: "cond/", suffix: ".safetensors"),
            vocoderFiles: try m.files.requiredURLs(under: "vocoder/", suffix: ".safetensors"),
            tokenizer: ModelFiles([
                "tokenizer/tokenizer.json": try m.files.url("tokenizer/tokenizer.json"),
                "tokenizer/tokenizer_config.json": try m.files.url("tokenizer/tokenizer_config.json"),
            ]),
            lmBits: bits["lm"] ?? 0, depthBits: bits["depth"] ?? 0, ditBits: bits["dit"] ?? 0, groupSize: m.groupSize == 0 ? QuantRules.groupSize : m.groupSize)
    }
}

public struct MiniMaxRequest {
    /// The caption (what the song should be), lyrics with `[Verse]`-style tags.
    public var caption: String
    public var lyrics: String
    public var duration: Double
    public var steps = 30
    public var lmCfg = MiniMaxAR.cfgScale
    public var ditCfg: Float = 1.7
    public var topK = MiniMaxAR.samplerTopK
    public init(caption: String, lyrics: String, duration: Double) {
        self.caption = caption
        self.lyrics = lyrics
        self.duration = duration
    }
}

public struct MiniMaxTimings {
    public var frames = 0, windows = 0
    public var endedOnEOS = false
    public var loadLM = 0.0, lm = 0.0, loadDiT = 0.0, dit = 0.0, loadVocoder = 0.0, vocoder = 0.0
    /// MLX allocator peak of each stage (the counter is reset at the start of each), bytes.
    public var lmPeakBytes = 0, ditPeakBytes = 0, vocoderPeakBytes = 0
    /// Process `phys_footprint` at the end of each stage's work, before its weights are released (GB).
    public var lmFootprintGB = 0.0, ditFootprintGB = 0.0, vocoderFootprintGB = 0.0
}

public struct MiniMaxResult {
    /// `[N, 2]` float32 interleaved-ready (left, right), clamped to [-1, 1], 44.1 kHz.
    public let audio: MLXArray
    public let timings: MiniMaxTimings
}

/// What a request fixes once (the token ids); each take runs the three stages on it.
public final class MiniMaxPrepared {
    public let request: MiniMaxRequest
    let ids: MiniMaxPromptIDs
    let maxFrames: Int
    init(request: MiniMaxRequest, ids: MiniMaxPromptIDs, maxFrames: Int) {
        self.request = request
        self.ids = ids
        self.maxFrames = maxFrames
    }
    public var promptTokens: Int { ids.count }
}

public final class MiniMaxPipeline {
    public var layout: MiniMaxWeightLayout
    /// Activation dtype of the LM, the depth decoder and the DiT (bf16 as the reference's own bf16 path; fp32 only for parity runs).
    public var compute = DType.bfloat16

    public init(layout: MiniMaxWeightLayout) { self.layout = layout }

    private func check(_ h: ACEHooks) throws { if h.isCancelled() { throw QMCError.cancelled } }

    /// A noise key per window: `split(key(seed ^ tag), n)[k]`.
    static func windowKeys(seed: UInt64, windows n: Int) -> [MLXArray] {
        MLXRandom.split(key: MLXRandom.key(seed ^ 0x4D4D_3344_4954_0001), into: max(n, 2))
    }

    public func prepare(_ request: MiniMaxRequest, hooks: ACEHooks = ACEHooks()) async throws -> MiniMaxPrepared {
        guard request.duration > 0, request.duration <= MiniMax.maxSeconds else { throw QMCError.invalid("duration must be 0...\(Int(MiniMax.maxSeconds)) seconds") }
        let frames = try MiniMaxFrames.maxFrames(seconds: request.duration)
        let tokenizer = try MiniMaxTokenizer(layout.tokenizer)
        let ids = try tokenizer.ids(prompt: request.caption, lyrics: request.lyrics)
        try check(hooks)
        return MiniMaxPrepared(request: request, ids: ids, maxFrames: frames)
    }

    public func render(_ p: MiniMaxPrepared, seed: UInt64, take: Int? = nil, hooks: ACEHooks = ACEHooks()) throws -> MiniMaxResult {
        var tm = MiniMaxTimings()
        let r = p.request
        let t0 = Date()

        // MARK: 1 plan
        hooks.stage("plan", take)
        Memory.peakMemory = 0
        var hiddens: MLXArray
        do {
            hooks.loading("language_model")
            let lm = try MiniMaxGlobalLM(
                config: MiniMaxLMConfig.load(layout.lmConfig), files: layout.lmFiles, compute: compute, groupSize: layout.groupSize)
            try MiniMaxDepthDecoder.validate(config: layout.depthConfig)
            let depth = try MiniMaxDepthDecoder(files: layout.depthFiles, compute: compute, groupSize: layout.groupSize)
            tm.loadLM = Date().timeIntervalSince(t0)
            hooks.loaded("language_model", tm.loadLM)
            try check(hooks)
            let t1 = Date()
            let ids = MLXArray(p.ids.conditional.map { Int32($0) } + p.ids.unconditional.map { Int32($0) }, [2, p.ids.count])
            var cfg = MiniMaxARConfig()
            cfg.cfgScale = r.lmCfg
            cfg.cfgTopK = r.topK
            cfg.samplerTopK = r.topK
            let result = try MiniMaxFrameLoop(lm: lm, depth: depth).generate(
                textIDs: ids, maxFrames: p.maxFrames, config: cfg, random: MiniMaxARRandom(seed: seed),
                onIteration: { it in
                    if hooks.isCancelled() { throw QMCError.cancelled }
                    if it % 10 == 0 { hooks.progress("plan", take, it, p.maxFrames) }
                })
            hiddens = result.frameHiddens
            eval(hiddens)
            tm.frames = result.frames
            tm.endedOnEOS = result.endedOnEOS
            tm.lm = Date().timeIntervalSince(t1)
            tm.lmPeakBytes = Memory.peakMemory
            tm.lmFootprintGB = currentFootprintGB()
            hooks.progress("plan", take, p.maxFrames, p.maxFrames)
        }
        Memory.clearCache()  // the LM, the depth decoder and the KV caches are gone: nothing of them is referenced any more
        try check(hooks)

        // MARK: 2 diffuse
        hooks.stage("diffuse", take)
        Memory.peakMemory = 0
        let latents: [MLXArray]
        do {
            let t1 = Date()
            hooks.loading("diffusion_transformer")
            let encoder = try MiniMaxConditionEncoder(files: layout.condFiles)
            let dit = try MiniMaxDiT(files: layout.ditFiles, compute: compute, groupSize: layout.groupSize)
            tm.loadDiT = Date().timeIntervalSince(t1)
            hooks.loaded("diffusion_transformer", tm.loadDiT)
            let windows = MiniMaxFrames.chunkStarts(frames: tm.frames).count
            tm.windows = windows
            let keys = Self.windowKeys(seed: seed, windows: windows)
            let steps = r.steps
            let sampler = MiniMaxSampler(dit: dit, options: MiniMaxSamplerOptions(steps: steps, guidance: r.ditCfg))
            let t2 = Date()
            hooks.progress("diffuse", take, 0, windows * steps)
            latents = try sampler.run(
                frameHiddens: hiddens, encoder: encoder,
                noise: { k, l in MLXRandom.normal([1, MiniMaxVocoder.latentChannels, l], key: keys[k]) },
                observer: { s in
                    if hooks.isCancelled() { throw QMCError.cancelled }
                    hooks.progress("diffuse", take, s.window * steps + s.step + 1, windows * steps)
                    return true
                })
            tm.dit = Date().timeIntervalSince(t2)
            tm.ditPeakBytes = Memory.peakMemory
            tm.ditFootprintGB = currentFootprintGB()
        }
        hiddens = MLXArray(0)
        Memory.clearCache()
        try check(hooks)

        // MARK: 3 decode
        hooks.stage("decode", take)
        Memory.peakMemory = 0
        let wave: MLXArray
        do {
            let t1 = Date()
            hooks.loading("vocoder")
            let vocoder = try MiniMaxVocoder(files: layout.vocoderFiles)
            tm.loadVocoder = Date().timeIntervalSince(t1)
            hooks.loaded("vocoder", tm.loadVocoder)
            let t2 = Date()
            let n = latents.count
            hooks.progress("decode", take, 0, n)
            wave = try vocoder.decodeWindows(latents, waveform: { k, _ in
                if hooks.isCancelled() { throw QMCError.cancelled }
                hooks.progress("decode", take, k + 1, n)
            })
            tm.vocoder = Date().timeIntervalSince(t2)
            tm.vocoderPeakBytes = Memory.peakMemory
            tm.vocoderFootprintGB = currentFootprintGB()
        }
        let audio = contiguous(wave[0].transposed(1, 0))  // [N, 2]
        eval(audio)
        Memory.clearCache()
        return MiniMaxResult(audio: audio, timings: tm)
    }
}

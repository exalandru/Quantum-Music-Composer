import Foundation
import MLX
import Tokenizers

public enum ACEVariant: String {
    case turbo, sft

    public var solve: SolveConfig { self == .turbo ? .turbo : .sft }
}

/// A text2music request. With `planner` (the default, as QMC 0.3 ran it) the 5 Hz planner writes the semantic codes and fills
/// every metadata field the user left empty (`bpm`, `keyScale`, `timeSignature`, `language`, and the duration when it is <= 0);
/// `planner = false` keeps the silence-latent path of P1a. Codes given by the caller win over both.
public struct ACERequest {
    public var caption: String
    public var lyrics: String
    /// nil: the planner decides (the DiT then reads "en" for the lyric header); a value is forced into the CoT verbatim.
    public var language: String?
    public var planner = true
    public var bpm: Int?
    public var timeSignature: String?
    public var keyScale: String?
    public var duration: Double
    public var seed: UInt64 = 0
    public var steps: Int?
    public var guidance: Float?
    public var shift: Double?
    public var codes: [Int32]?

    public init(caption: String, lyrics: String, duration: Double) {
        self.caption = caption
        self.lyrics = lyrics
        self.duration = duration
    }

    static let instruction = "Fill the audio semantic mask based on the given conditions:"

    /// `_dict_to_meta_string` for the metadata block of `SFT_GEN_PROMPT`.
    var metas: String {
        "- bpm: \(bpm.map(String.init) ?? "N/A")\n- timesignature: \(timeSignature ?? "N/A")\n"
            + "- keyscale: \(keyScale ?? "N/A")\n- duration: \(Int(duration)) seconds\n"
    }

    /// `SFT_GEN_PROMPT.format(instruction, caption, metas)`.
    public var textPrompt: String { "# Instruction\n\(Self.instruction)\n\n# Caption\n\(caption)\n\n# Metas\n\(metas)<|endoftext|>\n" }

    /// `_format_lyrics`.
    public var lyricPrompt: String { "# Languages\n\(language ?? "en")\n\n# Lyric\n\(lyrics)<|endoftext|>" }
}

public struct StageTimings {
    public var plan = 0.0, text = 0.0, condition = 0.0, load = 0.0, dit = 0.0, vae = 0.0
    public var peakMemoryBytes = 0
    /// MLX peak up to the end of the planner stage (before the planner is released).
    public var planPeakMemoryBytes = 0
}

public struct ACEResult {
    public let audio: MLXArray  // [1, N, 2] fp32
    public let latents: MLXArray
    public let timings: StageTimings
    /// The planner's output (CoT, metadata actually used, codes) when it ran.
    public let plan: PlannerOutput?
    /// The request as the DiT saw it (metadata and caption completed by the planner).
    public let effectiveRequest: ACERequest
}

// MARK: - Weight layout

/// Where every weight of one ACE-Step pipeline lives, as a `ModelFiles` keyed by the store manifest's logical paths:
/// `dit/…`, `condition/…`, `text_encoder/…`, `vae/…`, `planner/…`, `silence_latent/silence_latent.safetensors`, `shared/qmc-model.json`.
/// A store job carries them as file maps (`job(_:variant:)`); the raw parity forms build the same map from the official snapshots.
public struct ACEWeightLayout: Equatable {
    public static let silenceLogical = "silence_latent/silence_latent.safetensors"
    public static let silenceTorchLogical = "silence_latent/silence_latent.pt"

    public var files: ModelFiles
    /// 0 = the official bf16/fp32 weights, else the quantization bit width of the job.
    public var bits = 0
    public var groupSize = QuantRules.groupSize
    /// The silence latent is a torch `silence_latent.pt` (raw snapshots) rather than a safetensors file.
    public var silenceIsTorch = false

    public init(files: ModelFiles, bits: Int = 0, groupSize: Int = QuantRules.groupSize, silenceIsTorch: Bool = false) {
        self.files = files
        self.bits = bits
        self.groupSize = groupSize
        self.silenceIsTorch = silenceIsTorch
    }

    public var hasPlanner: Bool { files.has("planner/config.json") }

    /// The official snapshots: the variant snapshot (`config.json`, shards, `silence_latent.pt`), the bundle's `Qwen3-Embedding-0.6B` and
    /// `vae`, and optionally the planner snapshot.
    public static func raw(bundle: URL, variantDirectory: URL, planner: URL? = nil) -> ACEWeightLayout {
        func dir(_ u: URL, _ prefix: String) -> ModelFiles { (try? ModelFiles(directory: u, prefix: prefix, recursive: false)) ?? ModelFiles([:]) }
        let ditFiles = dir(variantDirectory, "dit/")
        var map = ditFiles.map
        // the condition modules live in the same shards as the DiT in the official variant snapshot
        for (logical, url) in ditFiles.files(under: "dit/", suffix: ".safetensors") { map["condition/" + logical.dropFirst("dit/".count)] = url }
        map.merge(dir(bundle.appendingPathComponent("Qwen3-Embedding-0.6B"), "text_encoder/").map) { $1 }
        map.merge(dir(bundle.appendingPathComponent("vae"), "vae/").map) { $1 }
        if let planner { map.merge(dir(planner, "planner/").map) { $1 } }
        let sil = variantDirectory.appendingPathComponent("silence_latent.pt")
        var layout = ACEWeightLayout(files: ModelFiles(map))
        if FileManager.default.fileExists(atPath: sil.path) { layout.setSilenceLatent(sil, torch: true) }
        return layout
    }

    /// Points the silence latent at `url` (a safetensors file with one tensor, or a torch `.pt`).
    public mutating func setSilenceLatent(_ url: URL, torch: Bool) {
        var m = files.map
        m.removeValue(forKey: Self.silenceLogical)
        m.removeValue(forKey: Self.silenceTorchLogical)
        m[torch ? Self.silenceTorchLogical : Self.silenceLogical] = url
        files = ModelFiles(m)
        silenceIsTorch = torch
    }

    /// Replaces the planner part with the snapshot directory `planner` (`nil` removes it).
    public mutating func setPlanner(directory planner: URL?) {
        var m = files.map.filter { !$0.key.hasPrefix("planner/") }
        if let planner, let p = try? ModelFiles(directory: planner, prefix: "planner/", recursive: false) { m.merge(p.map) { $1 } }
        files = ModelFiles(m)
    }

    /// Validates the official snapshots before anything is loaded (`QMCError.weights` names the file).
    public func validateRaw(needsPlanner: Bool) throws {
        try files.validateSafetensors(under: "dit/")
        try files.validateSafetensors(under: "text_encoder/")
        try files.validateSafetensors(under: "vae/")
        if needsPlanner {
            guard hasPlanner else { throw QMCError.weights("planner weights not given (weights.planner)") }
            try files.validateSafetensors(under: "planner/")
        }
    }

    /// The planner's files must be in the job when the request uses it.
    public func requirePlanner() throws {
        _ = try files.url("planner/config.json")
        _ = try files.requiredURLs(under: "planner/", suffix: ".safetensors")
    }

    /// The store form: the job's one model (`acestep-15-xl-sft` | `acestep-15-xl-turbo`). Required files must be named by the job;
    /// the `qmc-model.json` facts that matter (family, part, variant, bits) are read through the file map.
    public static func job(_ weights: JobWeights, variant: ACEVariant) throws -> ACEWeightLayout {
        guard weights.models.count == 1, let m = weights.models.first else {
            throw QMCError.invalid("acestep needs exactly one model in weights.models (got \(weights.models.count))")
        }
        let md = try QMCModelManifest.read(file: try m.files.url("dit/qmc-model.json"))
        let ms = try QMCModelManifest.read(file: try m.files.url("shared/qmc-model.json"))
        guard md.family == "acestep", md.part == "dit", ms.family == "acestep", ms.part == "shared" else {
            throw QMCError.weights("\(m.modelId): dit/qmc-model.json and shared/qmc-model.json are not an acestep dit + shared pair")
        }
        guard md.variant == variant.rawValue else { throw QMCError.weights("\(m.modelId) holds the \(md.variant ?? "?") DiT, not \(variant.rawValue)") }
        guard md.bits == m.bits, ms.bits == m.bits else {
            throw QMCError.weights("\(m.modelId): the job says \(m.bits)-bit, qmc-model.json says dit \(md.bits)-bit / shared \(ms.bits)-bit")
        }
        for logical in ["dit/config.json", "vae/config.json", "text_encoder/tokenizer.json", "text_encoder/tokenizer_config.json", silenceLogical] {
            _ = try m.files.url(logical)
        }
        _ = try m.files.requiredURLs(under: "dit/", suffix: ".safetensors")
        _ = try m.files.requiredURLs(under: "condition/", suffix: ".safetensors")
        _ = try m.files.requiredURLs(under: "text_encoder/", suffix: ".safetensors")
        _ = try m.files.requiredURLs(under: "vae/", suffix: ".safetensors")
        return ACEWeightLayout(files: m.files, bits: m.bits, groupSize: m.groupSize)
    }
}

/// What a request reports while it runs. The server turns these into protocol events; the library tests ignore them.
public struct ACEHooks {
    public var isCancelled: () -> Bool = { false }
    public var loading: (String) -> Void = { _ in }
    public var loaded: (String, Double) -> Void = { _, _ in }
    /// `plan` | `encode` | `diffuse` | `decode`, with the take index when per take.
    public var stage: (String, Int?) -> Void = { _, _ in }
    /// `(stage, take, step, steps)`; `steps` 0 = unknown.
    public var progress: (String, Int?, Int, Int) -> Void = { _, _, _, _ in }
    public var planned: (PlannerOutput, ACERequest) -> Void = { _, _ in }
    public init() {}
}

/// Everything the planner and the encoders produce once per request; each take only runs the DiT and the VAE on it.
public struct ACEPrepared {
    public let request: ACERequest
    public let plan: PlannerOutput?
    let encoderStates: MLXArray
    let nullCondition: MLXArray
    let context: MLXArray
    let frames: Int
    var timings: StageTimings
}

/// Text -> waveform for one ACE-Step XL variant. Stages are loaded and evicted in sequence: the planner (released before
/// anything else loads), the text encoder and condition modules (released after encoding), then the DiT and the VAE, which
/// stay resident (`keepResident`) until `unload()` or until a planner request needs the memory.
public final class ACEPipeline {
    public var layout: ACEWeightLayout
    public var variant: ACEVariant
    public var precision: DiTPrecision
    public var plannerPrecision: DiTPrecision = .bf16
    public var plannerOptions = PlannerOptions()
    /// The server keeps the DiT and the VAE between requests; the P1 tests and the bench drop them after each call.
    public var keepResident = false
    var dit: ACEDiT?
    var vae: OobleckDecoder?
    var planner: Planner?
    var plannerFiles: ModelFiles?
    var silenceCache: MLXArray?

    public init(layout: ACEWeightLayout, variant: ACEVariant, precision: DiTPrecision = .fp32) {
        self.layout = layout
        self.variant = variant
        self.precision = precision
    }

    public convenience init(bundle: URL, variantDirectory: URL, variant: ACEVariant, precision: DiTPrecision = .fp32, plannerDirectory: URL? = nil) {
        self.init(layout: .raw(bundle: bundle, variantDirectory: variantDirectory, planner: plannerDirectory), variant: variant, precision: precision)
    }

    static func now() -> Double { Date().timeIntervalSinceReferenceDate }

    public var hasResidentDiT: Bool { dit != nil }
    public var hasResidentVAE: Bool { vae != nil }

    /// Points the pipeline at other weights. The DiT is dropped when its directory or variant changed (turbo <-> sft), the
    /// VAE when its directory changed; nothing else is resident between requests.
    public func reconfigure(layout new: ACEWeightLayout, variant newVariant: ACEVariant) {
        if new.files.sub("dit/") != layout.files.sub("dit/") || newVariant != variant || new.bits != layout.bits || new.groupSize != layout.groupSize { dit = nil }
        if new.files.sub("vae/") != layout.files.sub("vae/") { vae = nil }
        if new.files.sub("planner/") != layout.files.sub("planner/") || new.bits != layout.bits || new.groupSize != layout.groupSize { planner = nil }
        layout = new
        variant = newVariant
        silenceCache = nil
        MLX.Memory.clearCache()
    }

    public func unload() {
        dit = nil
        vae = nil
        planner = nil
        silenceCache = nil
        MLX.Memory.clearCache()
    }

    public func tokenizer() async throws -> any Tokenizer {
        try TokenizerLoading.tokenizer(layout.files, prefix: "text_encoder/")
    }

    public func silenceLatent(frames: Int) throws -> MLXArray {
        let s: MLXArray
        if let c = silenceCache {
            s = c
        } else {
            let u = try layout.files.url(layout.silenceIsTorch ? ACEWeightLayout.silenceTorchLogical : ACEWeightLayout.silenceLogical)
            guard let loaded = layout.silenceIsTorch ? try TorchSilenceLatent.read(u) : try loadSafetensors(u).values.first else {
                throw QMCError.weights("silence latent holds no tensor: \(u.path)")
            }
            s = loaded
            silenceCache = s
        }
        if frames <= s.dim(1) { return s[0..., 0 ..< frames, 0...] }
        let reps = (frames + s.dim(1) - 1) / s.dim(1)
        return concatenated([MLXArray](repeating: s, count: reps), axis: 1)[0..., 0 ..< frames, 0...]
    }

    private func check(_ h: ACEHooks) throws { if h.isCancelled() { throw QMCError.cancelled } }

    // MARK: once per request

    /// Planner (when requested), text encoder and condition modules. The planner and a resident DiT never coexist: the DiT is
    /// dropped before the planner loads and reloaded by `render`.
    public func prepare(_ request: ACERequest, hooks: ACEHooks = ACEHooks()) async throws -> ACEPrepared {
        var tm = StageTimings()
        Memory.peakMemory = 0
        var request = request
        var plan: PlannerOutput?
        try check(hooks)

        // 0. planner: caption + lyrics -> CoT -> codes, then the weights are released
        var t0 = Self.now()
        if request.planner && (request.codes ?? []).isEmpty {
            guard layout.hasPlanner else { throw QMCError.config("planner requested but no planner weights are set") }
            let pfiles = layout.files.sub("planner/")
            func given(_ s: String?) -> String? {
                guard let v = s?.trimmingCharacters(in: .whitespaces), !v.isEmpty, v.lowercased() != "n/a" else { return nil }
                return v
            }
            if dit != nil { dit = nil; MLX.Memory.clearCache() }
            hooks.stage("plan", nil)
            var user = PlannerUserMetadata()
            user.bpm = request.bpm.flatMap { $0 > 0 ? $0 : nil }
            user.keyscale = given(request.keyScale)
            user.timesignature = given(request.timeSignature)
            user.duration = request.duration > 0 ? Int(request.duration) : nil
            user.language = given(request.language)
            if planner == nil || plannerFiles != pfiles {
                planner = Planner(files: pfiles, precision: plannerPrecision, bits: layout.bits, groupSize: layout.groupSize)
                plannerFiles = pfiles
            }
            let planner = self.planner!
            hooks.loading("planner")
            let tl = Self.now()
            _ = try planner.model()
            _ = try await planner.vocab(maxDuration: plannerOptions.maxDuration)
            hooks.loaded("planner", Self.now() - tl)
            try check(hooks)
            var opts = plannerOptions
            opts.isCancelled = hooks.isCancelled
            opts.onProgress = { _, n, total in hooks.progress("plan", nil, n, total) }
            defer { planner.release() }
            let out = try await planner.plan(
                caption: request.caption, lyrics: request.lyrics, user: user, targetDuration: request.duration > 0 ? request.duration : nil,
                options: opts)
            tm.planPeakMemoryBytes = Memory.peakMemory
            plan = out
            request.codes = out.codes
            // `_update_metadata_from_lm`: the LM fills what the user left empty; the CoT caption replaces the caption (use_cot_caption)
            if request.bpm == nil || request.bpm! <= 0 { request.bpm = out.metadata.bpm }
            if given(request.keyScale) == nil { request.keyScale = out.metadata.keyscale }
            if given(request.timeSignature) == nil { request.timeSignature = out.metadata.timesignature }
            if request.duration <= 0, let d = out.metadata.duration { request.duration = Double(d) }
            if plannerOptions.useCotCaption, let c = out.metadata.caption, !c.isEmpty { request.caption = c }
            hooks.planned(out, request)
        }
        MLX.Memory.clearCache()
        tm.plan = Self.now() - t0
        try check(hooks)
        guard request.duration > 0 else { throw QMCError.invalid("duration is unknown: give one or enable the planner") }
        let frames = Int((request.duration * 25).rounded())
        let cfg = try ACEConfig.load(try layout.files.url("dit/config.json"))

        // 1. text
        hooks.stage("encode", nil)
        t0 = Self.now()
        hooks.loading("text_encoder")
        let tok = try await tokenizer()
        let textIds = MLXArray(tok.encode(text: request.textPrompt).map(Int32.init)).reshaped([1, -1])
        let lyricIds = MLXArray(tok.encode(text: request.lyricPrompt).map(Int32.init)).reshaped([1, -1])
        var textHidden: MLXArray, lyricEmbeds: MLXArray
        do {
            let te = try Qwen3TextEncoder(files: layout.files.sub("text_encoder/"))
            textHidden = te.hiddenStates(textIds)
            lyricEmbeds = te.embedTokens(lyricIds)
            eval(textHidden, lyricEmbeds)
        }
        MLX.Memory.clearCache()
        tm.text = Self.now() - t0
        hooks.loaded("text_encoder", tm.text)
        try check(hooks)

        // 2. condition: encoders + (planner codes -> hints), fp32 compute
        t0 = Self.now()
        hooks.loading("condition")
        let silence = try silenceLatent(frames: max(frames, 750))
        var context: MLXArray
        var encoderStates: MLXArray, nullCondition: MLXArray
        do {
            let w = try Weights(
                files: try layout.files.requiredURLs(under: "condition/", suffix: ".safetensors"),
                drop: { !($0.hasPrefix("encoder.") || $0.hasPrefix("detokenizer.") || $0.hasPrefix("tokenizer.quantizer.") || $0 == "null_condition_emb") },
                groupSize: layout.groupSize, expectBits: layout.bits > 0 ? layout.bits : nil, model: "condition")
            let ce = try ConditionEncoder(w, cfg: cfg)
            encoderStates = ce(textHidden: textHidden, lyricEmbeds: lyricEmbeds, refer: silence[0..., 0 ..< 750, 0...])
            nullCondition = ce.nullConditionEmbedding
            var src = silence[0..., 0 ..< frames, 0...]
            if let codes = request.codes, !codes.isEmpty {
                let det = try Detokenizer(w, cfg: cfg)
                let hints = det(codes: codes)
                src = hints[0..., 0 ..< min(frames, hints.dim(1)), 0...]
                if src.dim(1) < frames {
                    src = concatenated([src, silence[0..., src.dim(1) ..< frames, 0...]], axis: 1)
                }
            }
            context = concatenated([src, MLXArray.ones([1, frames, 64])], axis: -1)
            eval(encoderStates, nullCondition, context)
        }
        MLX.Memory.clearCache()
        tm.condition = Self.now() - t0
        hooks.loaded("condition", tm.condition)
        return ACEPrepared(request: request, plan: plan, encoderStates: encoderStates, nullCondition: nullCondition, context: context, frames: frames, timings: tm)
    }

    // MARK: once per take

    /// One DiT solve and VAE decode from the prepared conditions. `noise` is drawn from `MLXRandom` keyed by `seed` when not supplied.
    public func render(
        _ prepared: ACEPrepared, seed: UInt64, take: Int? = nil, noise: MLXArray? = nil, hooks: ACEHooks = ACEHooks()
    ) throws -> (audio: MLXArray, latents: MLXArray, timings: StageTimings) {
        var tm = prepared.timings
        let request = prepared.request
        try check(hooks)
        var t0 = Self.now()
        if dit == nil {
            hooks.loading("dit")
            dit = try ACEDiT.load(files: layout.files.sub("dit/"), precision: precision, bits: layout.bits, groupSize: layout.groupSize)
            tm.load = Self.now() - t0
            hooks.loaded("dit", tm.load)
        }
        let dit = self.dit!
        dit.precision = precision
        try check(hooks)
        if vae == nil {
            hooks.loading("vae")
            let tv = Self.now()
            vae = try OobleckDecoder(files: layout.files.sub("vae/"))
            hooks.loaded("vae", Self.now() - tv)
        }
        try check(hooks)
        hooks.stage("diffuse", take)
        t0 = Self.now()
        var solve = variant.solve
        if let s = request.steps { solve.steps = s }
        if let g = request.guidance { solve.guidance = g }
        if let sh = request.shift { solve.shift = sh }
        let n = noise ?? MLXRandom.normal([1, prepared.frames, 64], key: MLXRandom.key(seed))
        let latents = try FlowSampler.solve(
            dit: dit, encoder: prepared.encoderStates, nullCondition: prepared.nullCondition, ctx: prepared.context, noise: n, config: solve,
            onStep: { r in
                hooks.progress("diffuse", take, r.index + 1, solve.steps)
                if hooks.isCancelled() { throw QMCError.cancelled }
            })
        eval(latents)
        tm.dit = Self.now() - t0
        MLX.Memory.clearCache()
        try check(hooks)

        hooks.stage("decode", take)
        t0 = Self.now()
        let audio = try vae!.decodeTiledChecked(latents) { i, total in
            hooks.progress("decode", take, i, total)
            if hooks.isCancelled() { throw QMCError.cancelled }
        }
        eval(audio)
        tm.vae = Self.now() - t0
        tm.peakMemoryBytes = Memory.peakMemory
        if !keepResident { self.dit = nil; self.vae = nil; MLX.Memory.clearCache() }
        return (audio, latents, tm)
    }

    /// One request, one take: `prepare` + `render`. `progress` receives `(stage, step, steps)` as the P1 bench prints it.
    public func generate(_ request: ACERequest, noise: MLXArray? = nil, progress: ((String, Int, Int) -> Void)? = nil) async throws -> ACEResult {
        var hooks = ACEHooks()
        if let progress {
            hooks.stage = { s, _ in progress(s == "diffuse" ? "diffusion" : s, 0, 1) }
            hooks.progress = { s, _, i, n in if s == "diffuse" { progress("diffusion", i, n) } }
        }
        let prepared = try await prepare(request, hooks: hooks)
        let r = try render(prepared, seed: request.seed, noise: noise, hooks: hooks)
        return ACEResult(audio: r.audio, latents: r.latents, timings: r.timings, plan: prepared.plan, effectiveRequest: prepared.request)
    }

    public static func writeFloatWAV(_ audio: MLXArray, to url: URL) throws {
        try WAV.writeFloat(url: url, samples: hostFloats(audio), channels: 2, sampleRate: OobleckDecoder.sampleRate)
    }

    public static func writeWAV(_ audio: MLXArray, to url: URL) throws {
        try WAV.write(url: url, samples: hostFloats(audio), channels: 2, sampleRate: OobleckDecoder.sampleRate)
    }
}

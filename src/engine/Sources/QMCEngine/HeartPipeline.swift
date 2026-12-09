import Foundation
import MLX
import MLXNN

// HeartMuLa pipeline: tags + lyrics -> codes (LM) -> waveform (HeartCodec). The LM and the codec are loaded one after the other and the
// LM is released before the codec loads (`Residency.sequential`, the default; measured in PORT-NOTES "P7a"); `.coexist` keeps both resident
// and exists for that measurement and for hosts with memory to spare.

public enum HeartResidency { case sequential, coexist }

public struct HeartRequest {
    /// Tags as the model reads them (`Heart.normalizeTags` output).
    public var tags: String
    public var lyrics: String
    /// Seconds of audio wanted at most (the song ends earlier when the model emits its end token).
    public var duration: Double = Heart.defaultSeconds
    public var seed: UInt64 = 0
    public var sampling = HeartSampling()
    public init(tags: String, lyrics: String, duration: Double = Heart.defaultSeconds) {
        self.tags = tags
        self.lyrics = lyrics
        self.duration = duration
    }
}

/// Where the weights live: the three official snapshots (`raw`) or the file maps of a store job (`job`).
public struct HeartWeightLayout: Equatable {
    public var lmFiles: [URL]
    public var lmConfig: URL
    public var codecFiles: [URL]
    public var codecConfig: URL
    /// `tokenizer.json` of the Llama-3 tokenizer, keyed by that name.
    public var tokenizer: ModelFiles
    /// Storage dtype of the unquantized LM weights (fp32 as shipped, bf16 converted).
    public var lmWeightDType: DType
    public var codecWeightDType: DType
    public var bits = 0
    public var groupSize = QuantRules.groupSize

    public static func raw(mula: URL, codec: URL, gen: URL) -> HeartWeightLayout {
        HeartWeightLayout(
            lmFiles: [], lmConfig: mula.appendingPathComponent("config.json"), codecFiles: [], codecConfig: codec.appendingPathComponent("config.json"),
            tokenizer: (try? ModelFiles(directory: gen, recursive: false)) ?? ModelFiles([:]), lmWeightDType: .float32, codecWeightDType: .float32,
            bits: 0, mula: mula, codecDir: codec)
    }

    public var mula: URL?
    public var codecDir: URL?

    public func validateRaw() throws {
        guard let m = mula, let c = codecDir else { return }
        try HeartConfig.validateMula(m.appendingPathComponent("config.json"))
        try HeartConfig.validateCodec(c.appendingPathComponent("config.json"))
        _ = try validateSafetensors(in: m)
        _ = try validateSafetensors(in: c)
        _ = try tokenizer.url("tokenizer.json")
    }

    var resolvedLM: [URL] { lmFiles.isEmpty ? ((try? validateSafetensors(in: mula!)) ?? []) : lmFiles }
    var resolvedCodec: [URL] { codecFiles.isEmpty ? ((try? validateSafetensors(in: codecDir!)) ?? []) : codecFiles }

    /// The store form: `heartmula-3b` (`lm/…`, `codec/…`) and `heartmula-tokenizer` (`tokenizer/tokenizer.json`).
    public static let modelId = "heartmula-3b"
    public static let tokenizerModelId = "heartmula-tokenizer"

    public static func job(_ weights: JobWeights) throws -> HeartWeightLayout {
        let m = try weights.model(modelId)
        let t = try weights.model(tokenizerModelId)
        let ml = try QMCModelManifest.read(file: try m.files.url("lm/qmc-model.json"))
        let mc = try QMCModelManifest.read(file: try m.files.url("codec/qmc-model.json"))
        guard ml.family == "heartmula", ml.part == "lm", mc.family == "heartmula", mc.part == "codec" else {
            throw QMCError.weights("\(m.modelId): lm/qmc-model.json and codec/qmc-model.json are not a heartmula lm + codec pair")
        }
        // The codec is one part shared by every LM precision: it is unquantized (`bits` 0) and says how it is stored.
        guard mc.bits == 0, let stored = mc.estimatorDType, let codecDType = ["fp32": DType.float32, "bf16": .bfloat16][stored] else {
            throw QMCError.weights("codec/qmc-model.json has bits \(mc.bits) and no usable estimatorDType: the codec part is not a HeartCodec of this engine")
        }
        guard ml.bits == m.bits else { throw QMCError.weights("\(m.modelId): the job says \(m.bits)-bit, lm/qmc-model.json says \(ml.bits)-bit") }
        return HeartWeightLayout(
            lmFiles: try m.files.requiredURLs(under: "lm/", suffix: ".safetensors"), lmConfig: try m.files.url("lm/config.json"),
            codecFiles: try m.files.requiredURLs(under: "codec/", suffix: ".safetensors"), codecConfig: try m.files.url("codec/config.json"),
            tokenizer: ModelFiles(["tokenizer.json": try t.files.url("tokenizer/tokenizer.json")]), lmWeightDType: .bfloat16, codecWeightDType: codecDType,
            bits: m.bits, groupSize: m.groupSize)
    }
}

/// Everything a request produces once (the tokenized prompt); each take runs the LM and the codec on it.
public final class HeartPrepared {
    public let request: HeartRequest
    let prompt: HeartPrompt
    init(request: HeartRequest, prompt: HeartPrompt) {
        self.request = request
        self.prompt = prompt
    }
}

public struct HeartTimings {
    public var load = 0.0, lm = 0.0, codecLoad = 0.0, codec = 0.0
    public var frames = 0
    public var endedOnEOS = false
    public var peakMemoryBytes = 0
    /// MLX allocator peak of the LM stage and of the codec stage (the counter is reset between them).
    public var lmPeakMemoryBytes = 0
    public var codecPeakMemoryBytes = 0
}

public final class HeartPipeline {
    public var layout: HeartWeightLayout
    public var residency = HeartResidency.sequential
    /// LM activation dtype (bf16 as the reference; fp32 only for parity checks).
    public var lmPrecision = DType.bfloat16
    var lm: HeartMuLaModel?
    var codec: HeartCodec?
    var tokenizer: HeartTokenizer?

    public init(layout: HeartWeightLayout) { self.layout = layout }

    static func now() -> Double { Date().timeIntervalSinceReferenceDate }

    public func reconfigure(layout new: HeartWeightLayout) {
        if new.lmFiles != layout.lmFiles || new.mula != layout.mula || new.bits != layout.bits || new.groupSize != layout.groupSize { lm = nil }
        if new.codecFiles != layout.codecFiles || new.codecDir != layout.codecDir { codec = nil }
        if new.tokenizer != layout.tokenizer { tokenizer = nil }
        layout = new
        Memory.clearCache()
    }

    public func unload() {
        lm = nil
        codec = nil
        tokenizer = nil
        Memory.clearCache()
    }

    private func check(_ h: ACEHooks) throws { if h.isCancelled() { throw QMCError.cancelled } }

    public func prepare(_ request: HeartRequest, hooks: ACEHooks = ACEHooks()) async throws -> HeartPrepared {
        guard request.duration >= 1, request.duration <= Heart.maxSeconds else { throw QMCError.invalid("duration must be 1...\(Int(Heart.maxSeconds)) seconds") }
        guard !request.tags.trimmingCharacters(in: .whitespaces).isEmpty else { throw QMCError.invalid("HeartMuLa needs tags") }
        try check(hooks)
        hooks.stage("encode", nil)
        if tokenizer == nil { tokenizer = try HeartTokenizer(files: layout.tokenizer) }
        return HeartPrepared(request: request, prompt: tokenizer!.prompt(tags: request.tags, lyrics: request.lyrics))
    }

    private func loadLM(_ hooks: ACEHooks) throws -> HeartMuLaModel {
        if let m = lm { return m }
        hooks.loading("lm")
        let t = Self.now()
        try HeartConfig.validateMula(layout.lmConfig)
        let m = try HeartMuLaModel(files: layout.resolvedLM, weightDType: layout.lmWeightDType == .float32 ? .bfloat16 : layout.lmWeightDType, compute: lmPrecision,
            groupSize: layout.groupSize, bits: layout.bits)
        hooks.loaded("lm", Self.now() - t)
        lm = m
        return m
    }

    private func loadCodec(_ hooks: ACEHooks) throws -> HeartCodec {
        if let c = codec { return c }
        hooks.loading("codec")
        let t = Self.now()
        try HeartConfig.validateCodec(layout.codecConfig)
        let c = try HeartCodec(files: layout.resolvedCodec, weightDType: layout.codecWeightDType)
        hooks.loaded("codec", Self.now() - t)
        codec = c
        return c
    }

    /// One song: LM frames (`generate`, one progress per frame), then the codec windows (`decode`, one progress before each window).
    /// Returns stereo audio `[N, 2]` fp32 at 48 kHz and the codes `[8, F]`.
    public func render(
        _ prepared: HeartPrepared, seed: UInt64, take: Int? = nil, hooks: ACEHooks = ACEHooks(), noise: ((Int) -> MLXArray)? = nil,
        random: HeartRandom? = nil
    ) throws -> (audio: MLXArray, codes: MLXArray, timings: HeartTimings) {
        var tm = HeartTimings()
        let req = prepared.request
        Memory.peakMemory = 0
        try check(hooks)
        var t0 = Self.now()
        // The LM lives in this closure only: with `.sequential` nothing references it when the codec loads (a `let model` in this scope
        // kept all 5 GB alive through the codec stage in the first version: the footprints of `.sequential` and `.coexist` were equal).
        let gen: HeartGeneration = try {
            let model = try loadLM(hooks)
            tm.load = Self.now() - t0

            hooks.stage("generate", take)
            t0 = Self.now()
            let cap = Heart.maxFrames(seconds: req.duration)
            let rnd = random ?? HeartRandom(seed: seed)
            let g = try model.generate(
                prompt: prepared.prompt, maxFrames: cap, sampling: req.sampling, random: rnd,
                onFrame: { i in
                    hooks.progress("generate", take, i + 1, cap + 1)
                    if hooks.isCancelled() { throw QMCError.cancelled }
                })
            if residency == .sequential { lm = nil }
            return g
        }()
        tm.lm = Self.now() - t0
        tm.frames = gen.frames
        tm.endedOnEOS = gen.endedOnEOS
        Memory.clearCache()
        tm.lmPeakMemoryBytes = Memory.peakMemory
        Memory.peakMemory = 0
        try check(hooks)

        // a song of at least one frame is needed; the reference would crash on an empty one
        guard gen.frames > 0 else { throw QMCError.config("the model produced no audio frames") }
        t0 = Self.now()
        let cd = try loadCodec(hooks)
        tm.codecLoad = Self.now() - t0

        hooks.stage("decode", take)
        t0 = Self.now()
        let audio = try cd.detokenize(
            codes: gen.codes, noise: noise, seed: seed &+ 1,
            window: { w, n in
                hooks.progress("decode", take, w, n)
                if hooks.isCancelled() { throw QMCError.cancelled }
            },
            step: { _, _ in if hooks.isCancelled() { throw QMCError.cancelled } })
        tm.codec = Self.now() - t0
        tm.codecPeakMemoryBytes = Memory.peakMemory
        tm.peakMemoryBytes = max(tm.lmPeakMemoryBytes, tm.codecPeakMemoryBytes)
        if residency == .sequential { codec = nil }
        Memory.clearCache()
        return (audio.transposed(1, 0), gen.codes, tm)
    }
}

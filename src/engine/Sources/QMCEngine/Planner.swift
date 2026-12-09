import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Tokenizers

// The 5 Hz planner (`acestep-5Hz-lm-4B`, Qwen3ForCausalLM, vocab 217204): two-phase generation as
// `LLMHandler.generate_with_stop_condition` runs it on the MLX backend (`_run_mlx_single_native`):
//   phase 1  chat prompt -> `<think>` chain of thought under the metadata FSM (no CFG), stops at EOS where `</think>` would be
//   phase 2  prompt + CoT -> audio codes only, LM-side CFG (uncond = "NO USER INPUT" + empty CoT), EOS forced at 5 x duration
// The network is mlx-swift-lm's `Qwen3Model` (it loads this checkpoint as is: tied embeddings, vocab 217204, keys with the
// `model.` prefix); only the loop, the FSM and the sampler are ours.

// MARK: - Options and results

public struct PlannerOptions {
    public var temperature: Float = 0.85
    public var topP: Float = 0.9
    public var topK: Int = 0
    public var cfgScale: Float = 2.0
    public var repetitionPenalty: Float = 1.0
    public var negativePrompt = PlannerPrompts.noUserInput
    public var useCotCaption = true
    public var useCotLanguage = true
    public var useCotMetas = true
    public var maxDuration = 600
    /// Seeds the global MLX PRNG before sampling (`mx.random.seed`); nil keeps the current state.
    public var seed: UInt64?
    /// Polled before every token; true ends the call with `QMCError.cancelled`.
    public var isCancelled: (() -> Bool)?
    /// `(phase, tokens so far, expected tokens or 0 when unknown)`, every 8 tokens.
    public var onProgress: ((Int, Int, Int) -> Void)?
    public init() {}
}

public struct PlannerTimings {
    public var load = 0.0, phase1 = 0.0, phase2 = 0.0
    public var phase1Tokens = 0, phase2Tokens = 0
}

public struct PlannerOutput {
    public var metadata: PlannerMetadata
    public var cotText: String
    /// Phase-1 text as the reference returns it (`decode(..., skip_special_tokens=False)`): ends with the EOS token text.
    public var phase1Text: String
    public var phase1Tokens: [Int]
    public var codes: [Int32]
    public var timings: PlannerTimings
}

// MARK: - Sampler (mlx-lm `make_sampler` as the pinned code builds it)

public enum PlannerSampler {
    /// `apply_top_p` on log-probabilities.
    public static func topP(_ logprobs: MLXArray, _ p: Float) -> MLXArray {
        let probs = exp(logprobs)
        let sortedIdx = argSort(logprobs, axis: -1)
        let sortedProbs = takeAlong(probs, sortedIdx, axis: -1)
        var cum = cumsum(sortedProbs, axis: -1)
        let n = sortedIdx.dim(-1)
        let inverse = putAlong(
            MLXArray.zeros(like: sortedIdx), sortedIdx, values: MLXArray.arange(n, dtype: sortedIdx.dtype).reshaped(sortedIdx.shape), axis: -1)
        cum = takeAlong(cum, inverse, axis: -1)
        let threshold = Float(1.0 - Double(p))
        return MLX.where(cum .> threshold, logprobs, MLXArray(-Float.infinity).asType(logprobs.dtype))
    }

    /// `apply_top_k`.
    public static func topK(_ logprobs: MLXArray, _ k: Int) -> MLXArray {
        let maskIdx = argPartition(-logprobs, kth: k - 1, axis: -1)[.ellipsis, k...]
        return putAlong(logprobs, maskIdx, values: MLXArray(-Float.infinity).asType(logprobs.dtype), axis: -1)
    }

    /// Draws one token per row of `logprobs` `[1, V]` from the global PRNG (`categorical_sampling`).
    public static func sample(logprobs: MLXArray, temperature: Float, topP p: Float, topK k: Int) -> MLXArray {
        if temperature == 0 { return argMax(logprobs, axis: -1) }
        var lp = logprobs
        if p > 0 && p < 1 { lp = topP(lp, p) }
        if k > 0 { lp = topK(lp, k) }
        return MLXRandom.categorical(lp * Float(1.0 / Double(temperature)))
    }

    /// The pinned loop's repetition penalty over every previous token id.
    public static func repetitionPenalty(_ logits: MLXArray, tokens: [Int], penalty: Float) -> MLXArray {
        guard penalty != 1.0, !tokens.isEmpty else { return logits }
        let idx = MLXArray(tokens.map { Int32($0) }).reshaped(1, -1)
        let selected = takeAlong(logits, idx, axis: -1)
        let modified = MLX.where(selected .> 0, selected / penalty, selected * penalty)
        return putAlong(logits, idx, values: modified, axis: -1)
    }
}

// MARK: - Oracle over MLX scores

struct MLXScoreOracle: ScoreOracle {
    let scores: MLXArray  // [1, V] fp32

    func top1() -> Int { argMax(scores[0], axis: -1).item(Int.self) }

    func best(among candidates: [Int]) -> Int {
        let idx = MLXArray(candidates.map { Int32($0) })
        let k = argMax(scores[0][idx], axis: -1).item(Int.self)
        return candidates[k]
    }
}

// MARK: - The model

public final class PlannerModel {
    public let precision: DiTPrecision
    public let model: Qwen3Model
    public let vocabSize: Int
    let embed: MLXArray

    /// A checkpoint snapshot directory (raw parity forms and the tests).
    public convenience init(directory: URL, precision: DiTPrecision = .bf16) throws {
        try self.init(files: try ModelFiles(directory: directory, recursive: false), precision: precision)
    }

    /// `files`: the planner part, keyed relative to it (`config.json`, `model-0000N.safetensors`). `.bf16` keeps the shipped dtype
    /// (shipping path), `.fp32` converts the weights (reference-precision parity runs). `bits` / `groupSize` are the job's (0 = unchecked).
    public init(files: ModelFiles, precision: DiTPrecision = .bf16, bits: Int = 0, groupSize: Int = QuantRules.groupSize) throws {
        self.precision = precision
        let cfg = try JSONDecoder().decode(Qwen3Configuration.self, from: Data(contentsOf: try files.url("config.json")))
        let w = try Weights(
            files: try files.requiredURLs(under: "", suffix: ".safetensors"), castFloats: precision.dtype, groupSize: groupSize,
            expectBits: bits > 0 ? bits : nil, model: "planner")
        let m = Qwen3Model(cfg)
        // A converted planner carries `.scales`/`.biases` next to the quantized projections.
        if let q = w.tensors["model.layers.0.self_attn.q_proj.scales"], let packed = w.tensors["model.layers.0.self_attn.q_proj.weight"] {
            let bits = packed.dim(-1) * 32 / (q.dim(-1) * groupSize)
            quantize(model: m) { path, _ in w.tensors[path + ".scales"] != nil ? (groupSize, bits, QuantizationMode.affine) : nil }
        }
        let params = ModuleParameters.unflattened(m.sanitize(weights: w.tensors))
        try m.update(parameters: params, verify: [.noUnusedKeys, .shapeMismatch])
        eval(m)
        model = m
        embed = try w.take("model.embed_tokens.weight")
        vocabSize = embed.dim(0)
    }

    func newCache() -> [KVCache] { (0 ..< model.kvHeads.count).map { _ in KVCacheSimple() as KVCache } }

    /// Full logits `[1, L, V]` (no cache): teacher forcing.
    public func logits(_ ids: MLXArray) -> MLXArray { model(ids, cache: nil) }

    /// Logits of the last position `[1, 1, V]`, extending `cache`.
    func lastLogits(_ ids: MLXArray, cache: [KVCache]) -> MLXArray {
        let h = model.model(ids, cache: cache)
        return matmul(h[0..., (h.dim(1) - 1)..., 0...], embed.T)
    }

    /// Chunked prefill as the pinned loop does (all but the last token in chunks of 2048, then the last token).
    func prefill(_ prompt: [Int], cache: [KVCache]) -> MLXArray {
        var rest = prompt.map { Int32($0) }[...]
        while rest.count > 1 {
            let n = min(2048, rest.count - 1)
            let chunk = MLXArray(Array(rest.prefix(n))).reshaped(1, -1)
            _ = model.model(chunk, cache: cache)
            eval(cache.flatMap { $0.state })
            rest = rest.dropFirst(n)
            MLX.Memory.clearCache()
        }
        return lastLogits(MLXArray(Array(rest)).reshaped(1, -1), cache: cache)
    }
}

// MARK: - The planner

public final class Planner {
    /// The planner part, keyed relative to it.
    public let files: ModelFiles
    public let precision: DiTPrecision
    public let bits: Int
    public let groupSize: Int
    private var net: PlannerModel?
    private var vocabCache: PlannerVocab?
    private var tokenizerCache: (any Tokenizers.Tokenizer)?

    public convenience init(directory: URL, precision: DiTPrecision = .bf16) {
        self.init(files: (try? ModelFiles(directory: directory, recursive: false)) ?? ModelFiles([:]), precision: precision)
    }

    public init(files: ModelFiles, precision: DiTPrecision = .bf16, bits: Int = 0, groupSize: Int = QuantRules.groupSize) {
        self.files = files
        self.precision = precision
        self.bits = bits
        self.groupSize = groupSize
    }

    /// Drops the weights (the DiT and the planner never coexist in memory).
    public func release() {
        net = nil
        MLX.Memory.clearCache()
    }

    public func tokenizer() async throws -> any Tokenizers.Tokenizer {
        if let t = tokenizerCache { return t }
        let t = try TokenizerLoading.tokenizer(files)
        tokenizerCache = t
        return t
    }

    public func vocab(maxDuration: Int = 600) async throws -> PlannerVocab {
        if let v = vocabCache { v.setMaxDuration(maxDuration); return v }
        let cfg = try JSONSerialization.jsonObject(with: Data(contentsOf: try files.url("config.json"))) as? [String: Any]
        let v = try PlannerVocab(tokenizer: try await tokenizer(), vocabSize: cfg?["vocab_size"] as? Int ?? 217204, maxDuration: maxDuration)
        vocabCache = v
        return v
    }

    public func model() throws -> PlannerModel {
        if let n = net { return n }
        let n = try PlannerModel(files: files, precision: precision, bits: bits, groupSize: groupSize)
        net = n
        return n
    }

    // MARK: masks

    private func codesMasks(_ vocab: PlannerVocab) -> (nonAudio: MLXArray, blockEOS: MLXArray, forceEOS: MLXArray) {
        let V = vocab.vocabSize
        var non = [Float](repeating: -Float.infinity, count: V)
        for id in vocab.audioCodeIds { non[id] = 0 }
        non[vocab.eos] = 0
        var block = non
        block[vocab.eos] = -Float.infinity
        var force = [Float](repeating: -Float.infinity, count: V)
        force[vocab.eos] = 0
        return (MLXArray(non, [1, V]), MLXArray(block, [1, V]), MLXArray(force, [1, V]))
    }

    private func captionMask(_ vocab: PlannerVocab) -> MLXArray {
        var m = [Float](repeating: 0, count: vocab.vocabSize)
        for id in vocab.audioCodeIds { m[id] = -Float.infinity }
        if let b = vocab.backtick { m[b] = -Float.infinity }
        return MLXArray(m, [1, vocab.vocabSize])
    }

    /// Applies one FSM decision to fp32 scores `[1, V]`.
    static func apply(_ d: FSMDecision, to scores: MLXArray, captionMask: MLXArray) -> MLXArray {
        var x = d.zeroScores ? MLXArray.zeros(like: scores) : scores
        switch d.constraint {
        case .free: break
        case .captionMask: x = x + captionMask
        case .whitelist(let ids):
            let V = x.dim(-1)
            let out = MLXArray.full([1, V], values: MLXArray(-Float.infinity))
            if ids.isEmpty { return out }
            let idx = MLXArray(ids.map { Int32($0) }).reshaped(1, -1)
            x = putAlong(out, idx, values: takeAlong(x, idx, axis: -1), axis: -1)
        }
        return x
    }

    // MARK: phase 1

    /// Phase 1: the chain of thought. Returns the generated token ids (the last one is EOS) and its text.
    public func generateCoT(
        caption: String, lyrics: String, user: PlannerUserMetadata, options: PlannerOptions = PlannerOptions(),
        onToken: ((Int) -> Void)? = nil
    ) async throws -> (tokens: [Int], text: String) {
        let net = try model()
        let vocab = try await vocab(maxDuration: options.maxDuration)
        let prompt = vocab.encode(PlannerPrompts.phase1(caption: caption, lyrics: lyrics))
        var cfg = PlannerFSMConfig()
        cfg.userMetadata = user
        cfg.skipGenres = true
        cfg.skipCaption = !options.useCotCaption
        cfg.skipLanguage = !options.useCotLanguage
        cfg.stopAtReasoning = true
        let fsm = PlannerFSM(vocab: vocab, config: cfg)
        let capMask = captionMask(vocab)
        if let s = options.seed { MLXRandom.seed(s) }

        let cache = net.newCache()
        var logits = net.prefill(prompt, cache: cache)
        var all = prompt
        var out: [Int] = []
        let maxNew = min(4096 - 64, PlannerVocab.maxDurationCap * 5 + 500)
        for step in 0 ..< maxNew {
            if options.isCancelled?() == true { throw QMCError.cancelled }
            if step % 8 == 0 { options.onProgress?(1, step, 0) }
            var x = logits.reshaped(1, -1)
            x = PlannerSampler.repetitionPenalty(x, tokens: all, penalty: options.repetitionPenalty)
            let scores = x.asType(.float32)
            let decision = fsm.decide(oracle: MLXScoreOracle(scores: scores))
            let constrained = Self.apply(decision, to: scores, captionMask: capMask)
            let lp = constrained - logSumExp(constrained, keepDims: true)
            let tok = PlannerSampler.sample(logprobs: lp, temperature: options.temperature, topP: options.topP, topK: options.topK)
            eval(tok)
            let t = tok.item(Int.self)
            out.append(t)
            all.append(t)
            onToken?(t)
            fsm.update(token: t)
            if t == vocab.eos { break }
            logits = net.lastLogits(MLXArray([Int32(t)]).reshaped(1, 1), cache: cache)
            if step % 256 == 0 && step > 0 { MLX.Memory.clearCache() }
        }
        return (out, vocab.tokenizer.decode(tokens: out, skipSpecialTokens: false))
    }

    // MARK: phase 2

    /// Phase 2: audio codes with LM-side CFG. `targetDuration` (seconds) fixes the count at `5 x duration` followed by EOS.
    public func generateCodes(
        caption: String, lyrics: String, cot: String, targetDuration: Double?, options: PlannerOptions = PlannerOptions(),
        onToken: ((Int) -> Void)? = nil
    ) async throws -> (codes: [Int32], tokens: [Int]) {
        let net = try model()
        let vocab = try await vocab(maxDuration: options.maxDuration)
        let masks = codesMasks(vocab)
        let fsm = PlannerFSM(vocab: vocab)
        fsm.beginCodesPhase(targetDuration: targetDuration)
        let cond = vocab.encode(PlannerPrompts.phase2(caption: caption, lyrics: lyrics, cot: cot))
        let useCFG = options.cfgScale > 1.0
        let uncond = vocab.encode(PlannerPrompts.phase2Uncond(negativePrompt: options.negativePrompt))
        if let s = options.seed { MLXRandom.seed(s) }

        let condCache = net.newCache()
        let uncondCache = useCFG ? net.newCache() : []
        var lastCond = net.prefill(cond, cache: condCache)
        var lastUncond = useCFG ? net.prefill(uncond, cache: uncondCache) : lastCond
        let maxNew: Int
        if let t = targetDuration, t > 0 {
            let effective = max(Double(PlannerVocab.durationMin), min(Double(options.maxDuration), t))
            maxNew = Int(effective * 5) + 10
        } else {
            maxNew = min(4096 - 64, PlannerVocab.maxDurationCap * 5 + 500)
        }
        var out: [Int] = []
        let first = vocab.audioCodeIds.first ?? 0
        for step in 0 ..< maxNew {
            if options.isCancelled?() == true { throw QMCError.cancelled }
            if step % 8 == 0 { options.onProgress?(2, step, maxNew - 10) }
            var x = useCFG ? lastUncond + options.cfgScale * (lastCond - lastUncond) : lastCond
            x = x.reshaped(1, -1)
            x = PlannerSampler.repetitionPenalty(x, tokens: cond + out, penalty: options.repetitionPenalty)
            var scores = x.asType(.float32)
            if let target = fsm.targetCodes {
                scores = scores + (fsm.codesCount < target ? masks.blockEOS : masks.forceEOS)
            } else {
                scores = scores + masks.nonAudio
            }
            let lp = scores - logSumExp(scores, keepDims: true)
            let tok = PlannerSampler.sample(logprobs: lp, temperature: options.temperature, topP: options.topP, topK: options.topK)
            eval(tok)
            let t = tok.item(Int.self)
            out.append(t)
            onToken?(t)
            fsm.update(token: t)
            if t == vocab.eos { break }
            let next = MLXArray([Int32(t)]).reshaped(1, 1)
            lastCond = net.lastLogits(next, cache: condCache)
            if useCFG { lastUncond = net.lastLogits(next, cache: uncondCache) } else { lastUncond = lastCond }
            if step % 256 == 0 && step > 0 { MLX.Memory.clearCache() }
        }
        let codes = out.compactMap { vocab.audioCodeSet.contains($0) ? Int32($0 - first) : nil }
        return (codes, out)
    }

    /// Diagnostic: milliseconds per decode step of the bare network, of network + sampler, with CFG-style double forward.
    public func profileDecode(steps: Int = 60) async throws -> (forward: Double, forwardSampler: Double, cfgForward: Double) {
        let net = try model()
        let vocab = try await vocab()
        let prompt = Array(vocab.encode(PlannerPrompts.phase1(caption: "x", lyrics: "y")).prefix(600))
        let cache = net.newCache(), cache2 = net.newCache()
        var l = net.prefill(prompt, cache: cache)
        _ = net.prefill(prompt, cache: cache2)
        eval(l)
        func time(_ body: () -> Void) -> Double { let t = Date(); body(); return Date().timeIntervalSince(t) * 1000 / Double(steps) }
        let f = time {
            for _ in 0 ..< steps { l = net.lastLogits(MLXArray([Int32(1000)]).reshaped(1, 1), cache: cache); eval(l) }
        }
        let fs = time {
            for _ in 0 ..< steps {
                l = net.lastLogits(MLXArray([Int32(1000)]).reshaped(1, 1), cache: cache)
                let x = l.reshaped(1, -1).asType(.float32)
                let lp = x - logSumExp(x, keepDims: true)
                let t = PlannerSampler.sample(logprobs: lp, temperature: 0.85, topP: 0.9, topK: 0)
                eval(t)
            }
        }
        let c = time {
            for _ in 0 ..< steps {
                let a = net.lastLogits(MLXArray([Int32(1000)]).reshaped(1, 1), cache: cache)
                let b = net.lastLogits(MLXArray([Int32(1000)]).reshaped(1, 1), cache: cache2)
                eval(a, b)
            }
        }
        let x0 = l.reshaped(1, -1).asType(.float32)
        eval(x0)
        let lp0 = x0 - logSumExp(x0, keepDims: true)
        eval(lp0)
        let sortT = time { for _ in 0 ..< steps { eval(argSort(lp0, axis: -1)) } }
        let topPT = time { for _ in 0 ..< steps { eval(PlannerSampler.topP(lp0, 0.9)) } }
        let catT = time { for _ in 0 ..< steps { eval(MLXRandom.categorical(lp0 * Float(1.17))) } }
        print(String(format: "PROFILE pieces ms: argSort=%.2f topP=%.2f categorical=%.2f", sortT, topPT, catT))
        return (f, fs, c)
    }

    // MARK: both phases

    /// `generate_with_stop_condition(infer_type="llm_dit")`.
    public func plan(
        caption: String, lyrics: String, user: PlannerUserMetadata = PlannerUserMetadata(), targetDuration: Double? = nil,
        options: PlannerOptions = PlannerOptions()
    ) async throws -> PlannerOutput {
        var timings = PlannerTimings()
        let tl = Date()
        _ = try model()
        _ = try await vocab(maxDuration: options.maxDuration)
        timings.load = Date().timeIntervalSince(tl)
        var metadata: PlannerMetadata
        var text = "", tokens: [Int] = []
        if !user.hasAllMetas && options.useCotMetas {
            let t0 = Date()
            let r = try await generateCoT(caption: caption, lyrics: lyrics, user: user, options: options)
            timings.phase1 = Date().timeIntervalSince(t0)
            timings.phase1Tokens = r.tokens.count
            text = r.text
            tokens = r.tokens
            metadata = PlannerParser.metadata(from: text)
        } else {
            metadata = user.asMetadata
        }
        var target = targetDuration
        if (target == nil || target! <= 0), let d = metadata.duration, d > 0 { target = Double(d) }
        let cot = PlannerPrompts.cotText(metadata)
        let t1 = Date()
        let r2 = try await generateCodes(caption: caption, lyrics: lyrics, cot: cot, targetDuration: target, options: options)
        timings.phase2 = Date().timeIntervalSince(t1)
        timings.phase2Tokens = r2.tokens.count
        return PlannerOutput(metadata: metadata, cotText: cot, phase1Text: text, phase1Tokens: tokens, codes: r2.codes, timings: timings)
    }
}

extension PlannerVocab {
    /// `DURATION_MAX`: the longest duration the CoT and the code budget allow for.
    public static let maxDurationCap = 600
}

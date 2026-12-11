import Foundation
import MLX

// MiniMax Music 3 frame loop = `SemanticGenerationStep.__call__` (diffusers @ dafe3733 `encoders.py:260-355`): per iteration the global LM's last hidden
// -> logits over the 16 385 allowed ids -> CFG 1.5 + conditional top-50 restriction -> top-50 sampler -> (EOS stops) -> depth decoder codes c1..c7 ->
// frame_hiddens row `[last_hidden[cond], 7 depth hiddens]` (iteration 0 is discarded: it only advances past `<|audio_start|>`) -> feedback
// embedding `(embed(c0 + 151675) + sum_i audio_embeddings(c_i + (i-1)*1024)) * 8^-0.5` -> one batch-2 LM step.

/// The Exp(1) draws that replace `torch.multinomial` (`argmax(probs / q)` samples the same distribution). MLX's generator is another stream than
/// torch's, so a seed does not reproduce a torch song; tests inject the recorded draws.
public final class MiniMaxARRandom {
    var key: MLXArray
    /// `iteration -> [16385]` (tests).
    public var globalOverride: ((Int) -> MLXArray)?
    /// `(iteration, codebook - 1) -> [1024]` (tests).
    public var depthOverride: ((Int, Int) -> MLXArray)?
    public init(seed: UInt64) { key = MLXRandom.key(seed) }

    private func exponential(_ n: Int) -> MLXArray {
        let (next, sub) = MLXRandom.split(key: key)
        key = next
        let u = MLXRandom.uniform(low: Float.leastNormalMagnitude, high: 1, [n], key: sub)
        return -log(u)
    }

    func global(_ iteration: Int) -> MLXArray { globalOverride?(iteration) ?? exponential(MiniMaxAR.allowedIDs.count) }
    func depth(_ iteration: Int, _ index: Int) -> MLXArray { depthOverride?(iteration, index) ?? exponential(MiniMaxAR.audioVocab) }
}

public struct MiniMaxARConfig {
    public var cfgScale = MiniMaxAR.cfgScale
    public var cfgTopK = MiniMaxAR.cfgTopK
    public var samplerTopK = MiniMaxAR.samplerTopK
    /// TEST ONLY: the `ar_twowin` capture bans EOS in the sampler input.
    public var banEOS = false
    /// TEST ONLY: the `ar_eos` capture forces EOS at this global iteration (the stop rule, not the model's choice).
    public var forceEOSAt: Int?
    public init() {}
}

/// Per-iteration tensors the parity tests compare (arrays stay lazy until read).
public final class MiniMaxARTrace {
    public final class DepthStep {
        public var hidden: [MLXArray] = []  // 7 x [2, 4096]
        public var logits: [MLXArray] = []  // 7 x [2, 1024]
        public var lastSequence: MLXArray?  // [2, 8, 4096], the input of the 7th call
        func append(hidden h: MLXArray, logits l: MLXArray, sequence: MLXArray?) {
            hidden.append(h)
            logits.append(l)
            if let s = sequence { lastSequence = s }
        }
    }

    public var lastHidden: [MLXArray] = []  // [2, 4096] entering iteration i
    public var logits: [MLXArray] = []  // [2, 16385]
    public var samplerInput: [MLXArray] = []  // [1, 16385]
    public var tokens: [MLXArray] = []  // [1] index into allowedIDs
    public var depth: [DepthStep] = []
    public var codes: [MLXArray] = []  // [8] per iteration that ran the depth decoder
    public var feedback: [MLXArray] = []  // [2, 1, 4096]
    public init() {}
}

public struct MiniMaxARResult {
    /// `[1, frames, 32768]` in the activation dtype: the condition input of the DiT stage.
    public let frameHiddens: MLXArray
    public let frames: Int
    public let iterations: Int
    public let endedOnEOS: Bool
    /// `[iterations_with_depth, 8]` int32 (row 0 is the discarded iteration 0).
    public let iterationCodes: MLXArray
}

public final class MiniMaxFrameLoop {
    public let lm: MiniMaxGlobalLM
    public let depth: MiniMaxDepthDecoder
    public init(lm: MiniMaxGlobalLM, depth: MiniMaxDepthDecoder) {
        self.lm = lm
        self.depth = depth
    }

    /// `textIDs` `[2, L]` (conditional, unconditional) -> frame hiddens. `maxFrames` is `MiniMaxFrames.maxFrames(...)`; the KV cache is sized
    /// `L + maxFrames + 1` (the reference does not cap positions at the 10 240 the LM was trained on). `onIteration(i)` runs first in every iteration and
    /// may throw (cancel).
    public func generate(
        textIDs: MLXArray, maxFrames: Int, config: MiniMaxARConfig = MiniMaxARConfig(), random: MiniMaxARRandom, trace: MiniMaxARTrace? = nil,
        onIteration: ((Int) throws -> Void)? = nil
    ) throws -> MiniMaxARResult {
        guard maxFrames > 0 else { throw QMCError.invalid("the duration is shorter than one audio frame") }
        guard textIDs.ndim == 2, textIDs.dim(0) == 2 else { throw QMCError.shape("text ids \(textIDs.shape): expected [2, L]") }
        let promptLength = textIDs.dim(1)
        let caches = lm.newCaches(batch: 2, capacity: promptLength + maxFrames + 1)
        var last = lm.forward(lm.embedTokens(textIDs), caches: caches)[0..., promptLength - 1, 0...]  // [2, 4096]
        var frames: [MLXArray] = [], allCodes: [MLXArray] = []
        var ended = false, iterations = 0
        for it in 0 ... maxFrames {
            try onIteration?(it)
            iterations = it + 1
            let logits = lm.logits(last)  // [2, 16385]
            let sampled = MiniMaxARSampler.guidedGlobal(logits, cfg: config.cfgScale, topK: config.cfgTopK, banEOS: config.banEOS)
            var token = MiniMaxARSampler.sample(sampled, topK: config.samplerTopK, q: random.global(it))  // [1] index into allowedIDs
            if config.forceEOSAt == it { token = MLXArray([Int32(MiniMaxAR.eosIndex)]) }
            trace?.lastHidden.append(last)
            trace?.logits.append(logits)
            trace?.samplerInput.append(sampled)
            trace?.tokens.append(token)
            if token.item(Int32.self) == Int32(MiniMaxAR.eosIndex) {
                ended = true
                break
            }
            let step = MiniMaxARTrace.DepthStep()
            let r = depth.generateCodes(
                lastHidden: last, semantic: token, embedToken: { self.lm.embedTokens($0) }, cfgScale: config.cfgScale, topK: config.samplerTopK,
                draws: { random.depth(it, $0) }, trace: trace == nil ? nil : step)
            trace?.depth.append(step)
            trace?.codes.append(r.codes)
            allCodes.append(r.codes)
            if it > 0 {
                frames.append(concatenated([last[0 ..< 1], r.hidden.reshaped([1, -1])], axis: -1).reshaped([1, 1, -1]))  // [1, 1, 32768]
                if frames.count >= maxFrames { break }
            }
            let feedback = depth.embedFrame(broadcast(r.codes.reshaped([1, MiniMaxAR.codebooks]), to: [2, MiniMaxAR.codebooks]), embedToken: lm.embedTokens)
            trace?.feedback.append(feedback)
            last = lm.forward(feedback, caches: caches)[0..., 0, 0...]
            if it % 64 == 63 { eval(last); Memory.clearCache() }
        }
        guard !frames.isEmpty else { throw QMCError.invalid("MiniMax Music 3 generated zero audio frames; the prompt ended generation immediately") }
        let fh = concatenated(frames, axis: 1)
        eval(fh)
        return MiniMaxARResult(frameHiddens: fh, frames: frames.count, iterations: iterations, endedOnEOS: ended, iterationCodes: stacked(allCodes, axis: 0))
    }
}

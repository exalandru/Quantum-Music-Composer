import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

/// The Enhance rewriter: Gemma 4 E4B (instruction tuned) at 4 bits, as `mlx-community` publishes it (no conversion), run through mlx-swift-lm
/// with thinking off. Adapted from Quantum Image Studio's `PromptRewriterSession`; the prompts, the sampling and the rules are QMC 0.3's.
public final class PromptRewriter: @unchecked Sendable {
    /// QMC 0.3's sampling (`enhance/catalogue.py`).
    public static let maxNewTokens = 450
    public static let temperature: Float = 0.6
    public static let topP: Float = 0.9
    /// mlx-lm's `generate` prefills in chunks of 2048 tokens; mlx-swift-lm's default is 512. The rewriter's prompts are a few hundred
    /// tokens, so one chunk either way, but the setting keeps the arithmetic the reference's if a prompt ever grows past 512.
    public static let prefillStepSize = 2048

    public let directory: URL
    public let loadSeconds: Double
    private let container: ModelContainer

    private init(directory: URL, container: ModelContainer, loadSeconds: Double) {
        self.directory = directory; self.container = container; self.loadSeconds = loadSeconds
    }

    /// What the weights directory must hold (the installer writes `qmc-model.json`; a bare snapshot works too).
    public static func validate(_ dir: URL) throws {
        let fm = FileManager.default
        for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] where !fm.fileExists(atPath: dir.appendingPathComponent(f).path) {
            throw QMCError.weights("rewriter weights incomplete: \(dir.appendingPathComponent(f).path) is missing")
        }
        let shards = (try? fm.contentsOfDirectory(atPath: dir.path))?.filter { $0.hasSuffix(".safetensors") } ?? []
        if shards.isEmpty { throw QMCError.weights("rewriter weights incomplete: no .safetensors file in \(dir.path)") }
        try validateSafetensors(in: dir)
        if let m = try? Data(contentsOf: dir.appendingPathComponent("qmc-model.json")),
           let o = try? JSONSerialization.jsonObject(with: m) as? [String: Any], let files = o["files"] as? [[String: Any]] {
            for f in files {
                guard let name = f["name"] as? String, let bytes = (f["bytes"] as? NSNumber)?.int64Value else { continue }
                let size = (try? fm.attributesOfItem(atPath: dir.appendingPathComponent(name).path)[.size] as? NSNumber)?.int64Value
                if size != bytes { throw QMCError.weights("rewriter weights incomplete: \(name) has \(size.map(String.init) ?? "no") bytes, \(bytes) expected") }
            }
        }
    }

    public static func load(from dir: URL) async throws -> PromptRewriter {
        try validate(dir)
        let t0 = Date()
        let container = try await LLMModelFactory.shared.loadContainer(from: dir, using: #huggingFaceTokenizerLoader())
        return PromptRewriter(directory: dir, container: container, loadSeconds: Date().timeIntervalSince(t0))
    }

    public struct Generated: Sendable {
        public var promptTokenIds: [Int]
        public var tokenIds: [Int]
        public var text: String
        public var seconds: Double
        public var peakMemoryGB: Double
    }

    /// One reply to `messages`. `greedy` (temperature 0) and a `seed` make it reproducible (tests, parity); the product samples at 0.3's
    /// temperature and top-p. `shouldCancel` is polled before every token; a cancelled run throws `QMCError.cancelled`.
    public func generate(
        _ messages: [EnhanceMessage], maxTokens: Int = PromptRewriter.maxNewTokens, greedy: Bool = false, seed: UInt64 = 0,
        shouldCancel: @escaping @Sendable () -> Bool = { false }, onToken: (@Sendable (Int) -> Void)? = nil
    ) async throws -> Generated {
        if shouldCancel() { throw QMCError.cancelled }
        let t0 = Date()
        let chat: [Chat.Message] = messages.map { m in
            switch m.role {
            case "system": return .system(m.content)
            case "assistant": return .assistant(m.content)
            default: return .user(m.content)
            }
        }
        let params: GenerateParameters = {
            var p = GenerateParameters(maxTokens: maxTokens, temperature: greedy ? 0 : Self.temperature, topP: greedy ? 1 : Self.topP, seed: seed)
            p.prefill.stepSize = Self.prefillStepSize
            return p
        }()
        MLXRandom.seed(seed)
        let r: (prompt: [Int], ids: [Int], text: String) = try await container.perform { context in
            // Gemma 4's chat template takes the system turn natively and thinks only when `enable_thinking` is true.
            let input = try await context.processor.prepare(input: UserInput(chat: chat, additionalContext: ["enable_thinking": false]))
            let prompt = input.text.tokens.asArray(Int.self)
            if shouldCancel() { throw QMCError.cancelled }
            var ids: [Int] = []
            var cancelled = false
            _ = try MLXLMCommon.generate(input: input, parameters: params, context: context) { token in
                ids.append(token)
                if shouldCancel() { cancelled = true; return .stop }
                onToken?(ids.count)
                return .more
            }
            if cancelled { throw QMCError.cancelled }
            return (prompt, ids, context.tokenizer.decode(tokenIds: ids, skipSpecialTokens: false))
        }
        return Generated(promptTokenIds: r.prompt, tokenIds: r.ids, text: r.text, seconds: Date().timeIntervalSince(t0),
                         peakMemoryGB: Double(Memory.peakMemory) / 1e9)
    }

    /// Teacher forcing, for parity: runs `promptIds + ids` through the model in one forward pass and returns, for every generated position,
    /// how far the chosen token's logit is below the best logit (0 where the chosen token is the argmax). Logits are bf16, so two candidates
    /// within one or two units in the last place (0.125 between 16 and 32) are a tie that any change of kernel order can decide either way.
    public func margins(promptIds: [Int], ids: [Int]) async throws -> [Float] {
        try await container.perform { context in
            guard let model = context.model as? Gemma4Model else { throw QMCError.config("the rewriter is not a Gemma 4 model") }
            let seq = MLXArray((promptIds + ids).map { Int32($0) }).expandedDimensions(axis: 0)
            let logits = model(seq, cache: nil)[0, (promptIds.count - 1) ..< (promptIds.count + ids.count - 1)].asType(.float32)
            let best = logits.max(axis: -1)
            let chosen = takeAlong(logits, MLXArray(ids.map { Int32($0) }).reshaped(-1, 1), axis: -1).squeezed(axis: -1)
            let d = best - chosen
            eval(d)
            return d.asArray(Float.self)
        }
    }

    /// For parity: the full-forward logit of token `a` minus that of token `b` at generated position `at` of `promptIds + ids` (what the cached
    /// decode step of either stack was choosing between where their free-running paths first differ).
    public func logitGap(promptIds: [Int], ids: [Int], at: Int, _ a: Int, _ b: Int) async throws -> Float {
        try await container.perform { context in
            guard let model = context.model as? Gemma4Model else { throw QMCError.config("the rewriter is not a Gemma 4 model") }
            let seq = MLXArray((promptIds + ids).map { Int32($0) }).expandedDimensions(axis: 0)
            let l = model(seq, cache: nil)[0, promptIds.count - 1 + at].asType(.float32)
            let d = l[a] - l[b]
            eval(d)
            return d.item(Float.self)
        }
    }

    /// The whole 0.3 procedure (up to three attempts, refusals named to the next one) for a description.
    public func enhance(
        _ text: String, _ ctx: EnhanceContext, greedy: Bool = false, seed: UInt64 = 0,
        shouldCancel: @escaping @Sendable () -> Bool = { false }, onAttempt: ((Int) -> Void)? = nil, onToken: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> EnhanceResult {
        var attempt = 0
        return try await EnhanceLoop.enhance(text, ctx) { messages in
            attempt += 1
            onAttempt?(attempt)
            let n = attempt
            return try await self.generate(messages, greedy: greedy, seed: seed &+ UInt64(n - 1), shouldCancel: shouldCancel) { onToken?(n, $0) }.text
        }
    }

    /// Releases the weights (the caller drops its reference first).
    public static func releaseMemory() { MLX.Memory.clearCache() }
}

/// Whether the rewriter may stay resident beside a music model, on a Mac with `ramBytes` of memory. The app's own budget
/// (`ModelFootprints`) is "the model's peak plus 8 GB kept free fits the RAM"; the rewriter adds its own footprint to the largest
/// peak of any music model (HeartMuLa 8 bit, 13.86 GB measured; MiniMax's child 13.58 GB; ACE-Step SFT 12.99 GB). Measured numbers are in
/// PROTOCOL.md "Residency".
public enum RewriterResidency {
    public static let headroomGB = 8.0
    public static let largestMusicPeakGB = 14.0
    /// The rewriter's footprint while it works (weights 5.2 GB + KV cache + MLX scratch), measured (P11, M3 Ultra, `phys_footprint` peak 5.53 GB): see PROTOCOL.md.
    public static var rewriterPeakGB = 5.6

    public static func coResident(ramBytes: UInt64 = ProcessInfo.processInfo.physicalMemory, rewriterPeakGB: Double = RewriterResidency.rewriterPeakGB) -> Bool {
        let ram = Double(ramBytes) / 1_073_741_824
        return largestMusicPeakGB + rewriterPeakGB + headroomGB <= ram
    }
}

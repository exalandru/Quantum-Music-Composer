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

    /// Identity of what is loaded (the weights directory for the parity form, the job's files and facts for a store job).
    public let key: String
    public let loadSeconds: Double
    private let container: ModelContainer
    private let view: ViewDirectory?

    private init(key: String, container: ModelContainer, loadSeconds: Double, view: ViewDirectory?) {
        self.key = key; self.container = container; self.loadSeconds = loadSeconds; self.view = view
    }

    /// Removes the view directory of a store job (unload / engine exit). The model stays usable until released.
    public func close() { view?.remove() }

    /// The logical paths the Gemma model needs (`gemma-4-e4b-it`: `model/…` weights and config, `tokenizer/…`).
    public static let modelId = "gemma-4-e4b-it"

    /// What the files of a store job must hold.
    public static func validate(_ files: ModelFiles) throws {
        for f in ["model/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"] { _ = try files.url(f) }
        _ = try files.requiredURLs(under: "model/", suffix: ".safetensors")
    }

    /// What a flat weights directory must hold (the parity form: a bare mlx-community snapshot).
    public static func validate(_ dir: URL) throws {
        let fm = FileManager.default
        for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] where !fm.fileExists(atPath: dir.appendingPathComponent(f).path) {
            throw QMCError.weights("rewriter weights incomplete: \(dir.appendingPathComponent(f).path) is missing")
        }
        let shards = (try? fm.contentsOfDirectory(atPath: dir.path))?.filter { $0.hasSuffix(".safetensors") } ?? []
        if shards.isEmpty { throw QMCError.weights("rewriter weights incomplete: no .safetensors file in \(dir.path)") }
        try validateSafetensors(in: dir)
    }

    /// Parity / raw form: a flat snapshot directory.
    public static func load(from dir: URL) async throws -> PromptRewriter {
        try validate(dir)
        let t0 = Date()
        let container = try await LLMModelFactory.shared.loadContainer(from: dir, using: #huggingFaceTokenizerLoader())
        return PromptRewriter(key: dir.standardizedFileURL.path, container: container, loadSeconds: Date().timeIntervalSince(t0), view: nil)
    }

    /// Store form. mlx-swift-lm's `loadContainer(from:)` only takes a folder and reads config, tokenizer and every `*.safetensors` from it, so
    /// the job's `model/*` and `tokenizer/*` files are linked, flattened, into one view directory (D9) that lives until `close()`.
    /// The job's `bits` / `groupSize` are checked against the headers of the shards (one quantized Linear) before anything loads.
    public static func load(files: ModelFiles, bits: Int, groupSize: Int, key: String, viewName: String, viewRoot: URL = ViewDirectory.defaultRoot) async throws -> PromptRewriter {
        try validate(files)
        let weights = try files.requiredURLs(under: "model/", suffix: ".safetensors")
        try verifyQuantizationHeaders(weights, bits: bits, groupSize: groupSize)
        let links = try viewLinks(files)
        let view = try ViewDirectory(key: viewName, links: links, root: viewRoot)
        do {
            let t0 = Date()
            let container = try await LLMModelFactory.shared.loadContainer(from: view.url, using: #huggingFaceTokenizerLoader())
            return PromptRewriter(key: key, container: container, loadSeconds: Date().timeIntervalSince(t0), view: view)
        } catch {
            view.remove()
            throw error
        }
    }

    /// What the view directory holds: `model/*` and `tokenizer/*` flattened into one folder, each name linked to the job's file.
    public static func viewLinks(_ files: ModelFiles) throws -> [String: URL] {
        var links: [String: URL] = [:]
        for prefix in ["model/", "tokenizer/"] {
            for (logical, url) in files.files(under: prefix) {
                let name = String(logical.dropFirst(prefix.count))
                guard links[name] == nil else { throw QMCError.weights("\(logical) collides with another file of the rewriter view (\(name))") }
                links[name] = url
            }
        }
        return links
    }

    /// One `.scales` tensor and its `.weight` sibling, read from the safetensors headers only (no tensor is loaded).
    public static func verifyQuantizationHeaders(_ files: [URL], bits: Int, groupSize: Int) throws {
        guard bits > 0 else { return }
        for f in files {
            let h = try SafetensorsHeader.read(f)
            let byName = Dictionary(uniqueKeysWithValues: h.entries.map { ($0.name, $0) })
            // a projection of a transformer layer (the embedding table may be quantized differently)
            let candidates = h.entries.map(\.name).filter { $0.hasSuffix(".scales") && $0.contains(".layers.") && byName[String($0.dropLast(7)) + ".weight"] != nil }.sorted()
            guard let sc = candidates.first else { continue }
            let scales = byName[sc]!, packed = byName[String(sc.dropLast(7)) + ".weight"]!
            guard let sl = scales.shape.last, let pl = packed.shape.last, (pl * 32) % bits == 0, sl * groupSize == pl * 32 / bits else {
                throw QMCError.weights("rewriter: the job says \(bits)-bit, group \(groupSize), but \(sc.dropLast(7)) has packed \(packed.shape) and scales \(scales.shape)")
            }
            return
        }
        throw QMCError.weights("rewriter: the job says \(bits)-bit, group \(groupSize), but the weights hold no quantized Linear")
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

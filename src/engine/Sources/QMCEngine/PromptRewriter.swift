import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import QuantumRewriting
import Tokenizers

/// The Enhance rewriter: Stylus 4B, the store's `stylus-4b` (the job's `bits` / `groupSize` say the width, nothing here assumes one), or a
/// developer's custom folder, run through mlx-swift-lm with thinking off. Adapted from Quantum Image Studio's `PromptRewriterSession`. Stylus
/// has its own prompt format and sampling (greedy); the generic prompts, sampling and rules (QMC 0.3's) serve a custom folder without a
/// `stylus.json` marker.
public final class PromptRewriter: @unchecked Sendable {
    /// QMC 0.3's sampling for the generic format (`enhance/catalogue.py`); Stylus is greedy.
    public static let maxNewTokens = 450
    public static let temperature: Float = 0.6
    public static let topP: Float = 0.9
    /// mlx-lm's `generate` prefills in chunks of 2048 tokens; mlx-swift-lm's default is 512. The rewriter's prompts are a few hundred
    /// tokens, so one chunk either way, but the setting keeps the arithmetic the reference's if a prompt ever grows past 512.
    public static let prefillStepSize = 2048

    /// Identity of what is loaded (the job's files and facts).
    public let key: String
    public let loadSeconds: Double
    /// The prompt format this rewriter serves, detected from the job's `model/stylus.json` marker at load time.
    public let format: PromptFormat
    private let container: ModelContainer
    private let view: ViewDirectory?

    private init(key: String, container: ModelContainer, loadSeconds: Double, format: PromptFormat, view: ViewDirectory?) {
        self.key = key; self.container = container; self.loadSeconds = loadSeconds; self.format = format; self.view = view
    }

    /// Removes the view directory of a store job (unload / engine exit). The model stays usable until released.
    public func close() { view?.remove() }

    /// The store model of the rewriter (`stylus-4b`: `model/…` weights, config and `stylus.json`, `tokenizer/…`).
    public static let modelId = RewriterModelIds.stylus
    /// The model ids a rewriter job accepts: Stylus and a developer's custom folder (Settings → "Use custom rewriter"). The id is not what
    /// picks the format: the files do (`stylus.json`).
    public static let acceptedModelIds = RewriterModelIds.accepted

    /// Maps a shared-logic refusal to the engine's `weights` error.
    private static func asWeightsError<T>(_ body: () throws -> T) throws -> T {
        do { return try body() } catch let error as RewriterError { throw QMCError.weights(error.message) }
    }

    /// What the files of a store job must hold.
    public static func validate(_ files: ModelFiles) throws {
        try asWeightsError { try RewriterFiles.validate(files.map) }
    }

    /// Store form. mlx-swift-lm's `loadContainer(from:)` only takes a folder and reads config, tokenizer and every `*.safetensors` from it, so
    /// the job's `model/*` and `tokenizer/*` files are linked, flattened, into one view directory (D9) that lives until `close()`.
    /// The job's `bits` / `groupSize` are checked against the headers of the shards (one quantized Linear) before anything loads.
    public static func load(files: ModelFiles, bits: Int, groupSize: Int, key: String, viewName: String, viewRoot: URL = ViewDirectory.defaultRoot) async throws -> PromptRewriter {
        try validate(files)
        let format: PromptFormat
        do { format = try PromptFormat.detect(markerURL: files.map[StylusMarker.logicalPath]) } catch {
            throw QMCError.weights("rewriter: \(error.localizedDescription)")
        }
        let weights = try asWeightsError { try RewriterFiles.weightFiles(files.map) }
        try verifyQuantizationHeaders(weights, bits: bits, groupSize: groupSize)
        let links = try withoutDraftHead(try viewLinks(files))
        let view = try ViewDirectory(key: viewName, links: links, root: viewRoot)
        do {
            let t0 = Date()
            let container = try await LLMModelFactory.shared.loadContainer(from: view.url, using: #huggingFaceTokenizerLoader())
            return PromptRewriter(key: key, container: container, loadSeconds: Date().timeIntervalSince(t0), format: format, view: view)
        } catch {
            view.remove()
            throw error
        }
    }

    /// What the view directory holds: `model/*` and `tokenizer/*` flattened into one folder, each name linked to the job's file.
    public static func viewLinks(_ files: ModelFiles) throws -> [String: URL] {
        try asWeightsError { try RewriterFiles.viewLinks(files.map) }
    }

    /// Draft-head shards (and the index that names them) are dropped; see `RewriterFiles.withoutDraftHead`. Headers only, no tensor is loaded.
    static func withoutDraftHead(_ links: [String: URL]) throws -> [String: URL] {
        try asWeightsError { try RewriterFiles.withoutDraftHead(links) { url in try SafetensorsHeader.read(url).entries.map(\.name) } }
    }

    /// One `.scales` tensor and its `.weight` sibling, read from the safetensors headers only (no tensor is loaded).
    public static func verifyQuantizationHeaders(_ files: [URL], bits: Int, groupSize: Int) throws {
        try asWeightsError {
            try RewriterFiles.verifyQuantization(files, bits: bits, groupSize: groupSize) { url in
                Dictionary(try SafetensorsHeader.read(url).entries.map { ($0.name, $0.shape) }) { first, _ in first }
            }
        }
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
            // The Gemma 4 chat template (Stylus's base) takes the system turn natively and thinks only when `enable_thinking` is true.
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

    /// The new-token budget of one attempt: the generic format's 450, Stylus's per target (HF-USAGE, `StylusPrompts.maxTokens`).
    public func maxTokens(_ ctx: EnhanceContext) -> Int {
        format == .stylus ? StylusPrompts.maxTokens(for: ctx) : PromptRewriter.maxNewTokens
    }

    /// The whole 0.3 procedure (up to three attempts, refusals named to the next one) for a description. Stylus is greedy whatever the
    /// caller asks: its evaluation is at temperature 0 (HF-USAGE), and a retry differs by its messages, not by a sampled seed.
    public func enhance(
        _ text: String, _ ctx: EnhanceContext, greedy: Bool = false, seed: UInt64 = 0,
        shouldCancel: @escaping @Sendable () -> Bool = { false }, onAttempt: ((Int) -> Void)? = nil, onToken: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> EnhanceResult {
        var attempt = 0
        let greedy = greedy || format == .stylus
        let budget = maxTokens(ctx)
        return try await EnhanceLoop.enhance(text, ctx, format: format) { messages in
            attempt += 1
            onAttempt?(attempt)
            let n = attempt
            return try await self.generate(messages, maxTokens: budget, greedy: greedy, seed: seed &+ UInt64(n - 1), shouldCancel: shouldCancel) { onToken?(n, $0) }.text
        }
    }

    /// Releases the weights (the caller drops its reference first).
    public static func releaseMemory() { MLX.Memory.clearCache() }
}

/// Whether the rewriter may stay resident beside a music model, on a Mac with `ramBytes` of memory. The app's own budget
/// (`ModelFootprints`) is "the model's peak plus 8 GB kept free fits the RAM"; the rewriter adds its own footprint to the largest
/// peak of any music model (MiniMax-Music3 q8 15.82 GB for a 161 s song; HeartMuLa 8 bit 13.86 GB; ACE-Step SFT 12.99 GB). Measured numbers are in
/// PROTOCOL.md "Residency".
public enum RewriterResidency {
    public static let headroomGB = 8.0
    /// The highest peak measured for any music model: MiniMax-Music3 q8, 15.82 GB for the longest song measured (a 161.76 s song; the 360 s
    /// maximum was never measured, so this stands in for it), `tools/bench/footprints-minimax.json` `longestSongMeasured.q8` line 79.
    /// Earlier: 14.0, from the 120 s runs.
    public static let largestMusicPeakGB = 15.82
    /// The rewriter's footprint while it works (weights mapped + KV cache + MLX scratch). Measured on Stylus 4B q8 (the local
    /// `Stylus-4B-q8` quant, same files as the store's `stylus-4b` q8; M3 Ultra, release engine, a fresh `qmc-engine --serve` per target, one
    /// greedy `enhance` each, load included): `done.peakFootprintGB` 8.70-9.10 across acestep / stableaudio3 / heartmula / minimax3,
    /// `done.peakMemoryGB` (MLX) 8.16-8.50. Rounded up from the largest footprint. See PROTOCOL.md "Residency".
    public static var rewriterPeakGB = 9.2

    public static func coResident(ramBytes: UInt64 = ProcessInfo.processInfo.physicalMemory, rewriterPeakGB: Double = RewriterResidency.rewriterPeakGB) -> Bool {
        let ram = Double(ramBytes) / 1_073_741_824
        return largestMusicPeakGB + rewriterPeakGB + headroomGB <= ram
    }
}

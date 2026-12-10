import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

/// The Enhance rewriter: Gemma 4 E4B (instruction tuned), the store's `gemma-4-e4b-it` at q8 (8 bits, group 64; the job's `bits` / `groupSize`
/// say so, nothing here assumes a width), run through mlx-swift-lm with thinking off. Adapted from Quantum Image Studio's `PromptRewriterSession`; the prompts, the sampling and the rules are QMC 0.3's.
public final class PromptRewriter: @unchecked Sendable {
    /// QMC 0.3's sampling (`enhance/catalogue.py`).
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

    /// The logical paths the Gemma model needs (`gemma-4-e4b-it`: `model/…` weights and config, `tokenizer/…`).
    public static let modelId = "gemma-4-e4b-it"
    /// The model id of a developer's custom rewriter folder (Settings → "Use custom rewriter"). The id is not what picks the format:
    /// the files do (`stylus.json`).
    public static let customModelId = "custom-rewriter"
    /// The model ids a rewriter job accepts.
    public static let acceptedModelIds = [modelId, customModelId]

    /// What the files of a store job must hold.
    public static func validate(_ files: ModelFiles) throws {
        for f in ["model/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"] { _ = try files.url(f) }
        _ = try files.requiredURLs(under: "model/", suffix: ".safetensors")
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
        let weights = try files.requiredURLs(under: "model/", suffix: ".safetensors")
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

    /// The checkpoint prefix of an MTP draft head (oMLX oQ `-mtp` builds: `language_model.mtp.*` in `model-mtp.safetensors`).
    static let draftHeadPrefix = "language_model.mtp."

    /// The rewriter decodes without speculation, and mlx-swift-lm's Gemma 4 refuses `mtp` keys, so draft-head shards are dropped. The
    /// safetensors index then names a missing file, so it goes too: the loader falls back to the `model*` shards. A shard mixing draft-head
    /// and backbone tensors is refused rather than half-loaded. Headers only, no tensor is loaded.
    static func withoutDraftHead(_ links: [String: URL]) throws -> [String: URL] {
        var kept = links
        var dropped = false
        for (name, url) in links where name.hasSuffix(".safetensors") {
            let names = try SafetensorsHeader.read(url).entries.map(\.name)
            let head = names.filter { $0.hasPrefix(draftHeadPrefix) }.count
            if head == 0 { continue }
            guard head == names.count else { throw QMCError.weights("rewriter: \(name) mixes MTP draft-head and backbone tensors") }
            kept[name] = nil
            dropped = true
        }
        if dropped { kept["model.safetensors.index.json"] = nil }
        return kept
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

    /// The new-token budget of one attempt: Gemma's 450, Stylus's per target (HF-USAGE, `StylusPrompts.maxTokens`).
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
/// peak of any music model (HeartMuLa 8 bit, 13.86 GB measured; MiniMax's child 13.58 GB; ACE-Step SFT 12.99 GB). Measured numbers are in
/// PROTOCOL.md "Residency".
public enum RewriterResidency {
    public static let headroomGB = 8.0
    public static let largestMusicPeakGB = 14.0
    /// The rewriter's footprint while it works (q8 weights 8.9 GB on disk, mapped, + KV cache + MLX scratch), measured on the store's
    /// `gemma-4-e4b-it` q8 (A3, M3 Ultra, one `enhance` through `qmc-engine --serve`, load included): `done.peakFootprintGB` 9.26,
    /// `done.peakMemoryGB` (MLX) 8.66. Rounded up. See PROTOCOL.md "Residency".
    public static var rewriterPeakGB = 9.3

    public static func coResident(ramBytes: UInt64 = ProcessInfo.processInfo.physicalMemory, rewriterPeakGB: Double = RewriterResidency.rewriterPeakGB) -> Bool {
        let ram = Double(ramBytes) / 1_073_741_824
        return largestMusicPeakGB + rewriterPeakGB + headroomGB <= ram
    }
}

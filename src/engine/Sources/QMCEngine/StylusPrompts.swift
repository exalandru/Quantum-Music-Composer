import Foundation

/// The prompt format a rewriter session serves. It is detected from the model's files (the `stylus.json` marker), never from
/// the job's model id: one job shape serves both rewriters (the store Gemma and a developer's custom folder).
public enum PromptFormat: Equatable, Sendable {
    /// The store Gemma rewriter: the per-family system prompts of `EnhanceRules` (today's path, byte-for-byte).
    case gemma
    /// Stylus (QuantumStylus/docs/HF-USAGE.md): the verbatim system prompt and a `Target:` user turn.
    case stylus

    /// The format the files at `markerURL` select: a `stylus.json` marker with the supported `promptFormat` is Stylus; no marker is
    /// Gemma; a marker with any other `promptFormat` is an error.
    public static func detect(markerURL: URL?) throws -> PromptFormat {
        guard let marker = try StylusMarker.load(from: markerURL) else { return .gemma }
        guard marker.promptFormat == StylusMarker.supportedPromptFormat else {
            throw StylusMarkerError.unknownPromptFormat(marker.promptFormat)
        }
        return .stylus
    }
}

/// The `stylus.json` marker a Stylus weights folder ships (`{"model": …, "version": …, "promptFormat": …}`).
public struct StylusMarker: Equatable, Sendable {
    /// The marker's file name inside the model folder; a job carries it as `model/stylus.json`.
    public static let fileName = "stylus.json"
    /// The logical path of the marker in a job's `files` map.
    public static let logicalPath = "model/" + fileName
    /// The only prompt format value this engine serves.
    public static let supportedPromptFormat = 1

    public let model: String
    public let version: String
    public let promptFormat: Int

    public init(model: String, version: String, promptFormat: Int) {
        self.model = model
        self.version = version
        self.promptFormat = promptFormat
    }

    /// Parses marker bytes; anything else is an error.
    public static func parse(data: Data) throws -> StylusMarker {
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let model = obj["model"] as? String, !model.isEmpty,
              let promptFormat = obj["promptFormat"] as? Int
        else {
            throw StylusMarkerError.invalid
        }
        let version = (obj["version"] as? String) ?? ""
        return StylusMarker(model: model, version: version, promptFormat: promptFormat)
    }

    /// Reads the marker at `url`; nil when there is no URL or the file is absent (the Gemma format).
    public static func load(from url: URL?) throws -> StylusMarker? {
        guard let url, FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try parse(data: Data(contentsOf: url))
    }
}

public enum StylusMarkerError: Error, LocalizedError, Equatable {
    case invalid
    case unknownPromptFormat(Int)

    public var errorDescription: String? {
        switch self {
        case .invalid:
            return "'stylus.json' is not a valid marker (expected {\"model\": …, \"version\": …, \"promptFormat\": …})"
        case .unknownPromptFormat(let value):
            return "'stylus.json' names promptFormat \(value); this engine serves promptFormat \(StylusMarker.supportedPromptFormat)"
        }
    }
}

/// Stylus's prompt format (QuantumStylus/docs/HF-USAGE.md): the verbatim system prompt, the `Target:` user turn, the token budgets.
/// Used by the Enhance loop when the rewriter's files carry the marker. Greedy decoding: Stylus is evaluated at temperature 0.
public enum StylusPrompts {
    /// The system prompt, verbatim: Stylus was trained on exactly this text.
    public static let systemPrompt = "You are Stylus, a prompt rewriter for generative models. The first line names the target model and its options; rewrite the request that follows into the prompt that model expects. Output only that prompt."

    /// The Stylus target of each music family (HF-USAGE.md, Music targets). Every family of `EnhanceRules.families` maps.
    public static let targets: [String: String] = [
        "acestep": "ace-step-1.5",
        "stableaudio3": "stable-audio-3",
        "heartmula": "heartmula",
        "minimax3": "minimax-music-3",
    ]

    /// The token budget of a Stylus reply (HF-USAGE: 1,400 for songs and music, 1,500 for MiniMax Music 3).
    public static func maxTokens(for ctx: EnhanceContext) -> Int {
        ctx.family == "minimax3" ? 1500 : 1400
    }

    /// The user turn: `Target: <target>, <sung|instrumental>`, one blank line, the idea.
    public static func userTurn(_ ctx: EnhanceContext, _ prompt: String) -> String {
        let target = targets[ctx.family]!
        let option = ctx.instrumental ? "instrumental" : "sung"
        return "Target: \(target), \(option)\n\n\(prompt.enhStrip)"
    }

    /// The messages of a Stylus rewrite: the system prompt and the `Target:` turn. A retry appends the failed reply and what was wrong
    /// with it, in the wording `EnhanceRules` uses for every format.
    public static func buildMessages(_ ctx: EnhanceContext, _ prompt: String, failed: String? = nil, broken: [String] = []) -> [EnhanceMessage] {
        EnhanceRules.appendRetry(
            [EnhanceMessage("system", systemPrompt), EnhanceMessage("user", userTurn(ctx, prompt))],
            failed: failed, broken: broken)
    }
}

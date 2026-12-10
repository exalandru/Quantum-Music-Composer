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

    // MARK: the MiniMax Music 3 caption shape

    /// The official MiniMax Music 3 caption (MiniMax's `music-caption-rewriter` references, the shape Stylus is trained on): exactly these
    /// non-empty lines, in this order, each starting with the label given. Sixteen lines for a sung piece and for an instrumental one.
    public static let miniMaxShape: [String] = [
        "Global Metadata",
        "Basic Attributes:",
        "Global Emotional Progression:",
        "Application Scenarios & Imagery:",
        "Sonics & Production Profile:",
        "Vocal Details",
        "Vocal Gender & Timbre:",
        "Vocal Style:",
        "Harmony/Backing Vocals:",
        "Vocal FX:",
        "Arrangement",
        "Instrument Lifecycle Description",
        "Primary:",
        "Secondary:",
        "Groove & Foundation Progression:",
        "Embellishments, Textures & Spatial FX:",
    ]

    /// The voice lines of the shape: `Vocal…` and `Harmony/…`. An instrumental piece says None on them.
    static func isVoiceLine(_ line: String) -> Bool { line.hasPrefix("Vocal") || line.hasPrefix("Harmony/") }

    /// The caption without its voice lines: the part an instrumental piece must not describe a voice in.
    public static func miniMaxBody(_ text: String) -> String {
        text.enhSplitlines.filter { !isVoiceLine($0.enhStrip) }.joined(separator: "\n")
    }

    /// What is wrong with a reply in the MiniMax Music 3 shape, in the loop's wording: the line count, each line's label in order, the value
    /// of every labelled field, and None on the voice lines of an instrumental piece.
    public static func miniMaxShapeBroken(_ text: String, instrumental: Bool) -> [String] {
        let lines = text.enhSplitlines.map { $0.enhStrip }.filter { !$0.isEmpty }
        if lines.count != miniMaxShape.count {
            return ["it has \(lines.count) lines, the MiniMax Music 3 shape has \(miniMaxShape.count): one line for each field, in order"]
        }
        var broken: [String] = []
        for (i, label) in miniMaxShape.enumerated() {
            let line = lines[i]
            guard line.hasPrefix(label) else {
                broken.append("line \(i + 1) must start with \(EnhanceRules.enhRepr(label)), it starts with \(EnhanceRules.enhRepr(String(line.prefix(30))))")
                continue
            }
            guard label.hasSuffix(":") else { continue }
            let value = String(line.dropFirst(label.count)).enhStrip
            let name = String(label.dropLast())
            if value.isEmpty {
                broken.append("the field \(EnhanceRules.enhRepr(name)) is missing or empty")
            } else if instrumental && isVoiceLine(label) && !value.hasPrefix("None") {
                broken.append("the piece is instrumental, so \(EnhanceRules.enhRepr(name)) must say None")
            }
        }
        return broken
    }
}

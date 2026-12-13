import Foundation

public enum Family: String, Codable, CaseIterable, Sendable {
    case acestep, stableaudio3, heartmula, minimax3
}

/// The optional controls of a request that a family may or may not understand. The UI greys the others
/// (keeping their values); `prompt` and the seed are understood by every family.
public enum ComposeField: String, Codable, CaseIterable, Sendable {
    case lyrics, instrumental, bpm, key, timeSignature, duration, language
}

public struct ParamControl: Equatable, Sendable {
    public enum Kind: String, Sendable { case int, float, bool }
    public var key: String
    public var label: String
    public var kind: Kind
    public var min: Double?
    public var max: Double?
    public var step: Double?
    public var help: String
}

public struct Variant: Equatable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var summary: String
    /// Defaults of the generation settings (0.3 ParamSpecs, `by_model` resolved).
    public var defaults: JSONObject
    public var controls: [ParamControl]
    /// Longest song the model makes, in seconds.
    public var maxDuration: Double
    /// Shortest song the model makes, in seconds (the engine's own floor).
    public var minDuration: Double = Catalogue.minDuration
    /// How slow the model is, when it is slow enough to say so in the picker ("slow (~6× real time)").
    public var speedNote: String? = nil
    /// Estimated memory while generating, GB, by converted precision (bits). Empty when no figure exists yet.
    public var memoryGB: [Int: Double] = [:]
    /// `memoryGB` was measured (`ModelFootprints`), not estimated: the sheet drops the "~".
    public var memoryMeasured: Bool = false
}

public struct FamilyInfo: Equatable, Sendable, Identifiable {
    public var family: Family
    public var id: String { family.rawValue }
    public var label: String
    public var fields: Set<ComposeField>
    public var promptLabel: String
    public var promptPlaceholder: String
    public var promptHelp: String
    /// What a family's licence asks the app to say next to the composer (MiniMax-Music3: its Acceptable Use Policy). The licence text itself
    /// is the store's: the Models sheet shows it, and the user accepts it before the first download.
    public var usageNote: String? = nil
    public var variants: [Variant]
    var defaultVariantID: String
    /// `true` when the family cannot sing (no lyrics, no instrumental switch): lyrics are kept but unused.
    public var instrumentalOnly: Bool { !fields.contains(.lyrics) }
    public var defaultVariant: Variant { variants.first { $0.id == defaultVariantID } ?? variants[0] }
    /// The description's limit in characters, per family (`Catalogue.promptLimits`; the engine's `PromptLimits` table has the same numbers).
    public var maxPrompt: Int { Catalogue.promptLimits[family]! }
}

public struct DraftRequest: Equatable, Sendable {
    public var family: Family
    public var variant: String?
    public var prompt: String
    public var lyrics: String
    public var instrumental: Bool
    public var bpm: Int?
    public var key: String
    public var timeSignature: Int?
    public var duration: Double?
    public var language: String
    public var params: JSONObject
    public var takes: Int
    public init(family: Family, variant: String?, prompt: String, lyrics: String = "", instrumental: Bool = false,
                bpm: Int? = nil, key: String = "", timeSignature: Int? = nil, duration: Double? = nil,
                language: String = "", params: JSONObject = [:], takes: Int = 1) {
        self.family = family; self.variant = variant; self.prompt = prompt; self.lyrics = lyrics
        self.instrumental = instrumental; self.bpm = bpm; self.key = key; self.timeSignature = timeSignature
        self.duration = duration; self.language = language; self.params = params; self.takes = takes
    }
}

/// One thing that stops Generate. `message` is what the UI says; `field` says where.
public struct Problem: Equatable, Sendable {
    public enum Code: String, Sendable {
        case unknownVariant, emptyPrompt, promptTooLong, lyricsTooLong, bpmOutOfRange, badKey,
             badTimeSignature, durationTooShort, durationTooLong, badTakes, unknownParam, paramOutOfRange,
             modelMissing, badSeed, queueRefused, notEnoughMemory
    }
    public var code: Code
    public var field: String
    public var message: String
    public init(code: Code, field: String, message: String) { self.code = code; self.field = field; self.message = message }
}

public enum Catalogue {
    /// The description limit of each family, in characters (the engine's `PromptLimits`, pinned by both test suites).
    public static let promptLimits: [Family: Int] = [.acestep: 900, .stableaudio3: 1250, .heartmula: 400, .minimax3: 4600]
    public static let maxLyrics = 4096
    public static let minDuration = 10.0
    public static let takesRange = 1...8
    public static let bpmRange = 30...300
    public static let timeSignatures = [2, 3, 4, 6]
    public static let roots = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

    private static let GB: Double = 1_000_000_000
    private static func bytes(_ gb: Double) -> Int64 { Int64(gb * GB) }

    // MARK: Controls

    private static func control(_ key: String, _ label: String, _ kind: ParamControl.Kind,
                                _ min: Double? = nil, _ max: Double? = nil, _ step: Double? = nil,
                                _ help: String = "") -> ParamControl {
        ParamControl(key: key, label: label, kind: kind, min: min, max: max, step: step, help: help)
    }

    private static let aceSteps = control("steps", "Diffusion steps", .int, 1, 100, 1,
                                          "Number of denoising steps. Turbo is distilled for 8.")
    private static let aceGuidance = control("guidance", "Guidance (CFG)", .float, 1, 15, 0.5,
                                             "How strictly the prompt is followed.")
    private static let aceShift = control("shift", "Timestep shift", .float, 1, 5, 0.1,
                                          "Timestep shift of the sampling schedule. 3 is ACE-Step's default.")
    private static let acePlanner = control("planner", "Plan with the language model", .bool, nil, nil, nil,
                                            "The planner drafts the song's structure and metadata before diffusion.")
    private static let acePlannerTemp = control("plannerTemperature", "Planner temperature", .float, 0, 2, 0.05,
                                                "Sampling temperature of the planner.")

    // MARK: Families

    public static let families: [FamilyInfo] = [
        FamilyInfo(
            family: .acestep, label: "ACE-Step 1.5 XL",
            fields: [.lyrics, .instrumental, .bpm, .key, .timeSignature, .duration, .language],
            promptLabel: "Style prompt",
            promptPlaceholder: "melancholic indie folk, fingerpicked guitar, warm female vocals, intimate",
            promptHelp: "Genre, instruments, mood and voice. Lyrics, tempo, key and language have their own fields.",
            variants: [
                Variant(id: "turbo", label: "XL Turbo", summary: "8 steps, no guidance: the fastest",
                        defaults: ["steps": .int(8), "shift": .double(3), "planner": .bool(true),
                                   "plannerTemperature": .double(0.85)],
                        controls: [aceSteps, aceShift, acePlanner, acePlannerTemp], maxDuration: 600,
                        memoryGB: [8: 11.99, 6: 11.98], memoryMeasured: true),
                Variant(id: "sft", label: "XL SFT", summary: "32 steps with guidance",
                        defaults: ["steps": .int(32), "guidance": .double(4), "shift": .double(3),
                                   "planner": .bool(true), "plannerTemperature": .double(0.85)],
                        controls: [aceSteps, aceGuidance, aceShift, acePlanner, acePlannerTemp], maxDuration: 600,
                        memoryGB: [8: 12.99, 6: 11.98], memoryMeasured: true),
            ], defaultVariantID: "sft"),
        FamilyInfo(
            family: .minimax3, label: "MiniMax-Music3",
            fields: [.lyrics, .instrumental, .bpm, .key, .duration],
            promptLabel: "Description",
            promptPlaceholder: "Global Metadata\nBasic Attributes: bpm is 100. key is D, and scale is minor. "
                + "Synthwave, instrumental.\nGlobal Emotional Progression: …\nArrangement\nPrimary: …",
            promptHelp: "A description of the song, 4600 characters at most. The trained format is a structured "
                + "caption; tempo and key come from their fields. Lyrics take section tags like [Verse].",
            usageNote: "MiniMax-Music3 is used under its Acceptable Use Policy: no infringing, harmful or deceptive content, no impersonation "
                + "of a person without their consent, no military use; say that music is machine-generated when you publish it.",
            variants: [
                Variant(id: "music-3", label: "Music 3", summary: "complete songs up to six minutes",
                        defaults: ["steps": .int(30), "lmCfg": .double(1.5), "ditCfg": .double(1.7),
                                   "topK": .int(50)],
                        controls: [control("steps", "Diffusion steps", .int, 4, 60, 1,
                                           "Diffusion steps per eight-second window."),
                                   control("lmCfg", "Planner guidance", .float, 1, 4, 0.1, ""),
                                   control("ditCfg", "Synthesis guidance", .float, 1, 4, 0.1, ""),
                                   control("topK", "Planner top-k", .int, 1, 200, 1, "")], maxDuration: 360,
                        speedNote: "slow (~4.5× real time)",
                        memoryGB: [8: 15.82, 6: 11.68, 4: 9.93], memoryMeasured: true),
            ], defaultVariantID: "music-3"),
        FamilyInfo(
            family: .stableaudio3, label: "Stable Audio 3",
            fields: [.bpm, .key, .duration],
            promptLabel: "Prompt",
            promptPlaceholder: "A nostalgic synthwave instrumental for a night drive: warm analog pads, a pulsing "
                + "bassline, gated-reverb drums and a soaring lead.",
            promptHelp: "Describe the track like a catalogue entry: genre, instruments, mood, energy. "
                + "Instrumental only. BPM and key are added to the prompt as text: hints, not controls.",
            variants: [
                Variant(id: "medium", label: "Medium", summary: "the largest, up to 6 minutes",
                        defaults: ["steps": .int(8)],
                        controls: [control("steps", "Diffusion steps", .int, 1, 100, 1,
                                           "Post-trained models are distilled for 8 steps.")], maxDuration: 380,
                        memoryGB: [8: 5.18, 6: 4.81], memoryMeasured: true),
            ], defaultVariantID: "medium"),
        FamilyInfo(
            family: .heartmula, label: "HeartMuLa",
            fields: [.lyrics, .instrumental, .duration],
            promptLabel: "Tags",
            promptPlaceholder: "synthwave, synthesizer, nostalgic, driving",
            promptHelp: "Comma-separated tags (genre, instruments, mood), not a description. HeartMuLa has no tempo, key or "
                + "language control, and it is trained on sung songs: instrumental is a request, not a guarantee.",
            variants: [
                Variant(id: "happy-new-year", label: "3B", summary: "the 3B song model (happy-new-year release)",
                        defaults: ["temperature": .double(1.0), "topK": .int(50), "cfgScale": .double(3.0)],
                        controls: [control("temperature", "Temperature", .float, 0.1, 2, 0.05, "Sampling temperature."),
                                   control("topK", "Top-k", .int, 1, 200, 1, "Tokens sampled from at each step."),
                                   control("cfgScale", "Guidance (CFG)", .float, 1, 10, 0.5,
                                           "Classifier-free guidance for the tags and lyrics. 1 turns it off.")], maxDuration: 360, minDuration: 1,
                        memoryGB: [8: 13.68, 6: 13.86], memoryMeasured: true),
            ], defaultVariantID: "happy-new-year"),
    ]

    public static func info(_ family: Family) -> FamilyInfo { families.first { $0.family == family }! }

    public static func variant(_ family: Family, _ id: String?) -> Variant? {
        id.flatMap { v in info(family).variants.first { $0.id == v } }
    }

    /// The store models a variant reads that are not in `installed` (store model ids).
    public static func missingModels(family: Family, variant: String?, installed: Set<String>) -> [String] {
        guard let v = Self.variant(family, variant) else { return [] }
        return StoreModels.ids(family: family, variant: v.id).filter { !installed.contains($0) }
    }

    // MARK: Validation

    private static let keyPattern = #"^(C|C#|D|Eb|E|F|F#|G|Ab|A|Bb|B) (major|minor)$"#

    /// What stops Generate, in the order the UI shows it. `installed` (component ids) adds a `modelMissing` problem
    /// when given (store model ids); fields the family does not understand are not checked (they are kept, greyed, and not sent).
    public static func validate(_ d: DraftRequest, installed: Set<String>? = nil) -> [Problem] {
        var out: [Problem] = []
        let info = info(d.family)
        func add(_ c: Problem.Code, _ f: String, _ m: String) { out.append(Problem(code: c, field: f, message: m)) }

        guard let variant = variant(d.family, d.variant ?? info.defaultVariant.id) else {
            add(.unknownVariant, "variant", "\(info.label) has no variant “\(d.variant ?? "")”.")
            return out
        }

        let prompt = d.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let lyrics = d.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let lyricsUsed = info.fields.contains(.lyrics) && !(info.fields.contains(.instrumental) && d.instrumental)
        // ACE-Step may be given lyrics alone.
        let promptOptional = d.family == .acestep && lyricsUsed && !lyrics.isEmpty
        if prompt.isEmpty && !promptOptional {
            add(.emptyPrompt, "prompt", d.family == .heartmula ? "Write some tags first" : "Write a description first")
        }
        if prompt.count > info.maxPrompt { add(.promptTooLong, "prompt", "The description is limited to \(info.maxPrompt) characters.") }
        if lyricsUsed && d.lyrics.count > maxLyrics {
            add(.lyricsTooLong, "lyrics", "Lyrics are limited to \(maxLyrics) characters.")
        }
        if info.fields.contains(.bpm), let b = d.bpm, !bpmRange.contains(b) {
            add(.bpmOutOfRange, "bpm", "Tempo is \(bpmRange.lowerBound)–\(bpmRange.upperBound) BPM.")
        }
        if info.fields.contains(.key), !d.key.isEmpty, d.key.range(of: keyPattern, options: .regularExpression) == nil {
            add(.badKey, "key", "Key looks like “D minor”.")
        }
        if info.fields.contains(.timeSignature), let t = d.timeSignature, !timeSignatures.contains(t) {
            add(.badTimeSignature, "timeSignature", "Time signature is 2, 3, 4 or 6.")
        }
        if info.fields.contains(.duration), let s = d.duration {
            if s < variant.minDuration { add(.durationTooShort, "duration", "At least \(Int(variant.minDuration)) second\(variant.minDuration == 1 ? "" : "s").") }
            if s > variant.maxDuration {
                add(.durationTooLong, "duration", "\(variant.label) makes up to \(clock(variant.maxDuration)).")
            }
        }
        if !takesRange.contains(d.takes) { add(.badTakes, "takes", "Takes: \(takesRange.lowerBound)–\(takesRange.upperBound).") }

        for (key, value) in d.params.sorted(by: { $0.key < $1.key }) {
            guard let c = variant.controls.first(where: { $0.key == key }) else {
                add(.unknownParam, key, "“\(key)” is not a setting of \(variant.label).")
                continue
            }
            if c.kind != .bool, let x = value.doubleValue {
                if let lo = c.min, x < lo { add(.paramOutOfRange, key, "\(c.label) is at least \(trim(lo)).") }
                else if let hi = c.max, x > hi { add(.paramOutOfRange, key, "\(c.label) is at most \(trim(hi)).") }
            }
        }

        if let installed {
            let missing = missingModels(family: d.family, variant: variant.id, installed: installed)
            if !missing.isEmpty {
                add(.modelMissing, "variant", "Download \(info.label) \(variant.label)…")
            }
        }
        return out
    }

    /// `m:ss`, as the Length field's "max m:ss".
    public static func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    private static func trim(_ x: Double) -> String { x == x.rounded() ? String(Int(x)) : String(x) }

    /// The generation-settings button's live label: "32 steps · guidance 4 · planner on · random seed".
    public static func settingsSummary(variant: Variant, params: JSONObject, randomSeed: Bool) -> String {
        var parts: [String] = []
        let p = variant.defaults.merging(params) { _, new in new }
        if let s = p["steps"]?.intValue { parts.append("\(s) steps") }
        for key in ["guidance", "cfgScale"] where variant.controls.contains(where: { $0.key == key }) {
            if let g = p[key]?.doubleValue { parts.append("guidance \(trim(g))") }
        }
        if let on = p["planner"]?.boolValue { parts.append("planner \(on ? "on" : "off")") }
        parts.append(randomSeed ? "random seed" : "fixed seed")
        return parts.joined(separator: " · ")
    }
}

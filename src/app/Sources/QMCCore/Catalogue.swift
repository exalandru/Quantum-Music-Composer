import Foundation

public enum Family: String, Codable, CaseIterable, Sendable {
    case acestep, stableaudio3, heartmula, minimax3, yue2
}

/// The optional controls of a request that a family may or may not understand. The UI greys the others
/// (keeping their values); `prompt` and the seed are understood by every family.
public enum ComposeField: String, Codable, CaseIterable, Sendable {
    case lyrics, instrumental, bpm, key, timeSignature, duration, language
}

/// A downloadable piece of a model. Shared pieces (the ACE-Step VAE, text encoder and planner) are listed once and
/// referenced by every variant that needs them.
public struct ModelComponent: Equatable, Sendable, Identifiable {
    public var id: String
    public var label: String
    /// Download size, from the 0.3 component tables (`git show c25d628:src/server/qmc/engines/`) or the research notes.
    public var downloadBytes: Int64
    /// The size is an estimate (no separate figure exists in the 0.3 tables).
    public var approximate: Bool
    /// What the part is, under its name in the install sheet ("diffusion model, 5.0B").
    public var caption: String = ""
    /// The part several precisions or variants of a family share: its own converted directory, kept while any model of the
    /// family needs it (ACE-Step / Stable Audio 3 `*-shared`, HeartMuLa's codec).
    public var isShared: Bool { id.hasSuffix("-shared") || id == "heartmula-codec" }
    /// What the installing step lists for a shared part ("text encoder · VAE · planner").
    public var sharedSummary: String { id == "heartmula-codec" ? "HeartCodec audio decoder" : "text encoder · VAE · planner" }
}

/// A model's licence: the name the install sheet shows and the page its "read" link opens.
public struct Licence: Equatable, Sendable {
    public var name: String
    public var url: String
}

/// A licence-gated repository: its weights are served only to an account that accepted the licence on the model page, so the
/// install sheet asks for a Hugging Face token and checks access (`HFAccess`) before anything is downloaded.
public struct Gate: Equatable, Sendable {
    /// Where the licence is accepted.
    public var modelPage: String
    /// The pinned repository and the weight file whose resolution answers for access (never the README: it answers 200
    /// before the licence is accepted).
    public var repo: SourceRepo
    public var probeFile: String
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
    public var components: [String]
    /// Longest song the model makes, in seconds.
    public var maxDuration: Double
    /// Shortest song the model makes, in seconds (the engine's own floor).
    public var minDuration: Double = Catalogue.minDuration
    /// `false` for a family whose engine is not written yet (the request is refused, the entry is shown).
    public var built: Bool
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
    /// Licence of the weights, verified against the model cards (checked against the model cards).
    public var licence: Licence
    /// Further licences that apply to the install (Stable Audio 3: the Gemma terms of its text encoder).
    public var extraLicences: [Licence] = []
    /// Set for a licence-gated family.
    public var gate: Gate? = nil
    /// Set for a family served by an interim runtime (MiniMax Music 3, plan D9): the install sheet says so instead of offering a precision.
    public var interimNote: String? = nil
    public var variants: [Variant]
    var defaultVariantID: String
    /// `true` when the family cannot sing (no lyrics, no instrumental switch): lyrics are kept but unused.
    public var instrumentalOnly: Bool { !fields.contains(.lyrics) }
    public var built: Bool { variants.contains { $0.built } }
    public var licences: [Licence] { [licence] + extraLicences }
    public var defaultVariant: Variant { variants.first { $0.id == defaultVariantID } ?? variants[0] }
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
        case unknownVariant, notBuilt, emptyPrompt, promptTooLong, lyricsTooLong, bpmOutOfRange, badKey,
             badTimeSignature, durationTooShort, durationTooLong, badTakes, unknownParam, paramOutOfRange,
             modelMissing, badSeed, queueRefused
    }
    public var code: Code
    public var field: String
    public var message: String
    public init(code: Code, field: String, message: String) { self.code = code; self.field = field; self.message = message }
}

public enum Catalogue {
    public static let maxPrompt = 1000
    public static let maxLyrics = 4096
    public static let minDuration = 10.0
    public static let takesRange = 1...8
    public static let bpmRange = 30...300
    public static let timeSignatures = [2, 3, 4, 6]
    public static let roots = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

    private static let GB: Double = 1_000_000_000
    private static func bytes(_ gb: Double) -> Int64 { Int64(gb * GB) }

    // MARK: Components

    public static let components: [ModelComponent] = [
        // ACE-Step: shared parts once (text encoder + VAE of the Ace-Step1.5 bundle, the 4B planner). Real sizes: the sum of
        // the files the installer downloads at the pinned revisions (`ModelSources`).
        .init(id: "acestep-shared", label: "ACE-Step parts shared by Turbo and SFT",
              downloadBytes: ModelSources.aceStepRoot.totalBytes + ModelSources.aceStepPlanner.totalBytes, approximate: false,
              caption: "planner 4.2B · text encoder 0.6B · VAE (kept as is)"),
        .init(id: "acestep-turbo", label: "ACE-Step XL Turbo", downloadBytes: ModelSources.aceStepTurbo.totalBytes,
              approximate: false, caption: "diffusion model, 5.0B"),
        .init(id: "acestep-sft", label: "ACE-Step XL SFT", downloadBytes: ModelSources.aceStepSFT.totalBytes,
              approximate: false, caption: "diffusion model, 5.0B"),
        // Stable Audio 3 Medium: the root files of the one repository (DiT + SAME decoder in `model.safetensors`) and the T5Gemma
        // encoder folder. Real sizes at the pinned revision (`ModelSources.stableAudio3Medium`).
        .init(id: "stableaudio3-medium", label: "Stable Audio 3 Medium",
              downloadBytes: ModelSources.stableAudio3Medium.topLevelFiles.reduce(0) { $0 + $1.bytes }, approximate: false,
              caption: "diffusion model 1.4B · SAME autoencoder"),
        .init(id: "stableaudio3-shared", label: "T5Gemma text encoder",
              downloadBytes: ModelSources.stableAudio3Medium.totalBytes - ModelSources.stableAudio3Medium.topLevelFiles.reduce(0) { $0 + $1.bytes },
              approximate: false, caption: "0.3B · kept with the SAME decoder"),
        // HeartMuLa 3B (happy-new-year): the three repositories the engine's `convert` reads, at the revisions P7a pinned
        // (`ModelSources.heartMuLa*`): the song model (4 fp32 shards) and its tokenizer repo, and HeartCodec (2 shards).
        .init(id: "heartmula-codec", label: "HeartCodec", downloadBytes: ModelSources.heartMuLaCodec.totalBytes, approximate: false,
              caption: "audio codec · decoder kept at full precision"),
        .init(id: "heartmula-3b-happy-new-year", label: "HeartMuLa 3B (happy-new-year)",
              downloadBytes: ModelSources.heartMuLaLM.totalBytes + ModelSources.heartMuLaGen.totalBytes, approximate: false,
              caption: "song model 3B · tokenizer"),
        // MiniMax Music 3 (interim runtime): the 0.3 Q8 GGUF set, two rows as the install sheet draws them (sheet F). Real sizes: the files of the
        // pinned revision (`ModelSources.miniMaxQ8`); nothing is converted, so what is kept is what is downloaded.
        .init(id: "minimax3-planner", label: "Planner 8B", downloadBytes: ModelSources.miniMaxQ8.files.first { $0.path == ModelSources.miniMaxPlannerFile }!.bytes,
              approximate: false, caption: "Q8 GGUF"),
        .init(id: "minimax3-synth", label: "Depth decoder, diffusion model, VAE",
              downloadBytes: ModelSources.miniMaxQ8.totalBytes - ModelSources.miniMaxQ8.files.first { $0.path == ModelSources.miniMaxPlannerFile }!.bytes,
              approximate: false, caption: "Q8 / F32 GGUF"),
        // Not built: size from research-music-models.md (7.3 GB bf16).
        .init(id: "yue2-3b", label: "YuE2-3B", downloadBytes: bytes(7.3), approximate: true, caption: "song model 3B"),
    ]

    public static func component(_ id: String) -> ModelComponent? { components.first { $0.id == id } }

    /// The component ids of a variant (what `InstalledModels.componentIDs` marks installed together).
    public static func components(ofVariant family: Family, _ variant: String) -> [String] { Self.variant(family, variant)?.components ?? [] }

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
            licence: Licence(name: "MIT", url: "https://github.com/ace-step/ACE-Step-1.5/blob/main/LICENSE"),
            variants: [
                Variant(id: "turbo", label: "XL Turbo", summary: "8 steps, no guidance: the fastest",
                        defaults: ["steps": .int(8), "shift": .double(3), "planner": .bool(true),
                                   "plannerTemperature": .double(0.85)],
                        controls: [aceSteps, aceShift, acePlanner, acePlannerTemp],
                        components: ["acestep-shared", "acestep-turbo"], maxDuration: 600, built: true,
                        memoryGB: [8: 11.99, 6: 11.98], memoryMeasured: true),
                Variant(id: "sft", label: "XL SFT", summary: "32 steps with guidance",
                        defaults: ["steps": .int(32), "guidance": .double(4), "shift": .double(3),
                                   "planner": .bool(true), "plannerTemperature": .double(0.85)],
                        controls: [aceSteps, aceGuidance, aceShift, acePlanner, acePlannerTemp],
                        components: ["acestep-shared", "acestep-sft"], maxDuration: 600, built: true,
                        memoryGB: [8: 12.99, 6: 11.98], memoryMeasured: true),
            ], defaultVariantID: "sft"),
        FamilyInfo(
            family: .minimax3, label: "MiniMax Music 3",
            fields: [.lyrics, .instrumental, .bpm, .key, .duration],
            promptLabel: "Description",
            promptPlaceholder: "Global Metadata\nBasic Attributes: bpm is 100. key is D, and scale is minor. "
                + "Synthwave, instrumental.\nGlobal Emotional Progression: …\nArrangement\nPrimary: …",
            promptHelp: "A description of the song, 1000 characters at most. The trained format is a structured "
                + "caption; tempo and key come from their fields. Lyrics take section tags like [Verse].",
            licence: Licence(name: "MiniMax-Music3 Community",
                             url: "https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE"),
            interimNote: "MiniMax Music 3 runs on its own bundled runtime until our engine supports it: the weights are used as published "
                + "(8 bits), no conversion. About 6× real time on this Mac: a 3-minute song takes ~18 minutes.",
            variants: [
                Variant(id: "music-3", label: "Music 3 (Q8)", summary: "complete songs up to six minutes",
                        defaults: ["steps": .int(30), "lmCfg": .double(1.5), "ditCfg": .double(1.7),
                                   "topK": .int(50)],
                        controls: [control("steps", "Diffusion steps", .int, 4, 60, 1,
                                           "Diffusion steps per eight-second window."),
                                   control("lmCfg", "Planner guidance", .float, 1, 4, 0.1, ""),
                                   control("ditCfg", "Synthesis guidance", .float, 1, 4, 0.1, ""),
                                   control("topK", "Planner top-k", .int, 1, 200, 1, "")],
                        components: ["minimax3-planner", "minimax3-synth"], maxDuration: 360, built: true,
                        speedNote: "slow (~6× real time)", memoryGB: [8: ModelFootprints.miniMaxPeakGB], memoryMeasured: true),
            ], defaultVariantID: "music-3"),
        FamilyInfo(
            family: .stableaudio3, label: "Stable Audio 3",
            fields: [.bpm, .key, .duration],
            promptLabel: "Prompt",
            promptPlaceholder: "A nostalgic synthwave instrumental for a night drive: warm analog pads, a pulsing "
                + "bassline, gated-reverb drums and a soaring lead.",
            promptHelp: "Describe the track like a catalogue entry: genre, instruments, mood, energy. "
                + "Instrumental only. BPM and key are added to the prompt as text: hints, not controls.",
            licence: Licence(name: "Stability AI Community",
                             url: "https://huggingface.co/stabilityai/stable-audio-3-medium/blob/main/LICENSE.md"),
            extraLicences: [Licence(name: "Gemma Terms of Use", url: "https://ai.google.dev/gemma/terms")],
            gate: Gate(modelPage: "https://huggingface.co/stabilityai/stable-audio-3-medium", repo: ModelSources.stableAudio3Medium,
                       probeFile: "model.safetensors"),
            variants: [
                Variant(id: "medium", label: "Medium", summary: "the largest, up to 6 minutes",
                        defaults: ["steps": .int(8)],
                        controls: [control("steps", "Diffusion steps", .int, 1, 100, 1,
                                           "Post-trained models are distilled for 8 steps.")],
                        components: ["stableaudio3-medium", "stableaudio3-shared"], maxDuration: 380, built: true,
                        memoryGB: [8: 5.18, 6: 4.81], memoryMeasured: true),
            ], defaultVariantID: "medium"),
        FamilyInfo(
            family: .heartmula, label: "HeartMuLa",
            fields: [.lyrics, .instrumental, .duration],
            promptLabel: "Tags",
            promptPlaceholder: "synthwave, synthesizer, nostalgic, driving",
            promptHelp: "Comma-separated tags (genre, instruments, mood), not a description. HeartMuLa has no tempo, key or "
                + "language control, and it is trained on sung songs: instrumental is a request, not a guarantee.",
            licence: Licence(name: "Apache-2.0", url: "https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year"),
            variants: [
                Variant(id: "happy-new-year", label: "3B", summary: "the 3B song model (happy-new-year release)",
                        defaults: ["temperature": .double(1.0), "topK": .int(50), "cfgScale": .double(3.0)],
                        controls: [control("temperature", "Temperature", .float, 0.1, 2, 0.05, "Sampling temperature."),
                                   control("topK", "Top-k", .int, 1, 200, 1, "Tokens sampled from at each step."),
                                   control("cfgScale", "Guidance (CFG)", .float, 1, 10, 0.5,
                                           "Classifier-free guidance for the tags and lyrics. 1 turns it off.")],
                        components: ["heartmula-codec", "heartmula-3b-happy-new-year"], maxDuration: 360, minDuration: 1, built: true,
                        memoryGB: [8: 13.68, 6: 13.86], memoryMeasured: true),
            ], defaultVariantID: "happy-new-year"),
        FamilyInfo(
            family: .yue2, label: "YuE2",
            fields: [.lyrics, .instrumental, .duration],
            promptLabel: "Genre tags",
            promptPlaceholder: "pop, female vocal, piano, uplifting",
            promptHelp: "Not built yet.",
            // The brief said Apache-2.0; the model card and its LICENSE say CC BY-NC 4.0 (non-commercial).
            licence: Licence(name: "CC BY-NC 4.0", url: "https://huggingface.co/m-a-p/YuE2-3B/blob/main/LICENSE"),
            variants: [
                Variant(id: "3b", label: "3B", summary: "lyrics to full song (not built yet)",
                        defaults: [:], controls: [], components: ["yue2-3b"], maxDuration: 300, built: false),
            ], defaultVariantID: "3b"),
    ]

    public static func info(_ family: Family) -> FamilyInfo { families.first { $0.family == family }! }

    public static func variant(_ family: Family, _ id: String?) -> Variant? {
        id.flatMap { v in info(family).variants.first { $0.id == v } }
    }

    /// Components of a variant that are not in `installed`, in install order.
    public static func missingComponents(family: Family, variant: String?, installed: Set<String>) -> [ModelComponent] {
        guard let v = Self.variant(family, variant) else { return [] }
        return v.components.filter { !installed.contains($0) }.compactMap(component)
    }

    // MARK: Validation

    private static let keyPattern = #"^(C|C#|D|Eb|E|F|F#|G|Ab|A|Bb|B) (major|minor)$"#

    /// What stops Generate, in the order the UI shows it. `installed` (component ids) adds a `modelMissing` problem
    /// when given; fields the family does not understand are not checked (they are kept, greyed, and not sent).
    public static func validate(_ d: DraftRequest, installed: Set<String>? = nil) -> [Problem] {
        var out: [Problem] = []
        let info = info(d.family)
        func add(_ c: Problem.Code, _ f: String, _ m: String) { out.append(Problem(code: c, field: f, message: m)) }

        guard let variant = variant(d.family, d.variant ?? info.defaultVariant.id) else {
            add(.unknownVariant, "variant", "\(info.label) has no variant “\(d.variant ?? "")”.")
            return out
        }
        if !variant.built { add(.notBuilt, "variant", "\(info.label) is not built yet.") }

        let prompt = d.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let lyrics = d.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let lyricsUsed = info.fields.contains(.lyrics) && !(info.fields.contains(.instrumental) && d.instrumental)
        // ACE-Step may be given lyrics alone.
        let promptOptional = d.family == .acestep && lyricsUsed && !lyrics.isEmpty
        if prompt.isEmpty && !promptOptional {
            add(.emptyPrompt, "prompt", d.family == .heartmula ? "Write some tags first" : "Write a description first")
        }
        if prompt.count > maxPrompt { add(.promptTooLong, "prompt", "The description is limited to \(maxPrompt) characters.") }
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
            let missing = missingComponents(family: d.family, variant: variant.id, installed: installed)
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

import Foundation
import QuantumRewriting

// The Enhance rules: what the rewriter is asked, and above all what it is refused. A line-for-line port of QMC 0.3's
// `git show c25d628:src/server/qmc/enhance/{profiles,prompt,__init__}.py` (the behaviour contract), pure functions over strings: no MLX, no weights.
// A rule that must hold is enforced here, not asked of the model: the system prompt asks for it, `check` makes it true.
// Python's `len`/slicing count code points, so every length and index below is in Unicode scalars, not Characters.

public struct EnhanceMessage: Equatable, Sendable {
    public var role: String
    public var content: String
    public init(_ role: String, _ content: String) { self.role = role; self.content = content }
}

/// What one music family wants its description to look like (0.3 `profiles.py`).
public struct EnhanceProfile: Sendable {
    public var format: String
    public var headings: [String] = []
    public var fields: [String] = []
    public var sectionFirst: [(String, String)] = []
    public var understandsNegation = false
    public var tags = false
    public var targetChars = 850
}

public struct EnhanceContext: Equatable, Sendable {
    /// The engine family: `acestep`, `stableaudio3`, `heartmula`, `minimax3`.
    public var family: String
    /// The song has no sung words (the toggle, or no lyrics on a family that sings).
    public var instrumental: Bool
    /// The family has a field for tempo / key, so the description must not state them.
    public var tempoField: Bool
    public var keyField: Bool
    public var language: String

    public init(family: String, instrumental: Bool, tempoField: Bool, keyField: Bool, language: String = "unknown") {
        self.family = family; self.instrumental = instrumental; self.tempoField = tempoField; self.keyField = keyField; self.language = language
    }

    public var profile: EnhanceProfile { EnhanceRules.profiles[family]! }

    /// 0.3 `context_for`: what the rewriter has to know about the song, from the family's own declaration of what it understands
    /// (its `fields`). Nil for a family without a profile.
    public static func forFamily(_ family: String, instrumental: Bool, hasLyrics: Bool, language: String) -> EnhanceContext? {
        guard let f = EnhanceRules.engineFields[family] else { return nil }
        let sings = f.contains("lyrics")
        return EnhanceContext(family: family, instrumental: instrumental || !sings || !hasLyrics,
                              tempoField: f.contains("bpm"), keyField: f.contains("key"), language: language)
    }
}

public struct EnhanceRejected: Error, Equatable, CustomStringConvertible {
    public let message: String
    public init(_ m: String) { message = m }
    public var description: String { message }
}

// MARK: - Python string helpers

extension String {
    var enhScalars: [Unicode.Scalar] { Array(unicodeScalars) }
    init(enhScalars: ArraySlice<Unicode.Scalar>) { var v = String.UnicodeScalarView(); v.append(contentsOf: enhScalars); self.init(v) }
    init(enhScalars: [Unicode.Scalar]) { self.init(enhScalars: enhScalars[...]) }
    /// `len(s)` of Python: code points.
    public var enhLength: Int { unicodeScalars.count }
    /// `str.strip()`.
    public var enhStrip: String { trimmingCharacters(in: .whitespacesAndNewlines) }
    /// `str.rstrip()`.
    var enhRstrip: String {
        var s = enhScalars[...]
        while let l = s.last, CharacterSet.whitespacesAndNewlines.contains(l) { s = s.dropLast() }
        return String(enhScalars: s)
    }
    /// `str.splitlines()`: splits on \n \r \r\n \v \f \x1c-\x1e \x85 \u2028 \u2029.
    var enhSplitlines: [String] {
        var out: [String] = []
        var cur = String.UnicodeScalarView()
        let breaks: Set<UInt32> = [0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029]
        var prevCR = false
        for u in unicodeScalars {
            if breaks.contains(u.value) {
                if u.value == 0x0A && prevCR { prevCR = false; continue }
                out.append(String(cur)); cur = String.UnicodeScalarView()
                prevCR = u.value == 0x0D
            } else {
                cur.append(u); prevCR = false
            }
        }
        if !cur.isEmpty { out.append(String(cur)) }
        return out
    }
    /// `str.split()` with no argument.
    var enhWords: [String] { components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty } }
}

private struct Rx {
    let re: NSRegularExpression
    init(_ pattern: String, _ options: NSRegularExpression.Options = []) {
        re = try! NSRegularExpression(pattern: pattern, options: options)
    }
    private func range(_ s: String) -> NSRange { NSRange(location: 0, length: (s as NSString).length) }
    func firstMatch(_ s: String) -> NSTextCheckingResult? { re.firstMatch(in: s, options: [], range: range(s)) }
    func search(_ s: String) -> String? { firstMatch(s).map { (s as NSString).substring(with: $0.range) } }
    func test(_ s: String) -> Bool { firstMatch(s) != nil }
    func group(_ s: String, _ i: Int) -> String? {
        guard let m = firstMatch(s), m.range(at: i).location != NSNotFound else { return nil }
        return (s as NSString).substring(with: m.range(at: i))
    }
    func findall(_ s: String) -> [String] { re.matches(in: s, options: [], range: range(s)).map { (s as NSString).substring(with: $0.range) } }
    func sub(_ s: String, _ with: String, count: Int = 0) -> String {
        let ns = s as NSString
        var out = "", last = 0, n = 0
        for m in re.matches(in: s, options: [], range: range(s)) {
            if count > 0 && n >= count { break }
            out += ns.substring(with: NSRange(location: last, length: m.range.location - last)) + with
            last = m.range.location + m.range.length; n += 1
        }
        return out + ns.substring(from: last)
    }
}

// MARK: - The rules

public enum EnhanceRules {
    public static let attempts = 3
    /// Below this share of the idea's words left in the description, it was rewritten into something else.
    public static let keep = 0.6

    /// The `fields` of the 0.3 engines (`engines/*.py`): what each family understands.
    static let engineFields: [String: Set<String>] = [
        "acestep": ["lyrics", "instrumental", "bpm", "key", "duration", "language"],
        "stableaudio3": ["bpm", "key", "duration"],
        "heartmula": ["lyrics", "instrumental", "duration"],
        "minimax3": ["lyrics", "instrumental", "bpm", "key", "duration"],
    ]
    public static var families: [String] { ["acestep", "stableaudio3", "heartmula", "minimax3"] }

    // MARK: profiles

    public static let profiles: [String: EnhanceProfile] = [
        "minimax3": EnhanceProfile(
            format: "The model is MiniMax Music 3, trained on structured captions. Write one in exactly this shape, every "
                + "heading on its own line, each field ONE dense sentence of at most 18 words, written on the same line "
                + "after its label and a colon, and nothing before or after it:\n"
                + "Global Metadata\n"
                + "Basic Attributes: <genre and sub-genre, the sound in one phrase>.\n"
                + "Global Emotional Progression: <how mood and energy move from the opening to the end>.\n"
                + "Sonics & Production Profile: <mix, space, texture, dynamics>.\n"
                + "Vocal Details\n"
                + "Vocal Gender & Timbre: <the singer, or the word None for an instrumental piece>.\n"
                + "Arrangement\n"
                + "Instrument Lifecycle: <the lead, then the supporting instruments, and where each one enters>.\n"
                + "Groove & Foundation Progression: <drums, bass and rhythm: how they start, build, drop and return>.\n"
                + "Replace every <...> with real content, and never print the angle brackets. A caption this short must be "
                + "dense: name instruments and techniques, not feelings alone.",
            headings: ["Global Metadata", "Vocal Details", "Arrangement"],
            fields: [
                "Basic Attributes", "Global Emotional Progression", "Sonics & Production Profile",
                "Vocal Gender & Timbre", "Instrument Lifecycle", "Groove & Foundation Progression",
            ],
            sectionFirst: [
                ("Global Metadata", "Basic Attributes"), ("Vocal Details", "Vocal Gender & Timbre"),
                ("Arrangement", "Instrument Lifecycle"),
            ],
            understandsNegation: true, tags: false, targetChars: 750),
        "acestep": EnhanceProfile(
            format: "The model is ACE-Step, conditioned on a caption. Write one dense paragraph, no headings: genre and "
                + "sub-genre, mood, the lead and supporting instruments, the production and texture, the era. Commas and "
                + "short phrases, like a producer's brief, about 50 to 90 words."),
        "stableaudio3": EnhanceProfile(
            format: "The model is Stable Audio 3, trained on the metadata of stock-music libraries. Write it the way such a "
                + "library describes a track: genre, mood, the instruments and what each does, the space and production, "
                + "the energy and how it develops. Two or three rich sentences, about 50 to 80 words."),
        "heartmula": EnhanceProfile(
            format: "The model is HeartMuLa, conditioned on tags. Write only a list of 6 to 12 short lowercase tags "
                + "separated by commas, each one to three words: genre, mood, instruments, timbre, scene. No sentences, "
                + "no full stops, no line breaks.",
            tags: true),
    ]

    // MARK: input

    static let common = "You write the text description that a music-generation model is conditioned on. The user gives a rough idea; "
        + "you return the improved description and nothing else: no preface, no quotation marks, no markdown, no "
        + "explanation, no notes.\n"
        + "Keep every musical fact the user stated (genre, instruments, mood, era, scene) and never contradict it. Fill "
        + "what the idea leaves open with specific choices that suit it: genre and era, which instruments lead and which "
        + "support, how the energy and the arrangement unfold, how it is produced. Prefer concrete musical terms to "
        + "adjectives, and never say the same thing twice. When the idea names a genre, stay inside that genre's own "
        + "conventions (the era, instruments and production it is known for): do not invent another era or blend in "
        + "another style.\n"
        + "Write in English, whatever the language of the idea.\n"
        + "Never write lyrics, a list of song sections, or section tags in square brackets, and never give durations, bar "
        + "counts or timestamps: the song's structure is decided elsewhere. Order things with words (first, then, later, in "
        + "the end), never with times."
    static let noTempo = "Never mention tempo, BPM or speed in numbers: it is set separately."
    static let noKey = "Never mention a key, a scale, or major or minor: it is set separately."
    static let noVoice = "The piece has no singer: write nothing about vocals, voices, singing, lyrics or choirs. Say what the music has, "
        + "never what it lacks: no 'no X' and no 'without X'."
    static let voice = "The piece is sung: describe the voice (gender, timbre, delivery) where the format has room for it."
    static let noNegation = "Say what the music has, never what it lacks: no 'no X' and no 'without X'."

    public static func systemPrompt(_ ctx: EnhanceContext) -> String {
        var parts = [common]
        if ctx.tempoField { parts.append(noTempo) }
        if ctx.keyField { parts.append(noKey) }
        let profile = ctx.profile
        if ctx.instrumental {
            parts.append(profile.understandsNegation
                ? "The piece is strictly instrumental: its vocal field says None and no voice is described." : noVoice)
        } else {
            parts.append(voice)
            if !profile.understandsNegation { parts.append(noNegation) }
        }
        parts.append(profile.format)
        parts.append("Stay under \(profile.targetChars) characters in total.")
        return parts.joined(separator: "\n")
    }

    /// Zero-shot: the system prompt and the idea. A retry adds the failed reply and what was wrong with it.
    public static func buildMessages(_ ctx: EnhanceContext, _ prompt: String, failed: String? = nil, broken: [String] = []) -> [EnhanceMessage] {
        appendRetry([EnhanceMessage("system", systemPrompt(ctx)), EnhanceMessage("user", prompt.enhStrip)], failed: failed, broken: broken)
    }

    /// The retry of every format: the failed reply, then the broken rules named to the model.
    static func appendRetry(_ messages: [EnhanceMessage], failed: String?, broken: [String]) -> [EnhanceMessage] {
        guard let failed else { return messages }
        var m = messages
        m.append(EnhanceMessage("assistant", failed))
        m.append(EnhanceMessage("user", "That reply breaks these rules: " + broken.joined(separator: "; ")
            + ". Write the description again, fixing them, and return only the description."))
        return m
    }

    // MARK: output

    private static let rxLabel = Rx("^\\s*(?:here(?:'s| is)[^:\\n]*|enhanced (?:prompt|description)|description|prompt|caption)\\s*:\\s*", [.caseInsensitive])

    /// The reply as the description it is: a single surrounding code fence and a label in front are not part of it; a reasoning tag or a
    /// code fence left in the reply (`OutputSanitiser.leak`) refuses it.
    public static func clean(_ raw: String) throws -> String {
        var text = OutputSanitiser.stripSingleCodeFence(raw)
        if let leak = OutputSanitiser.leak(in: text) { throw EnhanceRejected(leak) }
        text = rxLabel.sub(text, "", count: 1).enhStrip
        let s = text.enhScalars
        if s.count >= 2, s.first == s.last, s[0] == "\"" || s[0] == "'" { text = String(enhScalars: s[1 ..< s.count - 1]).enhStrip }
        return text.enhSplitlines.filter { !$0.enhStrip.isEmpty }.map { $0.enhRstrip }.joined(separator: "\n")
    }

    /// Put a structured caption back in the shape the model was asked for, where the fix is not a guess (0.3 `repair`).
    public static func repair(_ text: String, _ profile: EnhanceProfile) -> String {
        if profile.fields.isEmpty { return text }
        func esc(_ s: String) -> String { NSRegularExpression.escapedPattern(for: s) }
        let fields = profile.fields.map(esc).joined(separator: "|")
        let anything = (profile.fields + profile.headings).map(esc).joined(separator: "|")
        let headings = profile.headings.map(esc).joined(separator: "|")
        let first = Dictionary(uniqueKeysWithValues: profile.sectionFirst)
        let reAnything = Rx("\\A(?:\(anything))\\b")
        let reAlone = Rx("\\A(\(fields))\\s*:?\\z")
        let reInline = Rx("\\A(\(headings))\\s*:\\s*(\\S.*)\\z")
        let lines = text.enhSplitlines
        var out: [String] = []
        var i = 0
        while i < lines.count {
            let line = lines[i].enhStrip
            let following = i + 1 < lines.count ? lines[i + 1].enhStrip : ""
            let content = !following.isEmpty && !reAnything.test(following)
            let alone = reAlone.group(line, 1)
            let inlineH = reInline.group(line, 1), inlineC = reInline.group(line, 2)
            var stripped = line
            while stripped.hasSuffix(":") { stripped.removeLast() }
            stripped = stripped.enhStrip
            let heading: String? = profile.headings.contains(stripped) ? stripped : nil
            if let alone, content {
                out.append("\(alone): \(following)"); i += 2
            } else if let h = inlineH, let c = inlineC, let f = first[h] {
                out += [h, "\(f): \(c)"]; i += 1
            } else if let heading, content, let f = first[heading] {
                out += [heading, "\(f): \(following)"]; i += 2
            } else {
                out.append(heading ?? lines[i].enhRstrip); i += 1
            }
        }
        return out.joined(separator: "\n")
    }

    /// Cut an over-long reply back to its last complete line or sentence under `limit`.
    public static func trim(_ text: String, _ limit: Int) -> String {
        let s = text.enhScalars
        if s.count <= limit { return text }
        let cut = Array(s[0 ..< limit])
        for mark in ["\n", ". ", "! ", "? "] {
            let m = mark.enhScalars
            var at = -1
            if cut.count >= m.count {
                var j = cut.count - m.count
                while j >= 0 { if Array(cut[j ..< j + m.count]) == m { at = j; break }; j -= 1 }
            }
            if at > limit / 2 { return String(enhScalars: cut[0 ..< at + (mark == "\n" ? 0 : 1)]).enhRstrip }
        }
        var body = cut
        if let sp = body.lastIndex(of: " ") { body = Array(body[0 ..< sp]) }
        var str = String(enhScalars: body)
        while let l = str.unicodeScalars.last, " ,;:".unicodeScalars.contains(l) { str.unicodeScalars.removeLast() }
        return str
    }

    private static let rxTempo = Rx("\\b\\d{2,3}(?:\\s?[-–]\\s?\\d{2,3})?\\s*(?:bpm|beats per minute)\\b|\\bbpm\\b|\\btempo (?:of|is|at)\\s*\\d", [.caseInsensitive])
    private static let rxKey = Rx("\\b(?-i:[A-G])(?:#|b|♯|♭|[ -]?sharp|[ -]?flat)?[ -]+(?:major|minor)\\b|\\bkey (?:of|is)\\b|\\bin the key\\b|\\b(?:major|minor)[ -]key\\b|\\bscale is\\b", [.caseInsensitive])
    private static let rxVoice = Rx("\\b(?:vocals?|vocalists?|singers?|singing|sung|sings|lyrics?|choirs?|choral|rapper|rapping|a cappella|voices?|spoken|spoken-word)\\b", [.caseInsensitive])
    private static let rxTiming = Rx("\\b\\d+(?:\\.\\d+)?\\s*(?:seconds?|secs?|minutes?|mins?|bars?|measures?)\\b|\\b\\d{1,2}:\\d{2}\\b", [.caseInsensitive])
    private static let rxTag = Rx("\\[[^\\]\\n]{1,40}\\]")
    private static let rxPlaceholder = Rx("<[^>\\n]{1,80}>")
    private static let rxMarkup = Rx("\\*\\*|`|^\\s*#{1,6}\\s|^\\s*(?:[-*•]|\\d+[.)])\\s", [.anchorsMatchLines])
    private static let rxChatty = Rx("^\\s*(?:sure|certainly|of course|okay|ok|here(?:'s| is| are)|i(?:'m| am| can|'ll| will)|as an? |sorry|unfortunately)\\b|\\blet me know\\b|\\bI hope\\b", [.caseInsensitive])
    private static let rxNegation = Rx("\\b(?:no|without|never|none|lacking|absence of)\\b", [.caseInsensitive])
    private static let rxWord = Rx("[a-z]{4,}")
    private static let rxForeignWord = Rx("[a-zà-ÿ]+")
    private static let rxSinger = Rx("\\b(?:female|male|woman|women|man|men|girl|boy|voice|voices|vocal|vocals|singer|sung|choir)\\b")
    private static let stop: Set<String> = Set(("that this with from have been were will would could should about into over under some very more most "
        + "like make made song music track piece sound sounds want need please give using used feel feeling "
        + "style type kind sort something anything also just than then them they their there what when where which "
        + "while your yours").split(separator: " ").map(String.init))
    private static let foreign: Set<String> = Set(("pour avec une des les sur dans sans musique para con una los las und mit der die das ein eine per che uma "
        + "dei delle con della nel voor het een van met").split(separator: " ").map(String.init))

    private static func stem(_ w: String) -> String { String(enhScalars: w.enhScalars.prefix(5)) }

    /// The idea's content words that the description lost, when it lost too many to be the same idea.
    public static func dropped(_ source: String, _ text: String, sings: Bool = true) -> [String] {
        var lowered = source.lowercased()
        if !source.unicodeScalars.allSatisfy({ $0.isASCII }) || !foreign.isDisjoint(with: Set(rxForeignWord.findall(lowered))) { return [] }
        if !sings { lowered = rxSinger.sub(lowered, " ") }
        let words = Set(rxWord.findall(lowered).filter { !stop.contains($0) }).sorted()
        if words.count < 3 { return [] }
        let have = Set(rxWord.findall(text.lowercased()).map(stem))
        let lost = words.filter { !have.contains(stem($0)) }
        return Double(words.count - lost.count) < keep * Double(words.count) ? lost : []
    }

    /// Everything wrong with `text` as the description of `source`, or an empty list. `format` is the prompt format the reply was asked
    /// in: the Stylus minimax3 caption has its own shape (`StylusPrompts.miniMaxShapeBroken`), the rest keep the family's rules.
    public static func check(_ text: String, _ source: String, _ ctx: EnhanceContext, format: PromptFormat = .generic) -> [String] {
        let profile = ctx.profile
        let limit = PromptLimits.limit(ctx.family)
        let shaped = format == .stylus && ctx.family == "minimax3"
        var broken: [String] = []
        if text.enhStrip.isEmpty { return ["it is empty"] }
        if text.enhLength > limit { broken.append("it is \(text.enhLength) characters, over the \(limit) limit") }
        if rxChatty.test(text) { broken.append("it talks to the user instead of being the description") }
        if rxMarkup.test(text) { broken.append("it uses markdown (bold, bullets, numbering, headers or backticks)") }
        if rxPlaceholder.test(text) { broken.append("it still contains a <placeholder> from the format") }
        if rxTag.test(text) { broken.append("it contains a [section tag]; sections are not part of the description") }
        if let f = rxTiming.search(text) {
            broken.append("it gives a duration, a bar count or a timestamp (\(enhRepr(f))): say first, then, later, finally")
        }
        if ctx.tempoField, let f = rxTempo.search(text) { broken.append("it states the tempo or BPM (\(enhRepr(f))), which is set separately") }
        if ctx.keyField, let f = rxKey.search(text) { broken.append("it states a key or scale (\(enhRepr(f))), which is set separately") }
        if shaped {
            broken += StylusPrompts.miniMaxShapeBroken(text, instrumental: ctx.instrumental)
            if ctx.instrumental, let f = rxVoice.search(StylusPrompts.miniMaxBody(text)) {
                broken.append("it mentions vocals (\(enhRepr(f))), but the piece is instrumental")
            }
        } else {
            if ctx.instrumental && !profile.understandsNegation, let f = rxVoice.search(text) {
                broken.append("it mentions vocals (\(enhRepr(f))), but the piece is instrumental")
            }
            if !profile.understandsNegation, let f = rxNegation.search(text) { broken.append("it says what the music lacks (\(enhRepr(f))); say what it has") }
            let missing = profile.headings.filter { h in
                !Rx("^\\s*\(NSRegularExpression.escapedPattern(for: h))\\s*:?\\s*$", [.anchorsMatchLines]).test(text)
            }
            if !missing.isEmpty { broken.append("it lacks the heading " + missing.map(enhRepr).joined(separator: ", ")) }
            if profile.tags {
                let tags = text.components(separatedBy: ",").map { $0.enhStrip }
                if text.contains("\n") || text.contains(".") || !(3 ... 16).contains(tags.count) || tags.contains(where: { $0.isEmpty || $0.enhWords.count > 4 }) {
                    broken.append("it is not a plain comma-separated list of short tags")
                }
            }
            for label in profile.fields {
                if !Rx("^\\s*\(NSRegularExpression.escapedPattern(for: label))\\s*:\\s*\\S", [.anchorsMatchLines]).test(text) {
                    broken.append("the field \(enhRepr(label)) is missing or empty")
                }
            }
            if ctx.instrumental && profile.understandsNegation && !profile.fields.isEmpty
                && !Rx("^\\s*Vocal Gender & Timbre\\s*:\\s*None\\b", [.anchorsMatchLines]).test(text) {
                broken.append("the piece is instrumental, so 'Vocal Gender & Timbre' must say None")
            }
        }
        let lost = dropped(source, text, sings: !ctx.instrumental || profile.understandsNegation)
        if !lost.isEmpty { broken.append("it dropped what the user asked for (" + lost.prefix(6).joined(separator: ", ") + ")") }
        return broken
    }

    /// Python's `repr` of a str that holds no backslash or quote of both kinds (what the 0.3 messages show with `!r`).
    static func enhRepr(_ s: String) -> String {
        if s.contains("'") && !s.contains("\"") { return "\"\(s)\"" }
        return "'" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "'", with: "\\'")
            .replacingOccurrences(of: "\n", with: "\\n") + "'"
    }
}

// MARK: - The loop (0.3 `PromptEnhancer.enhance`)

public struct EnhanceResult: Equatable, Sendable {
    public var prompt: String
    /// False when the description was left as it was, and why (`note`).
    public var changed: Bool
    public var note: String
    public var attempts: Int
    public init(prompt: String, changed: Bool, note: String = "", attempts: Int = 0) {
        self.prompt = prompt; self.changed = changed; self.note = note; self.attempts = attempts
    }
}

public struct EnhanceFailed: Error, Equatable, CustomStringConvertible {
    public let message: String
    /// The last reply that was refused, for the log.
    public let reply: String
    public var description: String { message }
}

public enum EnhanceLoop {
    /// `run` takes the messages and returns the model's raw reply. Up to `attempts` tries; a refusal names the broken rules to the next one.
    /// `format` picks the first attempt's messages (generic: the family's system prompt; Stylus: its verbatim system prompt and `Target:` turn).
    public static func enhance(_ rawText: String, _ ctx: EnhanceContext, format: PromptFormat = .generic,
                               run: ([EnhanceMessage]) async throws -> String) async throws -> EnhanceResult {
        let text = rawText.enhStrip
        let limit = PromptLimits.limit(ctx.family)
        if text.enhLength >= PromptLimits.full(ctx.family) {
            return EnhanceResult(prompt: text, changed: false, note: "The description is already as full as the limit allows.")
        }
        var failed: String?
        var broken: [String] = []
        for attempt in 0 ..< EnhanceRules.attempts {
            let messages = format == .stylus
                ? StylusPrompts.buildMessages(ctx, text, failed: failed, broken: broken)
                : EnhanceRules.buildMessages(ctx, text, failed: failed, broken: broken)
            var reply: String
            do {
                let raw = try await run(messages)
                // Layer 2 of the minors-safety policy: Stylus's own refusal is the answer, not a description to repair or retry.
                if format == .stylus && StylusFormat.isRefusal(raw) { throw EnhanceFailed(message: StylusFormat.refusalNote, reply: raw) }
                let cleaned = try EnhanceRules.clean(raw)
                // Stylus writes its own shape: the family's repair (which rebuilds the generic layout) does not apply to it.
                reply = format == .stylus ? cleaned : EnhanceRules.repair(cleaned, ctx.profile)
            } catch let e as EnhanceRejected {
                failed = ""; broken = [e.message]
                continue
            }
            broken = EnhanceRules.check(reply, text, ctx, format: format)
            if broken.isEmpty { return EnhanceResult(prompt: reply, changed: reply != text, attempts: attempt + 1) }
            failed = reply
            // Cut back only when that is the sole fault and what is left is whole.
            if attempt == EnhanceRules.attempts - 1 && broken.allSatisfy({ $0.hasPrefix("it is ") && $0.contains("limit") }) {
                let cut = EnhanceRules.trim(reply, limit)
                if EnhanceRules.check(cut, text, ctx, format: format).isEmpty { return EnhanceResult(prompt: cut, changed: cut != text, attempts: attempt + 1) }
            }
        }
        throw EnhanceFailed(message: "The enhancer could not write a valid description this time: " + broken.joined(separator: "; ") + ".", reply: failed ?? "")
    }
}

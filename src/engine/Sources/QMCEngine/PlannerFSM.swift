import Foundation
import Tokenizers

// Constrained decoding of the planner's chain of thought: a port of `MetadataConstrainedLogitsProcessor`
// (acestep/constrained_logits_processor.py at the pinned commit). One state per CoT field, prefix trees over *token id
// sequences* for the numeric fields / keyscale / language, a character trie for genres, forced injection of the values the
// user fixed, and the phase-2 rule (audio codes only, EOS exactly at 5 x duration codes).
//
// The processor is data-dependent in two places only (greedy language choice, and the top-1 token after a caption newline).
// Those read the scores through a `ScoreOracle`, so the allowed sets can be checked against the Python processor without the
// model: tests feed the recorded decisions.

// MARK: - Public types

public enum FSMState: String {
    case thinkTag = "THINK_TAG", newlineAfterThink = "NEWLINE_AFTER_THINK", bpmName = "BPM_NAME", bpmValue = "BPM_VALUE"
    case captionName = "CAPTION_NAME", captionValue = "CAPTION_VALUE", durationName = "DURATION_NAME", durationValue = "DURATION_VALUE"
    case genresName = "GENRES_NAME", genresValue = "GENRES_VALUE", keyscaleName = "KEYSCALE_NAME", keyscaleValue = "KEYSCALE_VALUE"
    case languageName = "LANGUAGE_NAME", languageValue = "LANGUAGE_VALUE", timesigName = "TIMESIG_NAME", timesigValue = "TIMESIG_VALUE"
    case thinkEndTag = "THINK_END_TAG", codesGeneration = "CODES_GENERATION", completed = "COMPLETED"
}

public enum TokenConstraint: Equatable {
    /// Only these tokens may be sampled (an empty list blocks everything, as the Python whitelist does).
    case whitelist([Int])
    /// Scores unchanged.
    case free
    /// Caption text: audio-code tokens and the backtick are blocked.
    case captionMask
}

/// The result of one FSM step. `zeroScores`: the reference zeroes the scores after a state transition inside the call
/// (`scores.zero_()` before it recurses), so the constraint then applies to a flat score vector.
public struct FSMDecision: Equatable {
    public var constraint: TokenConstraint
    public var zeroScores: Bool
}

/// Access to the raw scores for the two data-dependent decisions.
public protocol ScoreOracle {
    /// `torch.argmax(scores[0])`.
    func top1() -> Int
    /// The candidate with the highest score (`torch.argmax(scores[0, candidates])` mapped back).
    func best(among candidates: [Int]) -> Int
}

struct ZeroOracle: ScoreOracle {
    func top1() -> Int { 0 }
    func best(among candidates: [Int]) -> Int { candidates.first ?? 0 }
}

public struct PlannerFSMConfig {
    public var userMetadata = PlannerUserMetadata()
    public var skipGenres = true
    public var skipCaption = false
    public var skipLanguage = false
    public var stopAtReasoning = false
    /// Phase 1 passes `nil`; a value forces the duration digits (`set_target_duration`).
    public var targetDuration: Double?
    public init() {}
}

// MARK: - Vocabulary data (built once per tokenizer)

public final class PlannerVocab {
    public static let validLanguages = [
        "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id", "is", "it", "ja",
        "ko", "la", "lt", "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk",
        "ur", "vi", "yue", "zh", "unknown",
    ]
    public static let bpmRange = 30 ... 300
    public static let durationMin = 10
    public static let validTimeSignatures = [2, 3, 4, 6]
    public static let audioCodeCount = 64000

    public let tokenizer: any Tokenizer
    public let vocabSize: Int
    public let newline: Int
    public let eos: Int
    public let backtick: Int?
    public let digits: [Int: Int]
    public let audioCodeIds: [Int]
    public let audioCodeSet: Set<Int>
    public private(set) var maxDuration: Int
    public private(set) var keyscaleTree: [[Int]: Set<Int>] = [:]
    public private(set) var languageTree: [[Int]: Set<Int>] = [:]
    public private(set) var bpmTree: [[Int]: Set<Int>] = [:]
    public private(set) var durationTree: [[Int]: Set<Int>] = [:]
    public private(set) var timesigTree: [[Int]: Set<Int>] = [:]

    private var decodeCache: [Int: String] = [:]
    private var encodeCache: [String: [Int]] = [:]
    private var genres: GenresIndex?
    private var tokenText: [Int: String]?
    private var charToTokens: [String: [Int]]?

    public init(tokenizer: any Tokenizer, vocabSize: Int, maxDuration: Int = 600) throws {
        self.tokenizer = tokenizer
        self.vocabSize = vocabSize
        self.maxDuration = maxDuration
        func enc(_ s: String) -> [Int] { tokenizer.encode(text: s, addSpecialTokens: false) }
        newline = enc("\n").last ?? 198
        guard let eosId = tokenizer.eosTokenId else { throw QMCError.config("planner tokenizer has no EOS token") }
        eos = eosId
        backtick = enc("`").last
        var d: [Int: Int] = [:]
        for k in 0 ..< 10 { if let t = enc(String(k)).last { d[k] = t } }
        digits = d
        var ids: [Int] = []
        ids.reserveCapacity(Self.audioCodeCount)
        for n in 0 ..< Self.audioCodeCount { if let id = tokenizer.convertTokenToId("<|audio_code_\(n)|>") { ids.append(id) } }
        guard ids.count == Self.audioCodeCount else { throw QMCError.config("planner tokenizer: \(ids.count) audio code tokens, expected 64000") }
        audioCodeIds = ids
        audioCodeSet = Set(ids)
        keyscaleTree = buildKeyscaleTree()
        let bpmValues = Self.bpmRange.map(String.init)
        bpmTree = buildNumericTree(bpmValues, matching: "bpm:", tokenization: "bpm: ")
        durationTree = buildNumericTree((Self.durationMin ... maxDuration).map(String.init), matching: "duration:", tokenization: "duration: ")
        timesigTree = buildNumericTree(Self.validTimeSignatures.map(String.init), matching: "timesignature:", tokenization: "timesignature: ")
        languageTree = buildLanguageTree()
    }

    /// `set_max_duration`.
    public func setMaxDuration(_ m: Int) {
        guard m != maxDuration else { return }
        maxDuration = m
        durationTree = buildNumericTree((Self.durationMin ... m).map(String.init), matching: "duration:", tokenization: "duration: ")
    }

    func encode(_ s: String) -> [Int] {
        if let c = encodeCache[s] { return c }
        let r = tokenizer.encode(text: s, addSpecialTokens: false)
        encodeCache[s] = r
        return r
    }

    /// `tokenizer.decode([id])`.
    func decode(_ id: Int) -> String {
        if let c = decodeCache[id] { return c }
        let r = tokenizer.decode(tokens: [id], skipSpecialTokens: false)
        decodeCache[id] = r
        return r
    }

    // MARK: prefix trees (token-id sequence keys)

    private func addValue(_ tree: inout [[Int]: Set<Int>], _ valueTokens: [Int]) {
        for i in 0 ... valueTokens.count {
            let prefix = Array(valueTokens[..<i])
            if i < valueTokens.count { tree[prefix, default: []].insert(valueTokens[i]) } else { tree[prefix, default: []].insert(newline) }
        }
    }

    private func valueTokens(_ value: String, matching: String, tokenization: String) -> [Int]? {
        let context = encode(matching)
        let full = encode(tokenization + value)
        guard full.count >= context.count, Array(full[..<context.count]) == context else { return nil }
        return Array(full[context.count...])
    }

    private func buildNumericTree(_ values: [String], matching: String, tokenization: String) -> [[Int]: Set<Int>] {
        var tree: [[Int]: Set<Int>] = [:]
        for v in values { if let t = valueTokens(v, matching: matching, tokenization: tokenization) { addValue(&tree, t) } }
        return tree
    }

    private func buildLanguageTree() -> [[Int]: Set<Int>] {
        var tree: [[Int]: Set<Int>] = [:]
        for l in Self.validLanguages {
            guard let t = valueTokens(l, matching: "language:", tokenization: "language: "), !t.isEmpty else { continue }
            addValue(&tree, t)
        }
        return tree
    }

    public static let validKeyscales: [String] = {
        var r: [String] = []
        for n in ["A", "B", "C", "D", "E", "F", "G"] { for a in ["", "#", "b", "♯", "♭"] { for m in ["major", "minor"] { r.append("\(n)\(a) \(m)") } } }
        return r
    }()

    private func buildKeyscaleTree() -> [[Int]: Set<Int>] {
        var tree: [[Int]: Set<Int>] = [:]
        for ks in Self.validKeyscales {
            guard let t = valueTokens(ks, matching: "keyscale:", tokenization: "keyscale: "), let first = t.first else { continue }
            let text = Substring(decode(first).pyLStrip())
            if let c = text.first, !"ABCDEFG".contains(String(c).uppercased()) { continue }
            addValue(&tree, t)
        }
        return tree
    }

    // MARK: genres

    static func genresVocabURL() throws -> URL {
        guard let url = Bundle.module.url(forResource: "genres_vocab", withExtension: "txt") else { throw QMCError.config("genres_vocab.txt missing from the bundle") }
        return url
    }

    func genresIndex() throws -> GenresIndex {
        if let g = genres { return g }
        let g = try GenresIndex(url: try Self.genresVocabURL())
        genres = g
        return g
    }

    /// `_precompute_char_token_mapping`: decoded text of every token and the first-character index (built on first use).
    func genreTokenMaps() -> (text: [Int: String], byChar: [String: [Int]]) {
        if let t = tokenText, let c = charToTokens { return (t, c) }
        var text: [Int: String] = [:]
        var byChar: [String: [Int]] = [:]
        for id in 0 ..< vocabSize {
            let s = decode(id)
            decodeCache[id] = nil  // keep the cache small: only generated tokens are re-read
            if s.isEmpty { continue }
            let lower = s.lowercased()
            let hasContent = !lower.pyStrip().isEmpty
            text[id] = hasContent ? lower.pyRStrip() : " "
            let firstScalar = String(s.unicodeScalars.first!).lowercased()
            byChar[firstScalar, default: []].append(id)
            let stripped = s.pyLStrip()
            if !stripped.isEmpty, stripped != s, let f = stripped.unicodeScalars.first {
                byChar[String(f).lowercased(), default: []].append(id)
            }
        }
        tokenText = text
        charToTokens = byChar
        return (text, byChar)
    }
}

// MARK: - Genres vocabulary as a sorted array (equivalent to the character trie of the reference)

/// Loads the engine's bundled resource (`genres_vocab.txt`, through `Bundle.module`) and returns the number of genre entries. `qmc-engine --self-check`
/// runs it, so a packaged engine can prove it finds its resource bundle without weights.
public func bundledResourceCheck() throws -> Int {
    try GenresIndex(url: try PlannerVocab.genresVocabURL()).entries.count
}

final class GenresIndex {
    let entries: [[Unicode.Scalar]]

    init(url: URL) throws {
        let text = try String(contentsOf: url, encoding: .utf8)
        var list: [[Unicode.Scalar]] = []
        text.enumerateLines { line, _ in
            let t = line.pyStrip()
            if !t.isEmpty && !t.hasPrefix("#") { list.append(Array(t.lowercased().unicodeScalars)) }
        }
        entries = list.sorted { Self.less($0, $1) }
    }

    static func less(_ a: [Unicode.Scalar], _ b: [Unicode.Scalar]) -> Bool {
        let n = min(a.count, b.count)
        var i = 0
        while i < n { if a[i] != b[i] { return a[i].value < b[i].value }; i += 1 }
        return a.count < b.count
    }

    /// Range of entries that start with `prefix` (nil when none: the reference's `node is None`).
    func range(of prefix: [Unicode.Scalar]) -> Range<Int>? {
        var lo = 0, hi = entries.count
        while lo < hi {  // first entry >= prefix
            let mid = (lo + hi) / 2
            if Self.less(entries[mid], prefix) { lo = mid + 1 } else { hi = mid }
        }
        var end = lo
        // entries starting with prefix are contiguous from lo
        var l2 = lo, h2 = entries.count
        while l2 < h2 {
            let mid = (l2 + h2) / 2
            if entries[mid].count >= prefix.count && Array(entries[mid][..<prefix.count]) == prefix { l2 = mid + 1 } else if Self.less(entries[mid], prefix) { l2 = mid + 1 } else { h2 = mid }
        }
        end = l2
        return lo < end ? lo ..< end : nil
    }

    func isEnd(_ prefix: [Unicode.Scalar], range r: Range<Int>) -> Bool { entries[r.lowerBound].count == prefix.count }

    /// The distinct characters that can follow `prefix` (keys of the trie node other than `_end`).
    func nextChars(_ prefix: [Unicode.Scalar], range r: Range<Int>) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        var i = r.lowerBound
        let d = prefix.count
        while i < r.upperBound {
            if entries[i].count <= d { i += 1; continue }
            let c = entries[i][d]
            out.append(c)
            // skip every entry sharing prefix + c
            var lo = i + 1, hi = r.upperBound
            while lo < hi {
                let mid = (lo + hi) / 2
                if entries[mid].count > d && entries[mid][d] == c { lo = mid + 1 } else { hi = mid }
            }
            i = lo
        }
        return out
    }
}

// MARK: - The FSM

public final class PlannerFSM {
    public let vocab: PlannerVocab
    public private(set) var config: PlannerFSMConfig
    public private(set) var state: FSMState = .thinkTag
    public var codesCount = 0
    /// `target_codes = int(duration * 5)`.
    public private(set) var targetCodes: Int?

    var positionInState = 0
    var accumulatedValue = ""
    var accumulatedTokenIds: [Int] = []
    var captionAfterNewline = false
    var captionTokenCount = 0
    var captionEnding = false
    var pendingFieldName = ""
    var userFieldTokenQueue: [Int] = []
    var currentUserField: String?

    static let fixedStrings: [FSMState: String] = [
        .thinkTag: "<think>", .newlineAfterThink: "\n", .bpmName: "bpm:", .captionName: "caption:", .durationName: "duration:",
        .genresName: "genres:", .keyscaleName: "keyscale:", .languageName: "language:", .timesigName: "timesignature:", .thinkEndTag: "</think>",
    ]
    private var nextState: [FSMState: FSMState] = [:]

    public init(vocab: PlannerVocab, config: PlannerFSMConfig = PlannerFSMConfig()) {
        self.vocab = vocab
        self.config = config
        setTargetDuration(config.targetDuration)
        buildTransitions()
    }

    /// `reset` + the phase switch: the codes phase starts directly in `CODES_GENERATION` (the prompt already holds `</think>`).
    public func beginCodesPhase(targetDuration: Double?) {
        reset()
        setTargetDuration(targetDuration)
        state = .codesGeneration
        codesCount = 0
    }

    public func reset() {
        state = .thinkTag
        positionInState = 0
        accumulatedValue = ""
        accumulatedTokenIds = []
        codesCount = 0
        userFieldTokenQueue = []
        currentUserField = nil
        captionAfterNewline = false
        captionTokenCount = 0
        captionEnding = false
        pendingFieldName = ""
    }

    func setTargetDuration(_ d: Double?) {
        config.targetDuration = d
        if let d = d, d > 0 { targetCodes = Int(d * 5) } else { targetCodes = nil }
    }

    // MARK: transitions

    private static let fieldOrder = ["bpm", "caption", "duration", "genres", "keyscale", "language", "timesignature"]
    private static let fieldNameState: [String: FSMState] = [
        "bpm": .bpmName, "caption": .captionName, "duration": .durationName, "genres": .genresName, "keyscale": .keyscaleName,
        "language": .languageName, "timesignature": .timesigName,
    ]

    private func nextFieldState(after field: String) -> FSMState {
        guard let idx = Self.fieldOrder.firstIndex(of: field) else { return .thinkEndTag }
        for f in Self.fieldOrder[(idx + 1)...] {
            if f == "genres" && config.skipGenres { continue }
            if f == "caption" && config.skipCaption { continue }
            if f == "language" && config.skipLanguage { continue }
            return Self.fieldNameState[f]!
        }
        return .thinkEndTag
    }

    private func buildTransitions() {
        nextState = [.thinkTag: .newlineAfterThink, .newlineAfterThink: .bpmName, .thinkEndTag: .codesGeneration, .codesGeneration: .completed]
        nextState[.bpmName] = .bpmValue
        nextState[.bpmValue] = nextFieldState(after: "bpm")
        if !config.skipCaption {
            nextState[.captionName] = .captionValue
            nextState[.captionValue] = nextFieldState(after: "caption")
        }
        nextState[.durationName] = .durationValue
        nextState[.durationValue] = nextFieldState(after: "duration")
        if !config.skipGenres {
            nextState[.genresName] = .genresValue
            nextState[.genresValue] = nextFieldState(after: "genres")
        }
        nextState[.keyscaleName] = .keyscaleValue
        nextState[.keyscaleValue] = nextFieldState(after: "keyscale")
        if !config.skipLanguage {
            nextState[.languageName] = .languageValue
            nextState[.languageValue] = nextFieldState(after: "language")
        }
        nextState[.timesigName] = .timesigValue
        nextState[.timesigValue] = .thinkEndTag
    }

    private func transitionToNext() {
        guard let n = nextState[state] else { return }
        state = n
        positionInState = 0
        accumulatedValue = ""
        accumulatedTokenIds = []
        captionAfterNewline = false
        captionTokenCount = 0
        captionEnding = false
        pendingFieldName = ""
    }

    // MARK: allowed tokens

    /// `_get_allowed_tokens_for_fixed_string`.
    func allowedForFixed(_ fixed: String, position: Int) -> [Int] {
        let scalars = Array(fixed.unicodeScalars)
        guard position < scalars.count else { return [] }
        let remaining = Array(scalars[position...])
        func str(_ s: ArraySlice<Unicode.Scalar>) -> String { String(String.UnicodeScalarView(s)) }
        var end = remaining.count
        while end >= 1 {
            let t = vocab.encode(str(remaining[..<end]))
            if t.count == 1 { return [t[0]] }
            end -= 1
        }
        // fallback: every first token whose text matches the start of some prefix, longest prefix first
        var order: [Int] = []
        var best: [Int: Int] = [:]
        for e in 1 ..< min(remaining.count + 1, 20) {
            let prefix = str(remaining[..<e])
            let tokens = vocab.encode(prefix)
            guard let first = tokens.first else { continue }
            let decoded = vocab.decode(first)
            let np = Self.lstripLower(prefix), nd = Self.lstripLower(decoded)
            if Self.scalarHasPrefix(nd, np) || Self.scalarHasPrefix(np, nd) {
                if best[first] == nil { order.append(first); best[first] = e } else if e > best[first]! { best[first] = e }
            }
        }
        return order.enumerated().sorted { (a, b) in
            let la = best[a.element]!, lb = best[b.element]!
            return la != lb ? la > lb : a.offset < b.offset
        }.map { $0.element }
    }

    static func lstripLower(_ s: String) -> String { s.pyLStrip().lowercased() }
    static func scalarHasPrefix(_ s: String, _ p: String) -> Bool {
        let a = Array(s.unicodeScalars), b = Array(p.unicodeScalars)
        return a.count >= b.count && Array(a[..<b.count]) == b
    }

    /// `_get_allowed_genres_tokens`.
    private func allowedGenres() -> [Int] {
        guard let g = try? vocab.genresIndex() else { return [] }
        let current = accumulatedValue.lowercased().pyStrip()
        let prefix = Array(current.unicodeScalars)
        guard let range = prefix.isEmpty ? (g.entries.isEmpty ? nil : 0 ..< g.entries.count) : g.range(of: prefix) else { return [vocab.newline] }
        let complete = g.isEnd(prefix, range: range)
        let valid = g.nextChars(prefix, range: range)
        if valid.isEmpty { return complete ? [vocab.newline] : [] }
        let maps = vocab.genreTokenMaps()
        var candidates = Set<Int>()
        let validStrings = Set(valid.map { String($0) })
        for c in validStrings { if let t = maps.byChar[c] { candidates.formUnion(t) } }
        var allowed = Set<Int>()
        for id in candidates {
            let dn = maps.text[id] ?? ""
            if dn.isEmpty || dn.pyStrip().isEmpty {
                if validStrings.contains(" ") || validStrings.contains(",") { allowed.insert(id) }
                continue
            }
            let newPrefix = Array((current + dn).lowercased().unicodeScalars)
            if g.range(of: newPrefix) != nil { allowed.insert(id) }
        }
        if complete { allowed.insert(vocab.newline) }
        return Array(allowed)
    }

    private func treeAllowed(_ tree: [[Int]: Set<Int>]) -> [Int] { tree[accumulatedTokenIds].map { Array($0) } ?? [] }

    // MARK: one step of the processor

    /// `__call__` for a single sequence in the metadata phase. Mutates the state exactly where the reference does.
    public func decide(oracle: ScoreOracle) -> FSMDecision {
        if state == .completed { return FSMDecision(constraint: .free, zeroScores: false) }
        return process(oracle: oracle, zeroed: false)
    }

    private func inject(_ field: String, _ oracleZero: Bool) -> FSMDecision? {
        guard let value = config.userMetadata.value(field) else { return nil }
        let tokens = vocab.encode(" \(value)\n")
        guard !tokens.isEmpty else { return nil }
        userFieldTokenQueue = tokens
        currentUserField = field
        return FSMDecision(constraint: .whitelist([tokens[0]]), zeroScores: oracleZero)
    }

    private func process(oracle: ScoreOracle, zeroed: Bool) -> FSMDecision {
        func d(_ c: TokenConstraint) -> FSMDecision { FSMDecision(constraint: c, zeroScores: zeroed) }
        if let next = userFieldTokenQueue.first { return d(.whitelist([next])) }

        if let fixed = Self.fixedStrings[state] {
            let allowed = allowedForFixed(fixed, position: positionInState)
            if !allowed.isEmpty {
                if state == .thinkEndTag && config.stopAtReasoning {
                    let remaining = fixed.unicodeScalars.count - positionInState
                    if remaining <= 10 { return d(.whitelist([vocab.eos])) }
                }
                return d(.whitelist(allowed))
            }
            if state == .thinkEndTag && config.stopAtReasoning { return d(.whitelist([vocab.eos])) }
            transitionToNext()
            if Self.fixedStrings[state] != nil { return d(.free) }
            return process(oracle: ZeroOracle(), zeroed: true)
        }

        switch state {
        case .bpmValue:
            if config.userMetadata.bpm != nil && userFieldTokenQueue.isEmpty && accumulatedTokenIds.isEmpty, let r = inject("bpm", zeroed) { return r }
            var allowed = treeAllowed(vocab.bpmTree)
            if let s = vocab.bpmTree[accumulatedTokenIds], s.contains(vocab.newline) { allowed.append(vocab.newline) }
            return d(.whitelist(allowed))

        case .captionValue:
            if config.userMetadata.caption != nil && userFieldTokenQueue.isEmpty && accumulatedValue.isEmpty, let r = inject("caption", zeroed) { return r }
            if captionAfterNewline {
                let top = oracle.top1()
                let text = vocab.decode(top)
                if let f = text.unicodeScalars.first, f != " " && f != "\t" {
                    captionAfterNewline = false
                    captionEnding = true
                    pendingFieldName = ""
                    return d(.free)
                } else {
                    captionAfterNewline = false
                }
            }
            if captionEnding { return d(.free) }
            if captionTokenCount >= 512 { return d(.whitelist([vocab.newline])) }
            return d(.captionMask)

        case .durationValue:
            if config.userMetadata.duration != nil && userFieldTokenQueue.isEmpty && accumulatedTokenIds.isEmpty, let r = inject("duration", zeroed) { return r }
            if let target = config.targetDuration {
                let t = Array(String(Int(target)))
                let pos = accumulatedValue.unicodeScalars.count
                if pos < t.count {
                    if let tok = vocab.digits[Int(String(t[pos]))!] { return d(.whitelist([tok])) }
                    return d(.free)
                }
                return d(.whitelist([vocab.newline]))
            }
            var allowed = treeAllowed(vocab.durationTree)
            if let s = vocab.durationTree[accumulatedTokenIds], s.contains(vocab.newline) { allowed.append(vocab.newline) }
            return d(.whitelist(allowed))

        case .genresValue:
            if config.userMetadata.genres != nil && userFieldTokenQueue.isEmpty && accumulatedValue.isEmpty, let r = inject("genres", zeroed) { return r }
            let allowed = allowedGenres()
            if !allowed.isEmpty { return d(.whitelist(allowed)) }
            return d(.whitelist([vocab.newline]))

        case .keyscaleValue:
            if config.userMetadata.keyscale != nil && userFieldTokenQueue.isEmpty && accumulatedTokenIds.isEmpty, let r = inject("keyscale", zeroed) { return r }
            if let s = vocab.keyscaleTree[accumulatedTokenIds], s.contains(vocab.newline) { return d(.whitelist([vocab.newline])) }
            let allowed = treeAllowed(vocab.keyscaleTree)
            return d(.whitelist(allowed.isEmpty ? [vocab.newline] : allowed))

        case .languageValue:
            if config.userMetadata.language != nil && userFieldTokenQueue.isEmpty && accumulatedTokenIds.isEmpty, let r = inject("language", zeroed) { return r }
            if accumulatedTokenIds.isEmpty {
                if let first = vocab.languageTree[[]] {
                    let cands = Array(first).sorted()
                    if !cands.isEmpty { return d(.whitelist([oracle.best(among: cands)])) }
                    return d(.whitelist([vocab.newline]))
                }
                return d(.whitelist([vocab.newline]))
            }
            if let s = vocab.languageTree[accumulatedTokenIds], s.contains(vocab.newline) { return d(.whitelist([vocab.newline])) }
            let allowed = treeAllowed(vocab.languageTree)
            return d(.whitelist(allowed.isEmpty ? [vocab.newline] : allowed))

        case .timesigValue:
            if config.userMetadata.timesignature != nil && userFieldTokenQueue.isEmpty && accumulatedTokenIds.isEmpty, let r = inject("timesignature", zeroed) { return r }
            if let s = vocab.timesigTree[accumulatedTokenIds], s.contains(vocab.newline) { return d(.whitelist([vocab.newline])) }
            return d(.whitelist(treeAllowed(vocab.timesigTree)))

        default:
            return d(.free)
        }
    }

    // MARK: after a token

    /// `update_state`.
    public func update(token: Int) {
        if state == .completed { return }
        if state == .codesGeneration { codesCount += 1; return }

        if !userFieldTokenQueue.isEmpty {
            userFieldTokenQueue.removeFirst()
            if userFieldTokenQueue.isEmpty {
                let field = currentUserField ?? ""
                currentUserField = nil
                state = nextFieldState(after: field)
                positionInState = 0
                accumulatedValue = ""
                accumulatedTokenIds = []
            }
            return
        }

        let text = vocab.decode(token)
        if let fixed = Self.fixedStrings[state] {
            positionInState += text.unicodeScalars.count
            if positionInState >= fixed.unicodeScalars.count {
                if state == .thinkEndTag && config.stopAtReasoning {
                    state = .completed
                    positionInState = 0
                    accumulatedValue = ""
                    accumulatedTokenIds = []
                } else {
                    transitionToNext()
                }
            }
            return
        }

        switch state {
        case .bpmValue, .durationValue, .timesigValue:
            if token == vocab.newline {
                transitionToNext()
                if Self.fixedStrings[state] != nil { return }
            } else {
                accumulatedTokenIds.append(token)
                let t = text.pyStrip()
                if !t.isEmpty && t.unicodeScalars.allSatisfy({ $0.properties.numericType == .decimal }) { accumulatedValue += t }
            }
        case .genresValue:
            if token == vocab.newline {
                transitionToNext()
                if Self.fixedStrings[state] != nil { return }
            } else {
                accumulatedValue += text
            }
        case .captionValue:
            captionTokenCount += 1
            accumulatedValue += text
            if text.unicodeScalars.contains("\n") { captionAfterNewline = true } else { captionAfterNewline = false }
            if captionEnding {
                pendingFieldName += text
                if text.unicodeScalars.contains(":") || text.pyStrip() == ":" {
                    let name = pendingFieldName.pyStrip()
                    var n = Substring(name)
                    while n.hasSuffix(":") { n = n.dropLast() }
                    let field = String(n).pyStrip().lowercased()
                    let map: [String: FSMState] = ["duration": .durationValue, "genres": .genresValue, "keyscale": .keyscaleValue, "language": .languageValue, "timesignature": .timesigValue]
                    if let s = map[field] {
                        state = s
                        positionInState = 0
                        accumulatedValue = ""
                        accumulatedTokenIds = []
                        captionEnding = false
                        pendingFieldName = ""
                    } else {
                        captionEnding = false
                        pendingFieldName = ""
                        transitionToNext()
                    }
                }
            }
        case .keyscaleValue, .languageValue:
            if token == vocab.newline {
                transitionToNext()
                if Self.fixedStrings[state] != nil { return }
            } else {
                accumulatedTokenIds.append(token)
                accumulatedValue += text
            }
        default:
            break
        }
    }

    /// Token ids the constraint allows, over a vocabulary of `vocabSize` entries (tests compare these sets).
    public func allowedSet(_ decision: FSMDecision) -> Set<Int> {
        switch decision.constraint {
        case .whitelist(let ids): return Set(ids)
        case .free: return Set(0 ..< vocab.vocabSize)
        case .captionMask:
            var s = Set(0 ..< vocab.vocabSize)
            s.subtract(vocab.audioCodeSet)
            if let b = vocab.backtick { s.remove(b) }
            return s
        }
    }
}

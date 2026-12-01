import Foundation

// Text side of the 5 Hz planner: chat prompts, the YAML chain-of-thought block and the parser of the model's output.
// Ground truth: acestep/llm_inference.py (`build_formatted_prompt`, `build_formatted_prompt_with_cot`,
// `_format_metadata_as_cot`, `parse_lm_output`) at the pinned commit; tools/goldens/acestep_xl_capture.py records them.

// MARK: - Python string semantics

extension Unicode.Scalar {
    /// `str.isspace()` for one character: Python's whitespace set (U+200B is not in it; Foundation's is).
    var isPySpace: Bool {
        switch value {
        case 0x09 ... 0x0D, 0x1C ... 0x20, 0x85, 0xA0, 0x1680, 0x2000 ... 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000: return true
        default: return false
        }
    }
}

extension String {
    func pyLStrip() -> String {
        var v = unicodeScalars[...]
        while let f = v.first, f.isPySpace { v = v.dropFirst() }
        return String(String.UnicodeScalarView(v))
    }
    func pyRStrip() -> String {
        var v = unicodeScalars[...]
        while let l = v.last, l.isPySpace { v = v.dropLast() }
        return String(String.UnicodeScalarView(v))
    }
    func pyStrip() -> String { pyLStrip().pyRStrip() }
}

// MARK: - Metadata

/// The fields of the planner's chain of thought. `duration` and `bpm` are Ints when the model produced digits.
public struct PlannerMetadata: Equatable {
    public var bpm: Int?
    public var caption: String?
    public var duration: Int?
    public var genres: String?
    public var keyscale: String?
    public var language: String?
    public var timesignature: String?

    public init(bpm: Int? = nil, caption: String? = nil, duration: Int? = nil, genres: String? = nil, keyscale: String? = nil,
                language: String? = nil, timesignature: String? = nil) {
        self.bpm = bpm
        self.caption = caption
        self.duration = duration
        self.genres = genres
        self.keyscale = keyscale
        self.language = language
        self.timesignature = timesignature
    }
}

/// Values the user fixed. The FSM injects them verbatim (`user_provided_metadata` of the pinned processor); the tokens of
/// `" {value}\n"` are forced one by one.
public struct PlannerUserMetadata: Equatable {
    public var bpm: Int?
    public var caption: String?
    public var duration: Int?
    public var genres: String?
    public var keyscale: String?
    public var language: String?
    public var timesignature: String?

    public init(bpm: Int? = nil, caption: String? = nil, duration: Int? = nil, genres: String? = nil, keyscale: String? = nil,
                language: String? = nil, timesignature: String? = nil) {
        self.bpm = bpm
        self.caption = caption
        self.duration = duration
        self.genres = genres
        self.keyscale = keyscale
        self.language = language
        self.timesignature = timesignature
    }

    public var isEmpty: Bool { self == PlannerUserMetadata() }

    /// `has_all_metas`: bpm, keyscale, timesignature and duration are all given (then phase 1 is skipped).
    public var hasAllMetas: Bool { bpm != nil && keyscale != nil && timesignature != nil && duration != nil }

    func value(_ field: String) -> String? {
        switch field {
        case "bpm": return bpm.map(String.init)
        case "caption": return caption
        case "duration": return duration.map(String.init)
        case "genres": return genres
        case "keyscale": return keyscale
        case "language": return language
        case "timesignature": return timesignature
        default: return nil
        }
    }

    var asMetadata: PlannerMetadata {
        PlannerMetadata(bpm: bpm, caption: caption, duration: duration, genres: genres, keyscale: keyscale, language: language, timesignature: timesignature)
    }
}

// MARK: - Prompts

public enum PlannerPrompts {
    /// `DEFAULT_LM_INSTRUCTION`.
    public static let instruction = "Generate audio semantic tokens based on the given conditions:"
    public static let noUserInput = "NO USER INPUT"

    /// Qwen3 chat template with `add_generation_prompt` (system + one user message, assistant turn left open).
    static func chat(user: String) -> String {
        "<|im_start|>system\n# Instruction\n\(instruction)\n\n<|im_end|>\n<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n"
    }

    /// Phase 1, conditional: `build_formatted_prompt`.
    public static func phase1(caption: String, lyrics: String) -> String { chat(user: "# Caption\n\(caption)\n\n# Lyric\n\(lyrics)\n") }

    /// Phase 1, unconditional (`is_negative_prompt`): no caption unless a negative prompt other than the default is given.
    public static func phase1Uncond(lyrics: String, negativePrompt: String = noUserInput) -> String {
        let neg = negativePrompt.pyStrip()
        if !neg.isEmpty && neg != noUserInput { return chat(user: "# Caption\n\(negativePrompt)\n\n# Lyric\n\(lyrics)\n") }
        return chat(user: "# Lyric\n\(lyrics)\n")
    }

    /// Phase 2, conditional: the chain of thought is part of the open assistant turn, then `\n\n`.
    public static func phase2(caption: String, lyrics: String, cot: String) -> String {
        phase1(caption: caption, lyrics: lyrics) + cot + "\n\n"
    }

    /// Phase 2, unconditional: the user message is the raw negative prompt and the reasoning is empty.
    public static func phase2Uncond(negativePrompt: String = noUserInput) -> String {
        let neg = negativePrompt.pyStrip()
        let user = (!neg.isEmpty && neg != noUserInput) ? negativePrompt : noUserInput
        return chat(user: user) + "<think>\n\n</think>" + "\n\n"
    }
}

// MARK: - YAML (PyYAML `yaml.dump(items, allow_unicode=True, sort_keys=True)` for flat str/int mappings)

/// A port of the parts of PyYAML's emitter that a flat mapping of ints and strings reaches: the implicit resolver (plain
/// strings that would read back as bool/null/int/float/timestamp are quoted), `analyze_scalar`, `choose_scalar_style`
/// and the plain / single-quoted / double-quoted writers with their 80 column folding.
enum PyYAML {
    static let bestWidth = 80
    static let valueIndent = 2

    /// Would the plain scalar resolve to a tag other than `str`?
    static func resolvesToNonString(_ s: String) -> Bool {
        if s.isEmpty { return true }  // null resolver matches the empty string
        let u = Array(s.unicodeScalars)
        func matches(_ pattern: String) -> Bool {
            s.range(of: pattern, options: .regularExpression) != nil
        }
        let first = u[0]
        let boolChars: Set<Unicode.Scalar> = Set("yYnNtTfFoO".unicodeScalars)
        if boolChars.contains(first), matches("^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)$") { return true }
        let numChars: Set<Unicode.Scalar> = Set("-+0123456789.".unicodeScalars)
        if numChars.contains(first) {
            if matches("^(?:[-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+][0-9]+)?|\\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*|[-+]?\\.(?:inf|Inf|INF)|\\.(?:nan|NaN|NAN))$") { return true }
        }
        if "-+0123456789".unicodeScalars.contains(first) {
            if matches("^(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+)$") { return true }
        }
        if first == "<", s == "<<" { return true }
        if "~nN".unicodeScalars.contains(first), matches("^(?:~|null|Null|NULL)$") { return true }
        if "0123456789".unicodeScalars.contains(first) {
            if matches("^(?:[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]|[0-9][0-9][0-9][0-9]-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \\t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\\.[0-9]*)?(?:[ \\t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?)$") { return true }
        }
        if first == "=", s == "=" { return true }
        return false
    }

    struct Analysis {
        var empty = false, multiline = false
        var allowBlockPlain = true, allowSingleQuoted = true, allowDoubleQuoted = true
    }

    static func analyze(_ text: [Unicode.Scalar]) -> Analysis {
        if text.isEmpty { return Analysis(empty: true, multiline: false, allowBlockPlain: true, allowSingleQuoted: true, allowDoubleQuoted: true) }
        func isWS(_ c: Unicode.Scalar) -> Bool { c == "\0" || c == " " || c == "\t" || c == "\r" || c == "\n" || c == "\u{85}" || c == "\u{2028}" || c == "\u{2029}" }
        func isBreak(_ c: Unicode.Scalar) -> Bool { c == "\n" || c == "\u{85}" || c == "\u{2028}" || c == "\u{2029}" }
        var blockInd = false, flowInd = false, lineBreaks = false, special = false
        var leadingSpace = false, leadingBreak = false, trailingSpace = false, trailingBreak = false, breakSpace = false, spaceBreak = false
        let str = String(String.UnicodeScalarView(text))
        if str.hasPrefix("---") || str.hasPrefix("...") { blockInd = true; flowInd = true }
        var precededByWS = true
        var followedByWS = text.count == 1 || isWS(text[1])
        var prevSpace = false, prevBreak = false
        var i = 0
        while i < text.count {
            let ch = text[i]
            if i == 0 {
                if "#,[]{}&*!|>'\"%@`".unicodeScalars.contains(ch) { flowInd = true; blockInd = true }
                if ch == "?" || ch == ":" { flowInd = true; if followedByWS { blockInd = true } }
                if ch == "-" && followedByWS { flowInd = true; blockInd = true }
            } else {
                if ",?[]{}".unicodeScalars.contains(ch) { flowInd = true }
                if ch == ":" { flowInd = true; if followedByWS { blockInd = true } }
                if ch == "#" && precededByWS { flowInd = true; blockInd = true }
            }
            if isBreak(ch) { lineBreaks = true }
            if !(ch == "\n" || (ch.value >= 0x20 && ch.value <= 0x7E)) {
                let v = ch.value
                let printable = (v == 0x85 || (v >= 0xA0 && v <= 0xD7FF) || (v >= 0xE000 && v <= 0xFFFD) || (v >= 0x10000 && v < 0x10FFFF)) && v != 0xFEFF
                if !printable { special = true }  // allow_unicode = True: printable non-ASCII is fine
            }
            if ch == " " {
                if i == 0 { leadingSpace = true }
                if i == text.count - 1 { trailingSpace = true }
                if prevBreak { breakSpace = true }
                prevSpace = true; prevBreak = false
            } else if isBreak(ch) {
                if i == 0 { leadingBreak = true }
                if i == text.count - 1 { trailingBreak = true }
                if prevSpace { spaceBreak = true }
                prevSpace = false; prevBreak = true
            } else {
                prevSpace = false; prevBreak = false
            }
            i += 1
            precededByWS = isWS(ch)
            followedByWS = (i + 1 >= text.count) || isWS(text[i + 1])
        }
        var a = Analysis()
        a.multiline = lineBreaks
        if leadingSpace || leadingBreak || trailingSpace || trailingBreak { a.allowBlockPlain = false }
        if breakSpace { a.allowBlockPlain = false; a.allowSingleQuoted = false }
        if spaceBreak || special { a.allowBlockPlain = false; a.allowSingleQuoted = false }
        if lineBreaks { a.allowBlockPlain = false }
        if blockInd { a.allowBlockPlain = false }
        return a
    }

    /// Mutable emitter state of one block-mapping value (`self.column`, `whitespace`, `indention` of the PyYAML Emitter).
    struct Writer {
        var out: [Unicode.Scalar] = []
        var column = 0
        var whitespace = false
        var indention = false
        let indent = valueIndent

        mutating func put(_ s: [Unicode.Scalar]) { out.append(contentsOf: s); column += s.count }
        mutating func lineBreak() { out.append("\n"); whitespace = true; indention = true; column = 0 }
        mutating func writeIndent() {
            if !indention || column > indent || (column == indent && !whitespace) { lineBreak() }
            if column < indent {
                whitespace = true
                out.append(contentsOf: [Unicode.Scalar](repeating: " ", count: indent - column))
                column = indent
            }
        }
        mutating func indicator(_ ind: Unicode.Scalar, needWhitespace: Bool) {
            let data: [Unicode.Scalar] = (whitespace || !needWhitespace) ? [ind] : [" ", ind]
            whitespace = false
            // indention = indention and indention(False)
            indention = false
            column += data.count
            out.append(contentsOf: data)
        }

        mutating func plain(_ text: [Unicode.Scalar], split: Bool) {
            if text.isEmpty { return }
            if !whitespace { put([" "]) }
            whitespace = false
            indention = false
            var spaces = false, breaks = false
            var start = 0, end = 0
            while end <= text.count {
                let ch: Unicode.Scalar? = end < text.count ? text[end] : nil
                if spaces {
                    if ch != " " {
                        if start + 1 == end && column > bestWidth && split {
                            writeIndent(); whitespace = false; indention = false
                        } else {
                            put(Array(text[start ..< end]))
                        }
                        start = end
                    }
                } else if breaks {
                    if ch == nil || !Self.isBreakScalar(ch!) {
                        if text[start] == "\n" { lineBreak() }
                        for br in text[start ..< end] { if br == "\n" { lineBreak() } else { out.append(br); whitespace = true; indention = true; column = 0 } }
                        writeIndent(); whitespace = false; indention = false
                        start = end
                    }
                } else {
                    if ch == nil || ch! == " " || Self.isBreakScalar(ch!) {
                        put(Array(text[start ..< end]))
                        start = end
                    }
                }
                if let c = ch { spaces = (c == " "); breaks = Self.isBreakScalar(c) }
                end += 1
            }
        }

        mutating func singleQuoted(_ text: [Unicode.Scalar], split: Bool) {
            indicator("'", needWhitespace: true)
            var spaces = false, breaks = false
            var start = 0, end = 0
            while end <= text.count {
                let ch: Unicode.Scalar? = end < text.count ? text[end] : nil
                if spaces {
                    if ch == nil || ch! != " " {
                        if start + 1 == end && column > bestWidth && split && start != 0 && end != text.count {
                            writeIndent()
                        } else {
                            put(Array(text[start ..< end]))
                        }
                        start = end
                    }
                } else if breaks {
                    if ch == nil || !Self.isBreakScalar(ch!) {
                        if text[start] == "\n" { lineBreak() }
                        for br in text[start ..< end] { if br == "\n" { lineBreak() } else { out.append(br); whitespace = true; indention = true; column = 0 } }
                        writeIndent()
                        start = end
                    }
                } else {
                    if ch == nil || ch! == " " || Self.isBreakScalar(ch!) || ch! == "'" {
                        if start < end { put(Array(text[start ..< end])); start = end }
                    }
                }
                if ch == "'" { put(["'", "'"]); start = end + 1 }
                if let c = ch { spaces = (c == " "); breaks = Self.isBreakScalar(c) }
                end += 1
            }
            indicator("'", needWhitespace: false)
        }

        static let escapes: [UInt32: String] = [0: "0", 7: "a", 8: "b", 9: "t", 10: "n", 11: "v", 12: "f", 13: "r", 0x1B: "e", 0x22: "\"", 0x5C: "\\", 0x85: "N", 0xA0: "_", 0x2028: "L", 0x2029: "P"]

        mutating func doubleQuoted(_ text: [Unicode.Scalar], split: Bool) {
            indicator("\"", needWhitespace: true)
            var start = 0, end = 0
            while end <= text.count {
                let ch: Unicode.Scalar? = end < text.count ? text[end] : nil
                var needsEscape = ch == nil
                if let c = ch {
                    let v = c.value
                    let plainOK = (v >= 0x20 && v <= 0x7E) || (v >= 0xA0 && v <= 0xD7FF) || (v >= 0xE000 && v <= 0xFFFD)
                    needsEscape = c == "\"" || c == "\\" || c == "\u{85}" || c == "\u{2028}" || c == "\u{2029}" || c == "\u{FEFF}" || !plainOK
                }
                if needsEscape {
                    if start < end { put(Array(text[start ..< end])); start = end }
                    if let c = ch {
                        let v = c.value
                        let data: String
                        if let r = Self.escapes[v] { data = "\\" + r }
                        else if v <= 0xFF { data = "\\x" + String(format: "%02X", v) }
                        else if v <= 0xFFFF { data = "\\u" + String(format: "%04X", v) }
                        else { data = "\\U" + String(format: "%08X", v) }
                        put(Array(data.unicodeScalars))
                        start = end + 1
                    }
                }
                if end > 0 && end < text.count - 1 && (ch == " " || start >= end) && column + (end - start) > bestWidth && split {
                    var data = Array(text[start ..< end]); data.append("\\")
                    if start < end { start = end }
                    put(data)
                    writeIndent(); whitespace = false; indention = false
                    if text[start] == " " { put(["\\"]) }
                }
                end += 1
            }
            indicator("\"", needWhitespace: false)
        }

        static func isBreakScalar(_ c: Unicode.Scalar) -> Bool { c == "\n" || c == "\u{85}" || c == "\u{2028}" || c == "\u{2029}" }
    }

    /// `key: value` for a string value (block mapping, value context).
    static func emitString(key: String, _ value: String) -> String {
        let text = Array(value.unicodeScalars)
        let a = analyze(text)
        var w = Writer()
        w.column = key.unicodeScalars.count + 1  // "key:" written, whitespace False
        w.whitespace = false
        w.indention = false
        let implicitPlain = !resolvesToNonString(value)
        // choose_scalar_style
        if implicitPlain && a.allowBlockPlain {
            w.plain(text, split: true)
        } else if a.allowSingleQuoted {
            w.singleQuoted(text, split: true)
        } else {
            w.doubleQuoted(text, split: true)
        }
        return key + ":" + String(String.UnicodeScalarView(w.out))
    }

    /// `_format_metadata_as_cot`: `<think>\n{yaml}\n</think>` over the non-empty fields (sorted keys; digit strings become ints).
    static func cot(_ items: [(String, Any)]) -> String {
        var lines: [String] = []
        for (k, v) in items.sorted(by: { $0.0 < $1.0 }) {
            if let i = v as? Int { lines.append("\(k): \(i)") } else if let s = v as? String { lines.append(emitString(key: k, s)) }
        }
        return "<think>\n" + lines.joined(separator: "\n") + "\n</think>"
    }
}

extension PlannerPrompts {
    /// `_format_metadata_as_cot`.
    public static func cotText(_ m: PlannerMetadata) -> String {
        var items: [(String, Any)] = []
        func put(_ key: String, _ s: String?) {
            guard var v = s else { return }
            if key == "timesignature", v.hasSuffix("/4") { v = String(v.split(separator: "/", maxSplits: 1, omittingEmptySubsequences: false)[0]) }
            if !v.isEmpty, v.unicodeScalars.allSatisfy({ $0.properties.numericType == .decimal }), let i = Int(v) { items.append((key, i)) } else { items.append((key, v)) }
        }
        if let b = m.bpm { items.append(("bpm", b)) }
        put("caption", m.caption)
        if let d = m.duration { items.append(("duration", d)) }
        put("keyscale", m.keyscale)
        put("language", m.language)
        put("timesignature", m.timesignature)
        return PyYAML.cot(items)
    }
}

// MARK: - Parsing the model output

public enum PlannerParser {
    /// `postprocess_caption`: YAML multi-line text to a single line.
    public static func postprocessCaption(_ caption: String) -> String {
        caption.split(separator: "\n", omittingEmptySubsequences: false)
            .map { String($0).pyStrip() }.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// `parse_lm_output` (metadata part): the text between `<think>` and `</think>`, or everything before the first audio code.
    public static func metadata(from output: String) -> PlannerMetadata {
        var reasoning: String?
        if let open = output.range(of: "<think>"), let close = output.range(of: "</think>", range: open.upperBound ..< output.endIndex) {
            reasoning = String(output[open.upperBound ..< close.lowerBound]).pyStrip()
        }
        if reasoning == nil || reasoning!.isEmpty {
            // `if not reasoning_text`: an empty match falls through to the text before the first code
            let before = output.range(of: "<|audio_code_").map { String(output[..<$0.lowerBound]) } ?? output
            reasoning = before.pyStrip()
        }
        var md = PlannerMetadata()
        var key: String?
        var lines: [String] = []
        func save() {
            defer { key = nil; lines = [] }
            guard let k = key, !lines.isEmpty else { return }
            let value = lines.joined(separator: "\n")
            let t = value.pyStrip()
            switch k {
            case "bpm": md.bpm = Int(t)
            case "caption": md.caption = postprocessCaption(value)
            case "duration": md.duration = Int(t)
            case "genres": md.genres = t
            case "keyscale": md.keyscale = t
            case "language": md.language = t
            case "timesignature": md.timesignature = t
            default: break
            }
        }
        for line in (reasoning ?? "").split(separator: "\n", omittingEmptySubsequences: false).map(String.init) {
            if line.pyStrip().hasPrefix("<") { continue }
            if let f = line.unicodeScalars.first, !(f == " " || f == "\t" || f == "\n" || f == "\r"), line.contains(":") {
                save()
                let parts = line.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
                if parts.count == 2 {
                    key = String(parts[0]).pyStrip().lowercased()
                    let first = String(parts[1])
                    if !first.pyStrip().isEmpty { lines.append(first) }
                }
            } else if line.hasPrefix(" ") || line.hasPrefix("\t") {
                if key != nil { lines.append(line) }
            }
        }
        save()
        return md
    }
}

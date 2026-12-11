import Foundation
import Tokenizers

// MiniMax Music 3 prompt assembly, tokenizer wrapper and the frame / window arithmetic of the pipeline.
// Reference: HF diffusers @ dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d, `modular_pipelines/minimax_music3/{encoders,before_denoise,denoise,decoders}.py`
// and `models/condition_embedders/condition_embedder_minimax_music3.py`. Goldens: tools/goldens/minimax_capture.py (tokenizer.json).
//
// The two text functions are ports of Python `re` / `str` semantics, written as scanners over Unicode scalars (a Python `str` is a sequence of code
// points) instead of NSRegularExpression: each scanner mirrors the backtracking outcome of its pattern (derivations next to each function), and the
// golden tests compare every output with the Python one on prompts, mutations and the full code point range of the character classes.

// MARK: - Python str semantics

enum PyStr {
    /// `str.isspace()` / `re` `\s` for str patterns: the Unicode White_Space set plus U+001C..U+001F.
    static func isSpace(_ c: Unicode.Scalar) -> Bool {
        switch c.value {
        case 0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000: return true
        default: return false
        }
    }

    /// `str.strip()` / `str.rstrip()` without arguments.
    static func strip(_ s: ArraySlice<Unicode.Scalar>) -> ArraySlice<Unicode.Scalar> {
        var a = s.startIndex, b = s.endIndex
        while a < b, isSpace(s[a]) { a += 1 }
        while b > a, isSpace(s[b - 1]) { b -= 1 }
        return s[a ..< b]
    }

    static func rstrip(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var b = s.count
        while b > 0, isSpace(s[b - 1]) { b -= 1 }
        return Array(s[0 ..< b])
    }

    /// `str.splitlines()` (no keepends): \n \r \r\n \v \f \x1c \x1d \x1e \x85 \u2028 \u2029; a final terminator does not open an empty line.
    static func splitlines(_ s: [Unicode.Scalar]) -> [[Unicode.Scalar]] {
        var out: [[Unicode.Scalar]] = []
        var cur: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            let c = s[i].value
            if c == 0x0A || c == 0x0D || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x85 || c == 0x2028 || c == 0x2029 {
                out.append(cur)
                cur = []
                if c == 0x0D, i + 1 < s.count, s[i + 1].value == 0x0A { i += 1 }
            } else {
                cur.append(s[i])
            }
            i += 1
        }
        if !cur.isEmpty { out.append(cur) }
        return out
    }

    /// `str.split(None, 1)`: leading whitespace skipped, split at the first whitespace run, the rest has its leading whitespace dropped
    /// (the remainder keeps trailing whitespace; callers pass a stripped string).
    static func splitFirst(_ s: [Unicode.Scalar]) -> (first: [Unicode.Scalar], rest: [Unicode.Scalar]?) {
        var i = 0
        while i < s.count, isSpace(s[i]) { i += 1 }
        let start = i
        while i < s.count, !isSpace(s[i]) { i += 1 }
        let first = Array(s[start ..< i])
        var j = i
        while j < s.count, isSpace(s[j]) { j += 1 }
        return (first, j < s.count ? Array(s[j...]) : nil)
    }

    /// `str.lower()`: the full (SpecialCasing) lowercase mapping per code point, plus the one contextual rule Python implements, the
    /// final sigma (U+03A3 -> U+03C2 when preceded by a cased letter and not followed by one, case-ignorable code points skipped).
    static func lower(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        out.reserveCapacity(s.count)
        for (i, c) in s.enumerated() {
            if c.value == 0x3A3 {
                var j = i - 1
                while j >= 0, s[j].properties.isCaseIgnorable { j -= 1 }
                var final = j >= 0 && s[j].properties.isCased
                if final {
                    j = i + 1
                    while j < s.count, s[j].properties.isCaseIgnorable { j += 1 }
                    final = !(j < s.count && s[j].properties.isCased)
                }
                out.append(Unicode.Scalar(final ? 0x3C2 : 0x3C3)!)
            } else {
                out.append(contentsOf: c.properties.lowercaseMapping.unicodeScalars)
            }
        }
        return out
    }

    static func replace(_ s: [Unicode.Scalar], _ old: String, _ new: String) -> [Unicode.Scalar] {
        let o = Array(old.unicodeScalars), n = Array(new.unicodeScalars)
        var out: [Unicode.Scalar] = []
        out.reserveCapacity(s.count)
        var i = 0
        while i < s.count {
            if i + o.count <= s.count, Array(s[i ..< i + o.count]) == o {
                out.append(contentsOf: n)
                i += o.count
            } else {
                out.append(s[i])
                i += 1
            }
        }
        return out
    }

    static func string(_ s: [Unicode.Scalar]) -> String {
        var v = String.UnicodeScalarView()
        v.append(contentsOf: s)
        return String(v)
    }
}

private extension Unicode.Scalar {
    static let star: Unicode.Scalar = "*"
    static let newline: Unicode.Scalar = "\n"
}

// MARK: - MiniMaxPrompt

public enum MiniMaxPrompt {
    public static let imStart = "<|im_start|>", imEnd = "<|im_end|>"
    public static let captionStart = "<|caption_start|>", captionEnd = "<|caption_end|>"
    public static let lyricsStart = "<|lyrics_start|>", lyricsEnd = "<|lyrics_end|>"
    public static let audioStart = "<|audio_start|>"
    public static let audioEndTokenID = 151_670
    public static let audioCFGTokenID = 151_654
    public static let audioCodeOffset = 151_675
    public static let semanticVocabSize = 16_384
    public static let maxPromptTokens = 5_000

    /// `_clean_caption` (encoders.py:54-77).
    public static func cleanCaption(_ caption: String) -> String {
        // `<|([^|]*)|>` -> `a is b` for two or more words, else the inner text. Scan: `<|`, then non-`|` characters, then `|>`
        // (`[^|]*` cannot cross a `|`, so the first `|` after `<|` must be followed by `>`).
        let src = Array(caption.unicodeScalars)
        var text: [Unicode.Scalar] = []
        var i = 0
        while i < src.count {
            if src[i] == "<", i + 1 < src.count, src[i + 1] == "|" {
                var j = i + 2
                while j < src.count, src[j] != "|" { j += 1 }
                if j + 1 < src.count, src[j] == "|", src[j + 1] == ">" {
                    let inner = Array(PyStr.strip(src[(i + 2) ..< j]))
                    let (first, rest) = PyStr.splitFirst(inner)
                    if let rest { text.append(contentsOf: first + Array(" is ".unicodeScalars) + rest) } else { text.append(contentsOf: inner) }
                    i = j + 2
                    continue
                }
            }
            text.append(src[i])
            i += 1
        }
        var lines: [[Unicode.Scalar]] = []
        for raw in PyStr.splitlines(text) {
            var line = raw
            line = dropHeading(line)
            line = dropBullet(line, allowed: ["*", "+", "-"])
            line = dropBullet(line, allowed: ["*"])
            while contains2Stars(line) {
                let updated = unwrapBold(line)
                if updated == line { break }
                line = updated
            }
            line = unwrapItalic(line)
            lines.append(PyStr.rstrip(line))
        }
        var joined: [Unicode.Scalar] = []
        for (k, l) in lines.enumerated() {
            if k > 0 { joined.append("\n") }
            joined.append(contentsOf: l)
        }
        joined = dropRules(joined)
        joined = PyStr.replace(joined, "• ", "")
        joined = PyStr.replace(joined, "    ", "")
        return PyStr.string(collapseNewlines(joined))
    }

    /// `^\s{0,3}#{1,6}\s+` -> "" . At most three leading whitespace characters, one to six `#`, then whitespace (greedy, all consumed).
    static func dropHeading(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var i = 0
        while i < s.count, i < 3, PyStr.isSpace(s[i]) { i += 1 }
        var h = 0
        while i + h < s.count, s[i + h] == "#" { h += 1 }
        guard h >= 1, h <= 6 else { return s }
        var j = i + h
        guard j < s.count, PyStr.isSpace(s[j]) else { return s }
        while j < s.count, PyStr.isSpace(s[j]) { j += 1 }
        return Array(s[j...])
    }

    /// `^\s*[<allowed>]\s+` -> "" (`\s*` greedy: the bullet must follow the whole leading whitespace run).
    static func dropBullet(_ s: [Unicode.Scalar], allowed: Set<Unicode.Scalar>) -> [Unicode.Scalar] {
        var i = 0
        while i < s.count, PyStr.isSpace(s[i]) { i += 1 }
        guard i < s.count, allowed.contains(s[i]) else { return s }
        var j = i + 1
        guard j < s.count, PyStr.isSpace(s[j]) else { return s }
        while j < s.count, PyStr.isSpace(s[j]) { j += 1 }
        return Array(s[j...])
    }

    static func contains2Stars(_ s: [Unicode.Scalar]) -> Bool {
        var i = 0
        while i + 1 < s.count {
            if s[i] == .star, s[i + 1] == .star { return true }
            i += 1
        }
        return false
    }

    /// `re.sub(r"\*\*([^*]+)\*\*", r"\1", line)`: `**`, one or more non-`*`, `**`; the scan restarts one character after a failed start.
    static func unwrapBold(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            if i + 1 < s.count, s[i] == .star, s[i + 1] == .star {
                var j = i + 2
                while j < s.count, s[j] != .star { j += 1 }
                if j > i + 2, j + 1 < s.count, s[j] == .star, s[j + 1] == .star {
                    out.append(contentsOf: s[(i + 2) ..< j])
                    i = j + 2
                    continue
                }
            }
            out.append(s[i])
            i += 1
        }
        return out
    }

    /// `re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", line)`: the look-behind and look-ahead read the ORIGINAL string.
    static func unwrapItalic(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            if s[i] == .star, i == 0 || s[i - 1] != .star {
                var j = i + 1
                while j < s.count, s[j] != .star, s[j] != .newline { j += 1 }
                if j > i + 1, j < s.count, s[j] == .star, j + 1 == s.count || s[j + 1] != .star {
                    out.append(contentsOf: s[(i + 1) ..< j])
                    i = j + 1
                    continue
                }
            }
            out.append(s[i])
            i += 1
        }
        return out
    }

    /// `re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)`. `\s` also matches `\n`, so a match can start on an empty line and end
    /// before a later newline. Outcome of the backtracking: `\s*` takes the whole whitespace run (only then does a rule character follow), the
    /// rule run is taken whole (a shorter one would be followed by a rule character, never by `$`), and the trailing `\s*` gives back
    /// characters until `$` holds (end of text or before a `\n`): the longest such length wins.
    static func dropRules(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        var i = 0
        var lastCopied = 0
        func isRule(_ c: Unicode.Scalar) -> Bool { c == "-" || c == "*" || c == "_" }
        while i <= s.count {
            if i == 0 || s[i - 1] == .newline {
                var p = i
                while p < s.count, PyStr.isSpace(s[p]) { p += 1 }
                var r = p
                while r < s.count, isRule(s[r]) { r += 1 }
                if r - p >= 3 {
                    var m = r
                    while m < s.count, PyStr.isSpace(s[m]) { m += 1 }
                    var end = m
                    var found = false
                    while end >= r {
                        if end == s.count || s[end] == .newline { found = true; break }
                        end -= 1
                    }
                    if found {
                        out.append(contentsOf: s[lastCopied ..< i])
                        lastCopied = end
                        i = end
                        if i == s.count { break }
                        continue
                    }
                }
            }
            i += 1
        }
        out.append(contentsOf: s[lastCopied...])
        return out
    }

    /// `re.sub(r"\n{2,}", "\n", text)`.
    static func collapseNewlines(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            if s[i] == .newline {
                var j = i
                while j < s.count, s[j] == .newline { j += 1 }
                out.append("\n")
                i = j
            } else {
                out.append(s[i])
                i += 1
            }
        }
        return out
    }

    /// `_normalize_lyrics` (encoders.py:80-91).
    public static func normalizeLyrics(_ lyrics: String) -> String {
        let src = Array(lyrics.unicodeScalars)
        var lines: [[Unicode.Scalar]] = [[]]
        for c in src {
            if c == .newline { lines.append([]) } else { lines[lines.count - 1].append(c) }
        }
        var joined: [Unicode.Scalar] = []
        for (k, line) in lines.enumerated() {
            if k > 0 { joined.append("\n") }
            if let end = leadingTagsEnd(line) {
                // group(1) starts at the first `[` (after `[ \t]*`) and ends after the trailing `[ \t]*` of the last tag
                var a = 0
                while a < line.count, line[a] == " " || line[a] == "\t" { a += 1 }
                joined.append(contentsOf: PyStr.strip(line[a ..< end]))
            } else {
                joined.append(contentsOf: line)
            }
        }
        var text = PyStr.replace(joined, "] ", "]\n")
        text = PyStr.replace(text, " [", "\n[")
        text = PyStr.replace(text, " ^ ", "\n")
        text = lowerTags(text)
        return "[start]\n" + PyStr.string(text)
    }

    /// `^[ \t]*((?:\[[^\]]+\][ \t]*)+)` -> end of the match (nil when the line does not start with a tag). A tag ends at the FIRST `]`
    /// after its `[`, and needs at least one character between.
    static func leadingTagsEnd(_ line: [Unicode.Scalar]) -> Int? {
        var i = 0
        while i < line.count, line[i] == " " || line[i] == "\t" { i += 1 }
        var end: Int?
        while i < line.count, line[i] == "[" {
            var j = i + 1
            while j < line.count, line[j] != "]" { j += 1 }
            guard j < line.count, j > i + 1 else { break }
            i = j + 1
            while i < line.count, line[i] == " " || line[i] == "\t" { i += 1 }
            end = i
        }
        return end
    }

    /// `re.sub(r"\[([^\]]+)\]", lambda m: "[" + m.group(1).lower() + "]", text)`.
    static func lowerTags(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            if s[i] == "[" {
                var j = i + 1
                while j < s.count, s[j] != "]" { j += 1 }
                if j < s.count, j > i + 1 {
                    out.append("[")
                    out.append(contentsOf: PyStr.lower(Array(s[(i + 1) ..< j])))
                    out.append("]")
                    i = j + 1
                    continue
                }
            }
            out.append(s[i])
            i += 1
        }
        return out
    }

    /// The assembled text (encoders.py:207-210), before tokenization.
    public static func assemble(prompt: String, lyrics: String) -> String {
        "\(imStart)\(captionStart)\(cleanCaption(prompt))\(captionEnd)\(lyricsStart)\(normalizeLyrics(lyrics))\(lyricsEnd)\(imEnd)\(audioStart)"
    }

    /// The unconditional row (encoders.py:216-217): every token except the first and the last two replaced by `<|audio_cfg|>`.
    public static func unconditionalIDs(_ ids: [Int]) -> [Int] {
        guard ids.count > 3 else { return ids }
        var u = ids
        for i in 1 ..< ids.count - 2 { u[i] = audioCFGTokenID }
        return u
    }

    /// `check_inputs` of the text encoder block: both strings must be non-empty after `strip()`.
    public static func validate(prompt: String, lyrics: String) throws {
        if PyStr.strip(Array(prompt.unicodeScalars)[...]).isEmpty {
            throw QMCError.invalid("`prompt` (the music description) must be a non-empty string")
        }
        if PyStr.strip(Array(lyrics.unicodeScalars)[...]).isEmpty { throw QMCError.invalid("`lyrics` must be a non-empty string") }
    }
}

// MARK: - Tokenizer

public struct MiniMaxPromptIDs: Equatable, Sendable {
    public let conditional: [Int]
    public let unconditional: [Int]
    public var count: Int { conditional.count }
}

/// The checkpoint's Qwen2 byte-level BPE tokenizer (`tokenizer/` of the model): no BOS, the 32 added tokens parsed as special tokens.
public struct MiniMaxTokenizer {
    let tokenizer: any Tokenizer

    /// `files` holds `tokenizer.json` and `tokenizer_config.json` at `prefix` (`"tokenizer/"` in the published layout).
    public init(_ files: ModelFiles, prefix: String = "tokenizer/") throws {
        tokenizer = try TokenizerLoading.tokenizer(files, prefix: prefix)
    }

    public func encode(_ text: String) -> [Int] { tokenizer.encode(text: text, addSpecialTokens: false) }

    /// Assemble, tokenize and build the CFG pair; more than 5000 tokens is the reference's `ValueError`.
    public func ids(prompt: String, lyrics: String) throws -> MiniMaxPromptIDs {
        try MiniMaxPrompt.validate(prompt: prompt, lyrics: lyrics)
        let ids = encode(MiniMaxPrompt.assemble(prompt: prompt, lyrics: lyrics))
        if ids.count > MiniMaxPrompt.maxPromptTokens {
            throw QMCError.invalid("The assembled prompt has \(ids.count) tokens; the maximum is \(MiniMaxPrompt.maxPromptTokens)")
        }
        return MiniMaxPromptIDs(conditional: ids, unconditional: MiniMaxPrompt.unconditionalIDs(ids))
    }
}

// MARK: - Frame / window arithmetic

/// The integer arithmetic between the autoregressive frames (25 Hz) and the Flow-VAE latents (44100 / 512 Hz), windows and crops.
public enum MiniMaxFrames {
    public static let inputSamplingRate = 24_000.0, inputHop = 960.0
    public static let outputSamplingRate = 44_100.0, outputHop = 512.0
    public static let frameRate = inputSamplingRate / inputHop  // 25.0
    public static let maxFrames = 9_000
    public static let chunkFrames = 200, chunkHop = 100
    public static let overlapLatents = 172
    public static let cropLeftLatents = 86, cropRightLatents = 344 - 86
    public static let latentHop = 512, samplingRate = 44_100

    /// `min(int(audio_duration * frame_rate), 9000)`; zero is the reference's `ValueError`.
    public static func maxFrames(seconds: Double) throws -> Int {
        guard seconds > 0 else { throw QMCError.invalid("`audio_duration` must be positive, got \(seconds)") }
        let n = min(Int(seconds * frameRate), maxFrames)
        guard n > 0 else { throw QMCError.invalid("`audio_duration` \(seconds) is shorter than one audio frame (1 / \(frameRate) s)") }
        return n
    }

    /// `[0] if F <= 200 else list(range(0, F - 100, 100))` (before_denoise.py:67-69).
    public static func chunkStarts(frames: Int) -> [Int] {
        frames <= chunkFrames ? [0] : Array(stride(from: 0, to: frames - chunkHop, by: chunkHop))
    }

    /// The frames `[start, min(start + 200, F))` of window `k`.
    public static func window(_ k: Int, frames: Int) -> Range<Int> {
        let s = chunkStarts(frames: frames)[k]
        return s ..< min(s + chunkFrames, frames)
    }

    /// `max(1, int(T * 44100 / 24000 * 960 / 512))` in Python float arithmetic, left to right.
    public static func latentLength(frames t: Int) -> Int {
        max(1, Int(Double(t) * outputSamplingRate / inputSamplingRate * inputHop / outputHop))
    }

    /// `F.interpolate(x, size: L, mode: "nearest")` source index per output position: `min(floor(i * (T / L)), T - 1)` with the scale in
    /// float32 (torch computes it as `float(T) / L`); equal sizes map to the identity and an exact doubling to `i >> 1`.
    public static func nearestIndices(from t: Int, to l: Int) -> [Int] {
        if t == l { return Array(0 ..< l) }
        if l == 2 * t { return (0 ..< l).map { $0 >> 1 } }
        let scale = Float(t) / Float(l)
        return (0 ..< l).map { min(Int((Float($0) * scale).rounded(.down)), t - 1) }
    }

    /// Overlap of a window with the previous window's carry: `min(previous latent length, this window's latent length)` (0 for the first).
    public static func overlap(previousLatents: Int?, windowLatents: Int) -> Int {
        previousLatents.map { min($0, windowLatents) } ?? 0
    }

    /// The carry kept after a window of `l` latents: `[max(0, l - 344), max(start, l - 172))` (denoise.py:206-208).
    public static func carryRange(latents l: Int) -> Range<Int> {
        let s = max(0, l - 2 * overlapLatents)
        return s ..< max(s, l - overlapLatents)
    }

    /// Waveform samples kept of window `k` of `n` with `l` latents: `[left, 512 * l - right)` (decoders.py:84-87).
    public static func keptSamples(window k: Int, of n: Int, latents l: Int) -> Range<Int> {
        let total = l * latentHop
        let left = k == 0 ? 0 : cropLeftLatents * latentHop
        let right = k == n - 1 ? 0 : cropRightLatents * latentHop
        return left ..< (total - right)
    }
}

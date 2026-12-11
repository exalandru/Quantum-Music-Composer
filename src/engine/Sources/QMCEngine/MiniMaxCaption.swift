import Foundation

// MiniMax Music 3 request rules ported from QMC 0.3 (`engines/minimax.py`): what the caption and the lyrics become for the model.
extension MiniMax {
    /// What a song without words is asked for with: the structure, and nothing to sing (0.3 `INSTRUMENTAL_LYRICS`).
    public static let instrumentalLyrics = "[Intro]\n\n[Verse]\n\n[Pre-Chorus]\n\n[Chorus]\n\n[Bridge]\n\n[Chorus]\n\n[Outro]"

    /// Tempo and key in the form the model was trained on (0.3 `caption_with_hints`).
    public static func captionWithHints(prompt: String, bpm: Int?, key: String?, instrumental: Bool) -> String {
        let base = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        var hints: [String] = []
        if instrumental { hints.append("Instrumental, no vocals.") }
        func mentions(_ word: String) -> Bool { base.range(of: "\\b\(word)\\b", options: [.regularExpression, .caseInsensitive]) != nil }
        // A structured caption states its own tempo and key: appended hints would contradict it.
        if let bpm, !mentions("bpm") { hints.append("bpm is \(bpm).") }
        if let key, !key.isEmpty, !mentions("key") {
            let tonic = key.split(separator: " ", maxSplits: 1).first.map(String.init) ?? key
            let rest = key.split(separator: " ", maxSplits: 1).dropFirst().first.map(String.init) ?? ""
            hints.append("key is \(tonic), and scale is \(rest.isEmpty ? "major" : rest).")
        }
        if hints.isEmpty { return base }
        // In a structured caption they belong on the "Basic Attributes" line; in prose, last.
        if let r = basicAttributesLine(base) {
            var line = String(base[r])
            while line.last == " " || line.last == "\t" { line.removeLast() }
            return base.replacingCharacters(in: r, with: line + " " + hints.joined(separator: " "))
        }
        return ([base] + hints).joined(separator: base.contains("\n") ? "\n" : " ")
    }

    /// The first `Basic Attributes:` line anywhere in the text (a multi-line `^…$` match).
    static func basicAttributesLine(_ s: String) -> Range<String.Index>? {
        guard let re = try? NSRegularExpression(pattern: "^Basic Attributes:[^\\n]*$", options: [.anchorsMatchLines]),
              let m = re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) else { return nil }
        return Range(m.range, in: s)
    }
}

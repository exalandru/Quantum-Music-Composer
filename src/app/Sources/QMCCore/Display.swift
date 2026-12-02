import Foundation

/// Display rules shared with the 0.3 composer (`git show c25d628:src/dashboard/src/composer/lib.ts`).
public enum Display {
    /// What a take is called: its description, or for a structured caption the "Basic Attributes" line.
    public static func titleOf(prompt: String) -> String {
        let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        var line = text.components(separatedBy: "\n").first ?? ""
        if let r = text.range(of: #"(?m)^Basic Attributes:\s*(.+)$"#, options: .regularExpression) {
            let m = String(text[r])
            line = m.replacingOccurrences(of: #"^Basic Attributes:\s*"#, with: "", options: .regularExpression)
        }
        if line.isEmpty { line = "Lyrics only" }
        return line.count > 110 ? String(line.prefix(107)) + "…" : line
    }

    /// What the user typed, else what the planner wrote. Instrumentals with only `[instrumental]` have none.
    public static func lyricsOf(request: ComposeRequest, take: Take?) -> (text: String, written: Bool)? {
        let typed = request.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let written = (take?.meta["lyrics"]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let isMarker = written.lowercased() == "[instrumental]"
        let text = typed.isEmpty ? (isMarker ? "" : written) : typed
        return text.isEmpty ? nil : (text, typed.isEmpty)
    }

    /// Gradient hues of a seed's cover (`hsl(a 60% 38%)` → `hsl(b 65% 24%)`), as in 0.3 `gradient()`.
    public static func coverHues(seed: UInt64) -> (a: Int, b: Int) {
        // 0.3: Math.abs(Math.imul(seed, 2654435761)) >>> 0, with the seed taken as a JS number (imul uses its low 32 bits).
        let product = Int32(truncatingIfNeeded: Int64(truncatingIfNeeded: seed) &* 2654435761)
        let n = UInt32(truncatingIfNeeded: abs(Int64(product)))
        let a = Int(n % 360)
        let b = (a + 40 + Int((n >> 9) % 90)) % 360
        return (a, b)
    }

    /// A HeartMuLa song the model ended before the requested length ("ended at 1:11 of 2:00"), `nil` otherwise. The model ends a
    /// song itself with an end token; the length asked for is an upper bound. Shorter by under a second is not an early end (the
    /// engine writes whole 80 ms frames), and the other families write what was asked for.
    public static func earlyEnd(family: Family, requested: Double?, actual: Double?) -> String? {
        guard family == .heartmula, let requested, let actual, actual > 0, requested - actual >= 1 else { return nil }
        return "ended at \(Catalogue.clock(actual)) of \(Catalogue.clock(requested))"
    }

    /// The engine's stage ids as the feed words them: plan / encode / generate / diffuse / decode → Planning / Encoding /
    /// Composing / Diffusion / Decoding. Any other stage is capitalised as it comes.
    public static func stageLabel(_ stage: String?) -> String {
        guard let s = stage, !s.isEmpty else { return "Starting" }
        switch s.lowercased() {
        case "plan": return "Planning"
        case "encode": return "Encoding"
        case "generate": return "Composing"
        case "diffuse": return "Diffusion"
        case "decode": return "Decoding"
        default: return s.prefix(1).uppercased() + s.dropFirst()
        }
    }

    /// The queue pill's estimate: minutes rounded up, "< 1 min" under 30 s ("est. 1 min", "est. < 1 min").
    public static func queueEstimate(seconds: Double) -> String {
        seconds < 30 ? "est. < 1 min" : "est. \(Int((seconds / 60).rounded(.up))) min"
    }
}

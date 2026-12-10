import Foundation

/// The description limit of each music family, in characters (Python `len`: code points). One table for every prompt the engine
/// takes: the generate requests, the enhance request and the Enhance loop. The app keeps its own copy (`Catalogue.promptLimits`);
/// both test suites pin the same four numbers.
///
/// The numbers are the ones Stylus was trained to respect (QuantumStylus `scripts/teacher.py`, `QMC_MAX_CHARS`): ACE-Step's encoder
/// truncates at 256 tokens (about 900 characters), Stable Audio 3 at 256 T5Gemma tokens, HeartMuLa's tags are short, MiniMax Music 3
/// takes 5000 tokens. Reasons in QuantumStylus `docs/PLAN.md` "Per-model prompt limits".
public enum PromptLimits {
    public static let limits: [String: Int] = [
        "acestep": 900,
        "stableaudio3": 1250,
        "heartmula": 400,
        "minimax3": 4600,
    ]

    /// The limit of a family. Every caller has validated the family id first (`EnhanceRules.families`, the generate parsers).
    public static func limit(_ family: String) -> Int { limits[family]! }

    /// The "already as full as the limit allows" threshold of a family: 85 % of its limit, rounded down. At or above it the Enhance
    /// loop does not call the model.
    public static func full(_ family: String) -> Int { limit(family) * 85 / 100 }
}

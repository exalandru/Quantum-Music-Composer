import Foundation

/// Measured sizes and memory of one converted variant at one precision (keyed by the store's model id and variant through
/// `StoreModels.footprintVariant`; the recommendation of the Models sheet reads the peaks). Sources: `tools/bench/footprints-acestep.json`
/// (qmc-engine, release build, M3 Ultra 96 GB, 30 s with the planner, fresh process): `convertedBytes.{dit,shared}` and
/// `generate30s.peakFootprintGB` (kernel lifetime peak of `phys_footprint`); `tools/bench/footprints-stableaudio3.json`:
/// `convertedBytes.{dit,shared}` and `generate180s.peakFootprintGB` (the longest duration measured).
public struct AceFootprint: Equatable, Sendable {
    public var bits: Int
    /// Bytes of the converted DiT directory / of the converted shared directory (the sum of its manifest's files).
    public var ditBytes: Int64
    public var sharedBytes: Int64
    /// Peak memory footprint while generating, GB.
    public var peakGB: Double
}

public enum ModelFootprints {
    /// Memory that stays free for the rest of the Mac (macOS, the app, other apps).
    public static let headroomGB = 8.0

    /// variant -> bits -> footprint. Rounded from the measured JSON, nothing else.
    public static let acestep: [String: [Int: AceFootprint]] = [
        "turbo": [
            8: AceFootprint(bits: 8, ditBytes: 4_705_040_149, sharedBytes: 7_095_593_121, peakGB: 11.99),
            6: AceFootprint(bits: 6, ditBytes: 3_686_610_497, sharedBytes: 6_008_937_753, peakGB: 11.98),
        ],
        "sft": [
            8: AceFootprint(bits: 8, ditBytes: 4_705_040_265, sharedBytes: 7_095_593_051, peakGB: 12.99),
            6: AceFootprint(bits: 6, ditBytes: 3_686_610_607, sharedBytes: 6_008_937_803, peakGB: 11.98),
        ],
    ]

    /// Stable Audio 3 Medium. The shared part (T5Gemma encoder + SAME decoder) is the same size at every precision.
    public static let stableaudio3: [String: [Int: AceFootprint]] = [
        "medium": [
            8: AceFootprint(bits: 8, ditBytes: 1_487_805_584, sharedBytes: 1_418_188_225, peakGB: 5.18),
            6: AceFootprint(bits: 6, ditBytes: 1_142_168_686, sharedBytes: 1_418_188_201, peakGB: 4.81),
        ],
    ]

    /// HeartMuLa 3B happy-new-year (`tools/bench/footprints-heartmula.json`, M3 Ultra 96 GB): `convertedBytes.{lm,codec}` and
    /// `generate120s.peakFootprintGB` (the longest duration measured). The codec is fp32 on disk and loaded fp32 (P7c; 0.6.0 loaded it as bf16 and measured ~10.9 GB).
    public static let heartmula: [String: [Int: AceFootprint]] = [
        "happy-new-year": [
            8: AceFootprint(bits: 8, ditBytes: 4_938_786_713, sharedBytes: 6_292_288_077, peakGB: 13.68),
            6: AceFootprint(bits: 6, ditBytes: 4_156_287_129, sharedBytes: 6_292_288_163, peakGB: 13.86),
        ],
    ]

    /// MiniMax Music 3 (interim runtime): the Q8 GGUF files as downloaded (nothing is converted), and the child process's peak
    /// `phys_footprint` of the real 30 s run (P8: `done.peakFootprintGB`, M3 Ultra 96 GB, `tools/bench/footprints-minimax.json`). One precision only.
    /// The five Q8 / F32 GGUF files of `minimax-music3-gguf` (sizes of the files at the revision QMC 0.3 pinned, `d4f7a64`).
    public static let miniMaxQ8Bytes: Int64 = 12_822_947_200
    public static let miniMaxPeakGB = 13.58
    public static let minimax: [String: [Int: AceFootprint]] = [
        "music-3": [8: AceFootprint(bits: 8, ditBytes: miniMaxQ8Bytes, sharedBytes: 0, peakGB: miniMaxPeakGB)],
    ]

    static func table(_ variant: String) -> [Int: AceFootprint]? { acestep[variant] ?? stableaudio3[variant] ?? heartmula[variant] ?? minimax[variant] }

    public static func footprint(variant: String, bits: Int) -> AceFootprint? { table(variant)?[bits] }

    public enum Recommendation: Equatable, Sendable {
        case bits(Int)
        /// Not even 6 bits leaves the headroom: the peak that was measured at 6 bits.
        case doesNotFit(peakGB: Double)
    }

    /// 8 bits when its peak plus the headroom fits the RAM, else 6, else does-not-fit. `ramBytes` is the physical memory
    /// (a "96 GB" Mac has 96 x 2^30 bytes).
    public static func recommendation(variant: String, ramBytes: UInt64) -> Recommendation? {
        // MiniMax has one precision: when 8 does not fit there is no smaller one.
        guard let tbl = table(variant), let p8 = tbl[8], let p6 = tbl[6] ?? (variant == "music-3" ? p8 : nil) else { return nil }
        let ram = Double(ramBytes) / 1_073_741_824
        if p8.peakGB + headroomGB <= ram { return .bits(8) }
        if p6.peakGB + headroomGB <= ram { return .bits(6) }
        return .doesNotFit(peakGB: p6.peakGB)
    }

    /// "needs ~12 GB plus 8 GB kept free; this Mac has 16 GB".
    public static func doesNotFitSentence(peakGB: Double, ramBytes: UInt64) -> String {
        let ram = Int((Double(ramBytes) / 1_073_741_824).rounded())
        return "needs ~\(Int(peakGB.rounded())) GB plus \(Int(headroomGB)) GB kept free; this Mac has \(ram) GB"
    }
}

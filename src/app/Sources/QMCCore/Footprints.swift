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

    /// MiniMax-Music3 (store `minimax-music3`, engine family `minimax3`, `tools/bench/footprints-minimax.json`, M3 Ultra 96 GB): `ditBytes` = the
    /// variant's own files (`lm/` + `dit/`), `sharedBytes` = the files every variant shares (`depth/`, `cond/`, `vocoder/`, `tokenizer/`);
    /// `peakGB` = `generate*.peakFootprintGB` of the longest run measured, the process lifetime peak. q4 keeps the DiT at 6 bits.
    public static let minimax: [String: [Int: AceFootprint]] = [
        "music-3": [
            8: AceFootprint(bits: 8, ditBytes: 11_784_555_454, sharedBytes: 1_086_126_459, peakGB: 13.34),
            6: AceFootprint(bits: 6, ditBytes: 9_444_133_268, sharedBytes: 1_086_126_459, peakGB: 11.68),
            4: AceFootprint(bits: 4, ditBytes: 7_707_691_074, sharedBytes: 1_086_126_459, peakGB: 9.93),
        ],
    ]

    static func table(_ variant: String) -> [Int: AceFootprint]? { acestep[variant] ?? stableaudio3[variant] ?? heartmula[variant] ?? minimax[variant] }

    public static func footprint(variant: String, bits: Int) -> AceFootprint? { table(variant)?[bits] }

    public enum Recommendation: Equatable, Sendable {
        case bits(Int)
        /// Not even the smallest precision leaves the headroom: the peak that was measured at it (6 bits; 4 for MiniMax-Music3).
        case doesNotFit(peakGB: Double)
    }

    /// 8 bits when its peak plus the headroom fits the RAM, else 6, else does-not-fit. `ramBytes` is the physical memory
    /// (a "96 GB" Mac has 96 x 2^30 bytes).
    public static func recommendation(variant: String, ramBytes: UInt64) -> Recommendation? {
        guard let tbl = table(variant), let p8 = tbl[8], let p6 = tbl[6] else { return nil }
        let ram = Double(ramBytes) / 1_073_741_824
        if p8.peakGB + headroomGB <= ram { return .bits(8) }
        if p6.peakGB + headroomGB <= ram { return .bits(6) }
        // MiniMax-Music3 also has a 4-bit variant (the language model at 4 bits; clearly lossier)
        if let p4 = tbl[4] {
            return p4.peakGB + headroomGB <= ram ? .bits(4) : .doesNotFit(peakGB: p4.peakGB)
        }
        return .doesNotFit(peakGB: p6.peakGB)
    }
}

import Foundation

/// Measured sizes and memory of one converted ACE-Step variant at one precision. Source: `tools/bench/footprints-acestep.json`
/// (qmc-engine, release build, M3 Ultra 96 GB, 30 s with the planner, fresh process): `convertedBytes.{dit,shared}` and
/// `generate30s.peakFootprintGB` (kernel lifetime peak of `phys_footprint`).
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

    public static func footprint(variant: String, bits: Int) -> AceFootprint? { acestep[variant]?[bits] }

    public enum Recommendation: Equatable, Sendable {
        case bits(Int)
        /// Not even 6 bits leaves the headroom: the peak that was measured at 6 bits.
        case doesNotFit(peakGB: Double)
    }

    /// 8 bits when its peak plus the headroom fits the RAM, else 6, else does-not-fit. `ramBytes` is the physical memory
    /// (a "96 GB" Mac has 96 x 2^30 bytes).
    public static func recommendation(variant: String, ramBytes: UInt64) -> Recommendation? {
        guard let table = acestep[variant], let p8 = table[8], let p6 = table[6] else { return nil }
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

import AVFoundation
import Foundation

/// "Is this audio?" — the content checks of a finished take, pure functions on decoded samples. Used by the real-weight serve test; its
/// own unit tests (`AudioSanityTests`) run on synthetic buffers and need no weights. Test support only: the engine has no runtime caller.
enum AudioSanity {
    /// Below this RMS (about -46 dBFS) a take counts as silent. A real song is far above it; silence, a failed vocoder or a zeroed buffer is not.
    static let rmsFloor = 0.005
    /// A decoded sample outside [-1, 1] is clipped or broken (24-bit PCM and FLAC cannot represent it).
    static let peakCeiling = 1.0
    /// A signal whose largest and smallest sample are closer than this is constant (silence or a DC offset), whatever its level.
    static let minimumSpan: Float = 1e-6

    struct Report: Equatable {
        var count: Int
        var nonFinite: Int
        var rms: Double
        var peak: Double
        var span: Double
    }

    static func measure(_ samples: [Float]) -> Report {
        var nonFinite = 0, sum = 0.0, peak = 0.0
        var lo = Float.greatestFiniteMagnitude, hi = -Float.greatestFiniteMagnitude
        var finite = 0
        for s in samples {
            guard s.isFinite else { nonFinite += 1; continue }
            finite += 1
            let d = Double(s)
            sum += d * d
            peak = max(peak, abs(d))
            lo = min(lo, s); hi = max(hi, s)
        }
        return Report(count: samples.count, nonFinite: nonFinite, rms: finite > 0 ? (sum / Double(finite)).squareRoot() : 0, peak: peak,
                      span: finite > 0 ? Double(hi - lo) : 0)
    }

    /// What is wrong with these samples; empty means they look like audio.
    static func problems(_ samples: [Float]) -> [String] {
        let r = measure(samples)
        var out: [String] = []
        if r.count == 0 { return ["no samples"] }
        if r.nonFinite > 0 { out.append("\(r.nonFinite) sample(s) are NaN or infinite") }
        if r.peak > peakCeiling { out.append("peak \(r.peak) is outside [-1, 1]") }
        if r.rms < rmsFloor { out.append("RMS \(r.rms) is below the floor \(rmsFloor): silent") }
        if r.span < Double(minimumSpan) { out.append("the signal is constant") }
        return out
    }

    /// Interleaved samples of a 16/24/32-bit integer PCM WAV, scaled to [-1, 1); nil when it is not one.
    static func decodePCMWAV(_ d: Data) -> [Float]? {
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        guard d.count > 44, String(decoding: d[0 ..< 4], as: UTF8.self) == "RIFF" else { return nil }
        var o = 12
        var bits = 0, format = 0
        while o + 8 <= d.count {
            let id = String(decoding: d[o ..< o + 4], as: UTF8.self), size = u32(o + 4)
            if id == "fmt " { format = u16(o + 8); bits = u16(o + 22) }
            if id == "data" {
                guard format == 1, [16, 24, 32].contains(bits) else { return nil }
                let width = bits / 8
                let end = min(d.count, o + 8 + size)
                var out: [Float] = []
                out.reserveCapacity((end - o - 8) / width)
                var p = o + 8
                while p + width <= end {
                    var v: Int32 = 0
                    for b in 0 ..< width { v |= Int32(d[p + b]) << Int32(8 * (4 - width + b)) }   // left-justify into 32 bits (sign kept)
                    out.append(Float(Double(v) / 2147483648.0))
                    p += width
                }
                return out
            }
            o += 8 + size
        }
        return nil
    }

    /// Interleaved float samples of any audio file AVFoundation reads (the FLAC of the serve test).
    static func decodeFile(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: file.processingFormat.sampleRate,
                                   channels: file.processingFormat.channelCount, interleaved: false)!
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length)) else { return [] }
        try file.read(into: buffer)
        var out: [Float] = []
        let n = Int(buffer.frameLength)
        out.reserveCapacity(n * Int(format.channelCount))
        for i in 0 ..< n { for c in 0 ..< Int(format.channelCount) { out.append(buffer.floatChannelData![c][i]) } }
        return out
    }
}

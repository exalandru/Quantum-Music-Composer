import AVFoundation
import Foundation

public enum PeaksError: Error, LocalizedError, Equatable {
    case empty(String)
    case unreadable(String)
    public var errorDescription: String? {
        switch self {
        case .empty(let f): return "\(f) holds no audio"
        case .unreadable(let m): return m
        }
    }
}

/// The waveform the player draws: 200 values per take, computed once and kept as `peaks/<take-id>.json`
/// (`{"peaks": [...], "duration": seconds}`, the 0.3 file format).
public enum Peaks {
    public static let buckets = 200

    public enum Measure: Sendable {
        /// What 0.3 `peaks.py` computes: the RMS of each slice, scaled so the loudest slice is 1.
        case rms
        /// The largest absolute sample of each slice, scaled so the file's peak is 1.
        case maxAbs
    }

    public struct Result: Equatable, Sendable {
        public var peaks: [Double]
        public var duration: Double
    }

    /// Reads the file with AVFoundation (WAV, FLAC, …) in one pass.
    public static func compute(url: URL, buckets requested: Int = buckets, measure: Measure = .rms) throws -> Result {
        let file: AVAudioFile
        do { file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false) }
        catch { throw PeaksError.unreadable("\(url.lastPathComponent): \(error.localizedDescription)") }
        let frames = Int(file.length)
        let rate = file.processingFormat.sampleRate
        let channels = Int(file.processingFormat.channelCount)
        guard frames > 0, rate > 0, channels > 0 else { throw PeaksError.empty(url.lastPathComponent) }
        let n = min(requested, frames)
        // numpy: np.linspace(0, frames, n + 1).astype(int)
        let edges = (0...n).map { Int(Double($0) * Double(frames) / Double(n)) }

        var acc = [Double](repeating: 0, count: n)  // sum of squares, or max |x|
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 65536) else {
            throw PeaksError.unreadable("no buffer")
        }
        var position = 0
        var bin = 0
        while position < frames {
            do { try file.read(into: buffer, frameCount: 65536) }
            catch { throw PeaksError.unreadable("\(url.lastPathComponent): \(error.localizedDescription)") }
            let got = Int(buffer.frameLength)
            if got == 0 { break }
            guard let data = buffer.floatChannelData else { throw PeaksError.unreadable("no float data") }
            for f in 0..<got {
                let index = position + f
                while bin < n - 1 && index >= edges[bin + 1] { bin += 1 }
                for c in 0..<channels {
                    let x = Double(data[c][f])
                    switch measure {
                    case .rms: acc[bin] += x * x
                    case .maxAbs: acc[bin] = max(acc[bin], abs(x))
                    }
                }
            }
            position += got
        }
        var values = acc
        if measure == .rms {
            for i in 0..<n {
                let count = Double((edges[i + 1] - edges[i]) * channels)
                values[i] = count > 0 ? (acc[i] / count).squareRoot() : 0
            }
        }
        let top = values.max() ?? 0
        let scaled = values.map { top > 0 ? $0 / top : $0 }.map { ($0 * 1000).rounded() / 1000 }
        return Result(peaks: scaled, duration: (Double(frames) / rate * 1000).rounded() / 1000)
    }

    public static func write(_ r: Result, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let obj: [String: Any] = ["peaks": r.peaks, "duration": r.duration]
        try JSONSerialization.data(withJSONObject: obj).write(to: url, options: .atomic)
    }

    public static func read(from url: URL) -> Result? {
        guard let d = try? Data(contentsOf: url),
              let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any],
              let p = o["peaks"] as? [Double], !p.isEmpty else { return nil }
        return Result(peaks: p, duration: (o["duration"] as? Double) ?? 0)
    }

    /// The cached peaks of a take, computed (and cached) when there are none.
    @discardableResult
    public static func loadOrCompute(audio: URL, cache: URL) throws -> Result {
        if let r = read(from: cache) { return r }
        let r = try compute(url: audio)
        try write(r, to: cache)
        return r
    }
}

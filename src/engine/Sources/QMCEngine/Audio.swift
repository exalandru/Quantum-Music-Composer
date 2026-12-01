import AVFoundation
import Foundation

/// Output files of a take: 24-bit PCM WAV, or FLAC through AVFoundation. Both write to `url` exactly as given
/// (the caller passes `<out>.part` and renames).
public enum AudioFile {
    public static func writeWAV24(url: URL, interleaved: [Float], channels: Int, sampleRate: Int) throws {
        try WAV.write24(url: url, samples: interleaved, channels: channels, sampleRate: sampleRate)
    }

    /// 24-bit FLAC. `interleaved` is `[N, channels]` float32 in [-1, 1].
    public static func writeFLAC(url: URL, interleaved: [Float], channels: Int, sampleRate: Int) throws {
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatFLAC, AVSampleRateKey: Double(sampleRate), AVNumberOfChannelsKey: channels,
            AVLinearPCMBitDepthKey: 24,
        ]
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: AVAudioChannelCount(channels), interleaved: false) else {
            throw QMCError.config("cannot build the FLAC processing format")
        }
        // AVAudioFile derives the container from the file extension: a `.part` name comes out as CAF holding FLAC. It writes a real
        // `.flac` in the temp directory, which is then moved to `url` (the caller's `<out>.part`) and renamed by the caller.
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-\(UUID().uuidString).flac")
        defer { try? FileManager.default.removeItem(at: temp) }
        var file: AVAudioFile? = try AVAudioFile(forWriting: temp, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let frames = interleaved.count / channels
        let chunk = 1 << 15
        var start = 0
        while start < frames {
            let n = min(chunk, frames - start)
            guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { throw QMCError.config("FLAC buffer") }
            buf.frameLength = AVAudioFrameCount(n)
            for c in 0 ..< channels {
                let dst = buf.floatChannelData![c]
                for i in 0 ..< n { dst[i] = interleaved[(start + i) * channels + c] }
            }
            try file!.write(from: buf)
            start += n
        }
        file = nil  // closes and flushes the FLAC stream
        try? FileManager.default.removeItem(at: url)
        try FileManager.default.moveItem(at: temp, to: url)
    }
}

import XCTest
@testable import QMCCore

final class PeaksTests: XCTestCase {
    private func reference(_ wav: URL, _ mode: String) throws -> [Double] {
        let data = try Support.python("peaks_ref.py", [wav.path, mode])
        let o = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        return o["peaks"] as! [Double]
    }

    func testMatchesPythonReferenceForRMSAndMaxAbs() throws {
        let dir = try Support.tempDir()
        let wav = dir.appendingPathComponent("a.wav")
        // a swell with a loud burst in the middle; 12345 frames (not a multiple of 200)
        try Support.writeWAV(to: wav, frames: 12345) { i, n in
            let x = Double(i) / Double(n)
            let burst = (0.45..<0.5).contains(x) ? 1.5 : 1.0
            return 0.1 + 0.5 * x * sin(Double(i) * 0.37) * burst
        }
        for (measure, name) in [(Peaks.Measure.rms, "rms"), (.maxAbs, "maxabs")] {
            let got = try Peaks.compute(url: wav, measure: measure)
            let want = try reference(wav, name)
            XCTAssertEqual(got.peaks.count, 200)
            XCTAssertEqual(want.count, 200)
            XCTAssertEqual(got.peaks.max(), 1.0)
            var worst = 0.0
            for (a, b) in zip(got.peaks, want) { worst = max(worst, abs(a - b)) }
            XCTAssertLessThanOrEqual(worst, 0.002, "\(name): worst difference to the Python reference")
            XCTAssertEqual(got.duration, (12345.0 / 8000 * 1000).rounded() / 1000)
        }
    }

    func testShortFileAndSilenceAndEmpty() throws {
        let dir = try Support.tempDir()
        let short = dir.appendingPathComponent("short.wav")
        try Support.writeWAV(to: short, frames: 50) { i, _ in i % 2 == 0 ? 0.5 : -0.5 }
        XCTAssertEqual(try Peaks.compute(url: short).peaks.count, 50, "fewer frames than bins")
        let silent = dir.appendingPathComponent("silent.wav")
        try Support.writeWAV(to: silent, frames: 4000) { _, _ in 0 }
        XCTAssertEqual(try Peaks.compute(url: silent).peaks, [Double](repeating: 0, count: 200))
        let empty = dir.appendingPathComponent("empty.wav")
        try Support.writeWAV(to: empty, frames: 0) { _, _ in 0 }
        XCTAssertThrowsError(try Peaks.compute(url: empty))
        let bad = dir.appendingPathComponent("bad.wav")
        try Data("nope".utf8).write(to: bad)
        XCTAssertThrowsError(try Peaks.compute(url: bad))
    }

    func testCacheFileFormatMatches03() throws {
        let dir = try Support.tempDir()
        let wav = dir.appendingPathComponent("a.wav")
        try Support.writeWAV(to: wav, frames: 8000) { i, _ in sin(Double(i) * 0.1) }
        let cache = dir.appendingPathComponent("peaks/a.json")
        let r = try Peaks.loadOrCompute(audio: wav, cache: cache)
        let o = try JSONSerialization.jsonObject(with: Data(contentsOf: cache)) as! [String: Any]
        XCTAssertEqual((o["peaks"] as! [Double]).count, 200)
        XCTAssertEqual(o["duration"] as? Double, 1.0)
        try FileManager.default.removeItem(at: wav)  // second call must come from the cache
        XCTAssertEqual(try Peaks.loadOrCompute(audio: wav, cache: cache), r)
    }
}

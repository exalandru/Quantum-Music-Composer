import XCTest

/// The content checks of the serve test, on synthetic buffers: no weights, no engine, no GPU.
final class AudioSanityTests: XCTestCase {
    private func sine(_ n: Int = 44100, amplitude: Float = 0.3, hz: Float = 440) -> [Float] {
        (0 ..< n).map { amplitude * sin(2 * .pi * hz * Float($0) / 44100) }
    }

    func testASineIsAudio() {
        XCTAssertEqual(AudioSanity.problems(sine()), [])
        let r = AudioSanity.measure(sine(amplitude: 0.3))
        XCTAssertEqual(r.rms, 0.3 / 2.0.squareRoot(), accuracy: 0.001)
        XCTAssertEqual(r.peak, 0.3, accuracy: 0.001)
    }

    func testSilenceIsRefused() {
        let p = AudioSanity.problems([Float](repeating: 0, count: 44100))
        XCTAssertTrue(p.contains { $0.contains("silent") }, "\(p)")
        XCTAssertTrue(p.contains { $0.contains("constant") }, "\(p)")
    }

    func testVeryQuietNoiseIsSilentButAQuietSongIsNot() {
        XCTAssertFalse(AudioSanity.problems(sine(amplitude: 0.002)).isEmpty, "-60 dBFS is below the floor")
        XCTAssertEqual(AudioSanity.problems(sine(amplitude: 0.03)), [], "-30 dBFS is quiet but audible")
    }

    func testNaNAndInfinityAreRefused() {
        var withNaN = sine(); withNaN[100] = .nan
        XCTAssertTrue(AudioSanity.problems(withNaN).contains { $0.contains("NaN or infinite") })
        var withInf = sine(); withInf[7] = .infinity
        XCTAssertTrue(AudioSanity.problems(withInf).contains { $0.contains("NaN or infinite") })
        XCTAssertEqual(AudioSanity.measure(withNaN).nonFinite, 1)
        XCTAssertTrue(AudioSanity.problems([.nan, .nan]).contains { $0.contains("NaN or infinite") }, "all-NaN is not audio either")
    }

    func testAConstantOffsetIsRefusedEvenWhenLoud() {
        let dc = [Float](repeating: 0.5, count: 44100)
        let p = AudioSanity.problems(dc)
        XCTAssertEqual(p.count, 1, "\(p)")
        XCTAssertTrue(p[0].contains("constant"))
    }

    func testAClippedBufferIsRefused() {
        let p = AudioSanity.problems(sine(amplitude: 1.5))
        XCTAssertTrue(p.contains { $0.contains("outside [-1, 1]") }, "\(p)")
        XCTAssertEqual(AudioSanity.problems(sine(amplitude: 1.0)), [], "a full-scale sine is the limit, not over it")
    }

    func testNoSamples() {
        XCTAssertEqual(AudioSanity.problems([]), ["no samples"])
    }

    func testDecodingA24BitWAVGivesTheSamples() throws {
        // two frames of stereo: (+0.5, -0.5) and (max, min); written by hand
        func le24(_ v: Int32) -> [UInt8] { [UInt8(v & 0xff), UInt8((v >> 8) & 0xff), UInt8((v >> 16) & 0xff)] }
        let samples: [Int32] = [4_194_304, -4_194_304, 8_388_607, -8_388_608]
        let pcm = samples.flatMap(le24)
        func le32(_ v: Int) -> [UInt8] { (0 ..< 4).map { UInt8((v >> (8 * $0)) & 0xff) } }
        func le16(_ v: Int) -> [UInt8] { (0 ..< 2).map { UInt8((v >> (8 * $0)) & 0xff) } }
        var wav: [UInt8] = Array("RIFF".utf8) + le32(36 + pcm.count) + Array("WAVE".utf8)
        wav += Array("fmt ".utf8) + le32(16) + le16(1) + le16(2) + le32(44100) + le32(44100 * 6) + le16(6) + le16(24)
        wav += Array("data".utf8) + le32(pcm.count) + pcm
        let decoded = try XCTUnwrap(AudioSanity.decodePCMWAV(Data(wav)))
        XCTAssertEqual(decoded.count, 4)
        XCTAssertEqual(decoded[0], 0.5, accuracy: 1e-6); XCTAssertEqual(decoded[1], -0.5, accuracy: 1e-6)
        XCTAssertEqual(decoded[2], 1.0, accuracy: 1e-6); XCTAssertEqual(decoded[3], -1.0, accuracy: 1e-6)
        XCTAssertNil(AudioSanity.decodePCMWAV(Data("not a wav file at all, not a wav file at all!!".utf8)))
    }
}

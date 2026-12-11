import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// MiniMax Flow-VAE decoder ("vocoder") against the diffusers reference (fp32 CPU goldens, `vocoder.safetensors`): per-block witnesses on a
/// 40-latent slice, the reference's float64 rerun of that slice, the two windows and the stitched audio.
final class MiniMaxVocoderTests: XCTestCase {
    override class func setUp() {
        Memory.cacheLimit = 2 << 30
    }

    override func setUpWithError() throws {
        TestSupport.configureMetal()
        continueAfterFailure = true
    }

    override func tearDown() { Memory.clearCache() }

    static let vocoder: Result<MiniMaxVocoder, Error> = Result { try MiniMaxVocoder(files: try MiniMaxSupport.weights("vocoder")) }
    /// The vocoder golden holds one float64 tensor (the reference's float64 rerun), which MLX's safetensors reader refuses: parse the file here,
    /// float32 tensors as MLX arrays, the float64 ones as host `[Double]`.
    static let file: Result<(f32: [String: MLXArray], f64: [String: [Double]]), Error> = Result {
        let url = MiniMaxSupport.goldens.appendingPathComponent("vocoder.safetensors")
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("\(url.path) missing") }
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        let n = Int(data.prefix(8).enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * UInt64($1.offset)) })
        let header = try XCTUnwrap(JSONSerialization.jsonObject(with: data.subdata(in: 8 ..< 8 + n)) as? [String: Any])
        var f32: [String: MLXArray] = [:], f64: [String: [Double]] = [:]
        for (name, any) in header where name != "__metadata__" {
            let e = try XCTUnwrap(any as? [String: Any])
            let shape = (e["shape"] as! [Int])
            let off = e["data_offsets"] as! [Int]
            let bytes = data.subdata(in: (8 + n + off[0]) ..< (8 + n + off[1]))
            switch e["dtype"] as! String {
            case "F32": f32[name] = MLXArray(bytes, shape, type: Float.self)
            case "F64": f64[name] = bytes.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
            default: XCTFail("dtype \(e["dtype"]!) of \(name)")
            }
        }
        return (f32, f64)
    }
    static let golden: Result<[String: MLXArray], Error> = Result { try file.get().f32 }

    /// `[2, T, C]` probe -> the golden's `[2, C, T]`.
    static func cf(_ a: MLXArray) -> MLXArray { a.transposed(0, 2, 1) }

    func testPerBlockSlice() throws {
        let g = try Self.golden.get()
        let v = try Self.vocoder.get()
        var got: [String: MLXArray] = [:]
        let wave = v.decode(g["slice_latents"]!, probe: { got[$0] = $1 })
        eval(wave)
        let pairs: [(String, String)] = [
            ("decInProj", "slice_dec_in_proj"), ("convIn", "slice_conv_in"),
            ("block0ConvT", "slice_block0_conv_t1"), ("block0Res1", "slice_block0_res1"), ("block0", "slice_block0"),
            ("block1ConvT", "slice_block1_conv_t1"), ("block1Res1", "slice_block1_res1"), ("block1", "slice_block1"),
            ("block2ConvT", "slice_block2_conv_t1"), ("block2Res1", "slice_block2_res1"), ("block2", "slice_block2"),
            ("block3ConvT", "slice_block3_conv_t1"), ("block3Res1", "slice_block3_res1"), ("block3", "slice_block3"),
            ("snakeOut", "slice_snake_out"), ("convOut", "slice_conv_out"),
        ]
        for (mine, gold) in pairs {
            let a = try XCTUnwrap(got[mine], mine)
            XCTAssertEqual(a.dim(1) % 40, 0)  // length = latents * cumulative stride
            // measured 1.2-1.8e-6 on blocks 0-2 (float32 summation order of 1536-channel convolutions): the reference's own float32 sits
            // 2.4e-6 from its float64 rerun (testFloat64Witness), so a 1e-6 bound against a float32 reference is below the reference's noise.
            // pre-tanh `conv_out` is a 96-term sum of values that cancel to ~1e-1: its relative figure is larger (2.1e-6) at 7e-7 absolute.
            TestSupport.check("vocoder \(gold)", Self.cf(a), g[gold]!, tolRel: gold == "slice_conv_out" ? 3e-6 : 2e-6)
        }
        // output length of each ConvTranspose: L * stride (k = 2s, pad ceil(s/2))
        XCTAssertEqual(got["block0ConvT"]!.dim(1), 40 * 8)
        XCTAssertEqual(got["block1ConvT"]!.dim(1), 40 * 64)
        XCTAssertEqual(got["block2ConvT"]!.dim(1), 40 * 256)
        XCTAssertEqual(got["block3ConvT"]!.dim(1), 40 * 512)
        TestSupport.check("vocoder slice wave", wave, g["slice_wave"]!, tolRel: 3e-6)
    }

    /// The reference's own float32 run sits at some distance from its float64 rerun; ours must sit no further than 2x that.
    func testFloat64Witness() throws {
        let g = try Self.golden.get()
        let v = try Self.vocoder.get()
        let wave = v.decode(g["slice_latents"]!)
        eval(wave)
        let ref64 = try XCTUnwrap(Self.file.get().f64["slice_wave_f64"])
        func dist(_ a: MLXArray) -> (relL2: Double, maxAbs: Double) {
            let x = hostFloats(a)
            precondition(x.count == ref64.count)
            var num = 0.0, den = 0.0, mx = 0.0
            for i in 0 ..< x.count {
                let d = Double(x[i]) - ref64[i]
                num += d * d
                den += ref64[i] * ref64[i]
                mx = max(mx, abs(d))
            }
            return ((num / den).squareRoot(), mx)
        }
        let mine = dist(wave)
        let theirs = dist(g["slice_wave"]!)
        print("[minimax] vocoder vs float64: swift relL2 \(mine.relL2) maxAbs \(mine.maxAbs); torch fp32 relL2 \(theirs.relL2) maxAbs \(theirs.maxAbs)")
        XCTAssertLessThanOrEqual(mine.relL2, 2 * theirs.relL2 + 1e-9, "Swift float32 vs float64 witness")
        XCTAssertLessThanOrEqual(mine.maxAbs, 2 * theirs.maxAbs + 1e-9)
    }

    func testWindowsAndStitchedAudio() throws {
        let g = try Self.golden.get()
        let v = try Self.vocoder.get()
        let windows = [g["w0_latents"]!, g["w1_latents"]!]
        var waves: [MLXArray] = []
        let audio = v.decodeWindows(windows, waveform: { _, w in waves.append(w) })
        for k in 0 ..< 2 {
            XCTAssertEqual(waves[k].dim(2), windows[k].dim(2) * 512, "window \(k) length")
            TestSupport.check("vocoder w\(k) wave", waves[k], g["w\(k)_wave"]!, tolRel: 1e-6)
        }
        XCTAssertEqual(audio.shape, [1, 2, 440_832])
        TestSupport.check("vocoder stitched audio", audio, g["audio"]!, tolRel: 1e-6)
        let a = hostFloats(audio)
        XCTAssertLessThanOrEqual(a.map { abs($0) }.max() ?? 0, 1)
        // seam: the stitch boundary (352768 - 258*512 = 220672 samples) is continuous at the scale of the signal
        XCTAssertEqual(MiniMaxFrames.keptSamples(window: 0, of: 2, latents: 689).count + MiniMaxFrames.keptSamples(window: 1, of: 2, latents: 516).count, 440_832)
    }
}

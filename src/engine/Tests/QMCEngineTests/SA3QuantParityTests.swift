import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Converted SA3 weights (`qmc-engine convert --family stableaudio3`, fixtures under `QMC_CONVERTED_ROOT`) against the fp32 goldens.
/// Reference = the raw checkpoint at fp32 (what SA3ParityTests holds the port to); the bounds are 1.5 x the measured relL2 of
/// that bit width, rounded up to two significant digits (as P4 did for ACE-Step). PORT-NOTES.md has the table.
final class SA3QuantParityTests: XCTestCase {
    override func setUpWithError() throws { TestSupport.configureMetal() }

    /// `<root>/sa3-<bits>/{dit,shared}`, converted on first use.
    static func fixture(bits: Int) throws -> (dit: URL, shared: URL) {
        let root = TestSupport.convertedRoot.appendingPathComponent("sa3-\(bits)")
        let (d, s) = (root.appendingPathComponent("dit"), root.appendingPathComponent("shared"))
        if FileManager.default.fileExists(atPath: d.appendingPathComponent(QMCModelManifest.fileName).path),
           FileManager.default.fileExists(atPath: s.appendingPathComponent(QMCModelManifest.fileName).path) { return (d, s) }
        let free = (try? FileManager.default.attributesOfFileSystem(forPath: TestSupport.convertedRoot.deletingLastPathComponent().path)[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
        if free < 60_000_000_000 { throw XCTSkip("less than 60 GB free on the converted volume") }
        let r = try SA3Converter.convert(SA3ConvertRequest(snapshot: try SA3Support.snapshot(), bits: bits, out: root, part: .all))
        print("CONVERT sa3 \(bits) bit: \(r.bytes) bytes in \(String(format: "%.1f", r.seconds)) s, MLX peak \(String(format: "%.2f", r.peakMemoryGB)) GB")
        return (d, s)
    }

    /// The product layout of a converted fixture: the store job form built from its directories, then `SA3WeightLayout.job`.
    static func layout(dit d: URL, shared s: URL) throws -> SA3WeightLayout {
        let bits = try QMCModelManifest.read(from: d).bits
        return try SA3WeightLayout.job(JobFixtures.jobWeights(JobFixtures.sa3(dit: d, shared: s, bits: bits)))
    }

    /// (velocity step 0, velocity step 3, solve) bounds per bit width, case a, fp32 compute on the converted DiT.
    static let ditBounds: [Int: (v0: Double, v3: Double, solve: Double)] = [8: (0.041, 0.045, 0.28), 6: (0.12, 0.099, 0.58)]

    func testConvertedDiT() throws {
        var measured: [Int: (Double, Double, Double)] = [:]
        let g = try SA3Support.golden("a.safetensors")
        let info = try SA3Support.caseInfo("a")
        for bits in [8, 6] {
            let (d, s) = try Self.fixture(bits: bits)
            let layout = try Self.layout(dit: d, shared: s)
            XCTAssertEqual(layout.bits, bits)
            let dit = try SA3DiT.load(files: layout.ditFiles, weightDType: layout.weightDType, precision: .fp32)
            let cond = SA3Support.ditCondition(dit, g)
            let v0 = dit.velocity(g["dit.step0.x"]!, t: 1, condition: cond, valid: info.valid)
            let v3 = dit.velocity(g["dit.step3.x"]!, t: hostFloats(g["dit.step3.t"]!)[0], condition: cond, valid: info.valid)
            let x = try SA3Sampler.pingPong(
                dit: dit, condition: cond, noise: g["noise.init"]!, sigmas: SA3Sampler.sigmas(steps: info.steps), valid: info.valid, noise: { g["noise.step\($0)"]! })
            let r0 = TestSupport.rel(v0, g["dit.step0.out"]!), r3 = TestSupport.rel(v3, g["dit.step3.out"]!), rs = TestSupport.rel(x, g["latents"]!)
            measured[bits] = (r0.relL2, r3.relL2, rs.relL2)
            let b = Self.ditBounds[bits]!
            TestSupport.log("DiT \(bits)-bit velocity step 0", r0, tolRel: b.v0)
            TestSupport.log("DiT \(bits)-bit velocity step 3", r3, tolRel: b.v3)
            TestSupport.log("DiT \(bits)-bit solve final latents", rs, tolRel: b.solve)
            XCTAssertLessThanOrEqual(r0.relL2, b.v0)
            XCTAssertLessThanOrEqual(r3.relL2, b.v3)
            XCTAssertLessThanOrEqual(rs.relL2, b.solve)
        }
        // a loader that ignored the bit width would pass the bounds above: 6 bits must sit further from the reference than 8 bits
        XCTAssertGreaterThan(measured[6]!.0, measured[8]!.0)
        XCTAssertGreaterThan(measured[6]!.1, measured[8]!.1)
    }

    /// The converted 8-bit DiT equals quantizing the raw checkpoint at load (same rule, same bits): bit-identical velocity.
    func testConvertedEqualsAtLoadQuantization() throws {
        let g = try SA3Support.golden("a.safetensors")
        let info = try SA3Support.caseInfo("a")
        let (d, s) = try Self.fixture(bits: 8)
        let layout = try Self.layout(dit: d, shared: s)
        let converted = try SA3DiT.load(files: layout.ditFiles, weightDType: .bfloat16, precision: .fp32)
        let raw = try Weights(files: try SA3Support.rawLayout().ditFiles, drop: { !$0.hasPrefix("model.model.") })
        let atLoad = try SA3DiT(SA3QuantMeasureTests.quantize(raw, bits: 8, select: SA3QuantRules.dit), weightDType: .bfloat16, precision: .fp32)
        let a = converted.velocity(g["dit.step0.x"]!, t: 1, condition: SA3Support.ditCondition(converted, g), valid: info.valid)
        let b = atLoad.velocity(g["dit.step0.x"]!, t: 1, condition: SA3Support.ditCondition(atLoad, g), valid: info.valid)
        let r = TestSupport.rel(a, b)
        TestSupport.log("converted 8-bit DiT vs the same quantization at load", r, tolRel: 0)
        XCTAssertEqual(r.maxAbs, 0, "converted weights must equal at-load quantization bit for bit")
    }

    /// The shared part (T5Gemma encoder stored bf16, SAME-L decoder bf16): the unquantized stored modules vs the goldens.
    func testConvertedSharedPart() throws {
        // the store's q8 `sa3-medium` (QP_STORE_ROOT): what QMC installs is what the converter wrote
        let layout = try SA3WeightLayout.job(JobFixtures.jobWeights(StoreWeights.sa3()))
        let t5 = try SA3Support.golden("t5.safetensors"), t32 = try SA3Support.golden("t5_fp32.safetensors")
        let w = try Weights(files: layout.textFiles, drop: { !$0.hasPrefix(SA3TextEncoder.prefix) })
        let enc = try SA3TextEncoder(w, dtype: .bfloat16)
        let ids = t5["t5.ids"]![0 ..< 1], mask = t5["t5.mask"]![0 ..< 1]
        let n = Int(hostFloats(mask.asType(.float32)).reduce(0, +))
        let out = enc(ids: ids, mask: mask, dtype: .float32)
        let r = TestSupport.rel(out[0..., ..<n, 0...], t32["t5.hidden_fp32"]![0 ..< 1][0..., ..<n, 0...])
        TestSupport.log("converted T5Gemma (bf16 stored) vs torch fp32", r, tolRel: 1e-5)
        XCTAssertLessThanOrEqual(r.relL2, 1e-5, "the checkpoint is bf16: storing it bf16 changes nothing")
        let g = try SA3Support.golden("a.safetensors")
        let dec = try SAMEDecoder.load(files: layout.decoderFiles, weightDType: layout.weightDType, precision: .fp32)
        let o = dec.decode(g["chunk0.in"]!, bottleneckNoise: g["noise.chunk0.bottleneck"]!, tokenNoise: g["noise.chunk0.tokens"]!)
        let rd = TestSupport.rel(o, g["chunk0.out"]!)
        TestSupport.log("converted SAME-L (bf16 stored) chunk 0 vs torch fp32", rd, tolRel: 2.9e-3)
        XCTAssertLessThanOrEqual(rd.relL2, 2.9e-3)
    }
}

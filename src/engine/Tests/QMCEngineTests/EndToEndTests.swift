import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Text -> waveform through `ACEPipeline` (no planner: the silence-latent path, `thinking=False`) against the
/// goldens: the same request, the same noise.
final class EndToEndTests: XCTestCase {
    override func setUp() { TestSupport.configureMetal() }

    static func request() throws -> ACERequest {
        let inputs = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: TestSupport.goldens.appendingPathComponent("inputs.json"))) as? [String: Any])
        var req = ACERequest(caption: inputs["caption"] as! String, lyrics: inputs["lyrics"] as! String, duration: Double(inputs["duration"] as! Int))
        req.language = inputs["language"] as! String
        req.planner = false  // P1a path: silence latents
        req.bpm = inputs["bpm"] as? Int
        req.timeSignature = inputs["timesignature"] as? String
        req.keyScale = inputs["keyscale"] as? String
        req.seed = UInt64(inputs["noise_seed"] as! Int)
        return req
    }

    /// MLXRandom keyed noise equals the MLX-py `mx.random.normal(shape, key=mx.random.key(seed))` the goldens use,
    /// so QMC seeds reproduce the starting noise of the old engine.
    func testSeededNoiseMatchesMLXPy() throws {
        let sg = try TestSupport.golden("solve-turbo.safetensors")
        let req = try Self.request()
        let n = MLXRandom.normal([1, 750, 64], key: MLXRandom.key(req.seed))
        TestSupport.check("MLXRandom.normal(key(\(req.seed))) vs mx.random.normal", n, sg["noise"]!, tolRel: 1e-9)
    }

    func testPipelineTurboFp32MatchesGoldens() async throws { try await run("turbo") }
    func testPipelineSFTFp32MatchesGoldens() async throws { try await run("sft") }

    private func run(_ v: String) async throws {
        let sg = try TestSupport.golden("solve-\(v).safetensors")
        let ref = try TestSupport.golden("reference-\(v).safetensors")
        let bundle = try TestSupport.bundle()
        let pipe = ACEPipeline(bundle: bundle, variantDirectory: try TestSupport.variant(v), variant: v == "turbo" ? .turbo : .sft, precision: .fp32)
        // the engine no longer reads the goldens' silence latent by itself: a snapshot without `silence_latent.pt` gets it here
        if !pipe.layout.files.has(ACEWeightLayout.silenceTorchLogical) { pipe.layout.setSilenceLatent(TestSupport.goldens.appendingPathComponent("silence.safetensors"), torch: false) }
        let r = try await pipe.generate(try Self.request())
        eval(r.latents, r.audio)
        TestSupport.check("[\(v)] pipeline latents (tokenizer, encoders, DiT, sampler, seeded noise; fp32) vs golden solve", r.latents, sg["final"]!, tolRel: 1e-3)
        // the shipping Python path rounds the timestep embedders through bf16 too, so a small, bounded gap is expected
        let gap = TestSupport.rel(r.latents, ref["latents"]!)
        TestSupport.log("[\(v)] pipeline latents vs shipping Python path (diagnostic)", gap, tolRel: 0.1)
        XCTAssertLessThanOrEqual(gap.relL2, 0.1)
        let python = TestSupport.rel(ref["audio"]!, r.audio)
        TestSupport.log("[\(v)] waveform vs shipping Python path (diagnostic)", python, tolRel: 1.0)
    }
}

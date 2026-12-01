import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Per-block parity against goldens from the pinned ACE-Step package (tools/goldens/acestep_xl_capture.py).
/// Tolerances are relL2 and are stated per block in src/engine/PORT-NOTES.md.
final class TextAndConditionParityTests: XCTestCase {
    override func setUp() { TestSupport.configureMetal() }

    func testQwen3TextEncoderMatchesTorchFp32() throws {
        let tokens = try TestSupport.golden("tokens.safetensors")
        let gold = try TestSupport.golden("text.safetensors")
        let enc = try Qwen3TextEncoder(directory: try TestSupport.bundle().appendingPathComponent("Qwen3-Embedding-0.6B"))
        let hidden = enc.hiddenStates(tokens["text_ids"]!)
        TestSupport.check("qwen3 text last_hidden_state (fp32)", hidden, gold["text_hidden"]!, tolRel: 2e-5)
        let lyr = enc.embedTokens(tokens["lyric_ids"]!)
        TestSupport.check("qwen3 lyric embed_tokens", lyr, gold["lyric_embeds"]!, tolRel: 1e-7)
    }

    func testConditionEncoderTurbo() throws { try runCondition("turbo") }
    func testConditionEncoderSFT() throws { try runCondition("sft") }

    private func runCondition(_ v: String) throws {
        let dir = try TestSupport.variant(v)
        let gold = try TestSupport.golden("enc-\(v).safetensors")
        let text = try TestSupport.golden("text.safetensors")
        let cfg = try ACEConfig.load(dir.appendingPathComponent("config.json"))
        let w = try Weights(
            files: try safetensorsShards(in: dir),
            drop: { !($0.hasPrefix("encoder.") || $0 == "null_condition_emb") })
        let enc = try ConditionEncoder(w, cfg: cfg)
        let silence = try TestSupport.silenceLatent(dir)
        let refer = silence[0..., 0 ..< 750, 0...]
        TestSupport.check("[\(v)] text_projector", enc.projectText(text["text_hidden"]!), gold["text_projected"]!, tolRel: 2e-5)
        TestSupport.check("[\(v)] lyric encoder (8 layers)", enc.encodeLyrics(text["lyric_embeds"]!), gold["lyric_encoded"]!, tolRel: 3e-5)
        // 751 tokens: the sliding window mask is live in the timbre encoder.
        TestSupport.check("[\(v)] timbre encoder (751 tokens, sliding)", enc.encodeTimbre(refer), gold["timbre_encoded"]!, tolRel: 5e-5)
        let packed = enc(textHidden: text["text_hidden"]!, lyricEmbeds: text["lyric_embeds"]!, refer: refer)
        TestSupport.check("[\(v)] packed encoder_hidden_states", packed, gold["encoder_hidden_states"]!, tolRel: 5e-5)
        TestSupport.check("[\(v)] null_condition_emb", enc.nullConditionEmbedding, gold["null_condition_emb"]!, tolRel: 1e-9)
    }

    func testDetokenizerTurbo() throws { try runDetok("turbo") }
    func testDetokenizerSFT() throws { try runDetok("sft") }

    private func runDetok(_ v: String) throws {
        let dir = try TestSupport.variant(v)
        let gold = try TestSupport.golden("enc-\(v).safetensors")
        let cfg = try ACEConfig.load(dir.appendingPathComponent("config.json"))
        let w = try Weights(
            files: try safetensorsShards(in: dir),
            drop: { !($0.hasPrefix("detokenizer.") || $0.hasPrefix("tokenizer.quantizer.")) })
        let det = try Detokenizer(w, cfg: cfg)
        let codes = hostFloats(gold["codes"]!).map { Int32($0) }
        let q = det.quantize(codes: codes)
        TestSupport.check("[\(v)] FSQ get_output_from_indices (150 codes)", q, gold["quantized"]!, tolRel: 1e-7)
        let hints = det(quantized: q)[0..., 0 ..< 750, 0...]
        TestSupport.check("[\(v)] detokenizer 150 codes -> 750 frames", hints, gold["lm_hints"]!, tolRel: 5e-6)
        let h12 = det(codes: Array(codes.prefix(12)))
        TestSupport.check("[\(v)] detokenizer 12 codes -> 60 frames", h12, gold["hints_12"]!, tolRel: 5e-6)
        // context_latents = cat(src_latents, chunk_masks): the context golden for the silence path
        let silence = try TestSupport.silenceLatent(dir)
        let ctx = concatenated([silence[0..., 0 ..< 750, 0...], MLXArray.ones([1, 750, 64])], axis: -1)
        TestSupport.check("[\(v)] context_latents (silence)", ctx, gold["context_silence"]!, tolRel: 1e-9)
        let ctxH = concatenated([hints, MLXArray.ones([1, 750, 64])], axis: -1)
        TestSupport.check("[\(v)] context_latents (planner-code hints)", ctxH, gold["context_hints"]!, tolRel: 5e-6)
    }

    func testSlidingWindowMaskDefinition() {
        // |i - j| <= 128 visible, additive -1e9 elsewhere; visibility identical to torch create_4d_mask (finding in
        // PORT-NOTES: compared for L in {31, 129, 130, 257, 258, 375} by the capture script).
        let m = slidingWindowMask(length: 260, window: 128, dtype: .float32)
        eval(m)
        XCTAssertEqual(m[0, 0, 0, 128].item(Float.self), 0)
        XCTAssertEqual(m[0, 0, 0, 129].item(Float.self), -1e9)
        XCTAssertEqual(m[0, 0, 259, 131].item(Float.self), 0)
        XCTAssertEqual(m[0, 0, 259, 130].item(Float.self), -1e9)
    }
}

extension TestSupport {
    /// `silence_latent.pt` is a torch pickle; the capture script re-exports it next to the goldens.
    static func silenceLatent(_ dir: URL) throws -> MLXArray {
        let g = try golden("silence.safetensors")
        return g["silence"]!
    }
}

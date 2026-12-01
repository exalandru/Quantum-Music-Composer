import Foundation
import MLX
import XCTest

@testable import QMCEngine

final class TokenizerTests: XCTestCase {
    /// Prompt text (SFT_GEN_PROMPT caption block, formatted lyrics) -> the ids the pinned Python tokenizer produced.
    func testPromptIdsMatchPythonTokenizer() async throws {
        let tokens = try TestSupport.golden("tokens.safetensors")
        let inputs = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: TestSupport.goldens.appendingPathComponent("inputs.json"))) as? [String: Any])
        var req = ACERequest(caption: inputs["caption"] as! String, lyrics: inputs["lyrics"] as! String, duration: Double(inputs["duration"] as! Int))
        req.language = inputs["language"] as! String
        req.bpm = inputs["bpm"] as? Int
        req.timeSignature = inputs["timesignature"] as? String
        req.keyScale = inputs["keyscale"] as? String
        XCTAssertEqual(req.textPrompt, inputs["text_prompt"] as? String, "SFT_GEN_PROMPT rendering")
        XCTAssertEqual(req.lyricPrompt, inputs["lyric_text"] as? String, "lyric header rendering")
        let bundle = try TestSupport.bundle()
        let pipe = ACEPipeline(bundle: bundle, variantDirectory: bundle, variant: .turbo)
        let tok = try await pipe.tokenizer()
        let t = tok.encode(text: req.textPrompt).map(Int32.init)
        let l = tok.encode(text: req.lyricPrompt).map(Int32.init)
        XCTAssertEqual(t, hostFloats(tokens["text_ids"]!).map { Int32($0) }, "caption prompt ids")
        XCTAssertEqual(l, hostFloats(tokens["lyric_ids"]!).map { Int32($0) }, "lyric ids")
    }
}

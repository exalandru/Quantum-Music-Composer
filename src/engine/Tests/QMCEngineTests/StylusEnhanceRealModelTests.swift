import Foundation
import MLX
import QuantumRewriting
import XCTest

@testable import QMCEngine

/// Stylus 4B (q8) as the Enhance rewriter, through the job path: the files of a job built from the model folder (the app's
/// custom-rewriter job: `model/…` config, weights, index and `stylus.json`; `tokenizer/…`), loaded with the job's bits and group size,
/// every family (MiniMax Music 3 sung and instrumental, ACE-Step sung, Stable Audio 3 and HeartMuLa instrumental), each reply passing
/// `EnhanceRules.check` in the Stylus format. Skips without the folder.
final class StylusEnhanceRealModelTests: XCTestCase {
    static let folder = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QuantumStylus/quants/Stylus-4B-q8", isDirectory: true)

    override func setUpWithError() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.folder.appendingPathComponent("stylus.json").path),
                          "no Stylus 4B folder at \(Self.folder.path)")
    }

    /// The job's logical files of the folder (what `CustomRewriterFolder.engineWeights` produces in the app).
    func jobFiles() throws -> ModelFiles {
        let names = try FileManager.default.contentsOfDirectory(atPath: Self.folder.path)
        var map: [String: URL] = ["model/config.json": Self.folder.appendingPathComponent("config.json")]
        for n in names where n.hasSuffix(".safetensors") || n == "model.safetensors.index.json" || n == "stylus.json" {
            map["model/" + n] = Self.folder.appendingPathComponent(n)
        }
        for n in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"] where names.contains(n) {
            map["tokenizer/" + n] = Self.folder.appendingPathComponent(n)
        }
        return ModelFiles(map)
    }

    func testSungAndInstrumentalFamiliesThroughTheJobPath() async throws {
        let files = try jobFiles()
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-stylus-real-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let rewriter = try await PromptRewriter.load(files: files, bits: 8, groupSize: 64, key: "custom-rewriter|8|64",
                                                    viewName: RewriterModelIds.custom, viewRoot: scratch)
        XCTAssertEqual(rewriter.format, .stylus, "the marker in the job's model/stylus.json selects the Stylus format")

        let cases: [(family: String, instrumental: Bool, hasLyrics: Bool, idea: String)] = [
            ("minimax3", false, true, "melancholic piano ballad with a soft female voice, slow and intimate"),
            ("minimax3", true, false, "melancholic piano ballad, slow and intimate, solo grand piano"),
            ("acestep", false, true, "melancholic synthwave night drive, juno pads, linndrum, saxophone solo"),
            ("stableaudio3", true, false, "cinematic orchestral swell, taiko drums and brass, epic and rising"),
            ("heartmula", true, false, "lo-fi study beat with rain sounds, warm vinyl crackle, soft piano"),
        ]
        for c in cases {
            let ctx = try XCTUnwrap(EnhanceContext.forFamily(c.family, instrumental: c.instrumental, hasLyrics: c.hasLyrics, language: "en"))
            let result = try await rewriter.enhance(c.idea, ctx, greedy: true)
            print("STYLUS SAMPLE \(c.family) (\(c.instrumental ? "instrumental" : "sung"), \(result.attempts) attempt(s)): \(result.prompt)")
            XCTAssertFalse(result.prompt.isEmpty)
            let broken = EnhanceRules.check(result.prompt, c.idea, ctx, format: .stylus)
            XCTAssertTrue(broken.isEmpty, "\(c.family): \(broken)")
        }
        rewriter.close()
        PromptRewriter.releaseMemory()
    }
}

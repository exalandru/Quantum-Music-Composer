import Foundation
import QuantumRewriting
import XCTest

@testable import QMCEngine
@testable import QMCEngineServer

/// Stylus's prompt format in the Enhance rewriter (no MLX, no weights): the target table, the messages, the token budgets, the
/// `stylus.json` marker that selects the format, the model ids the rewrite accepts, and the loop's retry in the Stylus format.
final class StylusFormatTests: XCTestCase {
    let idea = "melancholic synthwave night drive, juno pads, linndrum, saxophone solo"
    let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-stylus-\(UUID().uuidString)", isDirectory: true)

    override func setUpWithError() throws { try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true) }
    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    func ctx(_ family: String, instrumental: Bool) -> EnhanceContext {
        EnhanceContext(family: family, instrumental: instrumental, tempoField: true, keyField: true)
    }

    // MARK: the target table

    func testTheTargetTableCoversEveryFamilyAndOnlyThose() {
        XCTAssertEqual(Set(StylusPrompts.targets.keys), Set(EnhanceRules.families))
        XCTAssertEqual(StylusPrompts.targets, [
            "acestep": "ace-step-1.5", "stableaudio3": "stable-audio-3", "heartmula": "heartmula", "minimax3": "minimax-music-3",
        ])
    }

    // MARK: messages

    func testTheSystemPromptIsTheHFUsageTextVerbatim() {
        XCTAssertEqual(StylusFormat.systemPrompt,
                       "You are Stylus, a prompt rewriter for generative models. The first line names the target model and its options; rewrite the request that follows into the prompt that model expects. Output only that prompt.")
    }

    func testASungFamilyGetsTheTargetLineAndTheIdea() {
        let m = StylusPrompts.buildMessages(ctx("acestep", instrumental: false), "  \(idea)\n")
        XCTAssertEqual(m, [
            EnhanceMessage("system", StylusFormat.systemPrompt),
            EnhanceMessage("user", "Target: ace-step-1.5, sung\n\n\(idea)"),
        ])
    }

    func testAnInstrumentalFamilyNamesTheOption() {
        let m = StylusPrompts.buildMessages(ctx("heartmula", instrumental: true), idea)
        XCTAssertEqual(m[1], EnhanceMessage("user", "Target: heartmula, instrumental\n\n\(idea)"))
        XCTAssertEqual(StylusPrompts.buildMessages(ctx("minimax3", instrumental: true), idea)[1].content,
                       "Target: minimax-music-3, instrumental\n\n\(idea)")
        XCTAssertEqual(StylusPrompts.buildMessages(ctx("stableaudio3", instrumental: false), idea)[1].content,
                       "Target: stable-audio-3, sung\n\n\(idea)")
    }

    func testARetryCarriesTheFailedReplyAndTheBrokenRulesInTheLoopsWording() {
        let m = StylusPrompts.buildMessages(ctx("acestep", instrumental: false), idea, failed: "A draft.", broken: ["it says 120 BPM", "it is empty"])
        XCTAssertEqual(m.map(\.role), ["system", "user", "assistant", "user"])
        XCTAssertEqual(m[2], EnhanceMessage("assistant", "A draft."))
        XCTAssertEqual(m[3], EnhanceMessage("user", "That reply breaks these rules: it says 120 BPM; it is empty. Write the description again, fixing them, and return only the description."))
    }

    // MARK: token budgets and sampling

    func testTheTokenBudgetIs1400AndMiniMaxGets1500() {
        XCTAssertEqual(StylusPrompts.maxTokens(for: ctx("acestep", instrumental: false)), 1400)
        XCTAssertEqual(StylusPrompts.maxTokens(for: ctx("stableaudio3", instrumental: false)), 1400)
        XCTAssertEqual(StylusPrompts.maxTokens(for: ctx("heartmula", instrumental: true)), 1400)
        XCTAssertEqual(StylusPrompts.maxTokens(for: ctx("minimax3", instrumental: true)), 1500)
    }

    // MARK: format detection (the stylus.json marker)

    func testAMarkerWithPromptFormat1SelectsStylus() throws {
        let url = scratch.appendingPathComponent("stylus.json")
        try Data(#"{"model":"stylus-4b","version":"1.5","promptFormat":1}"#.utf8).write(to: url)
        XCTAssertEqual(try PromptFormat.detect(markerURL: url), .stylus)
        XCTAssertEqual(try StylusMarker.load(from: url), StylusMarker(model: "stylus-4b", version: "1.5", promptFormat: 1))
    }

    func testNoMarkerIsTheGenericFormat() throws {
        XCTAssertEqual(try PromptFormat.detect(markerURL: nil), .generic)
        XCTAssertEqual(try PromptFormat.detect(markerURL: scratch.appendingPathComponent("stylus.json")), .generic)
    }

    func testAnUnknownPromptFormatIsAnError() throws {
        let url = scratch.appendingPathComponent("stylus.json")
        try Data(#"{"model":"stylus-4b","version":"2.0","promptFormat":2}"#.utf8).write(to: url)
        XCTAssertThrowsError(try PromptFormat.detect(markerURL: url)) { error in
            XCTAssertEqual(error as? StylusMarkerError, .unknownPromptFormat(2))
        }
    }

    func testAMalformedMarkerIsAnError() throws {
        let url = scratch.appendingPathComponent("stylus.json")
        try Data(#"{"model":"stylus-4b"}"#.utf8).write(to: url)
        XCTAssertThrowsError(try PromptFormat.detect(markerURL: url)) { error in
            XCTAssertEqual(error as? StylusMarkerError, .invalid)
        }
    }

    func testTheRewriteAcceptsStylusAndTheCustomFolderOnly() {
        XCTAssertEqual(PromptRewriter.acceptedModelIds, ["stylus-4b", "custom-rewriter"])
        XCTAssertEqual(StylusMarker.logicalPath, "model/stylus.json")
    }

    // MARK: the loop in the Stylus format

    func testTheLoopSendsTheStylusMessagesAndKeepsThemOnRetry() async throws {
        let c = ctx("acestep", instrumental: false)
        let good = """
        Late-night synthwave with a melancholic pulse, warm analog pads, a gated LinnDrum beat, a saxophone solo that rises at the peak. \
        Lush and nostalgic, built on juno chords.
        """
        var seen: [[EnhanceMessage]] = []
        var replies = ["", good]   // the first reply is refused (empty), the second is accepted
        let result = try await EnhanceLoop.enhance(idea, c, format: .stylus) { messages in
            seen.append(messages)
            return replies.removeFirst()
        }
        XCTAssertEqual(seen.count, 2)
        XCTAssertEqual(seen[0], StylusPrompts.buildMessages(c, idea))
        XCTAssertEqual(seen[1].prefix(2).map { $0 }, StylusPrompts.buildMessages(c, idea))
        XCTAssertEqual(seen[1].count, 4)
        XCTAssertEqual(result.attempts, 2)
        XCTAssertTrue(EnhanceRules.check(result.prompt, idea, c).isEmpty)
    }

    func testTheServerAcceptsTheCustomAndStylusJobsAndNoOtherId() throws {
        func request(_ modelId: String) -> [String: Any] {
            ["id": "e1", "target": "acestep", "prompt": "synthwave", "weights": ["models": [[
                "modelId": modelId, "variant": "custom", "bits": 8, "groupSize": 64,
                "files": ["model/config.json": "/tmp/stylus/config.json", "tokenizer/tokenizer.json": "/tmp/stylus/tokenizer.json"],
            ]]]]
        }
        XCTAssertEqual(try EnhanceRequest.parse(request("custom-rewriter")).weights.modelId, "custom-rewriter")
        XCTAssertThrowsError(try EnhanceRequest.parse(request("gemma-4-e4b-it")), "the former default rewriter is gone")
        XCTAssertEqual(try EnhanceRequest.parse(request("stylus-4b")).weights.modelId, "stylus-4b")
        XCTAssertThrowsError(try EnhanceRequest.parse(request("krea-2-turbo")))
    }

    /// Layer 2 of the minors-safety policy: Stylus answers a request it refuses with one fixed line. That line is never a description.
    func testStylusOwnRefusalLineEndsTheLoopWithoutARetry() async throws {
        let refusal = "Refused: Stylus does not write nude or sexual depictions of minors."
        var attempts = 0
        do {
            let result = try await EnhanceLoop.enhance(idea, ctx("acestep", instrumental: false), format: .stylus) { _ in attempts += 1; return refusal }
            XCTFail("accepted as a description: \(result.prompt)")
        } catch let failed as EnhanceFailed {
            XCTAssertEqual(attempts, 1, "no retry: the refusal is the answer")
            XCTAssertEqual(failed.message, StylusFormat.refusalNote)
        }
    }

    func testTheDefaultFormatIsTheGenericOne() async throws {
        let c = ctx("heartmula", instrumental: true)
        var first: [EnhanceMessage] = []
        _ = try? await EnhanceLoop.enhance(idea, c) { messages in
            if first.isEmpty { first = messages }
            throw EnhanceRejected("stop")
        }
        XCTAssertEqual(first, EnhanceRules.buildMessages(c, idea))
        XCTAssertEqual(first[0].content, EnhanceRules.systemPrompt(c))
    }
}

import Foundation
import XCTest

@testable import QMCEngine

/// The Stylus MiniMax Music 3 caption shape (`StylusPrompts.miniMaxShape`) and its check, against captions the real Stylus 4B q8 wrote
/// (`Fixtures/stylus-minimax3-*.txt`, `build/venvs/mlx/bin/python` + mlx_lm, greedy, `enable_thinking` off, the verbatim system prompt).
final class StylusMiniMaxShapeTests: XCTestCase {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")
    static let sungIdea = "une ballade mélancolique au piano, voix féminine douce"
    static let instrumentalIdea = "une ballade mélancolique au piano, instrumentale"

    func fixture(_ name: String) throws -> String {
        try String(contentsOf: Self.fixtures.appendingPathComponent(name), encoding: .utf8)
    }

    func ctx(instrumental: Bool) -> EnhanceContext {
        EnhanceContext(family: "minimax3", instrumental: instrumental, tempoField: true, keyField: true)
    }

    /// The caption with one line replaced by `new` (nil drops it).
    func edit(_ text: String, line index: Int, _ new: String?) -> String {
        var lines = text.components(separatedBy: "\n")
        if let new { lines[index] = new } else { lines.remove(at: index) }
        return lines.joined(separator: "\n")
    }

    // MARK: the real captions pass

    func testTheRealSungCaptionIsTheShapeAndPasses() throws {
        let text = try fixture("stylus-minimax3-sung.txt")
        XCTAssertEqual(StylusPrompts.miniMaxShapeBroken(text, instrumental: false), [])
        XCTAssertEqual(EnhanceRules.check(text, Self.sungIdea, ctx(instrumental: false), format: .stylus), [])
        XCTAssertEqual(text.components(separatedBy: "\n").count, 16)
        XCTAssertGreaterThan(text.enhLength, 2500, "the official caption is 2,500 to 4,000 characters")
    }

    func testTheRealInstrumentalCaptionIsTheShapeAndPasses() throws {
        let text = try fixture("stylus-minimax3-instrumental.txt")
        XCTAssertEqual(StylusPrompts.miniMaxShapeBroken(text, instrumental: true), [])
        XCTAssertEqual(EnhanceRules.check(text, Self.instrumentalIdea, ctx(instrumental: true), format: .stylus), [])
    }

    // MARK: the shape is enforced

    func testDroppingALineFailsWithTheCount() throws {
        let text = edit(try fixture("stylus-minimax3-sung.txt"), line: 5, nil)  // "Vocal Details"
        XCTAssertEqual(EnhanceRules.check(text, Self.sungIdea, ctx(instrumental: false), format: .stylus),
                       ["it has 15 lines, the MiniMax Music 3 shape has 16: one line for each field, in order"])
    }

    func testReorderingFailsAtTheFirstLineOutOfOrder() throws {
        var lines = try fixture("stylus-minimax3-sung.txt").components(separatedBy: "\n")
        lines.swapAt(6, 7)  // "Vocal Gender & Timbre:" and "Vocal Style:"
        let broken = EnhanceRules.check(lines.joined(separator: "\n"), Self.sungIdea, ctx(instrumental: false), format: .stylus)
        XCTAssertEqual(broken.count, 2, "\(broken)")  // line 7 and line 8: each out of place
        XCTAssertTrue(broken[0].hasPrefix("line 7 must start with 'Vocal Gender & Timbre:', it starts with 'Vocal Style: "), broken[0])
        XCTAssertTrue(broken[1].hasPrefix("line 8 must start with 'Vocal Style:', it starts with 'Vocal Gender & Timbre:"), broken[1])
    }

    func testAnEmptyFieldFails() throws {
        let text = edit(try fixture("stylus-minimax3-sung.txt"), line: 1, "Basic Attributes:")
        XCTAssertEqual(EnhanceRules.check(text, Self.sungIdea, ctx(instrumental: false), format: .stylus),
                       ["the field 'Basic Attributes' is missing or empty"])
    }

    func testOverTheMiniMaxLimitFails() throws {
        let long = try fixture("stylus-minimax3-sung.txt") + " " + String(repeating: "Reverb tails hang in the room. ", count: 60)
        XCTAssertGreaterThan(long.enhLength, 4600)
        XCTAssertTrue(EnhanceRules.check(long, Self.sungIdea, ctx(instrumental: false), format: .stylus)
            .contains("it is \(long.enhLength) characters, over the 4600 limit"))
    }

    func testAnInstrumentalCaptionSaysNoneOnItsVoiceLines() throws {
        let text = try fixture("stylus-minimax3-instrumental.txt")
        let sung = edit(text, line: 7, "Vocal Style: Breathy, tender, half-whispered delivery.")
        XCTAssertEqual(StylusPrompts.miniMaxShapeBroken(sung, instrumental: true), ["the piece is instrumental, so 'Vocal Style' must say None"])
        XCTAssertEqual(StylusPrompts.miniMaxShapeBroken(sung, instrumental: false), [], "a sung piece may describe its voice")
    }

    func testAnInstrumentalBodyMayNotDescribeAVoice() throws {
        let text = edit(try fixture("stylus-minimax3-instrumental.txt"), line: 14, "Groove & Foundation Progression: The piano pulse is carried by a sung choir in the second half.")
        XCTAssertEqual(EnhanceRules.check(text, Self.instrumentalIdea, ctx(instrumental: true), format: .stylus).count, 1)
        XCTAssertTrue(EnhanceRules.check(text, Self.instrumentalIdea, ctx(instrumental: true), format: .stylus)[0].hasPrefix("it mentions vocals"))
    }

    func testTheGenericFormatStillUsesItsOwnMiniMaxShape() throws {
        let text = try fixture("stylus-minimax3-sung.txt")
        XCTAssertTrue(EnhanceRules.check(text, Self.sungIdea, ctx(instrumental: false)).contains("the field 'Instrument Lifecycle' is missing or empty"),
                      "the generic shape asks for its own 'Instrument Lifecycle:' field, not the official one")
    }

    // MARK: the loop keeps the Stylus caption as written

    func testTheLoopRetriesAShapeFailureAndReturnsTheCaptionUnrepaired() async throws {
        let good = try fixture("stylus-minimax3-sung.txt")
        var replies = [edit(good, line: 5, nil), good]
        var seen: [[EnhanceMessage]] = []
        let result = try await EnhanceLoop.enhance(Self.sungIdea, ctx(instrumental: false), format: .stylus) { messages in
            seen.append(messages)
            return replies.removeFirst()
        }
        XCTAssertEqual(result.attempts, 2)
        XCTAssertEqual(result.prompt, good)
        XCTAssertTrue(seen[1].last!.content.contains("it has 15 lines"), seen[1].last!.content)
    }
}

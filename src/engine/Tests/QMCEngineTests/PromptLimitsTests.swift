import Foundation
import XCTest

@testable import QMCEngine
@testable import QMCEngineServer

/// The per-family description limits (`PromptLimits`): the four numbers the app pins too (`Catalogue.promptLimits`), the 85 % threshold,
/// and the refusal of a description over its own family's limit on every prompt path (enhance and generate).
final class PromptLimitsTests: XCTestCase {
    func testTheFourLimitsArePinned() {
        XCTAssertEqual(PromptLimits.limits, ["acestep": 900, "stableaudio3": 1250, "heartmula": 400, "minimax3": 4600])
        XCTAssertEqual(Set(PromptLimits.limits.keys), Set(EnhanceRules.families))
    }

    func testTheFullThresholdIsEightyFivePercentOfEachLimit() {
        XCTAssertEqual(PromptLimits.full("acestep"), 765)
        XCTAssertEqual(PromptLimits.full("stableaudio3"), 1062)
        XCTAssertEqual(PromptLimits.full("heartmula"), 340)
        XCTAssertEqual(PromptLimits.full("minimax3"), 3910)
    }

    func testAnEnhanceDescriptionIsAcceptedUpToItsOwnFamilyLimitOnly() throws {
        let w = JobFixtures.models([JobFixtures.entry("gemma-4-e4b-it", bits: 8, files: ["model/config.json": "/nonexistent/config.json"])])
        for family in EnhanceRules.families {
            let limit = PromptLimits.limit(family)
            func parse(_ n: Int) throws -> EnhanceRequest {
                try EnhanceRequest.parse(["id": "p", "cmd": "enhance", "target": family, "weights": w,
                                          "prompt": String(repeating: "a", count: n)])
            }
            XCTAssertEqual(try parse(limit).prompt.enhLength, limit, family)
            XCTAssertThrowsError(try parse(limit + 1), family) { error in
                XCTAssertTrue(String(describing: error).contains("\(limit) characters"), "\(family): \(error)")
            }
        }
    }

    func testAGenerateDescriptionIsRefusedOverItsOwnFamilyLimit() throws {
        let w = JobFixtures.models([JobFixtures.entry("acestep-xl", bits: 8, files: ["model/config.json": "/nonexistent/config.json"])])
        func parse(_ n: Int) throws -> GenerateRequest {
            try GenerateRequest.parse(["id": "g", "family": "acestep", "variant": "sft", "weights": w,
                                       "prompt": String(repeating: "a", count: n)])
        }
        XCTAssertThrowsError(try parse(901)) { error in
            XCTAssertTrue(String(describing: error).contains("900 characters"), "\(error)")
        }
    }
}

import XCTest
@testable import QMCCore

/// The description limit of each family (`Catalogue.promptLimits`, the engine's `PromptLimits`): the four numbers, the field's
/// message, and the refusal of a description over its own family's limit.
final class PromptLimitsCatalogueTests: XCTestCase {
    func testTheFourLimitsArePinned() {
        XCTAssertEqual(Catalogue.promptLimits, [.acestep: 900, .stableaudio3: 1250, .heartmula: 400, .minimax3: 4600])
        for f in Family.allCases { XCTAssertEqual(Catalogue.info(f).maxPrompt, Catalogue.promptLimits[f]!, "\(f)") }
    }

    func testADescriptionAtItsFamilyLimitIsAcceptedAndOneOverIsRefused() {
        for f in Family.allCases {
            let limit = Catalogue.info(f).maxPrompt
            func codes(_ n: Int) -> [Problem.Code] {
                let d = DraftRequest(family: f, variant: Catalogue.info(f).defaultVariant.id, prompt: String(repeating: "a", count: n),
                                     lyrics: "", duration: 120, params: [:])
                return Catalogue.validate(d).map(\.code)
            }
            XCTAssertFalse(codes(limit).contains(.promptTooLong), "\(f) at \(limit)")
            XCTAssertTrue(codes(limit + 1).contains(.promptTooLong), "\(f) at \(limit + 1)")
        }
    }

    func testTheRefusalNamesTheFamilyLimit() {
        let d = DraftRequest(family: .minimax3, variant: Catalogue.info(.minimax3).defaultVariant.id,
                             prompt: String(repeating: "a", count: 4601), lyrics: "", duration: 120, params: [:])
        XCTAssertEqual(Catalogue.validate(d).first { $0.code == .promptTooLong }?.message, "The description is limited to 4600 characters.")
    }
}

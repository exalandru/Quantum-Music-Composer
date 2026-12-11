import Foundation
import XCTest
@testable import QMCCore
@testable import QMCUI

/// MiniMax-Music3 through the model: what the composer sends is in `StoreUITests`; here the progress words.
@MainActor
final class MiniMaxUITests: XCTestCase {
    override func setUp() {
        setenv("STUB_STEPS", "3", 1); setenv("STUB_STEP_MS", "5", 1); setenv("STUB_SECONDS", "0.5", 1)
    }

    func testMiniMaxProgressGivesNoEstimateButItsStagesAreNamed() {
        var p = TakeProgress(take: 0, stage: "plan", step: 100, steps: 250)
        p.started[0] = Date().addingTimeInterval(-20)
        XCTAssertNotNil(p.secondsLeft(), "another family: the estimate from the steps")
        p.phased = true
        XCTAssertNil(p.secondsLeft(), "three phases of very different length: no estimate from one of them")
        XCTAssertEqual(["plan", "diffuse", "decode"].map { Display.stageLabel($0) }, ["Planning", "Diffusion", "Decoding"])
    }

    /// The licence: the interface shows "MiniMax-Music3" (picker heading, composer, status bar) and the Acceptable Use Policy sits by the composer.
    func testTheInterfaceNamesTheModelAsTheLicenceAsks() {
        XCTAssertEqual(ModelNames.name(family: .minimax3, variant: "music-3"), "MiniMax-Music3")
        XCTAssertEqual(ModelNames.shortName(family: .minimax3, variant: "music-3"), "MiniMax-Music3")
        XCTAssertEqual(ModelNames.familyHeading(.minimax3), "MiniMax-Music3")
        XCTAssertTrue(ModelNames.oneLine(family: .minimax3, variant: "music-3").hasPrefix("Complete songs up to 6 min"))
        XCTAssertNotNil(Catalogue.info(.minimax3).usageNote)
    }
}

import Foundation
import XCTest
@testable import QMCCore
@testable import QMCUI

/// HeartMuLa 3B happy-new-year through the model: what the composer sends (`StoreUITests`), the length rules, the progress words.
@MainActor
final class HeartMuLaUITests: XCTestCase {
    override func setUp() {
        setenv("STUB_STEPS", "3", 1); setenv("STUB_STEP_MS", "5", 1); setenv("STUB_SECONDS", "0.5", 1)
    }

    private func makeModel() throws -> (AppModel, URL) {
        let root = try UISupport.tempRoot()
        let m = UISupport.model(root: root)
        m.ensureProject()
        return (m, root)
    }

    func testLengthBelowTenSecondsIsAllowedAndOutOfRangeIsSaidBeforeTheEngine() throws {
        let (m, _) = try makeModel()
        m.requireInstalledModels = false
        m.selectModel(.heartmula, "happy-new-year")
        m.draft.prompt = "ambient"
        m.draft.lengthText = "0:05"
        XCTAssertTrue(Catalogue.validate(m.makeDraftRequest()).isEmpty)
        m.draft.lengthText = "0:00"
        XCTAssertEqual(Catalogue.validate(m.makeDraftRequest()).first?.code, .durationTooShort)
        m.draft.lengthText = "6:01"
        m.generate()
        XCTAssertEqual(m.generateProblem?.code, .durationTooLong)
        XCTAssertEqual(m.generateProblem?.message, "3B makes up to 6:00.")
        m.draft.lengthText = "1:00"; m.draft.currentParams = ["cfgScale": .double(11)]
        m.generate()
        XCTAssertEqual(m.generateProblem?.code, .paramOutOfRange)
        XCTAssertEqual(m.generateProblem?.field, "cfgScale")
    }

    func testProgressEstimateIsNotDrawnFromAnUpperBound() {
        var p = TakeProgress(take: 0, stage: "generate", step: 100, steps: 1501)
        p.started = [0: Date(timeIntervalSinceNow: -10)]
        XCTAssertNil(p.secondsLeft(), "the song may end long before the cap: no time-left from it")
        p.stage = "diffuse"
        XCTAssertNotNil(p.secondsLeft())
    }
}

import Foundation
import QMCTestSupport
import XCTest
@testable import QMCCore
@testable import QMCUI

@MainActor
final class SA3UITests: XCTestCase {
    override func setUp() {
        setenv("STUB_STEPS", "3", 1); setenv("STUB_STEP_MS", "5", 1); setenv("STUB_SECONDS", "0.5", 1)
    }

    private func makeModel(stub: Bool = false, env: [String: String] = [:]) throws -> (AppModel, URL) {
        let root = try UISupport.tempRoot()
        let m = AppModel(paths: Paths(root: root), engineURL: stub ? try UISupport.stubURL(for: self) : nil,
                         modelSource: StoreFixture.emptySource(root: root), startTimers: false, engineEnvironment: env, updates: .off)
        m.ensureProject()
        return (m, root)
    }

    func testComposerGreysWhatSA3DoesNotTakeAndKeepsTheValues() throws {
        let (m, _) = try makeModel()
        m.draft.lyrics = "[Verse]\nla la"; m.draft.language = "fr"; m.draft.instrumental = true
        m.draft.bpmText = "96"; m.draft.key = "D minor"; m.draft.lengthText = "0:45"; m.draft.prompt = "dub techno"
        m.selectModel(.stableaudio3, "medium")
        XCTAssertFalse(m.fieldEnabled(.lyrics)); XCTAssertFalse(m.fieldEnabled(.language))
        XCTAssertFalse(m.fieldEnabled(.timeSignature)); XCTAssertFalse(m.fieldEnabled(.instrumental))
        XCTAssertTrue(m.fieldEnabled(.bpm)); XCTAssertTrue(m.fieldEnabled(.key)); XCTAssertTrue(m.fieldEnabled(.duration))
        XCTAssertTrue(m.lyricsGreyed)
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nla la", "greyed fields keep their values")
        XCTAssertEqual(m.draft.language, "fr")
        let d = m.makeDraftRequest()
        XCTAssertEqual(d.lyrics, ""); XCTAssertEqual(d.language, ""); XCTAssertFalse(d.instrumental); XCTAssertNil(d.timeSignature)
        XCTAssertEqual(d.bpm, 96); XCTAssertEqual(d.key, "D minor"); XCTAssertEqual(d.duration, 45)
        XCTAssertTrue(Catalogue.validate(d).isEmpty)
        m.draft.lengthText = "6:21"
        XCTAssertEqual(Catalogue.validate(m.makeDraftRequest()).first?.code, .durationTooLong, "380 s is the limit")
        m.draft.lengthText = "6:20"
        XCTAssertTrue(Catalogue.validate(m.makeDraftRequest()).isEmpty)
        m.selectModel(.acestep, "sft")
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nla la", "and are back on a model that uses them")
        XCTAssertEqual(m.settingsSummary, "32 steps · guidance 4 · planner on · random seed")
        m.selectModel(.stableaudio3, "medium")
        XCTAssertEqual(m.settingsSummary, "8 steps · random seed")
    }

}

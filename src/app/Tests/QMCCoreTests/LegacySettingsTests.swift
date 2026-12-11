import XCTest
@testable import QMCCore

/// Settings written by a release whose Enhance used the Gemma 4 E4B store model still load, keep what they hold, and Enhance now needs Stylus 4B.
final class LegacySettingsTests: XCTestCase {
    /// `settings.json` as the previous release wrote it (Enhance on a store rewriter: nothing in it names a model), plus a key a later
    /// release may add: unknown keys are ignored.
    static let previousRelease = #"{"customRewriterEnabled":false,"defaultFormat":"flac","idleUnloadSeconds":300,"rewriterModelId":"gemma-4-e4b-it"}"#

    func testASettingsFileOfTheGemmaReleaseDecodesAndKeepsItsValues() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-legacy-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data(Self.previousRelease.utf8).write(to: url)
        let s = Settings.load(from: url)
        XCTAssertEqual(s, Settings(defaultFormat: .flac, idleUnloadSeconds: 300, customRewriterEnabled: false, customRewriterFolder: nil))
    }

    func testEnhanceNowNeedsStylusAndNoRequirementNamesGemma() throws {
        XCTAssertEqual(ModelNeed.rewriter.modelIds, ["stylus-4b"])
        let bundled = ModelSource.bundledRequirements()
        XCTAssertTrue(bundled.models.contains { $0.modelId == "stylus-4b" && $0.section == "Enhance" })
        XCTAssertFalse(bundled.models.contains { $0.modelId.contains("gemma") })
    }
}

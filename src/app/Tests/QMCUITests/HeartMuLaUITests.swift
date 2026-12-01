import Foundation
import XCTest
@testable import QMCCore
@testable import QMCUI

/// HeartMuLa 3B happy-new-year through the model: what the composer sends, the install sheet, the picker row, the early end.
@MainActor
final class HeartMuLaUITests: XCTestCase {
    override func setUp() {
        setenv("STUB_STEPS", "3", 1); setenv("STUB_STEP_MS", "5", 1); setenv("STUB_SECONDS", "0.5", 1)
    }

    private func makeModel(stub: Bool = false, env: [String: String] = [:]) throws -> (AppModel, URL) {
        let root = try UISupport.tempRoot()
        let m = AppModel(paths: Paths(root: root), engineURL: stub ? try UISupport.stubURL(for: self) : nil, tokens: MemoryTokenStore(),
                         startTimers: false, engineEnvironment: env)
        m.ensureProject()
        return (m, root)
    }

    private func installFake(_ models: URL, bits: Int = 8) throws {
        try UISupport.fakeConverted(models, part: "codec", variant: nil, bits: bits, family: .heartmula)
        try UISupport.fakeConverted(models, part: "lm", variant: nil, bits: bits, family: .heartmula)
    }

    func testComposerSendsLyricsAndInstrumentalAndDropsTheGreyedFields() async throws {
        let log = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root) = try makeModel(stub: true, env: ["STUB_LOG": log.path])
        let models = root.appendingPathComponent("models")
        try installFake(models)
        m.refreshStatus()
        m.requireInstalledModels = true
        // values typed while another model was selected stay in the fields…
        m.draft.bpmText = "92"; m.draft.key = "D minor"; m.draft.language = "en"
        m.selectModel(.heartmula, "happy-new-year")
        XCTAssertEqual(m.generateLabel, "Generate")
        XCTAssertFalse(m.fieldEnabled(.bpm)); XCTAssertFalse(m.fieldEnabled(.key)); XCTAssertFalse(m.fieldEnabled(.language))
        XCTAssertTrue(m.fieldEnabled(.lyrics)); XCTAssertTrue(m.fieldEnabled(.instrumental)); XCTAssertTrue(m.fieldEnabled(.duration))
        XCTAssertEqual(m.draft.bpmText, "92"); XCTAssertEqual(m.draft.key, "D minor"); XCTAssertEqual(m.draft.language, "en")
        m.draft.prompt = "synthwave, nostalgic"; m.draft.lyrics = "[Verse]\nla la"; m.draft.lengthText = "0:30"; m.draft.takes = 2
        m.draft.currentParams = ["topK": .int(40)]
        m.generate()
        XCTAssertNil(m.generateProblem)
        let ok = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 2 }
        XCTAssertTrue(ok)
        // …and are not sent
        let sent = try String(contentsOf: log).split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            .first { $0["cmd"] as? String == "generate" }
        let cmd = try XCTUnwrap(sent)
        XCTAssertEqual(cmd["family"] as? String, "heartmula")
        XCTAssertEqual(cmd["weights"] as? [String: String], ["converted": ModelLayout.ditDir(models, variant: "happy-new-year", bits: 8).path,
                                                             "shared": ModelLayout.sharedDir(models, bits: 8, family: .heartmula).path])
        XCTAssertEqual(cmd["prompt"] as? String, "synthwave, nostalgic")
        XCTAssertEqual(cmd["lyrics"] as? String, "[Verse]\nla la")
        XCTAssertEqual(cmd["instrumental"] as? Bool, false)
        XCTAssertEqual((cmd["duration"] as? NSNumber)?.doubleValue, 30)
        for k in ["bpm", "key", "timeSignature", "language"] { XCTAssertNil(cmd[k], k) }
        let params = try XCTUnwrap(cmd["params"] as? [String: Any])
        XCTAssertEqual(params.keys.sorted(), ["cfgScale", "temperature", "topK"])
        XCTAssertEqual((params["topK"] as? NSNumber)?.intValue, 40)
        XCTAssertEqual(m.loadedModel, "HeartMuLa 3B")
        // the stub ends the 30 s song at 2 s: the take's real length and the note
        let e = try XCTUnwrap(m.entries.first)
        let t = try XCTUnwrap(e.takes.first)
        XCTAssertEqual(t.duration, 2)
        XCTAssertEqual(Display.earlyEnd(family: e.request.family, requested: e.request.duration, actual: t.duration), "ended at 0:02 of 0:30")
        m.shutdown()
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

    func testSheetShowsRealSizesRowsAndNoGate() throws {
        let (m, root) = try makeModel()
        m.openInstall(.heartmula, "happy-new-year")
        var s = try XCTUnwrap(m.installSheet)
        XCTAssertEqual(s.components.map(\.id), ["heartmula-codec", "heartmula-3b-happy-new-year"])
        XCTAssertEqual(s.bits, 8)
        XCTAssertTrue(s.sizesMeasured)
        XCTAssertNil(s.gate, "public repositories: no licence gate, no token")
        let f8 = try XCTUnwrap(ModelFootprints.footprint(variant: "happy-new-year", bits: 8))
        XCTAssertEqual(s.keptBytes(bits: 8), f8.ditBytes + f8.sharedBytes)
        XCTAssertEqual(s.keptBytes(of: s.components[0], bits: 8), f8.sharedBytes)
        XCTAssertEqual(s.keptBytes(of: s.components[1], bits: 8), f8.ditBytes)
        let total = ModelSources.heartMuLaLM.totalBytes + ModelSources.heartMuLaGen.totalBytes + ModelSources.heartMuLaCodec.totalBytes
        XCTAssertEqual(s.downloadBytes, total)
        XCTAssertEqual(s.downloadBytes(of: s.components[0]), ModelSources.heartMuLaCodec.totalBytes)
        XCTAssertEqual(s.headerTagText, "22.4 GB to download")
        XCTAssertEqual(s.variantInfo.memoryGB[8], 13.68)
        XCTAssertNil(s.doesNotFitSentence)
        XCTAssertEqual(s.components.filter(\.isShared).map(\.sharedSummary), ["HeartCodec audio decoder"])
        // installed at 8 bits: nothing to download there; at 6 bits the LM only (P7c: the codec is shared by every precision)
        try installFake(root.appendingPathComponent("models"))
        m.refreshStatus()
        m.openInstall(.heartmula, "happy-new-year")
        s = try XCTUnwrap(m.installSheet)
        XCTAssertEqual(s.downloadBytes, 0)
        XCTAssertEqual(s.headerTagText, "nothing to download")
        XCTAssertEqual(s.downloadBytes(bits: 6), total - ModelSources.heartMuLaCodec.totalBytes)
        // a sixteen-gigabyte Mac: 13.68 + 8 headroom does not fit
        s.ramBytes = 16 << 30
        XCTAssertEqual(s.recommendedBits, 6)
        XCTAssertNotNil(s.doesNotFitSentence)
        // the picker's row: on disk once both directories are there
        XCTAssertEqual(m.modelState(.heartmula, "happy-new-year"), .onDisk)
    }

    func testRemoveAndChangePrecisionFromThePickerRow() throws {
        let (m, root) = try makeModel()
        let models = root.appendingPathComponent("models")
        try installFake(models)
        try UISupport.fakeConverted(models, part: "shared", variant: nil, bits: 8)   // ACE-Step's, must stay
        m.refreshStatus()
        m.changePrecision(.heartmula, "happy-new-year")
        XCTAssertEqual(m.installSheet?.changing, true)
        XCTAssertEqual(m.installSheet?.bits, 6, "the other precision is offered first")
        XCTAssertEqual(m.installSheet?.missing.map(\.id), ["heartmula-3b-happy-new-year"], "P7c: the codec is installed once for every precision")
        m.installSheet = nil
        m.removeModel(.heartmula, "happy-new-year")
        XCTAssertNotNil(m.pendingRemoveModel)
        m.confirmRemoveModel()
        XCTAssertFalse(m.installedComponents.contains("heartmula-3b-happy-new-year"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "happy-new-year", bits: 8).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8, family: .heartmula).path), "no LM left: the codec goes")
        XCTAssertTrue(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8).path))
    }

    func testProgressEstimateIsNotDrawnFromAnUpperBound() {
        var p = TakeProgress(take: 0, stage: "generate", step: 100, steps: 1501)
        p.started = [0: Date(timeIntervalSinceNow: -10)]
        XCTAssertNil(p.secondsLeft(), "the song may end long before the cap: no time-left from it")
        p.stage = "diffuse"
        XCTAssertNotNil(p.secondsLeft())
    }
}

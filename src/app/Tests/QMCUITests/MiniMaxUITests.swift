import Foundation
import XCTest
@testable import QMCCore
@testable import QMCUI

/// MiniMax Music 3 (interim runtime) through the model: the install sheet of mockup F (no precision, no conversion, the speed said),
/// the picker state, what the composer sends, and the progress words.
@MainActor
final class MiniMaxUITests: XCTestCase {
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

    func testTheInstallSheetHasNoPrecisionAndNoConversion() throws {
        let (m, _) = try makeModel()
        m.selectModel(.minimax3, "music-3")
        XCTAssertEqual(m.modelState(.minimax3, "music-3"), .notDownloaded(bytes: ModelSources.miniMaxQ8.totalBytes))
        m.openInstall(.minimax3, "music-3")
        let s = try XCTUnwrap(m.installSheet)
        XCTAssertTrue(s.isInterim); XCTAssertTrue(s.managed)
        XCTAssertEqual(s.bits, 8, "the only precision, whatever this Mac's memory says")
        XCTAssertEqual(s.recommendedBits, 8)
        // sheet F: two rows, planner 9.1 GB and the rest 3.7 GB, kept = downloaded
        XCTAssertEqual(s.components.map(\.id), ["minimax3-planner", "minimax3-synth"])
        XCTAssertEqual(s.components.map { Fmt.gb(s.downloadBytes(of: $0)) }, ["9.1 GB", "3.7 GB"])
        XCTAssertEqual(s.components.map { Fmt.gb(s.keptBytes(of: $0, bits: 8)) }, ["9.1 GB", "3.7 GB"])
        XCTAssertEqual(Fmt.gb(s.downloadBytes), "12.8 GB")
        XCTAssertEqual(s.headerTagText, "12.8 GB to download")
        XCTAssertEqual(s.info.interimNote?.contains("~18 minutes"), true)
        XCTAssertEqual(Fmt.gb(s.keptBytes(bits: 8)), "12.8 GB")
        XCTAssertEqual(Fmt.gb(s.neededBytes(bits: 8)), "25.6 GB", "download + the copy placed in the models folder")
        XCTAssertEqual(s.info.licence.name, "MiniMax-Music3 Community")
        XCTAssertNil(s.gate)
    }

    func testInstalledStateAndTheDoesNotFitSentence() throws {
        let (m, root) = try makeModel()
        try UISupport.fakeConverted(root.appendingPathComponent("models"), part: "gguf", variant: "music-3", bits: 8, family: .minimax3)
        m.refreshStatus()
        XCTAssertEqual(m.modelState(.minimax3, "music-3"), .onDisk)
        XCTAssertTrue(m.modelAvailable(.minimax3, "music-3"))
        let small = InstallSheetState(family: .minimax3, variant: "music-3", freeBytes: 1 << 40, ramBytes: 16 << 30, installed: [])
        XCTAssertNotNil(small.doesNotFitSentence, "16 GB cannot hold the child's peak plus 8 GB free, and there is no smaller precision")
        let big = InstallSheetState(family: .minimax3, variant: "music-3", freeBytes: 1 << 40, ramBytes: 96 << 30, installed: [])
        XCTAssertNil(big.doesNotFitSentence)
    }

    func testComposerSendsTheGGUFDirectoryAndTheEngineRanges() async throws {
        let log = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root) = try makeModel(stub: true, env: ["STUB_LOG": log.path])
        let models = root.appendingPathComponent("models")
        try UISupport.fakeConverted(models, part: "gguf", variant: "music-3", bits: 8, family: .minimax3)
        m.refreshStatus()
        m.requireInstalledModels = true
        m.draft.language = "en"
        m.selectModel(.minimax3, "music-3")
        XCTAssertEqual(m.generateLabel, "Generate")
        XCTAssertFalse(m.fieldEnabled(.timeSignature)); XCTAssertFalse(m.fieldEnabled(.language))
        XCTAssertTrue(m.fieldEnabled(.bpm)); XCTAssertTrue(m.fieldEnabled(.key)); XCTAssertTrue(m.fieldEnabled(.lyrics))
        m.draft.prompt = "Synthwave, driving"; m.draft.lyrics = "[Verse]\nla"; m.draft.lengthText = "0:30"; m.draft.bpmText = "92"; m.draft.key = "D minor"
        m.generate()
        XCTAssertNil(m.generateProblem)
        let ok = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 1 }
        XCTAssertTrue(ok)
        let sent = try String(contentsOf: log).split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            .first { $0["cmd"] as? String == "generate" }
        let cmd = try XCTUnwrap(sent)
        XCTAssertEqual(cmd["family"] as? String, "minimax3")
        XCTAssertEqual(cmd["weights"] as? [String: String], ["gguf": ModelLayout.ditDir(models, variant: "music-3", bits: 8).path])
        XCTAssertEqual(cmd["bpm"] as? Int, 92); XCTAssertEqual(cmd["key"] as? String, "D minor")
        for k in ["timeSignature", "language"] { XCTAssertNil(cmd[k], k) }
        XCTAssertEqual((cmd["params"] as? [String: Any])?.keys.sorted(), ["ditCfg", "lmCfg", "steps", "topK"])
    }

    func testMiniMaxProgressGivesNoEstimateButItsStagesAreNamed() {
        var p = TakeProgress(take: 0, stage: "plan", step: 100, steps: 250)
        p.started[0] = Date().addingTimeInterval(-20)
        XCTAssertNotNil(p.secondsLeft(), "another family: the estimate from the steps")
        p.phased = true
        XCTAssertNil(p.secondsLeft(), "three phases of very different length: no estimate from one of them")
        XCTAssertEqual(["plan", "diffuse", "decode"].map { Display.stageLabel($0) }, ["Planning", "Diffusion", "Decoding"])
    }

    func testTheRowMenuHasNoPrecisionChangeForMiniMax() throws {
        // the engine runs the one set it is given: removal is offered, a precision change is not (ComposerView hides the item)
        XCTAssertEqual(ModelLayout.variants(of: .minimax3), ["music-3"])
        let root = try UISupport.tempRoot()
        try UISupport.fakeConverted(root, part: "gguf", variant: "music-3", bits: 8, family: .minimax3)
        XCTAssertEqual(InstalledModels.removeOtherPrecisions(variant: "music-3", keeping: 8, models: root), 0)
        XCTAssertEqual(InstalledModels.scan(models: root).usableBits(variant: "music-3"), [8], "nothing removed")
    }
}

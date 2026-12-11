import Foundation
import QMCTestSupport
import XCTest
@testable import QMCCore
@testable import QMCUI

/// The app on the shared store: what the composer sends to the engine (the store form of `weights`, files resolved by the store), the
/// "missing model" path into the Models sheet, the status of the picker and the Enhance toggle. An in-memory store and the stub engine.
@MainActor
final class StoreUITests: XCTestCase {
    private var fixture: StoreFixture!

    override func setUp() {
        setenv("STUB_STEPS", "3", 1); setenv("STUB_STEP_MS", "5", 1); setenv("STUB_SECONDS", "0.5", 1)
    }

    override func tearDown() async throws { fixture?.cleanUp() }

    /// A model over a scratch library: the stub engine, `requireInstalledModels` on (so the queue resolves the store models), the given
    /// store models installed (at the default variant).
    private func makeModel(installed: [String] = [], log: URL? = nil) async throws -> (AppModel, URL) {
        let root = try UISupport.tempRoot()
        fixture = try await StoreFixture.make(root: root.appendingPathComponent("store"))
        await fixture.source.refreshCatalogue()
        for id in installed {
            let m = StoreFixture.models.first { $0.id == id }!
            try await fixture.install(id, m.variants.contains(.q8) ? .q8 : .native)
        }
        var env: [String: String] = [:]
        if let log { env["STUB_LOG"] = log.path }
        let m = AppModel(paths: Paths(root: root), engineURL: try UISupport.stubURL(for: self), modelSource: fixture.source, startTimers: false,
                         requireInstalledModels: true, engineEnvironment: env, updates: .off)
        m.ensureProject()
        m.refreshStatus()
        return (m, root)
    }

    private func sentGenerate(_ log: URL) throws -> [String: Any] {
        let sent = try String(contentsOf: log).split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            .first { $0["cmd"] as? String == "generate" }
        return try XCTUnwrap(sent)
    }

    private func models(of cmd: [String: Any]) throws -> [[String: Any]] {
        try XCTUnwrap((cmd["weights"] as? [String: Any])?["models"] as? [[String: Any]])
    }

    private func assertFilesAreStoreBlobs(_ models: [[String: Any]], root: URL, file: StaticString = #filePath, line: UInt = #line) throws {
        for m in models {
            let files = try XCTUnwrap(m["files"] as? [String: String], file: file, line: line)
            XCTAssertFalse(files.isEmpty, file: file, line: line)
            for (logical, path) in files {
                XCTAssertTrue(path.hasPrefix(fixture.root.path), "\(logical) -> \(path) is in the store", file: file, line: line)
                XCTAssertTrue(FileManager.default.fileExists(atPath: path), "\(logical) is on disk", file: file, line: line)
            }
        }
    }

    func testHeartMuLaSendsTwoStoreModelsAndDropsTheGreyedFields() async throws {
        let log = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root) = try await makeModel(installed: [StoreModels.heartMuLa, StoreModels.heartMuLaTokenizer], log: log)
        m.draft.bpmText = "92"; m.draft.key = "D minor"; m.draft.language = "en"
        m.selectModel(.heartmula, "happy-new-year")
        XCTAssertEqual(m.generateLabel, "Generate")
        XCTAssertEqual(m.modelState(.heartmula, "happy-new-year"), .onDisk)
        m.draft.prompt = "synthwave, nostalgic"; m.draft.lyrics = "[Verse]\nla la"; m.draft.lengthText = "0:30"; m.draft.takes = 2
        m.generate()
        XCTAssertNil(m.generateProblem)
        let ok = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 2 }
        XCTAssertTrue(ok)
        let cmd = try sentGenerate(log)
        XCTAssertEqual(cmd["family"] as? String, "heartmula")
        let ms = try models(of: cmd)
        XCTAssertEqual(ms.compactMap { $0["modelId"] as? String }, ["heartmula-3b", "heartmula-tokenizer"])
        XCTAssertEqual(ms.compactMap { $0["variant"] as? String }, ["q8", "native"])
        XCTAssertEqual(ms.compactMap { $0["bits"] as? Int }, [8, 0])
        XCTAssertEqual((ms[1]["files"] as? [String: String])?.keys.sorted(), ["tokenizer/tokenizer.json"])
        XCTAssertTrue((ms[0]["files"] as? [String: String])?["lm/qmc-model.json"] != nil)
        try assertFilesAreStoreBlobs(ms, root: root)
        for k in ["bpm", "key", "timeSignature", "language"] { XCTAssertNil(cmd[k], k) }
        XCTAssertEqual(cmd["prompt"] as? String, "synthwave, nostalgic")
        m.shutdown()
    }

    func testMiniMaxSendsItsStoreModelAsLogicalPaths() async throws {
        let log = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root) = try await makeModel(installed: [StoreModels.miniMax], log: log)
        m.selectModel(.minimax3, "music-3")
        XCTAssertEqual(m.generateLabel, "Generate")
        m.draft.prompt = "Synthwave, driving"; m.draft.lyrics = "[Verse]\nla"; m.draft.lengthText = "0:30"; m.draft.bpmText = "92"; m.draft.key = "D minor"
        m.generate()
        let ok = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 1 }
        XCTAssertTrue(ok)
        let cmd = try sentGenerate(log)
        XCTAssertEqual(cmd["family"] as? String, "minimax3")
        let ms = try models(of: cmd)
        XCTAssertEqual(ms.count, 1)
        XCTAssertEqual(ms[0]["modelId"] as? String, "minimax-music3")
        XCTAssertEqual(ms[0]["variant"] as? String, "q8"); XCTAssertEqual(ms[0]["bits"] as? Int, 8)
        let paths = ((ms[0]["files"] as? [String: String]) ?? [:]).keys
        for part in ["lm", "dit", "depth", "cond", "vocoder", "tokenizer"] { XCTAssertTrue(paths.contains { $0.hasPrefix(part + "/") }, part) }
        try assertFilesAreStoreBlobs(ms, root: root)
        XCTAssertNil((cmd["weights"] as? [String: Any])?["gguf"], "the {gguf: dir} form is gone")
        m.shutdown()
    }

    func testStableAudioSendsItsOneModelAndSetsThePeak() async throws {
        let log = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root) = try await makeModel(installed: [StoreModels.stableAudio3], log: log)
        XCTAssertTrue(m.generateLabel.hasPrefix("Download"), "ACE-Step is still the selected model and is not installed")
        m.selectModel(.stableaudio3, "medium")
        XCTAssertEqual(m.generateLabel, "Generate")
        m.draft.prompt = "soft piano"; m.draft.lengthText = "0:30"; m.draft.takes = 2
        m.generate()
        let ok = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 2 }
        XCTAssertTrue(ok)
        XCTAssertEqual(m.peakFootprintGB, 1.5)
        XCTAssertEqual(m.loadedModel, "SA3 Medium")
        let cmd = try sentGenerate(log)
        let ms = try models(of: cmd)
        XCTAssertEqual(ms.compactMap { $0["modelId"] as? String }, ["sa3-medium"])
        XCTAssertEqual(ms[0]["groupSize"] as? Int, 64)
        try assertFilesAreStoreBlobs(ms, root: root)
        XCTAssertNil(cmd["lyrics"]); XCTAssertNil(cmd["language"])
        m.shutdown()
    }

    func testAMissingModelOpensTheModelsSheetOnItWithTheReason() async throws {
        let (m, _) = try await makeModel()
        m.selectModel(.stableaudio3, "medium")
        m.draft.prompt = "x"
        XCTAssertFalse(m.showModels)
        m.generate()
        XCTAssertTrue(m.showModels)
        XCTAssertEqual(m.models.focus?.target, "sa3-medium")
        XCTAssertEqual(m.models.focus?.reason, "Stable Audio 3 needs SA3 Medium.")
        XCTAssertEqual(m.models.focusedRowId, "sa3-medium")
        m.closeModels(); XCTAssertFalse(m.showModels)
        // HeartMuLa: the row of the group, naming what is missing
        m.selectModel(.heartmula, "happy-new-year")
        m.generate()
        XCTAssertEqual(m.models.focus?.target, "HeartMuLa")
        XCTAssertEqual(m.models.focus?.reason, "HeartMuLa needs HeartMuLa.")
        m.shutdown()
    }

    func testModelStatesFollowTheStore() async throws {
        let (m, _) = try await makeModel()
        if case .notDownloaded(let b) = m.modelState(.acestep, "turbo") { XCTAssertGreaterThan(b, 0, "the catalogue's size") } else { XCTFail("nothing is installed") }
        try await fixture.install(StoreModels.aceStepTurbo, .q8)
        m.refreshStatus()
        XCTAssertEqual(m.modelState(.acestep, "turbo"), .onDisk)
        if case .notDownloaded = m.modelState(.acestep, "sft") {} else { XCTFail("sft is its own model") }
        XCTAssertTrue(m.modelAvailable(.acestep, "turbo"))
        XCTAssertFalse(m.modelAvailable(.heartmula, "happy-new-year"))
        // the tokenizer alone is not HeartMuLa
        try await fixture.install(StoreModels.heartMuLaTokenizer, .native)
        m.refreshStatus()
        XCTAssertFalse(m.modelAvailable(.heartmula, "happy-new-year"))
        try await fixture.install(StoreModels.heartMuLa, .q8)
        m.refreshStatus()
        XCTAssertTrue(m.modelAvailable(.heartmula, "happy-new-year"))
        m.shutdown()
    }

    func testTheStatusBarShowsARunningDownloadWhileTheSheetIsClosed() async throws {
        let (m, _) = try await makeModel()
        fixture.transport.setChunkDelay(milliseconds: 20)
        fixture.transport.chunkSize = 64
        let row = try XCTUnwrap(m.models.row("acestep-15-xl-turbo"))
        m.models.select(row.id, .q8)
        m.models.get(row.id)
        let started = await UISupport.eventually(10) { m.installStatusText != nil }
        XCTAssertTrue(started)
        XCTAssertFalse(m.showModels, "the sheet is closed: the status bar says it")
        XCTAssertTrue(m.installStatusText?.hasPrefix("Installing ACE-Step 1.5 XL Turbo") ?? false, m.installStatusText ?? "-")
        m.models.cancel()
        await m.models.waitForInstall()
        XCTAssertNil(m.installStatusText)
        m.shutdown()
    }

    /// I5 with the real host: the lease of a finished job stays with the warm engine, and ends when the engine unloads (removal in the Models
    /// sheet asks for that first), when it stops, and nothing is left under lease after Quit.
    func testTheWarmEngineHoldsTheLeaseUntilItUnloadsOrQuits() async throws {
        let (m, _) = try await makeModel(installed: [StoreModels.stableAudio3, StoreModels.aceStepTurbo])
        m.selectModel(.stableaudio3, "medium")
        m.draft.prompt = "soft piano"; m.draft.lengthText = "0:10"
        m.generate()
        let done = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 1 }
        XCTAssertTrue(done)
        let warm = fixture.source.warm
        let held = await UISupport.eventually { warm.heldCount == 1 }
        XCTAssertTrue(held, "the engine is warm: the lease moved to the hold")
        let leased = await fixture.store.currentLease()?.manifests.count; XCTAssertEqual(leased, 1)
        // removing the model: the engine unloads first, then the lease goes
        await m.models.willRelease?(["sa3-medium"])
        XCTAssertEqual(warm.heldCount, 0)
        let none = await fixture.store.currentLease(); XCTAssertNil(none)
        // another job, then Quit: the engine stops, the lease with it
        m.draft.prompt = "more piano"
        m.generate()
        let again = await UISupport.eventually(30) { warm.heldCount == 1 && m.queueRows.isEmpty }
        XCTAssertTrue(again)
        m.shutdown()
        let quit = await UISupport.eventually(10) { warm.heldCount == 0 }
        XCTAssertTrue(quit)
        let gone = await fixture.store.currentLease()
        XCTAssertNil(gone, "nothing is under lease after the app quit")
    }
}

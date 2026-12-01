import XCTest
@testable import QMCCore
@testable import QMCUI

/// Enhance in the app, against the stub engine (which answers `enhance` as the real one does on the wire): the button's states, Undo restoring
/// exactly the text before, errors said in place with the text untouched, cancel, the lyrics staying out of it, and how it takes its turn
/// beside a running song.
@MainActor
final class EnhanceUITests: XCTestCase {
    private var root: URL!

    override func setUp() {
        setenv("STUB_STEPS", "4", 1)
        setenv("STUB_STEP_MS", "10", 1)
        setenv("STUB_SECONDS", "0.5", 1)
    }

    /// A model over a scratch library with the stub engine and the rewriter "installed" (a manifest, as the installer leaves one).
    private func makeModel(installed: Bool = true, log: Bool = false) throws -> AppModel {
        root = try UISupport.tempRoot()
        if log { setenv("STUB_ENHANCE_LOG", root.appendingPathComponent("enhance.log").path, 1) } else { unsetenv("STUB_ENHANCE_LOG") }
        let m = UISupport.model(root: root, stub: try UISupport.stubURL(for: self))
        m.ensureProject()
        if installed { try Self.installRewriter(in: m.settings.modelsURL(in: m.paths)); m.refreshStatus() }
        return m
    }

    static func installRewriter(in models: URL, bytes: Int = 64) throws {
        let dir = ModelLayout.rewriterDir(models)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("model.safetensors"))
        let m: [String: Any] = ["format": 1, "family": "rewriter", "part": "model", "bits": 4, "files": [["name": "model.safetensors", "bytes": bytes]]]
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }

    private func settle(_ m: AppModel, timeout: TimeInterval = 15) async -> Bool {
        await UISupport.eventually(timeout) { !m.enhanceBusy }
    }

    func testEnhanceReplacesTheDescriptionAndUndoRestoresExactlyWhatWasThere() async throws {
        let m = try makeModel()
        let original = "  warm synthwave,  night drive \n with a second line  "
        m.draft.family = .heartmula; m.draft.variant = "happy-new-year"
        m.draft.prompt = original
        m.draft.lyrics = "[Verse]\nthe lyrics stay"
        m.enhance()
        XCTAssertTrue(m.enhanceBusy)
        let done = await settle(m)
        XCTAssertTrue(done)
        XCTAssertEqual(m.draft.prompt, original + " [enhanced for heartmula]")
        XCTAssertEqual(m.draft.undoPrompt, original, "the text before, byte for byte")
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nthe lyrics stay", "the lyrics are never rewritten")
        XCTAssertNil(m.enhanceNote)
        m.undoEnhance()
        XCTAssertEqual(m.draft.prompt, original)
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nthe lyrics stay")
        m.undoEnhance()   // nothing to undo: harmless
        XCTAssertEqual(m.draft.prompt, original)
        m.shutdown()
    }

    func testTheEngineIsToldTheFamilyAndOnlyWhetherThereAreLyrics() async throws {
        let m = try makeModel(log: true)
        m.draft.family = .acestep; m.draft.variant = "sft"; m.draft.instrumental = false
        m.draft.prompt = "lofi rain"
        m.draft.lyrics = "[Verse]\nSECRET WORDS"
        m.enhance(); _ = await settle(m)
        m.draft.lyrics = "   "
        m.draft.instrumental = true
        m.enhance(); _ = await settle(m)
        let log = try String(contentsOf: root.appendingPathComponent("enhance.log"))
        let lines = log.split(separator: "\n")
        XCTAssertEqual(lines.count, 2)
        XCTAssertTrue(lines[0].contains("acestep hasLyrics=1 instrumental=0"), String(lines[0]))
        XCTAssertTrue(lines[1].contains("acestep hasLyrics=0 instrumental=1"), String(lines[1]))
        XCTAssertFalse(log.contains("SECRET"), "the lyrics never reach the rewriter")
        m.shutdown()
    }

    func testAnEditForgetsTheUndoAndAnotherModelToo() async throws {
        let m = try makeModel()
        m.draft.prompt = "synthwave"
        m.enhance(); _ = await settle(m)
        XCTAssertNotNil(m.draft.undoPrompt)
        m.draft.prompt += " plus"           // the user types
        XCTAssertNil(m.draft.undoPrompt, "what Undo would restore is stale once the text is edited")
        m.draft.prompt = "synthwave"
        m.enhance(); _ = await settle(m)
        XCTAssertNotNil(m.draft.undoPrompt)
        m.selectModel(.stableaudio3, "medium")
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertNil(m.enhanceNote)
        m.shutdown()
    }

    func testAFailureIsSaidInPlaceAndTheTextIsUntouched() async throws {
        let m = try makeModel()
        m.draft.prompt = "FAILURE please"
        m.enhance(); _ = await settle(m)
        XCTAssertEqual(m.draft.prompt, "FAILURE please")
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertTrue(m.enhanceNoteIsError)
        XCTAssertTrue(m.enhanceNote?.hasPrefix("The enhancer could not write a valid description this time") ?? false, m.enhanceNote ?? "nil")
        // broken files: the engine's words, and where to fix it
        m.draft.prompt = "NOWEIGHTS"
        m.enhance(); _ = await settle(m)
        XCTAssertTrue(m.enhanceNote?.contains("model.safetensors is missing") ?? false)
        XCTAssertTrue(m.enhanceNote?.contains("Reinstall it in Settings") ?? false)
        XCTAssertEqual(m.draft.prompt, "NOWEIGHTS")
        // a description already as full as the limit allows: unchanged, with the reason, no Undo
        m.draft.prompt = "UNCHANGED"
        m.enhance(); _ = await settle(m)
        XCTAssertEqual(m.draft.prompt, "UNCHANGED")
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertEqual(m.enhanceNote, "The description is already as full as the limit allows.")
        XCTAssertFalse(m.enhanceNoteIsError)
        m.shutdown()
    }

    func testNothingToRewriteAndNotInstalledAreSaidWithoutTouchingTheEngine() throws {
        let m = try makeModel(installed: false)
        m.draft.prompt = "   "
        m.enhance()
        XCTAssertEqual(m.enhanceNote, "Write a few words first: there is nothing to build on")
        XCTAssertFalse(m.enhanceBusy)
        m.draft.prompt = "synthwave"
        m.enhance()
        XCTAssertTrue(m.enhanceNote?.contains("not installed") ?? false)
        XCTAssertTrue(m.enhanceNote?.contains("Settings") ?? false)
        XCTAssertFalse(m.enhanceBusy)
        XCTAssertNil(m.engineProcessID, "the engine was never started")
        XCTAssertEqual(m.draft.prompt, "synthwave")
    }

    func testCancelStopsTheRewriteAndLeavesTheDescription() async throws {
        let m = try makeModel()
        m.draft.prompt = "SLOW synthwave"
        m.enhance()
        let running = await UISupport.eventually(5) { m.enhanceState == .running }
        XCTAssertTrue(running)
        try await Task.sleep(nanoseconds: 150_000_000)
        m.cancelEnhance()
        let done = await settle(m)
        XCTAssertTrue(done)
        XCTAssertEqual(m.draft.prompt, "SLOW synthwave")
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertTrue(m.enhanceNote?.contains("cancelled") ?? false)
        XCTAssertFalse(m.enhanceNoteIsError)
        // and it works again
        m.draft.prompt = "synthwave"
        m.enhance(); _ = await settle(m)
        XCTAssertEqual(m.draft.prompt, "synthwave [enhanced for acestep]")
        m.shutdown()
    }

    func testTextTypedWhileItWorksIsNeverReplaced() async throws {
        let m = try makeModel()
        m.draft.prompt = "SLOW synthwave"
        m.enhance()
        _ = await UISupport.eventually(5) { m.enhanceState == .running }
        m.draft.prompt = "SLOW synthwave, and more that I just typed"
        _ = await settle(m)
        XCTAssertEqual(m.draft.prompt, "SLOW synthwave, and more that I just typed")
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertTrue(m.enhanceNote?.contains("nothing was replaced") ?? false)
        m.shutdown()
    }

    func testItTakesItsTurnBesideARunningSongAndTheQueueGoesOn() async throws {
        setenv("STUB_STEPS", "20", 1); setenv("STUB_STEP_MS", "40", 1)   // a song of about 0.8 s
        let m = try makeModel()
        m.draft.prompt = "first song"; m.draft.takes = 1
        m.generate()
        let started = await UISupport.eventually(10) { m.queue.runningRequestID != nil }
        XCTAssertTrue(started)
        m.draft.prompt = "synthwave"
        m.enhance()
        XCTAssertEqual(m.enhanceState, .waiting, "a song is being made: Enhance waits for that request")
        XCTAssertEqual(m.enhanceNote, "Waiting for the song that is being made…")
        // a second song queued while Enhance holds the engine waits, it does not fail
        m.draft.prompt = "synthwave"
        _ = await settle(m, timeout: 30)
        XCTAssertEqual(m.draft.prompt, "synthwave [enhanced for acestep]")
        m.draft.prompt = "second song"
        m.generate()
        let idle = await m.queue.waitUntilIdle(timeout: 30)
        XCTAssertTrue(idle)
        try await Task.sleep(nanoseconds: 300_000_000)
        m.reloadFeed()
        let all = m.entries.flatMap(\.takes)
        XCTAssertEqual(all.count, 2)
        XCTAssertTrue(all.allSatisfy { $0.status == .done }, "\(all.map(\.status))")
        m.shutdown()
    }

    func testAWaitCanBeCancelledAndHoldsNothing() async throws {
        setenv("STUB_STEPS", "40", 1); setenv("STUB_STEP_MS", "40", 1)
        let m = try makeModel()
        m.draft.prompt = "long song"; m.draft.takes = 1
        m.generate()
        _ = await UISupport.eventually(10) { m.queue.runningRequestID != nil }
        m.draft.prompt = "synthwave"
        m.enhance()
        XCTAssertEqual(m.enhanceState, .waiting)
        m.cancelEnhance()
        let done = await settle(m)
        XCTAssertTrue(done)
        XCTAssertFalse(m.queue.engineIsHeld)
        XCTAssertEqual(m.draft.prompt, "synthwave")
        m.queue.cancelRunning()
        _ = await m.queue.waitUntilIdle(timeout: 20)
        m.shutdown()
    }

    func testTheEnhancerRowInstallsAndRemoves() throws {
        let m = try makeModel(installed: false)
        XCTAssertFalse(m.rewriterInstalled)
        XCTAssertNil(m.installedModels.rewriterBytes)
        try Self.installRewriter(in: m.settings.modelsURL(in: m.paths), bytes: 4096)
        m.refreshStatus()
        XCTAssertTrue(m.rewriterInstalled)
        XCTAssertEqual(m.installedModels.rewriterBytes, 4096)
        m.removeEnhancer()
        XCTAssertFalse(m.rewriterInstalled)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.rewriterDir(m.settings.modelsURL(in: m.paths)).path))
        m.shutdown()
    }
}

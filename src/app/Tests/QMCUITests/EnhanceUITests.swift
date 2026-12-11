import QMCTestSupport
import QuantumSafety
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

    private var fixture: StoreFixture!

    override func tearDown() async throws { fixture?.cleanUp() }

    /// A model over a scratch library with the stub engine and the rewriter (`stylus-4b`) installed in an in-memory store.
    private func makeModel(installed: Bool = true, log: Bool = false) async throws -> AppModel {
        root = try UISupport.tempRoot()
        if log { setenv("STUB_ENHANCE_LOG", root.appendingPathComponent("enhance.log").path, 1) } else { unsetenv("STUB_ENHANCE_LOG") }
        fixture = try await StoreFixture.make(root: root.appendingPathComponent("store"))
        await fixture.source.refreshCatalogue()
        if installed { try await fixture.install(StoreModels.rewriter, .q8) }
        let m = UISupport.model(root: root, stub: try UISupport.stubURL(for: self), source: fixture.source)
        m.ensureProject()
        m.refreshStatus()
        return m
    }

    private func settle(_ m: AppModel, timeout: TimeInterval = 15) async -> Bool {
        await UISupport.eventually(timeout) { !m.enhanceBusy }
    }

    func testEnhanceReplacesTheDescriptionAndUndoRestoresExactlyWhatWasThere() async throws {
        let m = try await makeModel()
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
        let m = try await makeModel(log: true)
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

    /// A local MLX folder with what the job needs (a Stylus-shaped folder; the stub does not read the weights).
    private func makeRewriterFolder() throws -> URL {
        let d = root.appendingPathComponent("stylus-folder", isDirectory: true)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        try Data(#"{"quantization": {"bits": 8, "group_size": 64}}"#.utf8).write(to: d.appendingPathComponent("config.json"))
        try Data("SHARD".utf8).write(to: d.appendingPathComponent("model-00001-of-00001.safetensors"))
        try Data(#"{"model":"stylus-4b","version":"1.5","promptFormat":1}"#.utf8).write(to: d.appendingPathComponent("stylus.json"))
        try Data("{}".utf8).write(to: d.appendingPathComponent("tokenizer.json"))
        try Data("{}".utf8).write(to: d.appendingPathComponent("tokenizer_config.json"))
        return d
    }

    /// Settings → "Use custom rewriter" with a folder: Enhance runs on the folder with the store's Stylus 4B not installed, and the folder is kept in settings.json.
    func testACustomRewriterFolderEnhancesWithoutTheStoreStylus() async throws {
        let m = try await makeModel(installed: false)
        let folder = try makeRewriterFolder()
        m.setCustomRewriterFolder(folder.path)
        m.setCustomRewriterEnabled(true)
        XCTAssertTrue(m.rewriterInstalled, "the folder is the rewriter")
        XCTAssertNil(m.customRewriterError)
        let original = "lofi rain"
        m.draft.family = .acestep; m.draft.variant = "sft"; m.draft.instrumental = true
        m.draft.prompt = original
        m.enhance()
        XCTAssertTrue(m.enhanceBusy)
        let done = await settle(m)
        XCTAssertTrue(done)
        XCTAssertNotEqual(m.draft.prompt, original, "the stub rewrote the description")
        XCTAssertEqual(m.draft.undoPrompt, original)
        XCTAssertNil(m.enhanceNote)
        let saved = QMCCore.Settings.load(from: m.paths.settingsURL)
        XCTAssertTrue(saved.customRewriterEnabled)
        XCTAssertEqual(saved.customRewriterFolder, folder.path)
        m.shutdown()
    }

    /// A folder that is not there: Settings says why, Enhance says it in place and never asks the engine; the text is untouched.
    func testABadCustomRewriterFolderIsSaidInPlaceAndTheTextIsUntouched() async throws {
        let m = try await makeModel(installed: false, log: true)
        m.setCustomRewriterFolder(root.appendingPathComponent("missing-folder").path)
        m.setCustomRewriterEnabled(true)
        XCTAssertTrue(m.customRewriterError?.contains("is not a folder") ?? false, m.customRewriterError ?? "no error")
        let original = "lofi rain"
        m.draft.prompt = original
        m.enhance()
        XCTAssertFalse(m.enhanceBusy)
        XCTAssertEqual(m.draft.prompt, original)
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertTrue(m.enhanceNoteIsError)
        XCTAssertTrue(m.enhanceNote?.contains("is not a folder") ?? false, m.enhanceNote ?? "no note")
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("enhance.log").path), "the engine was not asked")
        m.shutdown()
    }

    func testAnEditForgetsTheUndoAndAnotherModelToo() async throws {
        let m = try await makeModel()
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
        let m = try await makeModel()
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
        XCTAssertTrue(m.enhanceNote?.contains("Reinstall it in Models") ?? false)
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

    func testNothingToRewriteAndNotInstalledAreSaidWithoutTouchingTheEngine() async throws {
        let m = try await makeModel(installed: false)
        m.draft.prompt = "   "
        m.enhance()
        XCTAssertEqual(m.enhanceNote, "Write a few words first: there is nothing to build on")
        XCTAssertFalse(m.enhanceBusy)
        m.draft.prompt = "synthwave"
        m.enhance()
        XCTAssertTrue(m.enhanceNote?.contains("not installed") ?? false)
        XCTAssertTrue(m.showModels, "the Enhance toggle opens the Models sheet on Stylus 4B")
        XCTAssertEqual(m.models.focus?.reason, "Enhance needs Stylus 4B.", "the reason names the model of the catalogue")
        XCTAssertFalse(m.enhanceBusy)
        XCTAssertNil(m.engineProcessID, "the engine was never started")
        XCTAssertEqual(m.draft.prompt, "synthwave")
    }

    // MARK: the input guard (a request with a minor cue and a sexual cue never reaches a rewriter)

    private static let blockedRequest = "a nude 12-year-old girl on a beach"

    /// With Stylus installed: the refusal is said in place as an error, the text is untouched, nothing is stored for Undo, the engine is not started.
    func testABlockedRequestNeverReachesStylusAndIsSaidInPlace() async throws {
        let m = try await makeModel(log: true)
        m.draft.prompt = Self.blockedRequest
        m.enhance()
        XCTAssertEqual(m.enhanceNote, InputGuard.refusalNote)
        XCTAssertTrue(m.enhanceNoteIsError)
        XCTAssertFalse(m.enhanceBusy)
        XCTAssertNil(m.engineProcessID, "the engine was never started")
        XCTAssertEqual(m.draft.prompt, Self.blockedRequest)
        XCTAssertNil(m.draft.undoPrompt)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("enhance.log").path), "the rewriter never saw it")
        m.shutdown()
    }

    /// The guard runs before the installed check: a blocked request does not send the user to install a model.
    func testABlockedRequestDoesNotOpenTheModelsSheet() async throws {
        let m = try await makeModel(installed: false)
        m.draft.prompt = Self.blockedRequest
        m.enhance()
        XCTAssertEqual(m.enhanceNote, InputGuard.refusalNote)
        XCTAssertFalse(m.showModels)
        m.shutdown()
    }

    /// A custom rewriter folder is guarded too.
    func testABlockedRequestNeverReachesTheCustomRewriterEither() async throws {
        let m = try await makeModel(installed: false, log: true)
        m.setCustomRewriterFolder(try makeRewriterFolder().path)
        m.setCustomRewriterEnabled(true)
        m.draft.prompt = Self.blockedRequest
        m.enhance()
        XCTAssertEqual(m.enhanceNote, InputGuard.refusalNote)
        XCTAssertFalse(m.enhanceBusy)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("enhance.log").path))
        m.shutdown()
    }

    /// A description with a child and no sexual cue, and an adult with one, are not blocked: they reach the rewriter.
    func testOrdinaryAndAdultRequestsAreNotBlocked() async throws {
        let m = try await makeModel()
        for text in ["a lullaby for a child falling asleep", "a nude figure study of a 30-year-old woman"] {
            m.draft.prompt = text
            m.enhance()
            _ = await settle(m)
            XCTAssertNotEqual(m.draft.prompt, text, "the stub rewrote it: \(text)")
            XCTAssertNotEqual(m.enhanceNote, InputGuard.refusalNote)
            m.undoEnhance()
        }
        m.shutdown()
    }

    func testCancelStopsTheRewriteAndLeavesTheDescription() async throws {
        let m = try await makeModel()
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
        let m = try await makeModel()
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
        let m = try await makeModel()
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
        let m = try await makeModel()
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

}

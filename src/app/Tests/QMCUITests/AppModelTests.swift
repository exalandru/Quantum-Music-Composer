import AppKit
import AVFoundation
import XCTest
@testable import QMCCore
@testable import QMCUI

@MainActor
final class AppModelTests: XCTestCase {
    private func makeModel(stub: Bool = false) throws -> (AppModel, URL) {
        let root = try UISupport.tempRoot()
        let m = UISupport.model(root: root, stub: stub ? try UISupport.stubURL(for: self) : nil)
        m.ensureProject()
        return (m, root)
    }

    override func setUp() {
        setenv("STUB_STEPS", "4", 1)
        setenv("STUB_STEP_MS", "10", 1)
        setenv("STUB_SECONDS", "0.5", 1)
    }

    // MARK: Rail

    func testRailWidthIsClampedRememberedAndReset() throws {
        let (m, root) = try makeModel()
        m.resizeRail(to: 9999)
        XCTAssertEqual(m.railWidth, Theme.railWRange.upperBound)
        m.resizeRail(to: 1)
        XCTAssertEqual(m.railWidth, Theme.railWRange.lowerBound)
        m.resizeRail(to: 333)
        m.commitRail()
        // A new model over the same library remembers the width.
        m.shutdown()
        let again = UISupport.model(root: root)
        XCTAssertEqual(again.railWidth, 333)
        again.resetRail()
        XCTAssertEqual(again.railWidth, Theme.railW)
        XCTAssertEqual(UIPrefs.load(from: root.appendingPathComponent("ui.json")).railWidth, Double(Theme.railW))
        again.toggleRail()
        again.shutdown()
        XCTAssertTrue(UISupport.model(root: root).railCollapsed)
    }

    // MARK: Composer

    func testGreyedFieldsKeepTheirValueAcrossModelSwitches() throws {
        let (m, _) = try makeModel()
        m.draft.bpmText = "92"; m.draft.key = "D minor"; m.draft.language = "en"; m.draft.lengthText = "3:00"
        m.draft.lyrics = "[Verse]\nla la"
        m.selectModel(.heartmula, "happy-new-year")
        XCTAssertFalse(m.fieldEnabled(.bpm)); XCTAssertFalse(m.fieldEnabled(.key)); XCTAssertFalse(m.fieldEnabled(.language))
        XCTAssertEqual(m.draft.bpmText, "92"); XCTAssertEqual(m.draft.key, "D minor"); XCTAssertEqual(m.draft.language, "en")
        let d = m.makeDraftRequest()
        XCTAssertNil(d.bpm); XCTAssertEqual(d.key, ""); XCTAssertEqual(d.language, "")
        XCTAssertEqual(d.duration, 180)   // HeartMuLa has a length
        m.selectModel(.stableaudio3, "medium")
        XCTAssertTrue(m.lyricsGreyed)
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nla la")      // kept…
        XCTAssertEqual(m.makeDraftRequest().lyrics, "")        // …not sent
        XCTAssertEqual(m.makeDraftRequest().bpm, 92)
        m.selectModel(.acestep, "sft")
        XCTAssertFalse(m.lyricsGreyed)
        XCTAssertEqual(m.makeDraftRequest().language, "en")
        XCTAssertEqual(m.makeDraftRequest().lyrics, "[Verse]\nla la")
    }

    func testPickerNeverGreysAModelOutAndSwitchingKeepsParamsPerVariant() throws {
        let (m, _) = try makeModel()
        m.draft.currentParams = ["steps": .int(12)]
        m.selectModel(.acestep, "turbo")
        XCTAssertNil(m.draft.currentParams["steps"])
        m.selectModel(.acestep, "sft")
        XCTAssertEqual(m.draft.currentParams["steps"], .int(12))
        XCTAssertTrue(m.settingsSummary.contains("12 steps"))
    }

    func testGenerateSaysWhatIsMissing() throws {
        let (m, _) = try makeModel()
        m.selectModel(.minimax3, "music-3")
        m.draft.prompt = ""
        XCTAssertTrue(m.requireInstalledModels)
        XCTAssertEqual(m.generateLabel, "Download \(m.modelName)…")
        m.generate()
        XCTAssertEqual(m.generateProblem?.field, "prompt")
        XCTAssertEqual(m.generateProblem?.message, "Write a description first")
        XCTAssertFalse(m.showModels, "a missing description is said first; the Models sheet is not opened over it")
        // Editing the description clears the message.
        m.draft.prompt = "synthwave"
        XCTAssertNil(m.generateProblem)
        m.generate()
        XCTAssertTrue(m.showModels, "a missing model opens the Models sheet")
        XCTAssertEqual(m.models.focus?.reason, "MiniMax Music 3 needs minimax-music3-gguf.", "no catalogue yet: the model id; with one, its title")
    }

    func testGenerateMessagesForOtherFields() throws {
        let (m, _) = try makeModel()
        m.requireInstalledModels = false
        m.draft.prompt = "x"
        m.draft.bpmText = "5"
        m.generate()
        XCTAssertEqual(m.generateProblem?.field, "bpm")
        m.draft.bpmText = "90"
        m.draft.randomSeed = false; m.draft.seedText = "abc"
        m.generate()
        XCTAssertEqual(m.generateProblem?.field, "seed")
    }

    // MARK: Generating with the stub

    func testGenerateTwoTakesWithTheStubEngine() async throws {
        let (m, root) = try makeModel(stub: true)
        XCTAssertFalse(m.requireInstalledModels, "a development engine needs no weights")
        m.draft.family = .acestep; m.draft.variant = "turbo"
        m.draft.prompt = "warm pads"; m.draft.takes = 2; m.draft.bpmText = "90"
        m.generate()
        XCTAssertNil(m.generateProblem)
        let idle = await m.queue.waitUntilIdle(timeout: 30)
        XCTAssertTrue(idle)
        try await Task.sleep(nanoseconds: 300_000_000)   // the last events hop to the main actor
        m.reloadFeed()
        XCTAssertEqual(m.entries.count, 1)
        let takes = m.entries[0].takes
        XCTAssertEqual(takes.count, 2)
        XCTAssertTrue(takes.allSatisfy { $0.status == .done && $0.audioFile != nil })
        for t in takes {
            XCTAssertTrue(FileManager.default.fileExists(atPath: m.audioURL(t)!.path))
            XCTAssertNotNil(m.peaks(for: t) ?? [], "peaks load asynchronously")
        }
        XCTAssertEqual(m.selectedProject?.takeCount, 2)
        XCTAssertEqual(m.loadedModel, "XL Turbo")
        let pid = m.engineProcessID
        XCTAssertNotNil(pid)
        m.shutdown()
        try await Task.sleep(nanoseconds: 500_000_000)
        XCTAssertNotEqual(kill(pid!, 0), 0, "the stub is gone after shutdown")
        _ = root
    }

    func testProgressRowsFromEngineEvents() async throws {
        setenv("STUB_STEPS", "30", 1); setenv("STUB_STEP_MS", "40", 1)
        let (m, _) = try makeModel(stub: true)
        m.draft.prompt = "slow"; m.draft.takes = 2
        m.generate()
        var seen: TakeProgress?
        for _ in 0..<100 {
            try await Task.sleep(nanoseconds: 50_000_000)
            if let p = m.progress, p.steps == 30, p.step >= 3 { seen = p; break }
        }
        XCTAssertNotNil(seen)
        XCTAssertEqual(m.generatingCount, 1)
        XCTAssertEqual(m.waitingCount, 1)
        XCTAssertTrue(m.queueActive)
        m.togglePause()
        XCTAssertTrue(m.queuePaused)
        m.togglePause()
        XCTAssertFalse(m.queuePaused)
        m.cancelRunning()
        _ = await m.queue.waitUntilIdle(timeout: 30)
        m.shutdown()
    }

    // MARK: Hover, drag, keys

    func testHoverRevealsAreDrivenByHoverState() throws {
        let (m, _) = try makeModel()
        let (r, t) = try UISupport.addTrack(m, project: m.selectedProjectID!)
        XCTAssertFalse(m.showsTakeActions(t.id)); XCTAssertFalse(m.showsEntryActions(r.id)); XCTAssertFalse(m.showsProjectActions(m.selectedProjectID!))
        m.hoveredTakeID = t.id; m.hoveredEntryID = r.id; m.hoveredProjectID = m.selectedProjectID
        XCTAssertTrue(m.showsTakeActions(t.id)); XCTAssertTrue(m.showsEntryActions(r.id)); XCTAssertTrue(m.showsProjectActions(m.selectedProjectID!))
        m.renamingProjectID = m.selectedProjectID
        XCTAssertFalse(m.showsProjectActions(m.selectedProjectID!), "no hover buttons while renaming")
        m.hoveredTakeID = "other"
        XCTAssertFalse(m.showsTakeActions(t.id))
    }

    func testTakeDragProvidesTheWavURL() async throws {
        let (m, _) = try makeModel()
        let (_, t) = try UISupport.addTrack(m, project: m.selectedProjectID!)
        let provider = m.dragProvider(for: t)
        XCTAssertTrue(provider.hasItemConformingToTypeIdentifier("public.file-url"))
        let url: URL? = await withCheckedContinuation { c in
            provider.loadItem(forTypeIdentifier: "public.file-url", options: nil) { item, _ in
                if let d = item as? Data { c.resume(returning: URL(dataRepresentation: d, relativeTo: nil)) }
                else if let u = item as? URL { c.resume(returning: u) } else { c.resume(returning: nil) }
            }
        }
        XCTAssertEqual(url?.standardizedFileURL.path, m.audioURL(t)!.standardizedFileURL.path)
        XCTAssertEqual(url?.pathExtension, "wav")
        // A take without audio drags nothing.
        var gone = t; gone.audioFile = nil
        XCTAssertFalse(m.dragProvider(for: gone).hasItemConformingToTypeIdentifier("public.file-url"))
    }

    func testSpaceTogglesThePlayerExceptInTextFields() throws {
        let (m, _) = try makeModel()
        let (_, t) = try UISupport.addTrack(m, project: m.selectedProjectID!)
        XCTAssertFalse(m.handleKey(character: " ", firstResponder: nil), "nothing is loaded yet")
        m.playTake(t)
        XCTAssertTrue(m.player.isLoaded)
        XCTAssertFalse(m.player.failed)
        let before = m.player.isPlaying
        XCTAssertFalse(m.handleKey(character: " ", firstResponder: NSTextView()))
        XCTAssertFalse(m.handleKey(character: " ", firstResponder: NSTextField()))
        XCTAssertEqual(m.player.isPlaying, before)
        XCTAssertTrue(m.handleKey(character: " ", firstResponder: NSView()))
        XCTAssertNotEqual(m.player.isPlaying, before)
        XCTAssertFalse(m.handleKey(character: "a", firstResponder: nil))
        m.player.seek(fraction: 0)
        XCTAssertTrue(m.handleKey(character: "\u{F703}", firstResponder: nil))
        XCTAssertEqual(m.player.position, 1, accuracy: 0.05, "right arrow seeks +5 s (the take is 1 s long: clamped to the end)")
        XCTAssertFalse(m.handleKey(character: "\u{F702}", firstResponder: NSTextView()), "arrows belong to the text field")
        m.player.close()
    }

    func testPlayerSeekLoopVolumeAndNavigation() throws {
        let (m, _) = try makeModel()
        let (_, a) = try UISupport.addTrack(m, project: m.selectedProjectID!, prompt: "one", seed: 1)
        let (_, b) = try UISupport.addTrack(m, project: m.selectedProjectID!, prompt: "two", seed: 2)
        m.player.outputGain = 0
        m.playTake(a)
        XCTAssertEqual(m.player.duration, 1, accuracy: 0.05)
        m.player.seek(fraction: 0.5)
        XCTAssertEqual(m.player.position, 0.5, accuracy: 0.05)
        m.player.seek(by: -10)
        XCTAssertEqual(m.player.position, 0, accuracy: 0.05)
        m.player.loop = true; m.player.volume = 0.3; m.persistPrefs()
        let prefs = UIPrefs.load(from: m.paths.root.appendingPathComponent("ui.json"))
        XCTAssertTrue(prefs.loop); XCTAssertEqual(prefs.volume, 0.3, accuracy: 0.001)
        // Feed order is newest first: b then a. Next from b goes to a.
        m.playTake(b)
        XCTAssertEqual(m.player.take?.id, b.id)
        m.player.next()
        XCTAssertEqual(m.player.take?.id, a.id)
        m.player.next()   // end of list: stays
        XCTAssertEqual(m.player.take?.id, a.id)
        m.player.previous()
        XCTAssertEqual(m.player.take?.id, b.id)
        m.closePlayer()
        XCTAssertFalse(m.player.isLoaded)
    }

    // MARK: Library

    func testReuseSettingsPromptAndSeed() throws {
        let (m, _) = try makeModel()
        let r = ComposeRequest(projectID: m.selectedProjectID!, family: .minimax3, variant: "music-3", prompt: "Basic Attributes: bpm is 100.",
                               lyrics: "[Verse]\nhi", instrumental: false, bpm: 100, key: "A minor", duration: 120, language: "en",
                               params: ["steps": .int(20), "bogus": .int(1)], format: .flac, status: .done)
        let t = Take(requestID: r.id, index: 0, seed: 777, status: .done, audioFile: "x.flac", duration: 120)
        try m.store.insert(request: r, takes: [t])
        m.reloadFeed()
        let e = m.entries[0]
        m.draft.prompt = "other"
        m.reusePrompt(e)
        XCTAssertEqual(m.draft.prompt, r.prompt)
        m.draft.family = .acestep; m.draft.variant = "turbo"
        m.reuseSettings(e)
        XCTAssertEqual(m.draft.family, .minimax3)
        XCTAssertEqual(m.draft.variant, "music-3")
        XCTAssertEqual(m.draft.bpmText, "100"); XCTAssertEqual(m.draft.key, "A minor"); XCTAssertEqual(m.draft.lengthText, "2:00")
        XCTAssertEqual(m.draft.format, .flac)
        XCTAssertEqual(m.draft.currentParams["steps"], .int(20))
        XCTAssertNil(m.draft.currentParams["bogus"], "only controls of the variant are restored")
        m.reuseSeed(t)
        XCTAssertFalse(m.draft.randomSeed)
        XCTAssertEqual(m.draft.seedText, "777")
    }

    func testSearchOverTitlesAndPromptsAndFilters() throws {
        let (m, _) = try makeModel()
        let first = m.selectedProjectID!
        let second = m.createProject(title: "Night drive")!
        try UISupport.addTrack(m, project: first, prompt: "synthwave for a long drive", lyrics: "[Verse]\nla")
        try UISupport.addTrack(m, project: first, prompt: "piano", family: .stableaudio3, variant: "medium", instrumental: true, seed: 5)
        m.searchQuery = "drive"
        XCTAssertEqual(Set(m.visibleProjects.map(\.id)), [first, second])
        XCTAssertEqual(m.searchHits[first]?.promptMatches, 1)
        XCTAssertEqual(m.searchHits[second]?.titleMatches, true)
        m.searchQuery = "zzz"
        XCTAssertTrue(m.visibleProjects.isEmpty)
        m.searchQuery = ""
        XCTAssertEqual(m.visibleProjects.count, 2)

        m.selectProject(first)
        XCTAssertEqual(m.counts.total, 2)
        m.filter.vocal = .instrumental
        XCTAssertEqual(m.counts.shown, 1, "Stable Audio 3 has no lyrics: it counts as instrumental (0.3 rule), the sung request does not")
        XCTAssertEqual(m.entries[0].request.family, .stableaudio3)
        XCTAssertTrue(m.filterIsActive)
        m.filter.vocal = .vocals
        XCTAssertEqual(m.entries.map(\.request.family), [.acestep])
        m.filter = FeedFilter(favouritesOnly: true)
        XCTAssertTrue(m.entries.isEmpty)
        m.filter = FeedFilter(families: [.stableaudio3])
        XCTAssertEqual(m.entries.count, 1)
        m.filter = FeedFilter()
        XCTAssertFalse(m.filterIsActive)
    }

    func testFavouriteAndDelete() throws {
        let (m, _) = try makeModel()
        let (_, t) = try UISupport.addTrack(m, project: m.selectedProjectID!)
        m.toggleFavourite(t)
        XCTAssertTrue(m.entries[0].takes[0].favourite)
        let file = m.audioURL(t)!
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
        m.confirmDelete(take: t)
        XCTAssertNotNil(m.pendingDeleteTake)
        m.performDelete(take: t)
        XCTAssertTrue(m.entries.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
    }

    func testProjectsRenameDeleteAndEmptyState() throws {
        let (m, _) = try makeModel()
        let id = m.selectedProjectID!
        m.renameProject(id: id, to: "Renamed")
        XCTAssertEqual(m.selectedProject?.project.title, "Renamed")
        m.confirmDeleteProject(m.selectedProject!)
        m.performDeleteProject(m.pendingDeleteProject!)
        XCTAssertTrue(m.projects.isEmpty)
        XCTAssertNil(m.selectedProjectID)
        m.ensureProject()
        XCTAssertEqual(m.projects.count, 1)
        XCTAssertEqual(m.selectedProject?.takeCount, 0)
    }

    func testSettingsAreSaved() throws {
        let (m, root) = try makeModel()
        m.setDefaultFormat(.flac)
        m.setIdleMinutes(7)
        XCTAssertEqual(m.draft.format, .flac)
        let saved = Settings.load(from: root.appendingPathComponent("settings.json"))
        XCTAssertEqual(saved.defaultFormat, .flac)
        XCTAssertEqual(saved.idleUnloadSeconds, 420)
    }

    func testEmptyLibraryGetsAFirstProject() throws {
        let m = UISupport.model(root: try UISupport.tempRoot())
        m.ensureProject()
        XCTAssertEqual(m.projects.count, 1)
    }

    func testEscapeClosesPopoversAndSheets() throws {
        let (m, _) = try makeModel()
        XCTAssertFalse(m.handleEscape())
        m.popup = .models
        XCTAssertTrue(m.handleEscape()); XCTAssertEqual(m.popup, .none)
        m.openModels()
        XCTAssertTrue(m.showModels)
        XCTAssertTrue(m.handleEscape()); XCTAssertFalse(m.showModels)
    }

    func testFormatting() {
        XCTAssertEqual(Fmt.parseLength("3:00"), 180)
        XCTAssertEqual(Fmt.parseLength("90"), 90)
        XCTAssertNil(Fmt.parseLength(""))
        XCTAssertNil(Fmt.parseLength("a:b"))
        XCTAssertEqual(Fmt.clock(67), "1:07")
        XCTAssertEqual(Fmt.age(since: Date().timeIntervalSince1970 - 44 * 86400), "44 d ago")
        XCTAssertEqual(ModelNames.name(family: .acestep, variant: "sft"), "ACE-Step XL SFT")
        XCTAssertEqual(ModelNames.name(family: .heartmula, variant: "happy-new-year"), "HeartMuLa 3B")
        XCTAssertEqual(ModelNames.oneLine(family: .stableaudio3, variant: "medium"), "Instrumentals up to 6:20 · catalogue-style prose")
    }

    func testRailIsAlphabeticalAndDoesNotJumpWhenAProjectGenerates() throws {
        let (m, _) = try makeModel()
        let zed = m.createProject(title: "Zed")!
        let alpha = m.createProject(title: "alpha")!
        let mid = m.createProject(title: "Mid")!
        XCTAssertEqual(m.projects.filter { [zed, alpha, mid].contains($0.id) }.map(\.project.title), ["alpha", "Mid", "Zed"])
        let before = m.projects.map(\.id)
        try UISupport.addTrack(m, project: zed, prompt: "newest activity")
        let r = ComposeRequest(projectID: zed, family: .acestep, variant: "sft", prompt: "running", status: .running)
        try m.store.insert(request: r, takes: [Take(requestID: r.id, index: 0, seed: 1, status: .running)], queueSeq: 1)
        m.reloadAll()
        XCTAssertTrue(m.projects.first { $0.id == zed }!.isGenerating)
        XCTAssertEqual(m.projects.map(\.id), before, "a project with new tracks or a running request keeps its place")
    }

    func testFeedFilterIsAppliedByTheStoreNotByTheFeed() throws {
        let (m, _) = try makeModel()
        let p = m.selectedProjectID!
        try UISupport.addTrack(m, project: p, prompt: "sa3 piano", family: .stableaudio3, variant: "medium", seed: 9)
        try UISupport.addTrack(m, project: p, prompt: "sung", lyrics: "[Verse]\nla", seed: 10)
        m.filter.vocal = .instrumental
        XCTAssertEqual(m.entries.map(\.request.prompt), ["sa3 piano"])
        XCTAssertEqual(try m.store.entries(projectID: p, filter: m.filter).map(\.id), m.entries.map(\.id))
    }

    func testCoreInitialisersTheUIUses() throws {
        // `AppModel` builds a `Problem` from the UI module (non-@testable import), so these initialisers are public.
        let r = ComposeRequest(projectID: "p", family: .acestep, variant: "sft", prompt: "x")
        let e = RequestEntry(request: r, takes: [])
        XCTAssertEqual(e.id, r.id)
        let snap = QueueSnapshot(running: r, waiting: [], paused: true)
        XCTAssertTrue(snap.paused)
        XCTAssertEqual(Problem(code: .badSeed, field: "seed", message: "m").field, "seed")
    }

    // MARK: Installer wiring (P5)

    func testStatusBarGetsThePeakFootprintOfTheLastDone() async throws {
        let (m, _) = try makeModel(stub: true)
        m.draft.family = .acestep; m.draft.variant = "turbo"; m.draft.prompt = "warm pads"
        m.generate()
        _ = await m.queue.waitUntilIdle(timeout: 30)
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertEqual(m.peakFootprintGB, 1.5, "`done.peakFootprintGB` of the stub, not MLX's peakMemoryGB (0.1)")
        m.shutdown()
    }

}

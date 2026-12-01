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
        XCTAssertNil(m.installSheet, "a missing description is said first; the install sheet is not opened over it")
        // Editing the description clears the message.
        m.draft.prompt = "synthwave"
        XCTAssertNil(m.generateProblem)
        m.generate()
        XCTAssertEqual(m.installSheet?.family, .minimax3)
        XCTAssertEqual(m.installSheet?.isInterim, true, "MiniMax has an installer now (no precision, no conversion): Install is not pressed here, it would download")
        // a family without an installer still says so
        m.installSheet = nil
        m.openInstall(.yue2, "3b")
        m.install()
        XCTAssertTrue(m.installSheet?.message?.contains("Only the ACE-Step, Stable Audio 3, HeartMuLa and MiniMax models") == true, "other families have no installer yet")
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

    func testInstallSheetNumbersAndDiskCheck() throws {
        let (m, _) = try makeModel()
        m.openInstall(.acestep, "sft")
        var s = m.installSheet!
        XCTAssertEqual(s.downloadBytes, m.makeInstaller().plan(variant: "sft", bits: s.bits).fetchBytes,
                       "the sheet's download size comes from the installer's plan")
        XCTAssertEqual(s.sharedInstalled.count, 0)
        s.models.shared = [8]
        XCTAssertEqual(s.missing.map(\.id), ["acestep-sft"])
        XCTAssertEqual(s.sharedInstalled.map(\.id), ["acestep-shared"])
        XCTAssertEqual(s.downloadBytes, ModelSources.aceStepSFT.totalBytes)
        s.bits = 6   // the shared parts exist at 8 bits only: at 6 they are converted again
        XCTAssertEqual(s.missing.map(\.id), ["acestep-shared", "acestep-sft"])
        s.freeBytes = 1_000_000_000
        XCTAssertTrue(s.diskShort)
        s.freeBytes = 500_000_000_000
        XCTAssertFalse(s.diskShort)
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

    func testSettingsAreSavedAndTokenGoesToTheStore() throws {
        let (m, root) = try makeModel()
        m.setDefaultFormat(.flac)
        m.setIdleMinutes(7)
        XCTAssertEqual(m.draft.format, .flac)
        let saved = Settings.load(from: root.appendingPathComponent("settings.json"))
        XCTAssertEqual(saved.defaultFormat, .flac)
        XCTAssertEqual(saved.idleUnloadSeconds, 420)
        let folder = root.appendingPathComponent("elsewhere")
        m.setModelsFolder(folder)
        XCTAssertEqual(Settings.load(from: root.appendingPathComponent("settings.json")).modelsURL(in: m.paths).path, folder.path)
        let store = MemoryTokenStore()
        let m2 = AppModel(paths: Paths(root: root), engineURL: nil, tokens: store, startTimers: false)
        XCTAssertFalse(m2.tokenIsSet)
        m2.saveToken("  hf_abc ")
        XCTAssertEqual(store.token, "hf_abc")
        XCTAssertTrue(m2.tokenIsSet)
        m2.saveToken("")
        XCTAssertNil(store.token)
    }

    func testImportSheetOnFirstLaunchAndImportRun() async throws {
        // A minimal 0.3 layout.
        let src = try UISupport.tempRoot()
        let tracks = src.appendingPathComponent("tracks")
        let dir = tracks.appendingPathComponent("t1")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: [["id": "P", "title": "Old project", "created_at": 1000.0]]).write(to: tracks.appendingPathComponent("projects.json"))
        let req: [String: Any] = ["prompt": "old song", "lyrics": "", "instrumental": true, "seed": 3, "params": ["steps": 8, "model": "turbo"]]
        let track: [String: Any] = ["id": "t1", "engine": "acestep-1.5", "status": "done", "created_at": 2000.0, "request": req,
                                    "audio": "a.wav", "meta": [String: Any](), "project_id": "P"]
        try JSONSerialization.data(withJSONObject: track).write(to: dir.appendingPathComponent("track.json"))
        try UISupport.writeWAV(dir.appendingPathComponent("a.wav"))

        let root = try UISupport.tempRoot()
        let m = UISupport.model(root: root)
        m.presentImportIfFirstLaunch(source: src)
        XCTAssertNotNil(m.importSheet)
        XCTAssertEqual(m.importSheet?.scan?.tracks, 1)
        await m.startImport()
        XCTAssertNil(m.importSheet)
        XCTAssertEqual(m.projects.map(\.project.title), ["Old project"])
        XCTAssertEqual(m.selectedProject?.takeCount, 1)
        XCTAssertEqual(m.settings.lastImport?.takes, 1)
        // Not offered again.
        m.presentImportIfFirstLaunch(source: src)
        XCTAssertNil(m.importSheet)

        // Declining is remembered, and an empty library gets a first project.
        let root2 = try UISupport.tempRoot()
        let m2 = UISupport.model(root: root2)
        m2.presentImportIfFirstLaunch(source: src)
        m2.declineImport()
        XCTAssertNil(m2.importSheet)
        XCTAssertEqual(m2.projects.count, 1)
        m2.presentImportIfFirstLaunch(source: src)
        XCTAssertNil(m2.importSheet)
    }

    func testEscapeClosesPopoversAndSheets() throws {
        let (m, _) = try makeModel()
        XCTAssertFalse(m.handleEscape())
        m.popup = .models
        XCTAssertTrue(m.handleEscape()); XCTAssertEqual(m.popup, .none)
        m.openInstall(.acestep, "sft")
        XCTAssertTrue(m.handleEscape()); XCTAssertNil(m.installSheet)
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

    func testModelStatesFollowTheModelsFolder() throws {
        let (m, root) = try makeModel()
        if case .notDownloaded = m.modelState(.acestep, "turbo") {} else { XCTFail("nothing is installed") }
        // A converted directory counts when its qmc-model.json is valid, not when a folder exists.
        try FileManager.default.createDirectory(at: root.appendingPathComponent("models/acestep/turbo-8bit"), withIntermediateDirectories: true)
        m.refreshStatus()
        if case .notDownloaded = m.modelState(.acestep, "turbo") {} else { XCTFail("an empty folder is not an install") }
        try UISupport.fakeConverted(root.appendingPathComponent("models"), part: "shared", variant: nil, bits: 8)
        try UISupport.fakeConverted(root.appendingPathComponent("models"), part: "dit", variant: "turbo", bits: 8)
        m.refreshStatus()
        XCTAssertEqual(m.modelState(.acestep, "turbo"), .onDisk)
        if case .notDownloaded = m.modelState(.acestep, "sft") {} else { XCTFail("sft is missing its own part") }
        XCTAssertTrue(m.modelAvailable(.acestep, "turbo"))
        XCTAssertFalse(m.modelAvailable(.heartmula, "happy-new-year"))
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

    func testInstallSheetStateNamesWhoTheSharedPartsWereInstalledWith() {
        var models = InstalledModels()
        models.shared = [8]; models.dits = ["sft": [8]]
        var s = InstallSheetState(family: .acestep, variant: "turbo", freeBytes: 100_000_000_000, ramBytes: 96 << 30,
                                  installed: [], models: models)
        XCTAssertEqual(s.sharedInstalledWith, ["XL SFT"])
        XCTAssertEqual(s.missing.map(\.id), ["acestep-turbo"], "a second model installs only what it adds")
        XCTAssertEqual(s.memoryGB(bits: 8), 11.99)
        XCTAssertEqual(s.memoryGB(bits: 6), 11.98)
        s.models.dits = [:]
        XCTAssertTrue(s.sharedInstalledWith.isEmpty, "shared parts alone are not 'installed with SFT'")
        XCTAssertEqual(InstallSheetState(family: .minimax3, variant: "music-3", freeBytes: 0, ramBytes: 0, installed: []).memoryGB(bits: 8), ModelFootprints.miniMaxPeakGB, "MiniMax: the measured peak of the real run (P8)")
        XCTAssertNil(InstallSheetState(family: .yue2, variant: "3b", freeBytes: 0, ramBytes: 0, installed: []).memoryGB(bits: 8), "no figure for a family that is not built")
        XCTAssertEqual(InstallSheetState(family: .heartmula, variant: "happy-new-year", freeBytes: 0, ramBytes: 0, installed: []).memoryGB(bits: 8), 13.68, "HeartMuLa: the measured 120 s peak (P7c: fp32 codec)")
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

    func testInstallIsRefusedBeforeDownloadingWhenTheDiskIsShort() throws {
        let (m, _) = try makeModel()
        m.openInstall(.acestep, "sft")
        m.installSheet?.freeBytes = 1_000_000_000
        m.install()
        XCTAssertEqual(m.installSheet?.isInstalling, false)
        XCTAssertNil(m.installRun)
        XCTAssertTrue(m.installSheet?.message?.contains("Not enough space") == true, m.installSheet?.message ?? "-")
    }

    func testInstallIsRefusedOnAMacThatCannotKeepHeadroom() throws {
        var s = InstallSheetState(family: .acestep, variant: "turbo", freeBytes: 500_000_000_000, ramBytes: 16 << 30, installed: [])
        XCTAssertEqual(s.doesNotFitSentence, "needs ~12 GB plus 8 GB kept free; this Mac has 16 GB")
        s.ramBytes = 96 << 30
        XCTAssertNil(s.doesNotFitSentence)
        XCTAssertEqual(s.recommendedBits, 8)
        s.ramBytes = 20 << 30; s.variant = "sft"
        XCTAssertEqual(s.recommendedBits, 6, "12.99 + 8 GB does not fit 20 GB, 6 bits (11.98) does")
    }

    func testSheetSizesAreTheMeasuredOnes() throws {
        let (m, _) = try makeModel()
        m.openInstall(.acestep, "turbo")
        let s = m.installSheet!
        XCTAssertTrue(s.sizesMeasured)
        XCTAssertEqual(s.downloadBytes, ModelSources.aceStepTurbo.totalBytes + ModelSources.aceStepRoot.totalBytes + ModelSources.aceStepPlanner.totalBytes)
        XCTAssertEqual(s.keptBytes(bits: 8), 4_705_040_149 + 7_095_593_121)
        XCTAssertEqual(s.keptBytes(bits: 6), 3_686_610_497 + 6_008_937_753)
    }

    /// With a local hub cache holding the fixture files, the sheet says 0 to download (the plan's fetchBytes) and the
    /// needed bytes are the plan's; without the cache, the sheet reports plan.fetchBytes.
    func testSheetDownloadFiguresComeFromTheInstallerPlan() throws {
        let (m, root) = try makeModel()
        let cache = try UISupport.hubCache(root: root)
        m.setLocalHFCache(cache.path)
        m.installSources = UISupport.fixtureSources
        m.openInstall(.acestep, "turbo")
        let s = m.installSheet!
        let plan = s.plan!
        XCTAssertEqual(s.downloadBytes, 0, "a local cache holds every file: nothing to download")
        XCTAssertEqual(s.keptBytes(bits: s.bits), plan.convertedBytes)
        XCTAssertEqual(s.neededBytes(bits: s.bits), plan.neededBytes)
        XCTAssertEqual(s.headerTagText, "nothing to download")
        XCTAssertTrue(s.downloadRowText.contains("found on this Mac, not downloaded"), s.downloadRowText)
        m.setLocalHFCache(nil)
        m.openInstall(.acestep, "turbo")
        let s2 = m.installSheet!
        let plan2 = s2.plan!
        XCTAssertEqual(s2.downloadBytes, plan2.fetchBytes)
        XCTAssertEqual(s2.keptBytes(bits: s2.bits), plan2.convertedBytes)
        XCTAssertEqual(s2.neededBytes(bits: s2.bits), plan2.neededBytes)
        XCTAssertEqual(s2.headerTagText, "\(Fmt.gb(plan2.fetchBytes)) to download")
        XCTAssertFalse(s2.downloadRowText.contains("found on this Mac"))
    }

    func testRemoveAsksFirstAndKeepsSharedPartsWhileAnotherModelUsesThem() throws {
        let (m, root) = try makeModel()
        let models = root.appendingPathComponent("models")
        try UISupport.fakeConverted(models, part: "shared", variant: nil, bits: 8)
        try UISupport.fakeConverted(models, part: "dit", variant: "turbo", bits: 8)
        try UISupport.fakeConverted(models, part: "dit", variant: "sft", bits: 8)
        m.refreshStatus()
        m.removeModel(.acestep, "turbo")
        XCTAssertNotNil(m.pendingRemoveModel)
        XCTAssertTrue(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "turbo", bits: 8).path), "nothing is deleted before the confirmation")
        m.confirmRemoveModel()
        XCTAssertNil(m.pendingRemoveModel)
        XCTAssertEqual(Set(m.installedComponents.filter { $0.hasPrefix("acestep") }), Set(["acestep-shared", "acestep-sft"]))
        XCTAssertTrue(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8).path))
    }

    func testChangePrecisionOffersTheOtherPrecision() throws {
        let (m, root) = try makeModel()
        let models = root.appendingPathComponent("models")
        try UISupport.fakeConverted(models, part: "shared", variant: nil, bits: 8)
        try UISupport.fakeConverted(models, part: "dit", variant: "turbo", bits: 8)
        m.refreshStatus()
        m.changePrecision(.acestep, "turbo")
        XCTAssertEqual(m.installSheet?.changing, true)
        XCTAssertEqual(m.installSheet?.bits, 6)
        XCTAssertEqual(m.installSheet?.missing.map(\.id), ["acestep-shared", "acestep-turbo"], "at 6 bits both parts are converted again")
    }

    /// The whole install through the model: a local hub cache with fixture repositories (used in place), the stub engine as the
    /// converter. The sheet follows the progress; the originals are never copied; the manifests decide what is installed.
    func testInstallThroughTheModelWithALocalSourceAndTheStubEngine() async throws {
        let (m, root) = try makeModel(stub: true)
        let cache = try UISupport.hubCache(root: root)
        m.setLocalHFCache(cache.path)
        m.installSources = UISupport.fixtureSources
        m.openInstall(.acestep, "turbo")
        m.installSheet?.bits = 8
        m.install()
        XCTAssertEqual(m.installSheet?.isInstalling, true)
        let done = await UISupport.eventually(30) { m.installRun == nil }
        XCTAssertTrue(done)
        XCTAssertNil(m.installSheet, "the sheet closes when the installation succeeds")
        XCTAssertEqual(Set(m.installedComponents.filter { $0.hasPrefix("acestep") }), Set(["acestep-shared", "acestep-turbo"]))
        XCTAssertEqual(m.installedModels.usableBits(variant: "turbo"), [8])
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(root.appendingPathComponent("models")).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: cache.appendingPathComponent("hub/models--T--turbo/snapshots/\(UISupport.fixtureSources.turbo.revision)/config.json").path),
                      "the local source is untouched")
        m.shutdown()
    }

    func testCancelInstallDropsEverythingAndClosesTheSheet() async throws {
        let (m, root) = try makeModel(stub: true)
        let cache = try UISupport.hubCache(root: root)
        m.setLocalHFCache(cache.path)
        m.installSources = UISupport.fixtureSources
        setenv("STUB_STEP_MS", "150", 1)
        defer { unsetenv("STUB_STEP_MS") }
        m.openInstall(.acestep, "turbo")
        m.install()
        let converting = await UISupport.eventually(20) { m.installRun?.progress?.phase == .converting }
        XCTAssertTrue(converting)
        XCTAssertTrue(m.installStatusText?.contains("converting") == true, m.installStatusText ?? "-")
        m.continueInBackground()
        XCTAssertNil(m.installSheet)
        XCTAssertNotNil(m.installRun, "the installation goes on with the sheet closed")
        m.openInstall(.acestep, "turbo")
        XCTAssertEqual(m.installSheet?.isInstalling, true, "reopening the sheet shows the running installation")
        m.cancelInstall()
        let ended = await UISupport.eventually(20) { m.installRun == nil }
        XCTAssertTrue(ended)
        XCTAssertNil(m.installSheet)
        let models = root.appendingPathComponent("models")
        XCTAssertTrue(m.installedModels.componentIDs.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8).path), "the converted shared part is removed too")
        m.shutdown()
    }
}

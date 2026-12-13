import AppKit
import Foundation
import Observation
import QMCCore
import QuantumModels
import QuantumSafety
import QuantumUpdates
import UniformTypeIdentifiers

extension UpdateNotifier {
    /// A notifier that never checks and never shows: what every test model gets.
    public static var off: UpdateNotifier { UpdateNotifier(app: .qmc, checker: nil) }
}

public enum Popup: Equatable { case none, models, key, settings, queue }

/// Latest engine progress of the running request.
public struct TakeProgress: Equatable {
    public var take: Int?
    public var stage: String
    public var step: Int
    public var steps: Int
    /// When each take index first reported progress (for the time-left estimate).
    public var started: [Int: Date] = [:]
    /// MiniMax-Music3 reports three phases of very different length (planning, synthesis, decoding): no estimate can come from the
    /// steps of one of them, so none is given.
    public var phased = false

    /// Seconds left for the current take, once at least one step is done.
    public func secondsLeft(now: Date = Date()) -> Double? {
        // HeartMuLa's `generate` steps are an upper bound (the model ends the song itself): no estimate from them.
        guard let i = take, let s = started[i], step > 0, steps > step, stage != "generate", !phased else { return nil }
        let per = now.timeIntervalSince(s) / Double(step)
        return per * Double(steps - step)
    }
}

public struct QueueRow: Equatable, Identifiable {
    public var id: String { "\(requestID)#\(takeIndex)" }
    public var requestID: String
    public var takeIndex: Int
    public var takeCount: Int
    public var seed: UInt64
    public var title: String
    public var model: String
    public var family: Family
    public var running: Bool
}

public enum ModelState: Equatable {
    case loaded, onDisk, notDownloaded(bytes: Int64)
}

/// The one model of the window: library, composer, queue, player, sheets.
@MainActor
@Observable
public final class AppModel {
    /// The quiet "Update available" item of the status bar (QuantumUpdates: daily, background, silent offline).
    public let updates: UpdateNotifier
    public let paths: Paths
    public private(set) var store: Store
    public private(set) var settings: QMCCore.Settings
    public let engineURL: URL?
    public var devEngine: Bool { engineURL != nil }
    /// Generate needs the model on disk. Off only with a development engine (the stub), which needs no weights.
    public var requireInstalledModels: Bool
    /// The shared model store: the Models sheet's controller, installs, leases (QuantumKit's `AppModels` underneath).
    public let modelSource: ModelSource
    public var models: AppModels { modelSource.models }
    public let player = PlayerModel()
    @ObservationIgnored public private(set) var queue: Queue!
    @ObservationIgnored private var host: EngineHost?
    @ObservationIgnored private let runner = ObservingRunner()
    @ObservationIgnored private var jobModels: StoreJobModels?
    @ObservationIgnored private var prefsURL: URL { paths.root.appendingPathComponent("ui.json") }
    @ObservationIgnored private var statusTimer: Timer?
    @ObservationIgnored private var toastTask: Task<Void, Never>?
    @ObservationIgnored private var keyMonitor: Any?
    @ObservationIgnored public var peaksCache: [String: [Double]] = [:]
    @ObservationIgnored private var peaksLoading: Set<String> = []

    // Library
    public private(set) var projects: [ProjectSummary] = []
    public var selectedProjectID: String?
    public var searchQuery = "" { didSet { runSearch() } }
    public private(set) var searchHits: [String: SearchHit] = [:]
    public var searchFocusToken = 0
    public private(set) var entries: [RequestEntry] = []
    public private(set) var counts: (shown: Int, total: Int) = (0, 0)
    public var filter = FeedFilter() { didSet { filterChanged() } }
    public private(set) var libraryBytes: Int64 = 0
    public private(set) var freeBytes: Int64 = 0

    // Rail
    public var railWidth: CGFloat = Theme.railW
    public var railCollapsed = false

    // Composer
    public var draft = ComposerDraft() {
        didSet {
            if oldValue != draft { generateProblem = nil }
            // Typing in the description (or changing the model) forgets what Undo would restore; Enhance's own edits do not.
            if !applyingEnhance, draft.undoPrompt != nil, oldValue.prompt != draft.prompt || oldValue.family != draft.family { draft.undoPrompt = nil }
            if oldValue.family != draft.family, enhanceState == .idle { enhanceNote = nil; enhanceNoteIsError = false }
        }
    }
    public private(set) var generateProblem: Problem?
    /// Enhance: the line under the description (what is happening, what was left as it was, or what went wrong, in place).
    public var enhanceNote: String?
    public private(set) var enhanceNoteIsError = false
    public private(set) var enhanceState: EnhanceState = .idle
    @ObservationIgnored private var enhanceTask: Task<Void, Never>?
    @ObservationIgnored private var enhanceRequestID: String?
    /// While Enhance puts its result into the draft, the edit is not "the user typing" (which forgets the Undo).
    @ObservationIgnored private var applyingEnhance = false

    // Queue / engine
    public private(set) var queueSnapshot: QueueSnapshot?
    public private(set) var queuePaused = false
    public private(set) var queueRows: [QueueRow] = []
    public private(set) var progress: TakeProgress?
    public private(set) var engineLine = "No engine"
    public private(set) var loadedModel: String?
    /// Kernel lifetime peak of the engine's `phys_footprint` reported by the last `done` (falls back to MLX's peak).
    public private(set) var peakFootprintGB: Double?
    /// Store models installed for this app (ids), from `installs.json`; refreshed with the status bar.
    public private(set) var installedIds: Set<String> = []
    /// The family of the request the engine is working on (from its events), `nil` when idle.
    private var runningFamily: Family?

    // Chrome
    public var popup: Popup = .none
    /// The in-app Models sheet (QuantumModels), over the dimmed window.
    public private(set) var showModels = false
    public var toast: String?
    public var pendingDeleteProject: ProjectSummary?
    public var pendingDeleteRequest: RequestEntry?
    public var pendingDeleteTake: Take?
    public var renamingProjectID: String?
    public var expandedPrompts: Set<String> = []
    public var expandedLyrics: Set<String> = []

    // Hover (the views reveal actions from these; tests set them)
    public var hoveredProjectID: String?
    public var hoveredEntryID: String?
    public var hoveredTakeID: String?

    /// - Parameters:
    ///   - engineURL: the engine to run (the bundled `Contents/Helpers/qmc-engine`, `QMC_ENGINE_PATH`, or a test stub).
    ///   - requireInstalledModels: Generate needs the model on disk. `nil` = yes unless a development engine is attached.
    ///   - updates: the update notice; `nil` = the real one (daily GitHub check). Tests pass `.off`: they never reach the network.
    ///   - modelSource: the model store (the app: `ModelSource.standard()`, the shared store; tests: a temp root and an in-memory transport).
    public init(paths: Paths = .standard(), engineURL: URL? = nil, modelSource: ModelSource? = nil,
                startTimers: Bool = true, requireInstalledModels: Bool? = nil, engineEnvironment: [String: String] = [:],
                updates: UpdateNotifier? = nil) {
        self.updates = updates ?? .standard(app: .qmc)
        self.paths = paths
        self.engineURL = engineURL
        self.requireInstalledModels = requireInstalledModels ?? (engineURL == nil)
        self.modelSource = modelSource ?? ModelSource.standard()
        try? paths.ensureDirectories()
        let loaded = QMCCore.Settings.load(from: paths.settingsURL)
        settings = loaded
        // A library that cannot be opened is a startup failure the app cannot hide: the reason (for a library of a newer version,
        // "...Update the app to open it.") is the message of the stop.
        do { store = try Store(paths: paths) } catch { preconditionFailure("The library cannot be opened: \(error.localizedDescription)") }
        let prefs = UIPrefs.load(from: paths.root.appendingPathComponent("ui.json"))
        railWidth = Self.clampRail(CGFloat(prefs.railWidth))
        railCollapsed = prefs.railCollapsed
        player.loop = prefs.loop
        player.volume = prefs.volume
        selectedProjectID = prefs.projectID
        draft = prefs.draft
        filter = FeedFilter(families: Set(prefs.filterFamilies.compactMap(Family.init(rawValue:))),
                            vocal: VocalFilter(rawValue: prefs.filterVocal) ?? .all, favouritesOnly: prefs.filterFavourites)

        if let url = engineURL {
            let h = EngineHost(config: EngineHost.Config(executable: url, environment: engineEnvironment, logURL: paths.engineLogURL))
            h.idleSecondsProvider = { [weak self] in self?.idleSeconds.get ?? 0 }
            host = h
            runner.base = h
        }
        runner.observer = { [weak self] cmd, ev in
            Task { @MainActor in self?.observe(cmd, ev) }
        }
        let leases = StoreJobModels(self.modelSource)
        jobModels = leases
        queue = try! Queue(store: store, runner: runner, models: self.requireInstalledModels ? leases : nil)
        queue.onEvent = { [weak self] e in Task { @MainActor in self?.handle(e) } }

        // I5: what the warm engine holds, the app holds a store lease on. It ends when the engine unloads, stops or dies; removing a
        // model in the Models sheet first asks the engine to let go of it.
        let warm = self.modelSource.warm
        host?.onUnloaded = { warm.engineGone() }
        host?.onStop = { _ in warm.engineGone() }
        self.modelSource.setQueuedJobCounter { [weak self] ids in self?.queuedJobs(using: ids) ?? 0 }
        self.models.willRelease = { [weak self] ids in await self?.releaseWarm(ifHolding: ids) }
        // Another process (the Portal, another app) changed the store: the installed ids follow without a user action.
        self.models.onExternalChange = { [weak self] in self?.refreshStatus() }
        idleSeconds.set(settings.idleUnloadSeconds)
        player.onNavigate = { [weak self] t in self?.playTake(t) }
        reloadAll()
        if selectedProjectID == nil || !projects.contains(where: { $0.id == selectedProjectID }) {
            selectedProjectID = projects.first?.id
        }
        reloadFeed()
        refreshStatus()
        if startTimers {
            Task { [weak self] in await self?.modelSource.start(); self?.refreshStatus() }
            statusTimer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.refreshStatus() }
            }
            queue.kick()
        }
    }

    @ObservationIgnored private let idleSeconds = LockedBox<Int>(0)

    // MARK: - Reloading

    public func reloadAll() {
        // The rail is alphabetical, as drawn: a project that starts generating does not jump.
        projects = ((try? store.projectSummaries()) ?? []).sorted {
            let c = $0.project.title.localizedCaseInsensitiveCompare($1.project.title)
            return c == .orderedSame ? $0.id < $1.id : c == .orderedAscending
        }
        runSearch()
    }

    public func reloadFeed() {
        guard let pid = selectedProjectID else { entries = []; counts = (0, 0); updatePlaylist(); return }
        entries = (try? store.entries(projectID: pid, filter: filter)) ?? []
        let c = try? store.takeCounts(projectID: pid, filter: filter)
        counts = (c?.shown ?? 0, c?.total ?? 0)
        updatePlaylist()
    }

    private func updatePlaylist() {
        player.playlist = entries.flatMap { $0.takes.filter { $0.status == .done && $0.audioFile != nil } }
    }

    private func refreshQueue() {
        queueSnapshot = try? queue.snapshot()
        queuePaused = queue.isPaused
        var rows: [QueueRow] = []
        let reqs = [queueSnapshot?.running].compactMap { $0 } + (queueSnapshot?.waiting ?? [])
        for r in reqs {
            let takes = (try? store.takes(requestID: r.id)) ?? []
            for t in takes where t.status == .running || t.status == .queued {
                rows.append(QueueRow(requestID: r.id, takeIndex: t.index, takeCount: takes.count, seed: t.seed,
                                     title: Display.titleOf(prompt: r.prompt), model: ModelNames.name(of: r),
                                     family: r.family, running: t.status == .running))
            }
        }
        queueRows = rows
        if queueSnapshot?.running == nil { progress = nil }
    }

    public func refreshStatus() {
        libraryBytes = store.audioBytes()
        freeBytes = ModelFiles.freeBytes(at: modelSource.storeRoot)
        installedIds = modelSource.installedIds
        Task { [weak self] in
            guard let self else { return }
            await self.modelSource.refreshInstalled()
            if self.installedIds != self.modelSource.installedIds { self.installedIds = self.modelSource.installedIds }
        }
        if host == nil { engineLine = "No engine" }
        else if host!.isBusy { engineLine = "Engine busy" }
        else if host!.isRunning { engineLine = "Engine ready" }
        else { engineLine = "Engine idle" }
        if !(host?.isRunning ?? false) { loadedModel = nil }
    }

    private func handle(_ e: QueueEvent) {
        switch e {
        case .progress(_, let take, let stage, let step, let steps):
            var p = progress ?? TakeProgress(take: take, stage: stage, step: step, steps: steps)
            if let t = take, p.started[t] == nil { p.started[t] = Date() }
            p.take = take; p.stage = stage; p.step = step; p.steps = steps
            p.phased = runningFamily == .minimax3
            progress = p
            if queueSnapshot?.running == nil { refreshQueue() }
        case .changed:
            reloadAll(); reloadFeed(); refreshQueue()
        case .finished:
            runningFamily = nil
            reloadAll(); reloadFeed(); refreshQueue(); refreshStatus()
        }
    }

    private func observe(_ cmd: GenerateCommand, _ ev: EngineEvent) {
        switch ev {
        case .loaded, .stage, .progress:
            runningFamily = cmd.family
            loadedModel = ModelNames.shortName(family: cmd.family, variant: cmd.variant)
        case .done(_, _, let mem, let foot):
            if let g = foot ?? mem { peakFootprintGB = g }
        default: break
        }
    }

    // MARK: - Projects

    public func selectProject(_ id: String) {
        guard selectedProjectID != id else { return }
        selectedProjectID = id
        popup = .none
        reloadFeed()
        persistPrefs()
    }

    public var selectedProject: ProjectSummary? { projects.first { $0.id == selectedProjectID } }

    @discardableResult
    public func createProject(title: String = "Untitled project") -> String? {
        guard let p = try? store.createProject(title: title) else { return nil }
        reloadAll()
        selectedProjectID = p.id
        reloadFeed()
        persistPrefs()
        return p.id
    }

    public func renameProject(id: String, to title: String) {
        do { try store.renameProject(id: id, title: title) } catch { showToast(error.localizedDescription) }
        reloadAll()
    }

    public func confirmDeleteProject(_ s: ProjectSummary) { pendingDeleteProject = s }

    public func performDeleteProject(_ s: ProjectSummary) {
        pendingDeleteProject = nil
        if let t = player.take, entries.contains(where: { $0.takes.contains { $0.id == t.id } }), s.id == selectedProjectID { player.close() }
        _ = try? store.deleteProject(id: s.id)
        reloadAll()
        if selectedProjectID == s.id { selectedProjectID = projects.first?.id }
        reloadFeed()
        refreshQueue()
        persistPrefs()
    }

    /// First launch with an empty library and nothing to import: a first project so the composer is usable.
    public func ensureProject() {
        if projects.isEmpty { createProject() }
    }

    public var visibleProjects: [ProjectSummary] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        return q.isEmpty ? projects : projects.filter { searchHits[$0.id] != nil }
    }

    private func runSearch() {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { searchHits = [:]; return }
        let hits = (try? store.search(q)) ?? []
        searchHits = Dictionary(uniqueKeysWithValues: hits.map { ($0.project.id, $0) })
    }

    public func focusSearch() {
        if railCollapsed { toggleRail() }
        searchFocusToken += 1
    }

    // MARK: - Rail width

    public static func clampRail(_ w: CGFloat) -> CGFloat { min(max(w, Theme.railWRange.lowerBound), Theme.railWRange.upperBound) }
    public func resizeRail(to w: CGFloat) { railWidth = Self.clampRail(w) }
    public func commitRail() { persistPrefs() }
    public func resetRail() { railWidth = Theme.railW; persistPrefs() }
    public func toggleRail() { railCollapsed.toggle(); persistPrefs() }

    // MARK: - Filters

    private func filterChanged() { reloadFeed(); persistPrefs() }

    public var filterIsActive: Bool { !filter.families.isEmpty || filter.vocal != .all || filter.favouritesOnly }

    // MARK: - Composer

    public var family: FamilyInfo { Catalogue.info(draft.family) }
    public var variant: Variant { Catalogue.variant(draft.family, draft.variant) ?? family.defaultVariant }
    public var modelName: String { ModelNames.name(family: draft.family, variant: draft.variant) }

    /// Switching models changes only family and variant: every field keeps its value.
    public func selectModel(_ f: Family, _ v: String) {
        draft.family = f
        draft.variant = v
        popup = .none
    }

    public func fieldEnabled(_ f: ComposeField) -> Bool { family.fields.contains(f) }

    public var lyricsGreyed: Bool { !family.fields.contains(.lyrics) || (family.fields.contains(.instrumental) && draft.instrumental) }

    public func modelState(_ f: Family, _ v: String) -> ModelState {
        let missing = Catalogue.missingModels(family: f, variant: v, installed: installedIds)
        if !missing.isEmpty { return .notDownloaded(bytes: modelSource.downloadBytes(.music(family: f, variant: v))) }
        if loadedModel == ModelNames.shortName(family: f, variant: v) { return .loaded }
        return .onDisk
    }

    /// Whether Generate may run now: the model is on disk, or a development engine is attached.
    public func modelAvailable(_ f: Family, _ v: String) -> Bool {
        !requireInstalledModels || Catalogue.missingModels(family: f, variant: v, installed: installedIds).isEmpty
    }

    public var currentValues: (bpm: Int?, length: Double?) {
        (Int(draft.bpmText.trimmingCharacters(in: .whitespaces)), Fmt.parseLength(draft.lengthText))
    }

    /// The request the composer would send: fields the model cannot use are dropped here (and only here).
    public func makeDraftRequest() -> DraftRequest {
        let f = family.fields
        let lyricsUsed = f.contains(.lyrics)
        return DraftRequest(
            family: draft.family, variant: draft.variant, prompt: draft.prompt,
            lyrics: lyricsUsed ? draft.lyrics : "",
            instrumental: f.contains(.instrumental) ? draft.instrumental : false,
            bpm: f.contains(.bpm) ? currentValues.bpm : nil,
            key: f.contains(.key) ? draft.key : "",
            timeSignature: nil,
            duration: f.contains(.duration) ? currentValues.length : nil,
            language: f.contains(.language) ? draft.language : "",
            params: draft.currentParams, takes: draft.takes)
    }

    public var settingsSummary: String {
        Catalogue.settingsSummary(variant: variant, params: draft.currentParams, randomSeed: draft.randomSeed)
    }

    /// The label of the Generate button.
    public var generateLabel: String {
        modelAvailable(draft.family, draft.variant) ? "Generate" : "Download \(modelName)…"
    }

    /// Generate says what is missing: a download, a description, a number out of range.
    public func generate() {
        guard let pid = selectedProjectID else { showToast("Create a project first"); return }
        let d = makeDraftRequest()
        // A model this Mac cannot run is refused before anything is downloaded or queued.
        if let p = queue.memoryProblem(family: d.family) { generateProblem = p; return }
        let problems = Catalogue.validate(d, installed: requireInstalledModels ? installedIds : nil)
        // The first thing missing is said; a missing model alone opens the Models sheet on it.
        if let p = problems.first(where: { $0.code != .modelMissing }) {
            generateProblem = p; return
        }
        if problems.contains(where: { $0.code == .modelMissing }) { openModels(forMusic: draft.family, draft.variant); return }
        var seeds: [UInt64]?
        if !draft.randomSeed {
            guard let s = UInt64(draft.seedText.trimmingCharacters(in: .whitespaces)) else {
                generateProblem = Problem(code: .badSeed, field: "seed", message: "The seed is a whole number"); return
            }
            seeds = (0..<d.takes).map { s &+ UInt64($0) }
        }
        do {
            try queue.enqueue(projectID: pid, draft: d, format: draft.format, seeds: seeds)
            generateProblem = nil
            persistPrefs()
            reloadAll(); reloadFeed(); refreshQueue()
        } catch {
            generateProblem = Problem(code: .queueRefused, field: "queue", message: error.localizedDescription)
        }
    }

    // MARK: - Enhance

    public enum EnhanceState: Equatable {
        case idle
        /// A song is being made: Enhance takes its turn when that request has ended.
        case waiting
        case running
    }

    public var enhanceBusy: Bool { enhanceState != .idle }
    public var rewriterInstalled: Bool { customRewriter != nil || installedIds.contains(StoreModels.rewriter) }

    /// The custom rewriter (Settings → "Use custom rewriter" with a folder): the folder's job, or why the folder cannot be used. Nil when
    /// the toggle is off or no folder is set: Enhance uses the store's Stylus 4B.
    var customRewriter: Result<JobWeights, CustomRewriterFolderError>? {
        guard settings.customRewriterEnabled, let path = settings.customRewriterFolder, !path.isEmpty else { return nil }
        do { return .success(try CustomRewriterFolder.engineWeights(folder: URL(fileURLWithPath: path))) }
        catch let error as CustomRewriterFolderError { return .failure(error) }
        catch { return .failure(.notAFolder(path)) }
    }

    /// The custom rewriter folder's problem, for Settings; nil when it is off, unset or usable.
    public var customRewriterError: String? {
        if case .failure(let error)? = customRewriter { return error.localizedDescription }
        return nil
    }

    private func setEnhanceNote(_ text: String?, error: Bool = false) { enhanceNote = text; enhanceNoteIsError = error }

    /// Rewrites the description for the chosen model (QMC 0.3's contract: only the description; the lyrics stay, and only whether there
    /// are any is told to the rewriter). The text before is kept for Undo. Nothing is replaced on any failure, and the failure is said
    /// in place. The engine is one: a song that is being made finishes first, Enhance takes its turn, then the queue goes on.
    public func enhance() {
        guard enhanceState == .idle else { return }
        let original = draft.prompt
        if original.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            setEnhanceNote("Write a few words first: there is nothing to build on", error: true); return
        }
        // The input guard (ADR 0008 amendment 2): a request that carries a minor cue and a sexual cue never reaches Stylus or a custom rewriter.
        if case .refused(let note) = InputGuard.screen(original) {
            setEnhanceNote(note, error: true); return
        }
        guard rewriterInstalled else {
            // The Enhance toggle opens the Models sheet on Stylus 4B.
            setEnhanceNote("The prompt enhancer is not installed. Install it in Models.", error: true)
            openModels(forEnhance: true)
            return
        }
        // The custom folder's job is built before anything starts: a bad folder is said in place, the text is untouched.
        let folderJob: JobWeights?
        switch customRewriter {
        case .failure(let error)?:
            setEnhanceNote(error.localizedDescription, error: true)
            return
        case .success(let weights)?: folderJob = weights
        case nil: folderJob = nil
        }
        guard let host else { setEnhanceNote("No engine is attached: the bundled qmc-engine is missing.", error: true); return }
        let family = draft.family
        let id = "enhance-" + UUID().uuidString.prefix(8)
        let instrumental = draft.instrumental, hasLyrics = !draft.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let language = draft.language
        enhanceRequestID = id
        let waiting = queue.runningRequestID != nil
        enhanceState = waiting ? .waiting : .running
        setEnhanceNote(waiting ? "Waiting for the song that is being made…" : "Rewriting…")
        let queue: Queue = self.queue
        enhanceTask = Task { [weak self] in
            guard await queue.acquireEngine() else {
                await MainActor.run { [weak self] in self?.enhanceEnded() }
                return
            }
            await MainActor.run { [weak self] in if self?.enhanceState == .waiting { self?.enhanceState = .running; self?.setEnhanceNote("Rewriting…") } }
            // The rewriter's files are leased for the rewrite; a warm engine that keeps the rewriter loaded holds the lease on.
            // A custom folder has no store lease: its job is the folder's files.
            let handle: JobModelsHandle?
            if folderJob == nil {
                do { handle = try await self?.jobModels?.beginRewriter() } catch {
                    queue.releaseEngine()
                    await MainActor.run { [weak self] in self?.enhanceEnded(); self?.setEnhanceNote(error.localizedDescription, error: true) }
                    return
                }
            } else {
                handle = nil
            }
            let cmd = EnhanceCommand(
                id: id, weights: folderJob ?? handle?.weights ?? .empty, target: family, prompt: original,
                instrumental: instrumental, hasLyrics: hasLyrics, language: language)
            let box = LockedBox<EngineEvent?>(nil)
            let outcome = await host.enhance(cmd) { ev in
                switch ev {
                case .enhanced: box.set(ev)
                case .loading(_, let c) where c == "rewriter":
                    Task { @MainActor [weak self] in self?.setEnhanceNote("Loading the enhancer…") }
                case .loaded:
                    Task { @MainActor [weak self] in self?.setEnhanceNote("Rewriting…") }
                default: break
                }
            }
            await handle?.end(outcome)
            queue.releaseEngine()
            await MainActor.run { [weak self] in self?.enhanceFinished(outcome, result: box.get, original: original, family: family) }
        }
    }

    private func enhanceEnded() {
        enhanceState = .idle
        enhanceTask = nil
        enhanceRequestID = nil
    }

    private func enhanceFinished(_ outcome: GenerateOutcome, result: EngineEvent?, original: String, family: Family) {
        enhanceEnded()
        switch outcome {
        case .done:
            guard case .enhanced(_, let text, let changed, let note, _, _)? = result else {
                setEnhanceNote("The enhancer returned nothing.", error: true); return
            }
            guard draft.prompt == original, draft.family == family else {
                setEnhanceNote("The description changed while it was being rewritten, so nothing was replaced.", error: true); return
            }
            if changed {
                applyingEnhance = true
                var d = draft
                d.prompt = text
                d.undoPrompt = original
                draft = d
                applyingEnhance = false
            }
            setEnhanceNote(note.isEmpty ? nil : note)
            if changed { showToast("Rewritten by the enhancer · Undo restores yours") }
        case .cancelled:
            setEnhanceNote("Enhance cancelled · your description is untouched")
        case .failed(let code, let message, _):
            let text: String
            switch code {
            case "busy": text = "The engine is busy. Try again in a moment."
            case "weights": text = message.isEmpty ? "The enhancer's files are missing or damaged. Reinstall it in Models." : message + " Reinstall it in Models."
            default: text = message.isEmpty ? code : message
            }
            setEnhanceNote(text, error: true)
        case .died(let reason, _, _):
            setEnhanceNote(reason, error: true)
        }
    }

    /// Stops a rewrite in progress (or the wait for the song that is being made). The description is never touched.
    public func cancelEnhance() {
        guard enhanceState != .idle else { return }
        if enhanceState == .waiting { enhanceTask?.cancel(); return }
        if let id = enhanceRequestID { host?.cancel(id: id) }
    }

    /// Restores exactly the text from before the last Enhance.
    public func undoEnhance() {
        guard let u = draft.undoPrompt else { return }
        var d = draft
        d.prompt = u
        d.undoPrompt = nil
        applyingEnhance = true
        draft = d
        applyingEnhance = false
        setEnhanceNote(nil)
    }

    // MARK: - Reuse

    public func reusePrompt(_ e: RequestEntry) {
        draft.prompt = e.request.prompt
        showToast("Prompt reused")
    }

    public func reuseSettings(_ e: RequestEntry) {
        let r = e.request
        let info = Catalogue.info(r.family)
        draft.family = r.family
        draft.variant = r.variant ?? info.defaultVariant.id
        draft.prompt = r.prompt
        draft.lyrics = r.lyrics
        draft.instrumental = r.instrumental
        draft.bpmText = r.bpm.map(String.init) ?? ""
        draft.key = r.key
        draft.lengthText = r.duration.map { Fmt.clock($0) } ?? ""
        draft.language = r.language
        draft.format = r.format
        let variantInfo = Catalogue.variant(draft.family, draft.variant)
        let known = Set(variantInfo?.controls.map(\.key) ?? [])
        draft.currentParams = r.params.filter { known.contains($0.key) }
        draft.takes = max(Catalogue.takesRange.lowerBound, min(Catalogue.takesRange.upperBound, e.takes.count))
        showToast("Settings reused")
    }

    public func reuseSeed(_ t: Take) {
        draft.randomSeed = false
        draft.seedText = String(t.seed)
        showToast("Seed \(t.seed) will be used")
    }

    // MARK: - Takes

    public func audioURL(_ t: Take) -> URL? { t.audioFile.map { paths.audioURL(fileName: $0) } }

    public func toggleFavourite(_ t: Take) {
        try? store.setFavourite(takeID: t.id, !t.favourite)
        reloadFeed()
    }

    public func showInFinder(_ t: Take) {
        guard let u = audioURL(t), FileManager.default.fileExists(atPath: u.path) else { showToast("The audio file is missing"); return }
        NSWorkspace.shared.activateFileViewerSelecting([u])
    }

    public func confirmDelete(take t: Take) { pendingDeleteTake = t }
    public func confirmDelete(request e: RequestEntry) { pendingDeleteRequest = e }

    public func performDelete(take t: Take) {
        pendingDeleteTake = nil
        if player.take?.id == t.id { player.close() }
        try? store.deleteTake(id: t.id)
        reloadAll(); reloadFeed()
    }

    public func performDelete(request e: RequestEntry) {
        pendingDeleteRequest = nil
        if let pt = player.take, e.takes.contains(where: { $0.id == pt.id }) { player.close() }
        try? store.deleteRequest(id: e.id)
        reloadAll(); reloadFeed()
    }

    /// What dragging a take to Finder (or a DAW) provides: the WAV itself.
    public func dragProvider(for t: Take) -> NSItemProvider {
        guard let u = audioURL(t), FileManager.default.fileExists(atPath: u.path) else { return NSItemProvider() }
        return NSItemProvider(contentsOf: u) ?? NSItemProvider(object: u as NSURL)
    }

    public func peaks(for t: Take) -> [Double]? {
        if let p = peaksCache[t.id] { return p }
        guard !peaksLoading.contains(t.id), let audio = audioURL(t) else { return nil }
        peaksLoading.insert(t.id)
        let cache = paths.peaksURL(takeID: t.id)
        let id = t.id
        Task.detached(priority: .utility) { [weak self] in
            let r = try? Peaks.loadOrCompute(audio: audio, cache: cache)
            await MainActor.run {
                guard let self else { return }
                self.peaksCache[id] = r?.peaks ?? []
                self.peaksLoading.remove(id)
                self.peaksVersion += 1
            }
        }
        return nil
    }
    public private(set) var peaksVersion = 0

    // MARK: - Player

    public func entry(of t: Take) -> RequestEntry? { entries.first { $0.id == t.requestID } }

    public func playTake(_ t: Take) {
        if player.take?.id == t.id { player.toggle(); return }
        guard let u = audioURL(t) else { return }
        let r = entry(of: t)?.request ?? (try? store.request(id: t.requestID)) ?? nil
        let title = projects.first { $0.id == r?.projectID }?.project.title ?? ""
        player.load(take: t, request: r, projectTitle: title, url: u, autoplay: true)
    }

    public func closePlayer() { player.close() }

    /// Space plays/pauses unless the user is typing. Returns whether the key was consumed.
    @discardableResult
    public func handleKey(character: String, firstResponder: NSResponder?) -> Bool {
        guard player.isLoaded, PlayerKeys.spaceToggles(firstResponder: firstResponder) else { return false }
        switch character {
        case " ": player.toggle(); return true
        case "\u{F702}": player.seek(by: -5); return true   // left arrow: back 5 s
        case "\u{F703}": player.seek(by: 5); return true    // right arrow: forward 5 s
        default: return false
        }
    }

    /// Escape closes the open popover or sheet. Returns whether it did.
    @discardableResult
    public func handleEscape() -> Bool {
        if popup != .none { popup = .none; return true }
        if showModels { closeModels(); return true }
        return false
    }

    public func installKeyMonitor() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self, event.modifierFlags.intersection(.deviceIndependentFlagsMask).isEmpty else { return event }
            let consumed = MainActor.assumeIsolated {
                if event.keyCode == 53 { return self.handleEscape() }
                return self.handleKey(character: event.charactersIgnoringModifiers ?? "", firstResponder: event.window?.firstResponder)
            }
            return consumed ? nil : event
        }
    }

    // MARK: - Queue

    public var generatingCount: Int { queueRows.filter(\.running).count }
    public var waitingCount: Int { queueRows.filter { !$0.running }.count }
    public var queueActive: Bool { !queueRows.isEmpty || queuePaused }

    public var queueEstimate: String? {
        guard let p = progress, let left = p.secondsLeft(), let s = p.take.flatMap({ p.started[$0] }) else { return nil }
        let perTake = Date().timeIntervalSince(s) + left
        let all = left + Double(waitingCount) * perTake
        return Display.queueEstimate(seconds: all)
    }

    public func togglePause() {
        if queue.isPaused { try? queue.resume() } else { try? queue.pause() }
        refreshQueue()
    }

    public func cancelRunning() { queue.cancelRunning() }

    public func removeFromQueue(_ requestID: String) {
        try? queue.remove(requestID: requestID)
        reloadAll(); reloadFeed(); refreshQueue()
    }

    public func moveUp(_ requestID: String) { try? queue.moveUp(requestID: requestID); refreshQueue() }

    public func isRunning(_ requestID: String) -> Bool { queue.runningRequestID == requestID }

    // MARK: - Hover reveals

    public func showsEntryActions(_ id: String) -> Bool { hoveredEntryID == id }
    public func showsTakeActions(_ id: String) -> Bool { hoveredTakeID == id }
    public func showsProjectActions(_ id: String) -> Bool { hoveredProjectID == id && renamingProjectID != id }

    // MARK: - Models sheet (QuantumModels)

    /// Opens the Models sheet. `focus` names the row a job needs and why (the sheet's reason banner).
    public func openModels(focus: ModelsFocus? = nil) {
        popup = .none
        models.focus = focus
        if let focus { models.applyFocus(focus) }
        showModels = true
    }

    public func closeModels() { showModels = false }

    /// The composer's "missing model" path: the row of the model the family needs is focused, "<Family> needs <model>.".
    public func openModels(forMusic f: Family, _ v: String?) {
        let missing = Catalogue.missingModels(family: f, variant: v, installed: installedIds)
        let target = missing.first ?? StoreModels.ids(family: f, variant: v)[0]
        let row = modelSource.row(for: target)
        let name = row?.title ?? modelSource.displayName(target)
        openModels(focus: ModelsFocus(target: row?.id ?? target, reason: "\(Catalogue.info(f).label) needs \(name)."))
    }

    /// The Enhance toggle: the sheet focused on Stylus 4B.
    public func openModels(forEnhance _: Bool) {
        let row = modelSource.row(for: StoreModels.rewriter)
        openModels(focus: ModelsFocus(target: row?.id ?? StoreModels.rewriter, reason: "Enhance needs \(row?.title ?? "Stylus 4B")."))
    }

    /// The download in progress, for the status bar (shown while the sheet is closed).
    public var activeDownload: (row: ModelRow, progress: DownloadProgress)? {
        for row in models.rows {
            if case .downloading(let p)? = models.activities[row.id] { return (row, p) }
        }
        return nil
    }

    public var installStatusText: String? {
        guard let (row, p) = activeDownload else { return nil }
        return p.verifying ? "Installing \(row.title) · verifying" : "Installing \(row.title) · \(Fmt.gb(p.doneBytes)) / \(Fmt.gb(p.totalBytes))"
    }

    /// Queued requests that read any of the store models `ids` (the remove dialog says how many will ask again).
    func queuedJobs(using ids: [String]) -> Int {
        let set = Set(ids)
        return (queueSnapshot?.waiting ?? []).filter { !set.isDisjoint(with: StoreModels.ids(family: $0.family, variant: $0.variant)) }.count
    }

    /// Removing or switching a model in the Models sheet: a warm engine that still holds it lets go first (its lease ends), then the
    /// store collects garbage. A running job keeps its own lease, so its blobs stay until it ends.
    func releaseWarm(ifHolding ids: [String]) async {
        let warm = modelSource.warm
        guard warm.holds(anyOf: ids) else { return }
        if let h = host, h.isRunning, !h.isBusy { try? await h.unload() }
        await warm.release(anyOf: ids)
    }

    // MARK: - Settings

    public func saveSettings() { try? settings.save(to: paths.settingsURL) }

    public func setDefaultFormat(_ f: AudioFormat) {
        settings.defaultFormat = f
        draft.format = f
        saveSettings()
    }

    public func setIdleMinutes(_ m: Int) {
        settings.idleUnloadSeconds = max(0, m) * 60
        idleSeconds.set(settings.idleUnloadSeconds)
        saveSettings()
    }

    /// Settings → "Use custom rewriter": Enhance uses the folder instead of the store's Stylus 4B while on.
    public func setCustomRewriterEnabled(_ on: Bool) {
        settings.customRewriterEnabled = on
        saveSettings()
    }

    /// Sets the custom rewriter folder (nil clears it). The folder is kept while the toggle is off.
    public func setCustomRewriterFolder(_ path: String?) {
        settings.customRewriterFolder = path
        saveSettings()
    }

    /// Picks the custom rewriter folder with the system panel.
    public func chooseCustomRewriterFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        panel.message = "Choose an MLX model folder for the Enhance rewriter"
        if panel.runModal() == .OK, let url = panel.url { setCustomRewriterFolder(url.path) }
    }

    public func showLibraryInFinder() { NSWorkspace.shared.activateFileViewerSelecting([paths.root]) }

    // MARK: - Toast, prefs, shutdown

    public func showToast(_ text: String) {
        toast = text
        toastTask?.cancel()
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            if !Task.isCancelled { self?.toast = nil }
        }
    }

    public func persistPrefs() {
        var p = UIPrefs()
        p.railWidth = Double(railWidth)
        p.railCollapsed = railCollapsed
        p.loop = player.loop
        p.volume = player.volume
        p.projectID = selectedProjectID
        p.filterFamilies = filter.families.map(\.rawValue).sorted()
        p.filterVocal = filter.vocal.rawValue
        p.filterFavourites = filter.favouritesOnly
        p.draft = draft
        p.save(to: prefsURL)
    }

    /// Quit: the player stops, the engine gets `quit` and is waited for; nothing is left running.
    public func shutdown() {
        persistPrefs()
        player.close()
        statusTimer?.invalidate()
        if let k = keyMonitor { NSEvent.removeMonitor(k); keyMonitor = nil }
        queue.cancelRunning()
        // The engine stops, then every lease the app holds for it is given back: nothing is left under lease after Quit (I5).
        let warm = modelSource.warm
        let host = self.host
        let sem = DispatchSemaphore(value: 0)
        Task.detached { await host?.stopAndWait(); await warm.releaseAll(); sem.signal() }
        _ = sem.wait(timeout: .now() + 12)
    }

    public var engineProcessID: Int32? { host?.processID }
}

/// Wraps the host so the model sees `loaded`/`done` events the queue does not forward.
final class ObservingRunner: EngineRunner, @unchecked Sendable {
    var base: EngineRunner?
    var observer: (@Sendable (GenerateCommand, EngineEvent) -> Void)?

    func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
        guard let base else {
            return .died(reason: "No engine is attached yet. The engine arrives with a later build; set QMC_ENGINE_PATH to use a development engine.",
                         exitCode: nil, signal: nil)
        }
        let obs = observer
        return await base.generate(cmd) { ev in obs?(cmd, ev); onEvent(ev) }
    }

    func cancel(id: String) { base?.cancel(id: id) }
}

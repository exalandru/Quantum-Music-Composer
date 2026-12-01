import AppKit
import Foundation
import Observation
import QMCCore
import UniformTypeIdentifiers

public enum Popup: Equatable { case none, models, key, settings, queue }

/// Latest engine progress of the running request.
public struct TakeProgress: Equatable {
    public var take: Int?
    public var stage: String
    public var step: Int
    public var steps: Int
    /// When each take index first reported progress (for the time-left estimate).
    public var started: [Int: Date] = [:]
    /// MiniMax Music 3 reports three phases of very different length (planning, synthesis, decoding): no estimate can come from the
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

public struct ImportSheetState {
    public var source: URL
    public var scan: ImportScan?
    public var running = false
    public var done = 0
    public var total = 0
    public var error: String?
    public var report: ImportReport?
}

/// The install sheet: sizes (measured for ACE-Step: `ModelSources`, `ModelFootprints`), the precision choice and, once Install
/// is pressed, the progress of the three steps (state C).
public struct InstallSheetState {
    public var family: Family
    public var variant: String
    public var bits = 8
    public var freeBytes: Int64
    public var ramBytes: UInt64
    public var installed: Set<String>
    /// What the models folder holds (read from the `qmc-model.json` manifests).
    public var models = InstalledModels()
    public var message: String?
    /// `Change precision…`: the variant is installed; the new precision replaces the old one.
    public var changing = false
    /// Set while installing (also when the sheet is closed and the status bar shows it).
    public var progress: InstallProgress?
    public var error: String?
    /// Supplies the installer's plan for `(models, variant, bits)` — the families the installer converts. `nil` keeps the local computation.
    public var planProvider: ((InstalledModels, String, Int) -> InstallPlan?)?
    /// Licence-gated family: what "Check access" found out, the token being typed (never persisted by the sheet itself: Check access /
    /// Install put it into the Keychain), and whether the token field is outlined because Install found it missing.
    public var accessState: AccessState = .unchecked
    public var tokenField = ""
    public var tokenOutlined = false

    public init(family: Family, variant: String, freeBytes: Int64, ramBytes: UInt64, installed: Set<String>, models: InstalledModels = InstalledModels()) {
        self.family = family; self.variant = variant; self.freeBytes = freeBytes; self.ramBytes = ramBytes
        self.installed = installed; self.models = models
    }

    /// The installer's plan for the chosen variant and bits (ACE-Step and Stable Audio 3; other families keep the local computation).
    public var plan: InstallPlan? { managed ? planProvider?(models, variant, bits) : nil }
    private func plan(bits b: Int) -> InstallPlan? { managed ? planProvider?(models, variant, b) : nil }

    public var info: FamilyInfo { Catalogue.info(family) }
    public var variantInfo: Variant { Catalogue.variant(family, variant) ?? info.defaultVariant }
    public var isAceStep: Bool { family == .acestep }
    /// The families whose weights the installer downloads and converts (sizes measured, install state from the manifests).
    public var managed: Bool { ModelLayout.convertedFamilies.contains(family) }
    /// MiniMax Music 3 (interim runtime): published at one precision, installed as downloaded: no precision choice, no conversion.
    public var isInterim: Bool { info.interimNote != nil }
    /// The family's licence gate, when the install needs files from the network: files found in the local Hugging Face cache need
    /// neither the licence nor a token.
    public var gate: Gate? {
        guard let g = info.gate else { return nil }
        if let p = plan { return p.fetchBytes > 0 ? g : nil }
        return g
    }
    public var components: [ModelComponent] { variantInfo.components.compactMap(Catalogue.component) }

    /// ACE-Step: a part is there when its converted directory at the chosen precision is valid; other families: the folder rule.
    public func have(_ c: ModelComponent) -> Bool {
        guard managed else { return installed.contains(c.id) }
        if c.isShared { return models.shared(family).contains(bits) }
        return models.dits[variant]?.contains(bits) ?? false
    }
    public var missing: [ModelComponent] { components.filter { !have($0) } }

    /// Bytes to download for one component row: ACE-Step's shared parts are converted from the variant's own repo (its condition
    /// side), so a missing shared part also needs that repo (counted on the variant's row).
    public func downloadBytes(of c: ModelComponent) -> Int64 {
        guard managed else { return c.downloadBytes }
        if family != .acestep { return have(c) ? 0 : c.downloadBytes }
        let needShared = !(models.shared.contains(bits))
        if c.isShared { return needShared ? c.downloadBytes : 0 }
        let needDit = !(models.dits[variant]?.contains(bits) ?? false)
        return (needDit || needShared) ? c.downloadBytes : 0
    }
    public var downloadBytes: Int64 {
        if managed, let p = plan { return p.fetchBytes }
        return components.reduce(0) { $0 + downloadBytes(of: $1) }
    }

    /// Bytes kept on disk once installed: measured converted sizes for ACE-Step, `bits / 32` of the download otherwise.
    public func keptBytes(of c: ModelComponent, bits b: Int) -> Int64 {
        // Nothing is converted for MiniMax: what is kept is what is downloaded.
        if isInterim { return c.downloadBytes }
        guard managed, let f = ModelFootprints.footprint(variant: variant, bits: b) else {
            return Int64(Double(c.downloadBytes) * Double(b) / 32.0)
        }
        return c.isShared ? f.sharedBytes : f.ditBytes
    }
    public func keptBytes(bits b: Int) -> Int64 {
        if managed, let p = plan(bits: b) { return p.convertedBytes }
        guard managed else { return Int64(Double(downloadBytes) * Double(b) / 32.0) }
        let needShared = !models.shared(family).contains(b)
        let needDit = !(models.dits[variant]?.contains(b) ?? false)
        guard let f = ModelFootprints.footprint(variant: variant, bits: b) else { return 0 }
        return (needDit ? f.ditBytes : 0) + (needShared ? f.sharedBytes : 0)
    }
    /// Download size at precision `b` (the shared parts may exist at one precision and not at the other).
    public func downloadBytes(bits b: Int) -> Int64 {
        if managed, let p = plan(bits: b) { return p.fetchBytes }
        var c = self; c.bits = b; return c.downloadBytes
    }
    public func neededBytes(bits b: Int) -> Int64 {
        if managed, let p = plan(bits: b) { return p.neededBytes }
        return downloadBytes(bits: b) + keptBytes(bits: b)
    }
    /// The header tag: "installing", "nothing to download", or "<X GB> to download" (ACE-Step: from the plan).
    public var headerTagText: String {
        if isInstalling { return "installing" }
        if managed, let p = plan {
            return p.fetchBytes == 0 ? "nothing to download" : "\(Fmt.gb(p.fetchBytes)) to download"
        }
        return downloadBytes == 0 ? "installed" : "\(Fmt.gb(downloadBytes)) to download"
    }
    /// The Download disk row: with local files, the local bytes are said out loud.
    public var downloadRowText: String {
        if managed, let p = plan, p.localBytes > 0 {
            return "\(Fmt.gb(p.fetchBytes)) (\(Fmt.gb(p.localBytes)) found on this Mac, not downloaded)"
        }
        return Fmt.gb(downloadBytes)
    }
    /// The sizes of ACE-Step rows are measured; the "~" stays only on estimates.
    public var sizesMeasured: Bool { managed }

    public var recommendation: ModelFootprints.Recommendation? {
        managed ? ModelFootprints.recommendation(variant: variant, ramBytes: ramBytes) : nil
    }
    public var recommendedBits: Int {
        if isInterim { return ModelLayout.miniMaxBits }
        if case .bits(let b)? = recommendation { return b }
        if case .doesNotFit? = recommendation { return 6 }
        return ramBytes >= 32 * 1_073_741_824 ? 8 : 6
    }
    /// "needs ~12 GB plus 8 GB kept free; this Mac has 16 GB" when even 6 bits leaves no headroom.
    public var doesNotFitSentence: String? {
        if case .doesNotFit(let peak)? = recommendation { return ModelFootprints.doesNotFitSentence(peakGB: peak, ramBytes: ramBytes) }
        return nil
    }
    /// Parts shared with the family's other model that are already on disk.
    public var sharedInstalled: [ModelComponent] {
        components.filter { have($0) && $0.isShared }
    }
    /// Memory while generating at `bits`, when the catalogue has a figure (measured for ACE-Step).
    public func memoryGB(bits b: Int) -> Double? { variantInfo.memoryGB[b] }
    /// "SFT" for the Turbo sheet when the SFT model is complete on disk: who the shared parts were installed with.
    public var sharedInstalledWith: [String] {
        guard managed else {
            return info.variants.filter { $0.id != variant && $0.components.allSatisfy { installed.contains($0) } }.map(\.label)
        }
        return info.variants.filter { $0.id != variant && (models.dits[$0.id]?.contains(bits) ?? false) }.map(\.label)
    }
    public var diskShort: Bool { freeBytes < neededBytes(bits: bits) }
    public var shortBy: Int64 { max(0, neededBytes(bits: bits) - freeBytes) }
    public var isInstalling: Bool { progress != nil }
}

/// The one model of the window: library, composer, queue, player, sheets.
@MainActor
@Observable
public final class AppModel {
    public let paths: Paths
    public private(set) var store: Store
    public private(set) var settings: QMCCore.Settings
    public let engineURL: URL?
    public var devEngine: Bool { engineURL != nil }
    /// Generate needs the model on disk. Off only with a development engine (the stub), which needs no weights.
    public var requireInstalledModels: Bool
    public let tokens: TokenStore
    public let player = PlayerModel()
    @ObservationIgnored public private(set) var queue: Queue!
    @ObservationIgnored private var host: EngineHost?
    @ObservationIgnored private let runner = ObservingRunner()
    @ObservationIgnored private let modelsBox: LockedBox<URL>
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
    /// Settings → Prompt enhancer: the installation in progress (`nil` when none), and why the last one failed.
    public private(set) var rewriterInstall: InstallProgress?
    public private(set) var rewriterError: String?
    @ObservationIgnored private var rewriterInstaller: ModelInstaller?
    @ObservationIgnored private var rewriterTask: Task<Void, Never>?

    // Queue / engine
    public private(set) var queueSnapshot: QueueSnapshot?
    public private(set) var queuePaused = false
    public private(set) var queueRows: [QueueRow] = []
    public private(set) var progress: TakeProgress?
    public private(set) var engineLine = "No engine"
    public private(set) var loadedModel: String?
    /// Kernel lifetime peak of the engine's `phys_footprint` reported by the last `done` (falls back to MLX's peak).
    public private(set) var peakFootprintGB: Double?
    public private(set) var installedComponents: Set<String> = []
    public private(set) var installedModels = InstalledModels()
    /// The family of the request the engine is working on (from its events), `nil` when idle.
    private var runningFamily: Family?
    /// The installation in progress (the sheet may be closed; the status bar shows it).
    public private(set) var installRun: InstallSheetState?
    @ObservationIgnored private var installer: ModelInstaller?
    @ObservationIgnored private var installTask: Task<Void, Never>?
    @ObservationIgnored public var installSession: (@Sendable () -> URLSessionConfiguration)?
    @ObservationIgnored public var installBaseURL: URL?
    /// The repositories the installer reads (tests give small fixtures; the app uses the pinned revisions).
    @ObservationIgnored public var installSources: ModelSourceSet = .pinned
    public var pendingRemoveModel: (family: Family, variant: String)?

    // Chrome
    public var popup: Popup = .none
    public var installSheet: InstallSheetState?
    public var importSheet: ImportSheetState?
    public var toast: String?
    public var pendingDeleteProject: ProjectSummary?
    public var pendingDeleteRequest: RequestEntry?
    public var pendingDeleteTake: Take?
    public var renamingProjectID: String?
    public var tokenDraft: String?
    public private(set) var tokenIsSet = false
    /// The last access check of this session (Settings says "Set · access ok" after a pass).
    public private(set) var tokenAccess: AccessState = .unchecked
    public var expandedPrompts: Set<String> = []
    public var expandedLyrics: Set<String> = []

    // Hover (the views reveal actions from these; tests set them)
    public var hoveredProjectID: String?
    public var hoveredEntryID: String?
    public var hoveredTakeID: String?

    /// - Parameters:
    ///   - engineURL: the engine to run (the bundled `Contents/Helpers/qmc-engine`, `QMC_ENGINE_PATH`, or a test stub).
    ///   - requireInstalledModels: Generate needs the model on disk. `nil` = yes unless a development engine is attached.
    public init(paths: Paths = .standard(), engineURL: URL? = nil, tokens: TokenStore = KeychainTokenStore(),
                startTimers: Bool = true, requireInstalledModels: Bool? = nil, engineEnvironment: [String: String] = [:]) {
        self.paths = paths
        self.engineURL = engineURL
        self.requireInstalledModels = requireInstalledModels ?? (engineURL == nil)
        self.tokens = tokens
        try? paths.ensureDirectories()
        let loaded = QMCCore.Settings.load(from: paths.settingsURL)
        settings = loaded
        modelsBox = LockedBox(loaded.modelsURL(in: paths))
        // A library that cannot be opened is a startup failure the app cannot hide.
        store = try! Store(paths: paths)
        let prefs = UIPrefs.load(from: paths.root.appendingPathComponent("ui.json"))
        railWidth = Self.clampRail(CGFloat(prefs.railWidth))
        railCollapsed = prefs.railCollapsed
        player.loop = prefs.loop
        player.volume = prefs.volume
        selectedProjectID = prefs.projectID
        draft = prefs.draft
        filter = FeedFilter(families: Set(prefs.filterFamilies.compactMap(Family.init(rawValue:))),
                            vocal: VocalFilter(rawValue: prefs.filterVocal) ?? .all, favouritesOnly: prefs.filterFavourites)
        tokenIsSet = tokens.read() != nil

        if let url = engineURL {
            let h = EngineHost(config: EngineHost.Config(executable: url, environment: engineEnvironment, logURL: paths.engineLogURL))
            h.idleSecondsProvider = { [weak self] in self?.idleSeconds.get ?? 0 }
            host = h
            runner.base = h
        }
        runner.observer = { [weak self] cmd, ev in
            Task { @MainActor in self?.observe(cmd, ev) }
        }
        let req = self.requireInstalledModels
        let box = modelsBox
        queue = try! Queue(store: store, runner: runner, weights: { r in
            let models = box.get
            if ModelLayout.convertedFamilies.contains(r.family), let v = r.variant {
                if let w = InstalledModels.scan(models: models).weights(models: models, variant: v) { return w }
                if !req { return [:] }
                let missing = Catalogue.missingComponents(family: r.family, variant: r.variant, installed: [])
                throw QMCUIError.modelMissing(ModelNames.name(of: r), missing.last?.label ?? "model")
            }
            if !req { return [:] }
            let missing = Catalogue.missingComponents(family: r.family, variant: r.variant, installed: ModelFiles.installed(in: models))
            if let m = missing.first { throw QMCUIError.modelMissing(ModelNames.name(of: r), m.label) }
            return ["root": models.path]
        })
        queue.onEvent = { [weak self] e in Task { @MainActor in self?.handle(e) } }

        idleSeconds.set(settings.idleUnloadSeconds)
        player.onNavigate = { [weak self] t in self?.playTake(t) }
        reloadAll()
        if selectedProjectID == nil || !projects.contains(where: { $0.id == selectedProjectID }) {
            selectedProjectID = projects.first?.id
        }
        reloadFeed()
        refreshStatus()
        if startTimers {
            statusTimer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.refreshStatus() }
            }
            queue.kick()
        }
    }

    @ObservationIgnored private let idleSeconds = LockedBox<Int>(0)

    enum QMCUIError: LocalizedError {
        case modelMissing(String, String)
        var errorDescription: String? {
            switch self { case .modelMissing(let m, let c): return "\(m) is not downloaded (missing: \(c))" }
        }
    }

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
        freeBytes = ModelFiles.freeBytes(at: settings.modelsURL(in: paths))
        let models = settings.modelsURL(in: paths)
        installedModels = InstalledModels.scan(models: models)
        installedComponents = ModelFiles.installed(in: models).filter { !$0.hasPrefix("acestep-") && !$0.hasPrefix("stableaudio3-") && !$0.hasPrefix("heartmula-") && !$0.hasPrefix("minimax3-") }.union(installedModels.componentIDs)
        tokenIsSet = tokens.read() != nil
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
        let missing = Catalogue.missingComponents(family: f, variant: v, installed: installedComponents)
        if !missing.isEmpty { return .notDownloaded(bytes: missing.reduce(0) { $0 + $1.downloadBytes }) }
        if loadedModel == ModelNames.shortName(family: f, variant: v) { return .loaded }
        return .onDisk
    }

    /// Whether Generate may run now: the model is on disk, or a development engine is attached.
    public func modelAvailable(_ f: Family, _ v: String) -> Bool {
        !requireInstalledModels || Catalogue.missingComponents(family: f, variant: v, installed: installedComponents).isEmpty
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
        let problems = Catalogue.validate(d, installed: requireInstalledModels ? installedComponents : nil)
        // The first thing missing is said; a missing model alone opens the install sheet.
        if let p = problems.first(where: { $0.code != .modelMissing }) {
            generateProblem = p; return
        }
        if problems.contains(where: { $0.code == .modelMissing }) { openInstall(draft.family, draft.variant); return }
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
    public var rewriterInstalled: Bool { installedModels.rewriterBytes != nil }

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
        guard rewriterInstalled else {
            setEnhanceNote("The prompt enhancer is not installed. Install it in Settings, under Prompt enhancer (about 2.3 GB).", error: true); return
        }
        guard let host else { setEnhanceNote("No engine is attached: the bundled qmc-engine is missing.", error: true); return }
        let family = draft.family
        let id = "enhance-" + UUID().uuidString.prefix(8)
        let cmd = EnhanceCommand(
            id: id, weights: ["rewriter": ModelLayout.rewriterDir(settings.modelsURL(in: paths)).path], target: family, prompt: original,
            instrumental: draft.instrumental, hasLyrics: !draft.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, language: draft.language)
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
            case "weights": text = message.isEmpty ? "The enhancer's files are missing or damaged. Reinstall it in Settings." : message + " Reinstall it in Settings, under Prompt enhancer."
            default: text = message.isEmpty ? code : message
            }
            setEnhanceNote(text, error: true)
        case .died(let reason, _, _):
            setEnhanceNote(reason, error: true)
        case .converted:
            setEnhanceNote("The enhancer returned nothing.", error: true)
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

    // MARK: - The enhancer's installation (Settings → Prompt enhancer)

    public var rewriterInstallStatus: String? {
        guard let p = rewriterInstall else { return nil }
        switch p.phase {
        case .preparing: return "Preparing…"
        case .downloading: return "Downloading \(Fmt.gb(p.downloadedBytes)) of \(Fmt.gb(p.downloadTotal))"
        case .converting: return "Placing the files…"
        case .finishing, .done: return "Cleaning up…"
        }
    }

    /// Installs the rewriter through the installer (pinned revision, resume, local cache, checksums); said in place on failure.
    public func installEnhancer() {
        guard rewriterInstall == nil else { return }
        rewriterError = nil
        rewriterInstall = InstallProgress()
        let inst = makeInstaller()
        rewriterInstaller = inst
        rewriterTask = Task { [weak self] in
            do {
                try await inst.installRewriter { p in Task { @MainActor [weak self] in if self?.rewriterInstall != nil { self?.rewriterInstall = p } } }
                await MainActor.run { [weak self] in self?.rewriterInstallEnded(nil) }
            } catch {
                await MainActor.run { [weak self] in self?.rewriterInstallEnded(error) }
            }
        }
    }

    private func rewriterInstallEnded(_ error: Error?) {
        rewriterInstall = nil
        rewriterInstaller = nil
        rewriterTask = nil
        if let error {
            if (error as? InstallError) == .cancelled { showToast("Installation cancelled") } else { rewriterError = error.localizedDescription }
        } else {
            showToast("The prompt enhancer is installed")
        }
        refreshStatus()
    }

    public func cancelEnhancerInstall() { rewriterInstaller?.cancel() }

    /// Removes the rewriter's files (the engine releases it with its other models when it is next unloaded; a running rewrite is not interrupted:
    /// the button is disabled while one runs).
    public func removeEnhancer() {
        guard enhanceState == .idle, rewriterInstall == nil else { return }
        let freed = ModelInstaller.removeRewriter(models: settings.modelsURL(in: paths))
        rewriterError = nil
        // the engine may hold the rewriter resident: drop it so the memory goes back, and no file is read after this
        if let h = host, h.isRunning, !h.isBusy { Task { try? await h.unload() } }
        refreshStatus()
        showToast("The prompt enhancer was removed (\(Fmt.gb(freed)) freed)")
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

    /// Escape closes the open popover or sheet (a running import is not interrupted). Returns whether it did.
    @discardableResult
    public func handleEscape() -> Bool {
        if popup != .none { popup = .none; return true }
        if installSheet != nil { installSheet = nil; return true }
        if let s = importSheet, !s.running { declineImport(); return true }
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

    // MARK: - Import

    nonisolated public static let backupFolder = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QMC/backup/com.exalandru.qmc-0.3-2026-11-30")

    /// First launch: empty library, no earlier import, and a 0.3 layout to bring in.
    public func presentImportIfFirstLaunch(source: URL = AppModel.backupFolder) {
        guard (try? store.counts().takes) == 0, settings.lastImport == nil,
              (try? store.metaValue("import.declined")) != "1",
              let scan = try? LegacyImporter.scan(source: source), scan.tracks > 0 else { return }
        importSheet = ImportSheetState(source: source, scan: scan)
    }

    public func openImportSheet(source: URL) {
        importSheet = ImportSheetState(source: source, scan: try? LegacyImporter.scan(source: source))
    }

    public func declineImport() {
        try? store.setMeta("import.declined", "1")
        importSheet = nil
        ensureProject()
        reloadFeed()
    }

    public func chooseImportFolder() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true; p.canChooseFiles = false; p.allowsMultipleSelection = false
        p.message = "Choose a Quantum Music Composer 0.3 folder"
        if p.runModal() == .OK, let u = p.url { openImportSheet(source: u) }
    }

    /// Runs the QMCCore importer with progress; the library is reloaded when it ends.
    public func startImport() async {
        guard var s = importSheet, !s.running else { return }
        s.running = true; s.done = 0; s.total = s.scan?.tracks ?? 0; s.error = nil
        importSheet = s
        let source = s.source
        let store = self.store
        let result: Result<ImportReport, Error> = await Task.detached(priority: .userInitiated) {
            do {
                let report = try LegacyImporter.run(source: source, into: store) { done, total in
                    Task { @MainActor [weak self] in
                        self?.importSheet?.done = done
                        self?.importSheet?.total = total
                    }
                }
                return .success(report)
            } catch { return .failure(error) }
        }.value
        switch result {
        case .success(let report):
            settings.lastImport = report.record(source: source)
            try? settings.save(to: paths.settingsURL)
            importSheet = nil
            reloadAll()
            if selectedProjectID == nil || !projects.contains(where: { $0.id == selectedProjectID }) {
                selectedProjectID = projects.first?.id
            }
            reloadFeed()
            refreshStatus()
            showToast("Imported \(report.takes) tracks")
        case .failure(let e):
            importSheet?.running = false
            importSheet?.error = e.localizedDescription
        }
    }

    // MARK: - Install sheet and installer

    public func openInstall(_ f: Family, _ v: String, changingPrecision: Bool = false) {
        popup = .none
        // The installation in progress for this variant: the sheet shows its steps again.
        if let run = installRun, run.family == f, run.variant == v { installSheet = run; return }
        refreshStatus()
        var s = InstallSheetState(family: f, variant: v, freeBytes: freeBytes, ramBytes: ProcessInfo.processInfo.physicalMemory,
                                  installed: installedComponents, models: installedModels)
        s.planProvider = { [weak self] models, v, b in self?.makeInstaller().plan(variant: v, bits: b, models: models) }
        s.changing = changingPrecision
        s.bits = s.recommendedBits
        if changingPrecision, ModelLayout.convertedFamilies.contains(f), let cur = installedModels.bestBits(variant: v) {
            // Offer the other precision first.
            s.bits = cur == s.recommendedBits ? (cur == 8 ? 6 : 8) : s.recommendedBits
        }
        installSheet = s
    }

    /// The installer for the current models folder (also used by tests with a stub session).
    func makeInstaller() -> ModelInstaller {
        let cache = settings.localHFCache.flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
        var cfg = ModelInstaller.Config(models: settings.modelsURL(in: paths), localHFCache: cache)
        cfg.sources = installSources
        if let b = installBaseURL { cfg.baseURL = b }
        if let sc = installSession { cfg.sessionConfiguration = sc }
        let store = tokens
        cfg.token = { store.read() }
        let conv: ModelConverter = host ?? NoConverter()
        return ModelInstaller(config: cfg, converter: conv)
    }

    private struct NoConverter: ModelConverter {
        func convert(_ cmd: ConvertCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            .died(reason: "No engine is attached: the bundled qmc-engine is missing.", exitCode: nil, signal: nil)
        }
        func cancel(id: String) {}
    }

    public func install() {
        guard var s = installSheet, !s.isInstalling else { return }
        guard s.managed else {
            s.message = "Only the ACE-Step, Stable Audio 3, HeartMuLa and MiniMax models can be installed in this build."
            installSheet = s
            return
        }
        if s.doesNotFitSentence != nil {
            s.message = "This model does not fit this Mac: " + (s.doesNotFitSentence ?? "")
            installSheet = s
            return
        }
        if s.diskShort {
            s.message = InstallError.notEnoughDisk(needed: s.neededBytes(bits: s.bits), free: s.freeBytes, volume: Disk.volumeName(of: settings.modelsURL(in: paths))).localizedDescription
            installSheet = s
            return
        }
        if installRun != nil { s.message = "Another installation is running."; installSheet = s; return }
        if queue.runningRequestID != nil { s.message = InstallError.engineBusy.localizedDescription; installSheet = s; return }
        // A licence-gated model: Install stays clickable and says what is missing (the token field is outlined).
        let gate = s.gate
        if gate != nil {
            let typed = s.tokenField.trimmingCharacters(in: .whitespacesAndNewlines)
            if !typed.isEmpty { saveToken(typed); s.tokenField = "" }
            if (tokens.read() ?? "").isEmpty {
                s.accessState = .noToken
                s.tokenOutlined = true
                installSheet = s
                return
            }
        }
        s.tokenOutlined = false
        s.progress = InstallProgress()
        s.error = nil
        s.message = nil
        installSheet = s
        installRun = s
        let inst = makeInstaller()
        installer = inst
        let family = s.family, variant = s.variant, bits = s.bits, changing = s.changing
        let baseURL = installBaseURL ?? URL(string: "https://huggingface.co")!
        let sessionConfig = installSession
        let store = tokens
        installTask = Task { [weak self] in
            // The gate first: nothing is downloaded (or written) before a weight file resolves with this token.
            if let gate {
                let state = await HFAccess.check(gate: gate, token: store.read(), baseURL: baseURL,
                                                 sessionConfiguration: sessionConfig?() ?? .ephemeral)
                if state != .ok {
                    await MainActor.run { [weak self] in self?.installBlocked(by: state) }
                    return
                }
                await MainActor.run { [weak self] in self?.recordAccess(state) }
            }
            do {
                try await inst.install(variant: variant, bits: bits) { p in
                    Task { @MainActor [weak self] in self?.installProgressed(p) }
                }
                await MainActor.run { [weak self] in self?.installFinished(family, variant, bits, changing: changing, error: nil) }
            } catch {
                await MainActor.run { [weak self] in self?.installFinished(family, variant, bits, changing: changing, error: error) }
            }
        }
    }

    /// The gate refused: the installation never started; the sheet says why and the token field is outlined.
    private func installBlocked(by state: AccessState) {
        installer = nil
        installTask = nil
        installRun = nil
        recordAccess(state)
        installSheet?.progress = nil
        installSheet?.accessState = state
        installSheet?.tokenOutlined = true
        installSheet?.message = nil
        refreshStatus()
    }

    private func recordAccess(_ state: AccessState) {
        tokenAccess = state
        installSheet?.accessState = state
    }

    /// "Check access": puts the typed token into the Keychain (when there is one) and resolves a weight file of the pinned revision.
    public func checkAccess() {
        guard var s = installSheet, let gate = s.info.gate, s.accessState != .checking else { return }
        let typed = s.tokenField.trimmingCharacters(in: .whitespacesAndNewlines)
        if !typed.isEmpty { saveToken(typed); s.tokenField = "" }
        s.message = nil
        let token = tokens.read()
        if (token ?? "").isEmpty {
            s.accessState = .noToken; s.tokenOutlined = true
            installSheet = s
            return
        }
        s.accessState = .checking
        s.tokenOutlined = false
        installSheet = s
        let baseURL = installBaseURL ?? URL(string: "https://huggingface.co")!
        let cfg = installSession?() ?? .ephemeral
        Task { [weak self] in
            let state = await HFAccess.check(gate: gate, token: token, baseURL: baseURL, sessionConfiguration: cfg)
            await MainActor.run { [weak self] in
                self?.recordAccess(state)
                self?.installSheet?.tokenOutlined = state != .ok
            }
        }
    }

    private func installProgressed(_ p: InstallProgress) {
        guard installRun != nil else { return }
        installRun?.progress = p
        if installSheet != nil, installSheet?.variant == installRun?.variant { installSheet?.progress = p }
    }

    private func installFinished(_ f: Family, _ v: String, _ bits: Int, changing: Bool, error: Error?) {
        installer = nil
        installTask = nil
        installRun = nil
        if let error {
            let cancelled = (error as? InstallError) == .cancelled
            if cancelled { installSheet = nil; showToast("Installation cancelled") }
            else if installSheet != nil {
                installSheet?.progress = nil
                installSheet?.error = error.localizedDescription
            } else { showToast(error.localizedDescription) }
            refreshStatus()
            return
        }
        if changing { InstalledModels.removeOtherPrecisions(variant: v, keeping: bits, models: settings.modelsURL(in: paths)) }
        installSheet = nil
        refreshStatus()
        showToast("\(ModelNames.name(family: f, variant: v)) is installed (\(bits) bits)")
    }

    /// "Cancel installation": everything this installation downloaded or wrote is deleted.
    public func cancelInstall() {
        if installer != nil { installer?.cancel() } else { installSheet = nil }
    }

    /// "Continue in background": the sheet closes, the status bar shows the installation.
    public func continueInBackground() { installSheet = nil }

    public var installStatusText: String? {
        guard let run = installRun, let p = run.progress else { return nil }
        let name = ModelNames.shortName(family: run.family, variant: run.variant)
        switch p.phase {
        case .preparing: return "Installing \(name)…"
        case .downloading:
            return "Installing \(name) · downloading \(Fmt.gb(p.downloadedBytes)) / \(Fmt.gb(p.downloadTotal))"
        case .converting:
            return p.tensors > 0 ? "Installing \(name) · converting \(p.tensor) / \(p.tensors) tensors" : "Installing \(name) · converting"
        case .finishing, .done: return "Installing \(name) · cleaning up"
        }
    }

    /// The "read" link of the install sheet: the licence text of the family's weights.
    public func openLicence(_ f: Family) {
        if let u = URL(string: Catalogue.info(f).licence.url) { NSWorkspace.shared.open(u) }
    }

    /// Any link of the sheet (a further licence, the model page where the licence is accepted).
    public func openLink(_ url: String) {
        if let u = URL(string: url) { NSWorkspace.shared.open(u) }
    }

    /// Row menu → Remove…: asks first (`pendingRemoveModel`), `confirmRemoveModel` deletes.
    public func removeModel(_ f: Family, _ v: String) {
        popup = .none
        guard ModelLayout.convertedFamilies.contains(f) else { showToast("Only the ACE-Step, Stable Audio 3, HeartMuLa and MiniMax models can be removed in this build"); return }
        pendingRemoveModel = (f, v)
    }

    public func confirmRemoveModel() {
        guard let (f, v) = pendingRemoveModel else { return }
        pendingRemoveModel = nil
        let freed = InstalledModels.remove(variant: v, models: settings.modelsURL(in: paths))
        refreshStatus()
        showToast("Removed \(ModelNames.name(family: f, variant: v)) · \(Fmt.gb(freed)) freed")
    }

    public func changePrecision(_ f: Family, _ v: String) { openInstall(f, v, changingPrecision: true) }

    public func showModelInFinder(_ f: Family, _ v: String) {
        let url = settings.modelsURL(in: paths)
        NSWorkspace.shared.activateFileViewerSelecting([FileManager.default.fileExists(atPath: url.path) ? url : paths.root])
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

    public func setModelsFolder(_ url: URL?) {
        settings.modelsFolder = url?.path
        modelsBox.set(settings.modelsURL(in: paths))
        saveSettings()
        refreshStatus()
    }

    /// The hidden development key `localHFCache` (no UI): a Hugging Face hub cache read in place of a download.
    public func setLocalHFCache(_ path: String?) { settings.localHFCache = path; saveSettings() }

    public func chooseModelsFolder() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true
        p.message = "Choose the models folder"
        if p.runModal() == .OK, let u = p.url { setModelsFolder(u) }
    }

    public func showLibraryInFinder() { NSWorkspace.shared.activateFileViewerSelecting([paths.root]) }

    public func saveToken(_ t: String) {
        let trimmed = t.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { tokens.clear() } else if !tokens.write(trimmed) { showToast("The Keychain refused the token") }
        tokenIsSet = tokens.read() != nil
        tokenAccess = .unchecked
        tokenDraft = nil
    }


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
        guard let host else { return }
        let sem = DispatchSemaphore(value: 0)
        Task.detached { await host.stopAndWait(); sem.signal() }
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

import Foundation
import QuantumModels
import QuantumRewriting
import QuantumStore

// MARK: - The store models QMC knows

/// Model ids of the shared store (the catalogue's `modelId`s) and the logical paths QMC names. Nothing else in the app knows
/// where a model's files are: the store resolves a logical path to a blob under a lease.
public enum StoreModels {
    public static let aceStepTurbo = "acestep-15-xl-turbo"
    public static let aceStepSFT = "acestep-15-xl-sft"
    public static let stableAudio3 = "sa3-medium"
    public static let heartMuLa = "heartmula-3b"
    public static let heartMuLaTokenizer = "heartmula-tokenizer"
    public static let miniMax = "minimax-music3-gguf"
    public static let rewriter = RewriterModelIds.stylus

    /// The five GGUF files `mm-synth` expects, by their upstream names; the manifest's logical path is `gguf/<name>`.
    public static let miniMaxFiles = [
        "MiniMax-Music3-language_model-Q8_0.gguf", "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf", "MiniMax-Music3-transformer-Q8_0.gguf",
        "MiniMax-Music3-condition_encoder-F32.gguf", "MiniMax-Music3-vocoder-F32.gguf",
    ]
    public static let miniMaxPathPrefix = "gguf/"
    public static let heartMuLaTokenizerPath = "tokenizer/tokenizer.json"

    /// The model ids a family variant reads.
    public static func ids(family: Family, variant: String?) -> [String] {
        switch family {
        case .acestep: return [variant == "turbo" ? aceStepTurbo : aceStepSFT]
        case .stableaudio3: return [stableAudio3]
        case .heartmula: return [heartMuLa, heartMuLaTokenizer]
        case .minimax3: return [miniMax]
        }
    }

    /// The `modelId` -> footprint variant used by `ModelFootprints` (the recommendation hook of the Models sheet).
    static func footprintVariant(_ modelId: String) -> String? {
        switch modelId {
        case aceStepTurbo: return "turbo"
        case aceStepSFT: return "sft"
        case stableAudio3: return "medium"
        case heartMuLa: return "happy-new-year"
        default: return nil
        }
    }
}

/// What a job (or Enhance) needs from the store.
public struct ModelNeed: Hashable, Sendable {
    public var modelIds: [String]
    public var title: String
    public init(modelIds: [String], title: String) { self.modelIds = modelIds; self.title = title }

    public static func music(family: Family, variant: String?) -> ModelNeed {
        let info = Catalogue.info(family)
        let v = Catalogue.variant(family, variant ?? info.defaultVariant.id) ?? info.defaultVariant
        return ModelNeed(modelIds: StoreModels.ids(family: family, variant: v.id), title: family == .minimax3 ? info.label : "\(info.label) \(v.label)")
    }
    public static let rewriter = ModelNeed(modelIds: [StoreModels.rewriter], title: "The prompt enhancer")
}

public enum ModelSourceError: Error, LocalizedError, Equatable {
    case notInstalled(String)
    public var errorDescription: String? {
        switch self {
        case .notInstalled(let t): return "\(t) is not installed. Install it from Models… in the toolbar."
        }
    }
}

// MARK: - The weights of a job (PROTOCOL.md § weights)

/// One store model of a job: its facts from the manifest and every logical path -> blob file.
public struct JobModel: Equatable, Sendable {
    public var modelId: String
    public var variant: String
    public var bits: Int
    public var groupSize: Int
    public var files: [String: String]
    public init(modelId: String, variant: String, bits: Int, groupSize: Int, files: [String: String]) {
        self.modelId = modelId; self.variant = variant; self.bits = bits; self.groupSize = groupSize; self.files = files
    }
}

/// `weights` of a `generate` / `enhance`: `{"models": [...]}`. Empty only for a development engine that needs no weights (the stub).
public struct JobWeights: Equatable, Sendable {
    public var models: [JobModel]
    public init(models: [JobModel] = []) { self.models = models }
    public static let empty = JobWeights()

    public func json() -> [String: Any] {
        if models.isEmpty { return [:] }
        return ["models": models.map { m -> [String: Any] in
            ["modelId": m.modelId, "variant": m.variant, "bits": m.bits, "groupSize": m.groupSize, "files": m.files]
        }]
    }
}

// MARK: - Leases

/// The resolved files of one job under store leases that hold until `release()`: the store's garbage collection (and another
/// app's removal of the model) cannot delete the blobs while the engine reads them.
public final class JobLease: @unchecked Sendable {
    private let leases: [ModelLease]
    private let picks: [(modelId: String, variant: QuantumStore.Variant)]

    init(leases: [ModelLease], picks: [(modelId: String, variant: QuantumStore.Variant)]) { self.leases = leases; self.picks = picks }

    public var heldCount: Int { leases.reduce(0) { $0 + $1.heldCount } }
    public var modelIds: [String] { picks.map(\.modelId) }

    /// The job's `weights`: every model at the variant the app installed it at, `bits` and `groupSize` from its manifest.
    public func weights() throws -> JobWeights {
        var out: [JobModel] = []
        for p in picks {
            let r = try leases.lazy.compactMap { try? $0.resolved(p.modelId, p.variant) }.first ?? { throw ModelSourceError.notInstalled(p.modelId) }()
            let q = r.manifest.quantization
            out.append(JobModel(modelId: p.modelId, variant: p.variant.rawValue, bits: q?.bits ?? 0, groupSize: q?.groupSize ?? 0,
                                files: r.allFiles.mapValues(\.path)))
        }
        return JobWeights(models: out)
    }

    /// Releases every lease. Safe to call twice.
    public func release() async { for l in leases { await l.release() } }
}

/// The store lease of what the warm engine keeps loaded (I5). The lease taken for a job is handed over here when the job ended
/// with the engine holding the weights, and is released when the engine unloads, stops or dies, when another model replaces it
/// in its slot, or when the app removes the model. Two slots: the music family and the rewriter (the engine keeps both).
public final class WarmLeases: @unchecked Sendable {
    public enum Slot: String, Sendable { case music, rewriter }

    private let lock = NSLock()
    private var held: [Slot: JobLease] = [:]
    private var generation = 0

    public init() {}

    /// Bumped every time the engine stops or unloads. A job reads it before it starts and passes it to `adopt`: a stop in
    /// between means the weights are gone and the lease must not be kept.
    public var epoch: Int { lock.withLock { generation } }
    public var heldCount: Int { lock.withLock { held.values.reduce(0) { $0 + $1.heldCount } } }
    public func holds(anyOf ids: [String]) -> Bool { lock.withLock { held.values.contains { !Set($0.modelIds).isDisjoint(with: ids) } } }
    public func holds(_ slot: Slot) -> Bool { lock.withLock { held[slot] != nil } }

    /// Keeps `new` in `slot` and releases what the slot held. When the engine stopped since `epoch` was read, `new` is released
    /// instead. Returns whether it was kept.
    @discardableResult
    public func adopt(_ new: JobLease, slot: Slot, epoch seen: Int) async -> Bool {
        let (kept, old): (Bool, JobLease?) = lock.withLock {
            guard seen == generation else { return (false, nil) }
            let old = held[slot]; held[slot] = new
            return (true, old)
        }
        if kept { if old !== new { await old?.release() } } else { await new.release() }
        return kept
    }

    /// Waits for the releases `engineGone` started.
    private func settle() async {
        let tasks: [Task<Void, Never>] = lock.withLock { let t = pending; pending = []; return t }
        for t in tasks { await t.value }
    }

    /// Releases the lease of a slot (the engine dropped that model: a `minimax3` request unloads the music family).
    public func release(_ slot: Slot) async {
        await settle()
        let l: JobLease? = lock.withLock { let x = held[slot]; held[slot] = nil; return x }
        await l?.release()
    }

    /// The engine unloaded, stopped or died: everything it held is gone. Safe from any thread; releases in the background.
    public func engineGone() {
        // The take and the registration of the releasing task are one step, so `releaseAll` cannot miss a release in flight.
        lock.withLock {
            generation += 1
            let taken = Array(held.values); held = [:]
            guard !taken.isEmpty else { return }
            pending.append(Task { for l in taken { await l.release() } })
        }
    }
    private var pending: [Task<Void, Never>] = []

    /// Releases every lease and returns when all of them (also those `engineGone` started) are released.
    public func releaseAll() async {
        // One step: the hold and the releases `engineGone` has registered. Taking the pending tasks first and the hold later left a
        // gap in which `engineGone` could take the hold and `releaseAll` returned before that release ended (a lease left after Quit).
        let (taken, tasks): ([JobLease], [Task<Void, Never>]) = lock.withLock {
            generation += 1
            let all = Array(held.values); held = [:]
            let t = pending; pending = []
            return (all, t)
        }
        for t in tasks { await t.value }
        for l in taken { await l.release() }
    }

    /// Releases the leases that cover any of `ids` (a removal).
    public func release(anyOf ids: [String]) async {
        await settle()
        let taken: [JobLease] = lock.withLock {
            var out: [JobLease] = []
            for (s, l) in held where !Set(l.modelIds).isDisjoint(with: ids) { out.append(l); held[s] = nil }
            return out
        }
        for l in taken { await l.release() }
    }
}

// MARK: - ModelSource

/// QMC's door to the shared model store: the app's `AppModels` (the Models sheet, installs, removal, licences) and the per-job
/// resolution under leases. Nothing else in the app opens a model file.
@MainActor
public final class ModelSource {
    /// The Models controller: the sheet's model, the requirement key `com.exalandru.qmc`, the store.
    public let models: AppModels
    public let warm = WarmLeases()
    private let queuedJobs = QueuedJobCounter()

    /// Store model id -> the variant this app has installed it at (requirement present and a release >= `minRelease` on disk).
    public private(set) var installedVariants: [String: QuantumStore.Variant] = [:]
    public var installedIds: Set<String> { Set(installedVariants.keys) }

    /// Queued requests that read the given store models (the remove dialog says how many will ask again). Set by the app.
    public func setQueuedJobCounter(_ count: @escaping @MainActor ([String]) -> Int) { queuedJobs.count = count }

    public init(store: ModelStore, transport: any BlobTransport, requirements: AppRequirements = ModelSource.bundledRequirements(),
                freeSpace: @escaping @Sendable (URL) -> Int64 = { VolumeInfo.read(at: AppModels.existingAncestor($0)).freeBytes ?? 0 }) {
        let counter = queuedJobs
        self.models = AppModels(app: .qmc, requirements: requirements, store: store, transport: transport,
                                recommend: { ModelSource.recommendedVariant($0) },
                                freeSpace: freeSpace,
                                jobsUsing: { ids in counter.count(ids) })
        // Another process (the Portal, another app) changed the store: the installed variants follow without a user action.
        self.models.onExternalChange = { [weak self] in await self?.refreshInstalled() }
    }

    /// The shared model store: `QP_STORE_ROOT`, else the per-user location decided by QuantumKit (`StoreLocation`). `home` is injectable so tests never read the real Library.
    public static func standard(env: [String: String] = ProcessInfo.processInfo.environment,
                                home: URL = FileManager.default.homeDirectoryForCurrentUser) -> ModelSource {
        let root = StoreLocation.resolve(environment: env, home: home)
        return ModelSource(store: ModelStore(layout: StoreLayout(root: root)), transport: URLSessionTransport())
    }

    /// `quantum-requirements.json` embedded in the app (store spec §3.3).
    public nonisolated static func bundledRequirements() -> AppRequirements {
        let url = BundledResources.url("quantum-requirements", "json")
        guard let d = try? Data(contentsOf: url), let r = try? AppRequirements.decode(from: d) else {
            preconditionFailure("quantum-requirements.json is missing or invalid in the app bundle")
        }
        return r
    }

    /// The precision this Mac should use (QMC's RAM rule, `ModelFootprints.recommendation`): 8 bits when the measured peak plus
    /// the headroom fits, else 6; nil for models without a measured footprint.
    nonisolated static func recommendedVariant(_ e: QuantumStore.CatalogueEntry) -> QuantumStore.Variant? {
        guard let v = StoreModels.footprintVariant(e.modelId),
              let rec = ModelFootprints.recommendation(variant: v, ramBytes: ProcessInfo.processInfo.physicalMemory) else { return nil }
        switch rec {
        case .bits(8): return .q8
        case .bits(6): return .q6
        case .bits: return .q8
        case .doesNotFit: return .q6
        }
    }

    public var storeRoot: URL { models.store.layout.root }
    public var isInstalling: Bool { models.isInstalling }

    public func start() async { await models.start(); await refreshInstalled() }
    public func refreshCatalogue() async { await models.refreshCatalogue(); await refreshInstalled() }
    public func reload() async { await models.reload(); await refreshInstalled() }

    /// Reads `installs.json`: which variant of each model this app has installed.
    public func refreshInstalled() async {
        let key = models.requirementKey
        guard let installs = try? await models.store.installs() else { installedVariants = [:]; return }
        var out: [String: QuantumStore.Variant] = [:]
        for r in installs.requirements where r.app == key {
            if installs.installed.contains(where: { $0.modelId == r.modelId && $0.variant == r.variant && $0.release >= r.minRelease }) {
                out[r.modelId] = r.variant
            }
        }
        installedVariants = out
    }

    public func isInstalled(_ need: ModelNeed) -> Bool { need.modelIds.allSatisfy { installedVariants[$0] != nil } }
    public func missing(_ need: ModelNeed) -> [String] { need.modelIds.filter { installedVariants[$0] == nil } }

    /// The Models row that holds a store model.
    public func row(for modelId: String) -> ModelRow? { models.rows.first { $0.modelIds.contains(modelId) } }
    public func displayName(_ modelId: String) -> String { row(for: modelId)?.title ?? modelId }

    /// Bytes still to download for `need` (the catalogue's size of the variant the sheet would install), 0 when installed.
    public func downloadBytes(_ need: ModelNeed) -> Int64 {
        var total: Int64 = 0
        for id in need.modelIds where installedVariants[id] == nil {
            let r = row(for: id)
            let v = r.flatMap { models.selection[$0.id] } ?? r?.variants.first ?? .native
            let entry = models.catalogue?.models.first { $0.modelId == id }
            total += (entry?.variants[v.rawValue].flatMap { $0.totalBytes ?? $0.estimatedBytes }) ?? 0
        }
        return total
    }

    // MARK: acquire

    /// Resolves every model of `need` under store leases, all or nothing. The caller keeps the returned lease for the whole job and
    /// hands it to `warm` or releases it when the job ends, is cancelled or fails.
    public func acquire(_ need: ModelNeed) async throws -> JobLease {
        await refreshInstalled()
        var leases: [ModelLease] = []
        var picks: [(modelId: String, variant: QuantumStore.Variant)] = []
        do {
            for id in need.modelIds {
                guard let v = installedVariants[id] else { throw ModelSourceError.notInstalled(need.title) }
                do { leases.append(try await models.acquire(modelIds: [id], variant: v)) }
                catch is ModelAcquireError { throw ModelSourceError.notInstalled(need.title) }
                picks.append((id, v))
            }
        } catch {
            for l in leases { await l.release() }
            throw error
        }
        return JobLease(leases: leases, picks: picks)
    }
}

/// Holds the queue's job counter so the Models controller (created before the queue) can ask it.
@MainActor
final class QueuedJobCounter {
    var count: @MainActor ([String]) -> Int = { _ in 0 }
}

// MARK: - What the queue and Enhance see

/// One job's hold on the store: its `weights` and the end of the job. `end` is told how the job ended.
public protocol JobModelsHandle: Sendable {
    var weights: JobWeights { get }
    func end(_ outcome: GenerateOutcome) async
}

/// Resolves the models of a request under leases. The queue calls it once per request and `end`s the handle in every case.
public protocol JobModels: Sendable {
    func begin(family: Family, variant: String?) async throws -> JobModelsHandle
}

/// The shared bundle lookup for resources of QMCCore (the app bundle first, the SwiftPM resource bundle in tests and `swift run`).
public enum BundledResources {
    public static func url(_ name: String, _ ext: String) -> URL {
        if let u = Bundle.main.url(forResource: name, withExtension: ext) { return u }
        return Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "Resources")
            ?? Bundle.module.bundleURL.appendingPathComponent("Resources/\(name).\(ext)")
    }
}

/// `JobModels` on the store: a job's lease is held while the engine runs it. When the job ends with the engine alive and
/// holding the weights (done, cancelled, or a failure after the load began), the lease moves to the warm hold (until unload / quit / death / removal); a MiniMax job (the child
/// process holds nothing afterwards, and the engine dropped the other families) and a dead engine release it.
public final class StoreJobModels: JobModels, @unchecked Sendable {
    private let source: ModelSource
    public init(_ source: ModelSource) { self.source = source }

    public func begin(family: Family, variant: String?) async throws -> JobModelsHandle {
        let warm = await source.warm
        let epoch = warm.epoch
        let lease = try await source.acquire(.music(family: family, variant: variant))
        do {
            let handle = Handle(weights: try lease.weights(), lease: lease, warm: warm, epoch: epoch, slot: .music, keepsWeights: family != .minimax3,
                                dropsMusic: family == .minimax3)
            return handle
        } catch { await lease.release(); throw error }
    }

    /// The Enhance hold: the rewriter's lease.
    public func beginRewriter() async throws -> JobModelsHandle {
        let warm = await source.warm
        let epoch = warm.epoch
        let lease = try await source.acquire(.rewriter)
        do { return Handle(weights: try lease.weights(), lease: lease, warm: warm, epoch: epoch, slot: .rewriter, keepsWeights: true, dropsMusic: false) }
        catch { await lease.release(); throw error }
    }

    final class Handle: JobModelsHandle, @unchecked Sendable {
        let weights: JobWeights
        private let lease: JobLease
        private let warm: WarmLeases
        private let epoch: Int
        private let slot: WarmLeases.Slot
        private let keepsWeights: Bool
        private let dropsMusic: Bool

        init(weights: JobWeights, lease: JobLease, warm: WarmLeases, epoch: Int, slot: WarmLeases.Slot, keepsWeights: Bool, dropsMusic: Bool) {
            self.weights = weights; self.lease = lease; self.warm = warm; self.epoch = epoch; self.slot = slot
            self.keepsWeights = keepsWeights; self.dropsMusic = dropsMusic
        }

        func end(_ outcome: GenerateOutcome) async {
            if dropsMusic { await warm.release(.music) }   // a minimax3 request unloads whatever family was resident
            switch outcome {
            case .died:
                await lease.release()
            case .failed(let code, _, _) where ["invalid", "weights", "busy"].contains(code):
                await lease.release()   // refused before anything was loaded
            case .done, .cancelled, .failed:
                if keepsWeights { await warm.adopt(lease, slot: slot, epoch: epoch) } else { await lease.release() }
            }
        }
    }
}

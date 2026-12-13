import Foundation

/// What the queue needs from the engine: `EngineHost` in the app, a scripted double in tests.
public protocol EngineRunner: Sendable {
    func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome
    func cancel(id: String)
}

extension EngineHost: EngineRunner {}

public enum QueueError: Error, LocalizedError, Equatable {
    case invalid([Problem])
    case unknownProject(String)
    case notWaiting(String)
    public var errorDescription: String? {
        switch self {
        case .invalid(let p): return p.map(\.message).joined(separator: "; ")
        case .unknownProject(let id): return "No project \(id)"
        case .notWaiting(let id): return "Request \(id) is not waiting"
        }
    }
}

public enum QueueEvent: Equatable, Sendable {
    /// Something about the queue or a request changed (status, order, pause).
    case changed
    case progress(requestID: String, take: Int?, stage: String, step: Int, steps: Int)
    case finished(requestID: String, status: JobStatus)
}

public struct QueueSnapshot: Equatable, Sendable {
    public var running: ComposeRequest?
    public var waiting: [ComposeRequest]
    public var paused: Bool
    public init(running: ComposeRequest?, waiting: [ComposeRequest], paused: Bool) {
        self.running = running; self.waiting = waiting; self.paused = paused
    }
}

/// Global FIFO of requests across projects; one engine job at a time. A request is N takes, written by one engine
/// `generate`. Persisted in the Store (`requests.queue_seq`, `meta.queue.paused`): after a relaunch the waiting
/// requests are still there, and a take found `running` has become `failed`.
public final class Queue: @unchecked Sendable {
    public static let pausedKey = "queue.paused"

    private let store: Store
    private let runner: EngineRunner
    private let models: JobModels?
    private let lock = NSLock()
    private var pumping = false
    private var paused: Bool
    private var runningID: String?
    private var userCancelled = false
    /// Other users of the one engine (Enhance): while any holds it, no request is started (a request that is running finishes first).
    private var holds = 0
    /// The Mac's physical memory (injectable): the pre-flight of `enqueue`.
    private let physicalMemory: UInt64
    public var onEvent: (@Sendable (QueueEvent) -> Void)?

    /// - Parameter models: resolves the model files of a request under store leases (`StoreJobModels`); throws when the model is not
    ///   installed (the request then fails with that message). `nil` = a development engine that needs no weights (the stub).
    public init(store: Store, runner: EngineRunner, models: JobModels? = nil,
                physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) throws {
        self.physicalMemory = physicalMemory
        self.store = store
        self.runner = runner
        self.models = models
        paused = (try store.metaValue(Self.pausedKey)) == "1"
        try store.recoverInterrupted()
    }

    // MARK: Submitting

    /// Pre-flight: the model of `family` cannot run on this Mac (not even its smallest precision leaves the headroom). Checked before
    /// anything is queued, so the engine never starts for it.
    public func memoryProblem(family: Family) -> Problem? { MemoryFit.problem(family: family, ramBytes: physicalMemory) }

    /// Creates the request with its takes (seeds drawn here, so they are recorded) and queues it at the back.
    @discardableResult
    public func enqueue(projectID: String, draft: DraftRequest, format: AudioFormat = .wav,
                        seeds: [UInt64]? = nil) throws -> ComposeRequest {
        guard try store.project(id: projectID) != nil else { throw QueueError.unknownProject(projectID) }
        let problems = Catalogue.validate(draft)
        guard problems.isEmpty else { throw QueueError.invalid(problems) }
        if let p = memoryProblem(family: draft.family) { throw QueueError.invalid([p]) }
        let info = Catalogue.info(draft.family)
        let variant = draft.variant ?? info.defaultVariant.id
        let defaults = Catalogue.variant(draft.family, variant)?.defaults ?? [:]
        let r = ComposeRequest(
            projectID: projectID, family: draft.family, variant: variant, prompt: draft.prompt, lyrics: draft.lyrics,
            instrumental: draft.instrumental, bpm: draft.bpm, key: draft.key, timeSignature: draft.timeSignature,
            duration: draft.duration, language: draft.language,
            params: defaults.merging(draft.params) { _, new in new }, format: format, status: .queued)
        let drawn = seeds ?? (0..<draft.takes).map { _ in UInt64.random(in: 0..<(1 << 31)) }
        let takes = drawn.prefix(draft.takes).enumerated().map { i, s in Take(requestID: r.id, index: i, seed: s) }
        try store.insert(request: r, takes: takes, queueSeq: try store.nextQueueSeq())
        notify(.changed)
        kick()
        return r
    }

    // MARK: Control

    public var isPaused: Bool { lock.lock(); defer { lock.unlock() }; return paused }
    public var runningRequestID: String? { lock.lock(); defer { lock.unlock() }; return runningID }

    /// Pause after the current take: the running request stops when its current take has been written, its remaining
    /// takes wait (queued) at the head of the queue; nothing else starts until `resume`.
    public func pause() throws {
        lock.lock(); paused = true; lock.unlock()
        try store.setMeta(Self.pausedKey, "1")
        notify(.changed)
    }

    public func resume() throws {
        lock.lock(); paused = false; lock.unlock()
        try store.setMeta(Self.pausedKey, nil)
        notify(.changed)
        kick()
    }

    /// Cancels the running request: the take being made is dropped, finished takes are kept.
    public func cancelRunning() {
        lock.lock(); let id = runningID; if id != nil { userCancelled = true }; lock.unlock()
        if let id { runner.cancel(id: id) }
    }

    /// Removes a waiting request: deleted when nothing of it was made, else its unmade takes are cancelled.
    public func remove(requestID: String) throws {
        lock.lock(); let isRunning = runningID == requestID; lock.unlock()
        guard !isRunning, let r = try store.request(id: requestID), r.status == .queued else {
            throw QueueError.notWaiting(requestID)
        }
        let takes = try store.takes(requestID: requestID)
        if takes.contains(where: { $0.status == .done }) {
            for var t in takes where t.status == .queued { t.status = .cancelled; try store.updateTake(t) }
            try store.setRequestStatus(id: requestID, .done)
        } else {
            try store.deleteRequest(id: requestID)
        }
        notify(.changed)
    }

    /// Swaps a waiting request with the waiting one before it (never above the running request).
    public func moveUp(requestID: String) throws {
        let waiting = try waitingIDs()
        guard let i = waiting.firstIndex(of: requestID) else { throw QueueError.notWaiting(requestID) }
        guard i > 0 else { return }
        try store.swapQueueSeq(waiting[i - 1], requestID)
        notify(.changed)
    }

    private func waitingIDs() throws -> [String] {
        lock.lock(); let running = runningID; lock.unlock()
        return try store.queuedRequestIDs().filter { $0 != running }
    }

    public func snapshot() throws -> QueueSnapshot {
        lock.lock(); let running = runningID; let p = paused; lock.unlock()
        return QueueSnapshot(running: try running.flatMap { try store.request(id: $0) },
                             waiting: try waitingIDs().compactMap { try store.request(id: $0) }, paused: p)
    }

    /// Takes the engine for something that is not a song (Enhance): resolves once the request that is running (if any) has ended; from
    /// then on no request starts until `releaseEngine()`. Requests enqueued meanwhile wait, they do not fail. Returns `false` when the
    /// calling task was cancelled while waiting (nothing is held then).
    public func acquireEngine() async -> Bool {
        lock.withLock { holds += 1 }
        while lock.withLock({ pumping }) {
            if Task.isCancelled { releaseEngine(); return false }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        if Task.isCancelled { releaseEngine(); return false }
        return true
    }

    public func releaseEngine() {
        lock.withLock { holds = max(0, holds - 1) }
        kick()
    }

    /// True while a request is running or a hold is waiting for it.
    public var engineIsHeld: Bool { lock.withLock { holds > 0 } }

    /// Resolves when the queue has nothing running and nothing it may start (empty, or paused).
    public func waitUntilIdle(timeout: TimeInterval = 60) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if !lock.withLock({ pumping }) { return true }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        return false
    }

    // MARK: Pump

    /// Starts working through the queue unless paused (call after launch to continue a persisted queue).
    public func kick() {
        lock.lock()
        if pumping || paused || holds > 0 { lock.unlock(); return }
        pumping = true
        lock.unlock()
        Task { await self.pump() }
    }

    private func claimNext() -> ComposeRequest? {
        lock.lock(); defer { lock.unlock() }
        var next: ComposeRequest?
        if !paused && holds == 0 {
            next = (try? store.queuedRequestIDs())?.lazy.compactMap { try? self.store.request(id: $0) }
                .first { $0.status == .queued }
        }
        guard let n = next else { pumping = false; return nil }
        runningID = n.id
        userCancelled = false
        return n
    }

    private func pump() async {
        while let next = claimNext() {
            await run(next)
            lock.withLock { runningID = nil }
        }
    }

    private func notify(_ e: QueueEvent) { onEvent?(e) }

    private func fail(_ r: ComposeRequest, takes: [Take], message: String) {
        for var t in takes where t.status.isActive { t.status = .failed; t.error = message; try? store.updateTake(t) }
        try? store.setRequestStatus(id: r.id, .failed, error: message)
        notify(.finished(requestID: r.id, status: .failed))
    }

    private func run(_ r: ComposeRequest) async {
        let all = (try? store.takes(requestID: r.id)) ?? []
        let todo = all.filter { $0.status == .queued }
        guard !todo.isEmpty else {
            try? store.setRequestStatus(id: r.id, Store.settledStatus(of: all))
            return
        }
        // The store lease of the request's models is held from here until the job has ended, whatever way it ends.
        var handle: JobModelsHandle?
        if let models {
            do { handle = try await models.begin(family: r.family, variant: r.variant) } catch {
                fail(r, takes: todo, message: error.localizedDescription)
                return
            }
        }
        let ext = r.format.rawValue
        let outs = todo.map { store.paths.audioURL(takeID: $0.id, ext: ext) }
        let cmd = GenerateCommand(
            id: r.id, family: r.family, variant: r.variant, weights: handle?.weights ?? .empty, prompt: r.prompt, lyrics: r.lyrics,
            instrumental: r.instrumental, bpm: r.bpm, key: r.key, timeSignature: r.timeSignature, duration: r.duration,
            language: r.language, takes: zip(todo, outs).map { .init(seed: $0.seed, out: $1.path) }, params: r.params,
            format: r.format)

        try? store.setRequestStatus(id: r.id, .running)
        var first = todo[0]
        first.status = .running
        try? store.updateTake(first)
        notify(.changed)

        let tracker = RunTracker(store: store, runner: runner, request: r, takes: todo, ext: ext, queue: self)
        let outcome = await runner.generate(cmd, onEvent: { tracker.handle($0) })
        await handle?.end(outcome)

        for o in outs { try? FileManager.default.removeItem(atPath: o.path + ".part") }
        let cancelled = lock.withLock { userCancelled }
        finish(r, tracker: tracker, outcome: outcome, userCancelled: cancelled)
    }

    private func finish(_ r: ComposeRequest, tracker: RunTracker, outcome: GenerateOutcome, userCancelled: Bool) {
        var takes = tracker.currentTakes()
        func markRemaining(_ status: JobStatus, _ message: String?) {
            for i in takes.indices where takes[i].status.isActive {
                takes[i].status = status; takes[i].error = message
                try? store.updateTake(takes[i])
            }
        }
        switch outcome {
        case .done:
            markRemaining(.failed, "the engine finished without writing this take")
            let all = (try? store.takes(requestID: r.id)) ?? takes
            let s = Store.settledStatus(of: all)
            try? store.setRequestStatus(id: r.id, s, error: all.compactMap(\.error).first)
            notify(.finished(requestID: r.id, status: s))
        case .cancelled:
            lock.lock(); let isPaused = paused; lock.unlock()
            if isPaused && !userCancelled && takes.contains(where: { $0.status.isActive }) {
                // Paused after a take: the unmade takes wait at the head of the queue.
                for i in takes.indices where takes[i].status.isActive {
                    takes[i].status = .queued; takes[i].error = nil
                    try? store.updateTake(takes[i])
                }
                try? store.setRequestStatus(id: r.id, .queued)
                notify(.changed)
            } else {
                markRemaining(.cancelled, nil)
                try? store.setRequestStatus(id: r.id, .cancelled)
                notify(.finished(requestID: r.id, status: .cancelled))
            }
        case .failed(let code, let message, _):
            let text = message.isEmpty ? code : message
            markRemaining(.failed, text)
            try? store.setRequestStatus(id: r.id, .failed, error: text)
            notify(.finished(requestID: r.id, status: .failed))
        case .died(let reason, _, _):
            markRemaining(.failed, reason)
            try? store.setRequestStatus(id: r.id, .failed, error: reason)
            notify(.finished(requestID: r.id, status: .failed))
        }
    }

    fileprivate func pauseWanted() -> Bool { lock.lock(); defer { lock.unlock() }; return paused }
    fileprivate func emit(_ e: QueueEvent) { notify(e) }
}

/// Maps the events of one `generate` to take/request state. Events arrive in order on one thread.
private final class RunTracker: @unchecked Sendable {
    private let store: Store
    private let runner: EngineRunner
    private let request: ComposeRequest
    private var takes: [Take]
    private let ext: String
    private unowned let queue: Queue
    private var plannedMeta: JSONObject = [:]
    private let lock = NSLock()

    init(store: Store, runner: EngineRunner, request: ComposeRequest, takes: [Take], ext: String, queue: Queue) {
        self.store = store; self.runner = runner; self.request = request; self.takes = takes; self.ext = ext
        self.queue = queue
        self.takes[0].status = .running
    }

    func currentTakes() -> [Take] { lock.lock(); defer { lock.unlock() }; return takes }

    func handle(_ ev: EngineEvent) {
        lock.lock(); defer { lock.unlock() }
        switch ev {
        case .stage(_, let stage, let idx):
            if let i = idx, takes.indices.contains(i), takes[i].status == .queued { startTake(i) }
            queue.emit(.progress(requestID: request.id, take: idx, stage: stage, step: 0, steps: 0))
        case .progress(_, let idx, let stage, let step, let steps):
            if let i = idx, takes.indices.contains(i), takes[i].status == .queued { startTake(i) }
            queue.emit(.progress(requestID: request.id, take: idx, stage: stage, step: step, steps: steps))
        case .planned(_, let meta):
            plannedMeta = meta
            plannedMeta["plannedOnce"] = .bool(true)
            for i in takes.indices where takes[i].status.isActive {
                takes[i].meta = plannedMeta
                try? store.updateTake(takes[i])
            }
        case .take(_, let idx, _, let out, let seconds, let duration, let rate):
            guard takes.indices.contains(idx) else { return }
            var t = takes[idx]
            t.status = .done
            t.audioFile = URL(fileURLWithPath: out).lastPathComponent
            t.duration = duration
            t.sampleRate = rate
            t.timings = ["generate": .double(seconds)]
            t.error = nil
            if !plannedMeta.isEmpty { t.meta = plannedMeta }
            takes[idx] = t
            try? store.updateTake(t)
            _ = try? Peaks.loadOrCompute(audio: URL(fileURLWithPath: out), cache: store.paths.peaksURL(takeID: t.id))
            if let n = takes.indices.first(where: { takes[$0].status == .queued }) { startTake(n) }
            queue.emit(.changed)
            // "Pause after the current take": stop before the next one is made.
            if queue.pauseWanted(), takes.contains(where: { $0.status.isActive }) { runner.cancel(id: request.id) }
        default:
            break
        }
    }

    private func startTake(_ i: Int) {
        takes[i].status = .running
        try? store.updateTake(takes[i])
    }
}

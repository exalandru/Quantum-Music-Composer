import Foundation

// MARK: - Protocol types (src/engine/PROTOCOL.md, `qmc-engine --serve` protocol 1)

/// One `generate` command. `weights` are the store form (`{models: [{modelId, variant, bits, groupSize, files}]}`, PROTOCOL.md § weights):
/// the files of the models the job reads, by manifest logical path.
public struct GenerateCommand: Equatable, Sendable {
    public struct TakeSpec: Equatable, Sendable {
        public var seed: UInt64
        public var out: String
        public init(seed: UInt64, out: String) { self.seed = seed; self.out = out }
    }
    public var id: String
    public var family: Family
    public var variant: String?
    public var weights: JobWeights
    public var prompt: String
    public var lyrics: String
    public var instrumental: Bool
    public var bpm: Int?
    public var key: String
    public var timeSignature: Int?
    public var duration: Double?
    public var language: String
    public var takes: [TakeSpec]
    public var params: JSONObject
    public var format: AudioFormat

    public init(id: String, family: Family, variant: String? = nil, weights: JobWeights = .empty,
                prompt: String, lyrics: String = "", instrumental: Bool = false, bpm: Int? = nil, key: String = "",
                timeSignature: Int? = nil, duration: Double? = nil, language: String = "", takes: [TakeSpec],
                params: JSONObject = [:], format: AudioFormat = .wav) {
        self.id = id; self.family = family; self.variant = variant; self.weights = weights; self.prompt = prompt
        self.lyrics = lyrics; self.instrumental = instrumental; self.bpm = bpm; self.key = key
        self.timeSignature = timeSignature; self.duration = duration; self.language = language; self.takes = takes
        self.params = params; self.format = format
    }

    /// The protocol object. Optional fields are omitted when absent/empty ("absent = auto").
    public func json() -> [String: Any] {
        var o: [String: Any] = [
            "cmd": "generate", "id": id, "family": family.rawValue, "weights": weights.json(), "prompt": prompt,
            "instrumental": instrumental, "format": format.rawValue,
            "takes": takes.map { ["seed": $0.seed, "out": $0.out] as [String: Any] },
        ]
        if let variant { o["variant"] = variant }
        if !lyrics.isEmpty { o["lyrics"] = lyrics }
        if let bpm { o["bpm"] = bpm }
        if !key.isEmpty { o["key"] = key }
        if let timeSignature { o["timeSignature"] = timeSignature }
        if let duration { o["duration"] = duration }
        if !language.isEmpty { o["language"] = language }
        if !params.isEmpty { o["params"] = params.mapValues(\.any) }
        return o
    }
}

/// One `enhance` command: the description of a request rewritten for `target` by the local rewriter (src/engine/PROTOCOL.md § enhance).
/// `weights` = the store form with the `gemma-4-e4b-it` model. `greedy` / `seed` are the engine's deterministic test mode (the app never sets them).
public struct EnhanceCommand: Equatable, Sendable {
    public var id: String
    public var weights: JobWeights
    public var target: Family
    public var prompt: String
    public var instrumental: Bool
    public var hasLyrics: Bool
    public var language: String
    public var greedy: Bool
    public var seed: UInt64?
    public init(id: String, weights: JobWeights, target: Family, prompt: String, instrumental: Bool = false, hasLyrics: Bool = false,
                language: String = "", greedy: Bool = false, seed: UInt64? = nil) {
        self.id = id; self.weights = weights; self.target = target; self.prompt = prompt; self.instrumental = instrumental
        self.hasLyrics = hasLyrics; self.language = language; self.greedy = greedy; self.seed = seed
    }
    public func json() -> [String: Any] {
        var o: [String: Any] = ["cmd": "enhance", "id": id, "weights": weights.json(), "target": target.rawValue, "prompt": prompt,
                                "instrumental": instrumental, "hasLyrics": hasLyrics]
        if !language.isEmpty { o["language"] = language }
        if greedy { o["greedy"] = true }
        if let seed { o["seed"] = seed }
        return o
    }
}

public enum EngineEvent: Equatable, Sendable {
    case ready(protocolVersion: Int, pid: Int, families: [String])
    case loading(id: String, component: String)
    case loaded(id: String, component: String, seconds: Double)
    case stage(id: String, stage: String, take: Int?)
    case progress(id: String, take: Int?, stage: String, step: Int, steps: Int)
    case planned(id: String, meta: JSONObject)
    case take(id: String, take: Int, seed: UInt64, out: String, seconds: Double, duration: Double, sampleRate: Int)
    case done(id: String, seconds: Double, peakMemoryGB: Double?, peakFootprintGB: Double?)
    /// The terminal `done` of an `enhance`: the rewritten description (`changed` false: left as it was, `note` says why).
    case enhanced(id: String, prompt: String, changed: Bool, note: String, attempts: Int, seconds: Double)
    case cancelled(id: String, completed: [Int])
    case error(id: String?, code: String, message: String, completed: [Int])
    case unloaded

    public var id: String? {
        switch self {
        case .loading(let id, _), .loaded(let id, _, _), .stage(let id, _, _), .progress(let id, _, _, _, _),
             .planned(let id, _), .take(let id, _, _, _, _, _, _), .done(let id, _, _, _), .enhanced(let id, _, _, _, _, _), .cancelled(let id, _):
            return id
        case .error(let id, _, _, _): return id
        case .ready, .unloaded: return nil
        }
    }

    public var isTerminal: Bool {
        switch self { case .done, .enhanced, .cancelled, .error: return true; default: return false }
    }
}

public enum EngineEventParser {
    /// `nil` for a line that is not a protocol event (blank, malformed, unknown `event`).
    public static func parse(_ line: String) -> EngineEvent? {
        guard let data = line.data(using: .utf8),
              let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let name = o["event"] as? String else { return nil }
        func int(_ k: String) -> Int? { (o[k] as? NSNumber)?.intValue }
        func dbl(_ k: String) -> Double? { (o[k] as? NSNumber)?.doubleValue }
        func str(_ k: String) -> String? { o[k] as? String }
        let id = str("id")
        let completed = (o["completed"] as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? []
        switch name {
        case "ready":
            return .ready(protocolVersion: int("protocol") ?? 0, pid: int("pid") ?? 0,
                          families: (o["families"] as? [String]) ?? [])
        case "loading": return id.flatMap { i in str("component").map { .loading(id: i, component: $0) } }
        case "loaded":
            return id.flatMap { i in str("component").map { .loaded(id: i, component: $0, seconds: dbl("seconds") ?? 0) } }
        case "stage": return id.flatMap { i in str("stage").map { .stage(id: i, stage: $0, take: int("take")) } }
        case "progress":
            guard let i = id else { return nil }
            return .progress(id: i, take: int("take"), stage: str("stage") ?? "", step: int("step") ?? 0, steps: int("steps") ?? 0)
        case "planned":
            guard let i = id else { return nil }
            let meta = ((o["meta"] as? [String: Any]) ?? [:]).mapValues(JSONValue.from(any:))
            return .planned(id: i, meta: meta)
        case "take":
            guard let i = id, let t = int("take"), let out = str("out") else { return nil }
            let seed = (o["seed"] as? NSNumber)?.uint64Value ?? 0
            return .take(id: i, take: t, seed: seed, out: out, seconds: dbl("seconds") ?? 0,
                         duration: dbl("duration") ?? 0, sampleRate: int("sampleRate") ?? 0)
        case "done":
            if let p = str("prompt") {  // an `enhance` answers with the description in its `done`
                return id.map { .enhanced(id: $0, prompt: p, changed: (o["changed"] as? Bool) ?? false, note: str("note") ?? "", attempts: int("attempts") ?? 0, seconds: dbl("seconds") ?? 0) }
            }
            return id.map { .done(id: $0, seconds: dbl("seconds") ?? 0, peakMemoryGB: dbl("peakMemoryGB"), peakFootprintGB: dbl("peakFootprintGB")) }
        case "cancelled": return id.map { .cancelled(id: $0, completed: completed) }
        case "error":
            return .error(id: id, code: str("code") ?? "internal", message: str("message") ?? "", completed: completed)
        case "unloaded": return .unloaded
        default: return nil
        }
    }
}

public enum GenerateOutcome: Equatable, Sendable {
    case done(seconds: Double, peakMemoryGB: Double?, peakFootprintGB: Double?)
    case cancelled(completed: [Int])
    /// The engine answered `error`.
    case failed(code: String, message: String, completed: [Int])
    /// The engine process went away (crash, kill, or stop) before the request ended: `reason` says how.
    case died(reason: String, exitCode: Int32?, signal: Int32?)
}

public enum EngineStopReason: String, Equatable, Sendable { case requested, idle, died, readyTimeout }

public enum EngineHostError: Error, LocalizedError, Equatable {
    case spawnFailed(String)
    case exitedBeforeReady(String)
    case readyTimeout
    case busy
    case notRunning
    case writeFailed
    public var errorDescription: String? {
        switch self {
        case .spawnFailed(let m): return "The engine could not be started: \(m)"
        case .exitedBeforeReady(let m): return m
        case .readyTimeout: return "The engine did not become ready in time"
        case .busy: return "The engine is busy"
        case .notRunning: return "The engine is not running"
        case .writeFailed: return "The engine did not accept the command"
        }
    }
}

// MARK: - Host

/// Client of the engine protocol: spawns `qmc-engine --serve` in its own process group, waits for `ready`, speaks JSON
/// lines, maps the process's death to a reason, stops it with quit → SIGTERM (group) → SIGKILL (group), and respawns it
/// lazily on the next request. One request at a time.
public final class EngineHost: @unchecked Sendable {
    /// Seconds a cancelled request may take to end before the engine is terminated.
    public static let defaultCancelGrace: TimeInterval = 10
    /// Seconds between the SIGTERM of a cancel escalation and the SIGKILL.
    public static let defaultCancelKillAfter: TimeInterval = 2

    public struct Config: Sendable {
        public var executable: URL
        public var arguments: [String]
        public var environment: [String: String]
        public var logURL: URL?
        public var readyTimeout: TimeInterval
        /// After `quit`: SIGTERM to the group when the process is still there after this long…
        public var termAfter: TimeInterval
        /// …and SIGKILL after this long (both counted from `quit`).
        public var killAfter: TimeInterval
        public var idleCheckInterval: TimeInterval
        /// After a `cancel` was sent: the engine is terminated when the request has not ended after this long.
        public var cancelGrace: TimeInterval
        /// …SIGKILL after this long more when the terminated engine is still there.
        public var cancelKillAfter: TimeInterval

        public init(executable: URL, arguments: [String] = ["--serve"], environment: [String: String] = [:],
                    logURL: URL? = nil, readyTimeout: TimeInterval = 30, termAfter: TimeInterval = 3,
                    killAfter: TimeInterval = 10, idleCheckInterval: TimeInterval = 5,
                    cancelGrace: TimeInterval = EngineHost.defaultCancelGrace, cancelKillAfter: TimeInterval = EngineHost.defaultCancelKillAfter) {
            self.executable = executable; self.arguments = arguments; self.environment = environment
            self.logURL = logURL; self.readyTimeout = readyTimeout; self.termAfter = termAfter
            self.killAfter = killAfter; self.idleCheckInterval = idleCheckInterval
            self.cancelGrace = cancelGrace; self.cancelKillAfter = cancelKillAfter
        }
    }

    private final class Session: @unchecked Sendable {
        let pid: pid_t
        var stdinFD: Int32
        var isReady = false
        var stopRequested = false
        var stopReason: EngineStopReason?
        var readyWaiters: [CheckedContinuation<Void, Error>] = []
        private let cond = NSCondition()
        private var exited = false
        var waitStatus: Int32 = 0
        init(pid: pid_t, stdinFD: Int32) { self.pid = pid; self.stdinFD = stdinFD }
        func markExited(_ status: Int32) { cond.lock(); waitStatus = status; exited = true; cond.broadcast(); cond.unlock() }
        func waitForExit(timeout: TimeInterval?) -> Bool {
            cond.lock(); defer { cond.unlock() }
            let deadline = timeout.map { Date().addingTimeInterval($0) }
            while !exited {
                if let deadline { if !cond.wait(until: deadline) { return exited } } else { cond.wait() }
            }
            return true
        }
    }

    private struct Active {
        let id: String
        let onEvent: @Sendable (EngineEvent) -> Void
        let cont: CheckedContinuation<GenerateOutcome, Never>
        /// Take indices the engine reported finished for this request.
        var completed: [Int] = []
        /// A `cancel` was written and its escalation timer is armed.
        var cancelSent = false
    }

    public let config: Config
    private let lock = NSLock()
    private var session: Session?
    private var active: Active?
    /// Callers of `unload()` still waiting for the engine's answer.
    private var unloadWaiters: [CheckedContinuation<Void, Error>] = []
    /// An `unload` line is on the pipe and unanswered.
    private var unloadSent = false
    /// An `unload` was asked for while a request ran; it is written when that request ends.
    private var unloadPending = false
    private var lastUse = Date()
    private var idleTimer: DispatchSourceTimer?
    public private(set) var spawnCount = 0
    public private(set) var lastDeath: String?
    public var idleSecondsProvider: (@Sendable () -> Int)?
    public var onStop: (@Sendable (EngineStopReason) -> Void)?
    /// The engine answered `unload` (asked by the app or by the idle policy): nothing is resident any more.
    public var onUnloaded: (@Sendable () -> Void)?
    /// Families the last `ready` announced.
    public private(set) var families: [String] = []

    public init(config: Config) { self.config = config }

    /// Process id of the running engine (its process group id as well).
    public var processID: Int32? { lock.lock(); defer { lock.unlock() }; return session?.pid }
    public var isRunning: Bool { lock.lock(); defer { lock.unlock() }; return session != nil }
    public var isBusy: Bool { lock.lock(); defer { lock.unlock() }; return active != nil }

    // MARK: Requests

    /// Runs one request to its terminal event. Spawns the engine when it is not running (lazy respawn). Events with the
    /// request's `id` are passed to `onEvent` on the reader thread, in order, before this returns.
    public func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
        await submit(id: cmd.id, json: cmd.json(), onEvent: onEvent)
    }

    /// Runs one `enhance` request to its terminal event (`.enhanced` arrives through `onEvent`, the outcome is `.done`). One request at a time,
    /// like `generate`: `failed(code: "busy")` while another runs.
    public func enhance(_ cmd: EnhanceCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
        await submit(id: cmd.id, json: cmd.json(), onEvent: onEvent)
    }

    private func submit(id: String, json: [String: Any], onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
        do { try await ensureReady() }
        catch { return .died(reason: error.localizedDescription, exitCode: nil, signal: nil) }
        let data = (try? JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])) ?? Data()
        return await withCheckedContinuation { (cont: CheckedContinuation<GenerateOutcome, Never>) in
            lock.lock()
            guard let s = session, s.isReady, !s.stopRequested else {
                lock.unlock()
                cont.resume(returning: .died(reason: "The engine is not running", exitCode: nil, signal: nil))
                return
            }
            if active != nil {
                lock.unlock()
                cont.resume(returning: .failed(code: "busy", message: "The engine is busy", completed: []))
                return
            }
            active = Active(id: id, onEvent: onEvent, cont: cont)
            lastUse = Date()
            let fd = s.stdinFD
            lock.unlock()
            if !writeLine(data, to: fd) { finishActive(.died(reason: "The engine did not accept the request", exitCode: nil, signal: nil)) }
        }
    }

    /// Writes `cancel` for the active request `id`. When the request has not ended `config.cancelGrace` seconds later, the engine
    /// process is terminated and the request ends `cancelled` (see `escalateCancel`).
    public func cancel(id: String) {
        lock.lock()
        let s = session, fd = session?.stdinFD ?? -1
        let match = active?.id == id
        let arm = match && active?.cancelSent == false
        if arm { active?.cancelSent = true }
        lock.unlock()
        guard match, fd >= 0 else { return }
        _ = writeLine(Data("{\"cmd\":\"cancel\",\"id\":\"\(id)\"}".utf8), to: fd)
        if arm, let s {
            DispatchQueue.global().asyncAfter(deadline: .now() + config.cancelGrace) { [weak self] in self?.escalateCancel(id: id, session: s) }
        }
    }

    /// The grace period of a cancel is over: when `id` is still the active request on this very process, ends it `cancelled` with the
    /// takes seen so far and terminates the process (SIGTERM to the group, SIGKILL after `cancelKillAfter`). The process is marked as
    /// stopped, so the next request waits for its exit and respawns through the same path as after a crash.
    private func escalateCancel(id: String, session s: Session) {
        lock.lock()
        guard session === s, !s.stopRequested, let a = active, a.id == id else { lock.unlock(); return }
        active = nil
        lastUse = Date()
        s.stopRequested = true
        s.stopReason = .died
        let completed = Array(Set(a.completed)).sorted()
        lock.unlock()
        a.onEvent(.cancelled(id: id, completed: completed))
        a.cont.resume(returning: .cancelled(completed: completed))
        DispatchQueue.global().async { [config] in
            if s.waitForExit(timeout: 0) { return }
            _ = killpg(s.pid, SIGTERM)
            if s.waitForExit(timeout: config.cancelKillAfter) { return }
            _ = killpg(s.pid, SIGKILL)
            _ = s.waitForExit(timeout: nil)
        }
    }

    /// Asks the engine to release every resident model and returns when it answered. While a request runs the `unload` is not sent:
    /// with `deferWhenBusy` it is written when that request has ended, without it this throws `busy`. Always returns or throws once
    /// the engine answered, refused or went away.
    public func unload(deferWhenBusy: Bool = true) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            lock.lock()
            guard let s = session, s.isReady, !s.stopRequested else { lock.unlock(); cont.resume(); return }
            if active != nil {
                guard deferWhenBusy else { lock.unlock(); cont.resume(throwing: EngineHostError.busy); return }
                unloadWaiters.append(cont)
                unloadPending = true
                lock.unlock()
                return
            }
            unloadWaiters.append(cont)
            var failed: [CheckedContinuation<Void, Error>] = []
            if !unloadSent {
                // Written under the lock that saw no active request: a request started later writes its `generate` after this line.
                unloadSent = true
                if !writeLine(Data("{\"cmd\":\"unload\"}".utf8), to: s.stdinFD) { unloadSent = false; failed = unloadWaiters; unloadWaiters = [] }
            }
            lock.unlock()
            failed.forEach { $0.resume(throwing: EngineHostError.writeFailed) }
        }
    }

    // MARK: Stopping

    /// `quit`, then SIGTERM to the group after `termAfter`, SIGKILL after `killAfter`. Returns at once.
    public func stop(reason: EngineStopReason = .requested) {
        guard let s = beginStop(reason) else { return }
        DispatchQueue.global().async { [config] in Self.escalate(s, config) }
    }

    /// As `stop`, returning when the process has been reaped.
    public func stopAndWait(reason: EngineStopReason = .requested) async {
        guard let s = beginStop(reason) else { return }
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async { [config] in Self.escalate(s, config); c.resume() }
        }
    }

    private func beginStop(_ reason: EngineStopReason) -> Session? {
        lock.lock()
        guard let s = session, !s.stopRequested else { lock.unlock(); return nil }
        s.stopRequested = true
        s.stopReason = reason
        let fd = s.stdinFD
        lock.unlock()
        // The engine ends a running request `cancelled` itself, so the events of that request still arrive.
        _ = writeLine(Data("{\"cmd\":\"quit\"}".utf8), to: fd)
        return s
    }

    private static func escalate(_ s: Session, _ config: Config) {
        if s.waitForExit(timeout: config.termAfter) { return }
        _ = killpg(s.pid, SIGTERM)
        if s.waitForExit(timeout: max(0, config.killAfter - config.termAfter)) { return }
        _ = killpg(s.pid, SIGKILL)
        _ = s.waitForExit(timeout: nil)
    }

    // MARK: Idle

    /// The host owns the idle policy: after `idleSecondsProvider()` seconds without a request it sends `unload`.
    public func checkIdle() {
        let limit = idleSecondsProvider?() ?? 0
        guard limit > 0 else { return }
        lock.lock()
        let due = session?.isReady == true && active == nil && Date().timeIntervalSince(lastUse) >= Double(limit)
        if due { lastUse = Date() }
        lock.unlock()
        if due { Task { try? await self.unload(deferWhenBusy: false) } }
    }

    // MARK: Spawning

    private enum Step { case ready, wait(Session), waitExit(Session), spawned(Session) }

    private func nextStep() throws -> Step {
        lock.lock(); defer { lock.unlock() }
        if let s = session {
            if s.stopRequested { return .waitExit(s) }
            return s.isReady ? .ready : .wait(s)
        }
        return .spawned(try spawnLocked())
    }

    private func addReadyWaiter(_ s: Session, _ c: CheckedContinuation<Void, Error>) {
        lock.lock()
        if s.isReady { lock.unlock(); c.resume(); return }
        if session !== s {  // it died before anyone waited for it
            let why = lastDeath ?? "The engine exited before it was ready"
            lock.unlock()
            c.resume(throwing: EngineHostError.exitedBeforeReady(why))
            return
        }
        s.readyWaiters.append(c)
        lock.unlock()
    }

    private func ensureReady() async throws {
        while true {
            switch try nextStep() {
            case .ready: return
            case .wait(let s), .spawned(let s):
                try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in addReadyWaiter(s, c) }
                return
            case .waitExit(let s):
                await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                    DispatchQueue.global().async { _ = s.waitForExit(timeout: nil); c.resume() }
                }
                try? await Task.sleep(nanoseconds: 5_000_000)  // the reader thread clears `session` after the exit
            }
        }
    }

    private func spawnLocked() throws -> Session {
        var inPipe: [Int32] = [0, 0], outPipe: [Int32] = [0, 0]
        guard pipe(&inPipe) == 0 else { throw EngineHostError.spawnFailed("pipe: errno \(errno)") }
        guard pipe(&outPipe) == 0 else {
            Darwin.close(inPipe[0]); Darwin.close(inPipe[1])
            throw EngineHostError.spawnFailed("pipe: errno \(errno)")
        }
        _ = fcntl(inPipe[1], F_SETNOSIGPIPE, 1)
        // Close-on-exec everywhere: a child spawned meanwhile (another host) must not inherit these ends, or EOF
        // would never arrive. `dup2` below gives the child its own, inheritable, stdin/stdout.
        for fd in inPipe + outPipe { _ = fcntl(fd, F_SETFD, FD_CLOEXEC) }

        var fa: posix_spawn_file_actions_t? = nil
        posix_spawn_file_actions_init(&fa)
        defer { posix_spawn_file_actions_destroy(&fa) }
        posix_spawn_file_actions_adddup2(&fa, inPipe[0], STDIN_FILENO)
        posix_spawn_file_actions_adddup2(&fa, outPipe[1], STDOUT_FILENO)
        for fd in inPipe + outPipe { posix_spawn_file_actions_addclose(&fa, fd) }
        if let log = config.logURL {
            try? FileManager.default.createDirectory(at: log.deletingLastPathComponent(), withIntermediateDirectories: true)
            posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, log.path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
        }

        var attr: posix_spawnattr_t? = nil
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        // Own process group (the stop sequence signals the whole group), default signal dispositions and an empty
        // mask: a host that ignores SIGTERM/SIGPIPE or blocks signals must not hand that to the engine.
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK))
        posix_spawnattr_setpgroup(&attr, 0)
        var allSignals = sigset_t(); sigfillset(&allSignals)
        posix_spawnattr_setsigdefault(&attr, &allSignals)
        var noSignals = sigset_t(); sigemptyset(&noSignals)
        posix_spawnattr_setsigmask(&attr, &noSignals)

        var env = ProcessInfo.processInfo.environment
        for (k, v) in config.environment { env[k] = v }
        let args = [config.executable.path] + config.arguments
        let cArgs = args.map { strdup($0) } + [nil]
        let cEnv = env.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer { cArgs.forEach { free($0) }; cEnv.forEach { free($0) } }

        var child: pid_t = 0
        let rc = posix_spawn(&child, config.executable.path, &fa, &attr, cArgs, cEnv)
        Darwin.close(inPipe[0]); Darwin.close(outPipe[1])
        guard rc == 0 else {
            Darwin.close(inPipe[1]); Darwin.close(outPipe[0])
            throw EngineHostError.spawnFailed("\(config.executable.path): \(String(cString: strerror(rc)))")
        }

        let s = Session(pid: child, stdinFD: inPipe[1])
        session = s
        spawnCount += 1
        lastUse = Date()
        startIdleTimerLocked()

        let readFD = outPipe[0]
        Thread.detachNewThread { [weak self] in
            var buffer = Data()
            let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536)
            defer { chunk.deallocate() }
            while true {
                let n = Darwin.read(readFD, chunk, 65536)
                if n < 0 { if errno == EINTR { continue }; break }
                if n == 0 { break }
                buffer.append(chunk, count: n)
                while let nl = buffer.firstIndex(of: 0x0A) {
                    let line = String(decoding: buffer[buffer.startIndex..<nl], as: UTF8.self)
                    buffer.removeSubrange(buffer.startIndex...nl)
                    self?.handleLine(line, from: s)
                }
            }
            Darwin.close(readFD)
            var status: Int32 = 0
            while waitpid(child, &status, 0) < 0 && errno == EINTR {}
            s.markExited(status)
            self?.handleExit(s, status: status)
        }

        // ready timeout
        let timeout = config.readyTimeout
        DispatchQueue.global().asyncAfter(deadline: .now() + timeout) { [weak self, weak s] in
            guard let self, let s else { return }
            self.lock.lock(); let pending = !s.isReady && self.session === s; self.lock.unlock()
            if pending {
                self.failReadyWaiters(s, EngineHostError.readyTimeout)
                self.stop(reason: .readyTimeout)
            }
        }
        return s
    }

    private func startIdleTimerLocked() {
        guard idleTimer == nil else { return }
        let t = DispatchSource.makeTimerSource(queue: .global())
        t.schedule(deadline: .now() + config.idleCheckInterval, repeating: config.idleCheckInterval)
        t.setEventHandler { [weak self] in self?.checkIdle() }
        idleTimer = t
        t.resume()
    }

    private func failReadyWaiters(_ s: Session, _ error: Error) {
        lock.lock(); let w = s.readyWaiters; s.readyWaiters.removeAll(); lock.unlock()
        w.forEach { $0.resume(throwing: error) }
    }

    // MARK: Events

    private func handleLine(_ line: String, from s: Session) {
        guard let ev = EngineEventParser.parse(line) else { return }
        switch ev {
        case .ready(_, _, let fams):
            lock.lock()
            s.isReady = true
            families = fams
            let w = s.readyWaiters; s.readyWaiters.removeAll()
            lock.unlock()
            w.forEach { $0.resume() }
        case .unloaded:
            lock.lock(); let w = unloadWaiters; unloadWaiters = []; unloadSent = false; lastUse = Date(); lock.unlock()
            w.forEach { $0.resume() }
            onUnloaded?()
        default:
            lock.lock()
            // An id-less `busy` while an `unload` is unanswered is the engine's refusal of that `unload`: it ends no request.
            if case .error(nil, "busy", _, _) = ev, unloadSent {
                let w = unloadWaiters; unloadWaiters = []; unloadSent = false
                lock.unlock()
                w.forEach { $0.resume(throwing: EngineHostError.busy) }
                return
            }
            // Only the current process speaks for the active request (a terminated engine's late lines are dropped).
            let a = session === s ? active : nil
            if let a, case .take(let id, let n, _, _, _, _, _) = ev, id == a.id { active?.completed.append(n) }
            lock.unlock()
            guard let a, ev.id == a.id || (ev.id == nil && ev.isTerminal) else { return }
            a.onEvent(ev)
            if ev.isTerminal {
                switch ev {
                case .done(_, let sec, let mem, let foot): finishActive(.done(seconds: sec, peakMemoryGB: mem, peakFootprintGB: foot), ifID: a.id)
                case .enhanced(_, _, _, _, _, let sec): finishActive(.done(seconds: sec, peakMemoryGB: nil, peakFootprintGB: nil), ifID: a.id)
                case .cancelled(_, let c): finishActive(.cancelled(completed: c), ifID: a.id)
                case .error(_, let code, let msg, let c): finishActive(.failed(code: code, message: msg, completed: c), ifID: a.id)
                default: break
                }
            }
        }
    }

    /// Ends the active request (only when it is `ifID`, if given). An `unload` deferred meanwhile is written in the same lock section
    /// that clears `active`, so it reaches the engine before the `generate` of any later request.
    private func finishActive(_ outcome: GenerateOutcome, ifID: String? = nil) {
        lock.lock()
        guard let a = active, ifID == nil || a.id == ifID else { lock.unlock(); return }
        active = nil; lastUse = Date()
        var failed: [CheckedContinuation<Void, Error>] = []
        var failure: Error = EngineHostError.notRunning
        if unloadPending {
            unloadPending = false
            if let s = session, s.isReady, !s.stopRequested {
                if !unloadSent {
                    unloadSent = true
                    if !writeLine(Data("{\"cmd\":\"unload\"}".utf8), to: s.stdinFD) {
                        unloadSent = false; failed = unloadWaiters; unloadWaiters = []; failure = EngineHostError.writeFailed
                    }
                }
            } else { failed = unloadWaiters; unloadWaiters = [] }
        }
        lock.unlock()
        a.cont.resume(returning: outcome)
        failed.forEach { $0.resume(throwing: failure) }
    }

    private func handleExit(_ s: Session, status: Int32) {
        let d = Self.describeExit(status)
        let reason = s.stopRequested ? "The engine was stopped" : d.message
        lock.lock()
        let current = session === s
        if current && !s.stopRequested { lastDeath = reason }
        let stopReason = s.stopReason
        var waiters: [CheckedContinuation<Void, Error>] = []
        var unload: [CheckedContinuation<Void, Error>] = []
        if current {
            session = nil
            waiters = s.readyWaiters; s.readyWaiters.removeAll()
            unload = unloadWaiters; unloadWaiters = []; unloadSent = false; unloadPending = false
            idleTimer?.cancel(); idleTimer = nil
            if s.stdinFD >= 0 { Darwin.close(s.stdinFD); s.stdinFD = -1 }
        }
        lock.unlock()
        guard current else { return }
        waiters.forEach { $0.resume(throwing: EngineHostError.exitedBeforeReady(reason)) }
        unload.forEach { $0.resume(throwing: EngineHostError.notRunning) }
        finishActive(.died(reason: reason, exitCode: d.exitCode, signal: d.signal))
        onStop?(s.stopRequested ? (stopReason ?? .requested) : .died)
    }

    /// A `waitpid` status in plain English.
    public static func describeExit(_ status: Int32) -> (message: String, exitCode: Int32?, signal: Int32?) {
        let sig = status & 0x7f
        if sig == 0 {
            let code = (status >> 8) & 0xff
            return ("The engine exited unexpectedly (exit status \(code))", code, nil)
        }
        let text: String
        switch sig {
        case SIGKILL: text = "The engine was killed by the system (out of memory?)"
        case SIGSEGV: text = "The engine crashed (segmentation fault, SIGSEGV)"
        case SIGABRT: text = "The engine aborted unexpectedly (SIGABRT)"
        case SIGBUS: text = "The engine crashed (bus error, SIGBUS)"
        case SIGTERM: text = "The engine was terminated (SIGTERM)"
        default: text = "The engine was terminated by signal \(sig)"
        }
        return (text, nil, sig)
    }

    private func writeLine(_ json: Data, to fd: Int32) -> Bool {
        guard fd >= 0 else { return false }
        var payload = json
        payload.append(0x0A)
        return payload.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            var written = 0
            while written < payload.count {
                let n = Darwin.write(fd, base.advanced(by: written), payload.count - written)
                if n < 0 { if errno == EINTR { continue }; return false }
                if n == 0 { return false }
                written += n
            }
            return true
        }
    }
}

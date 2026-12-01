import Darwin
import Foundation
import QMCEngine

/// MiniMax Music 3 (interim runtime, plan D9): the engine serves family `minimax3` by running the bundled static `mm-synth`
/// (minimaxmusic.cpp, ggml + Metal) as a child process, one per take. Rules ported from QMC 0.3 (`engines/minimax.py`,
/// `engines/isolated.py`): argv, request JSON, progress lines, ranges, caption hints, lyrics for an instrumental, cancel by
/// killing the child's process group. No conversion: the Q8 GGUF files are used as downloaded.
enum MiniMax {
    /// The Q8 set 0.3 ran (the port also ships Q6 / Q5 / Q4 for the language model and the DiT).
    static let files = [
        "MiniMax-Music3-language_model-Q8_0.gguf",
        "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf",
        "MiniMax-Music3-transformer-Q8_0.gguf",
        "MiniMax-Music3-condition_encoder-F32.gguf",
        "MiniMax-Music3-vocoder-F32.gguf",
    ]
    static let maxSeconds = 360.0
    static let minSeconds = 10.0
    static let defaultSeconds = 120.0
    /// What a song without words is asked for with: the structure, and nothing to sing (0.3 `INSTRUMENTAL_LYRICS`).
    static let instrumentalLyrics = "[Intro]\n\n[Verse]\n\n[Pre-Chorus]\n\n[Chorus]\n\n[Bridge]\n\n[Chorus]\n\n[Outro]"
    static let sampleRate = 44100

    /// The runtime the host gave us (`QMC_MM_SYNTH`, an absolute path), when it is an executable file.
    static var synth: URL? {
        guard let p = ProcessInfo.processInfo.environment["QMC_MM_SYNTH"], p.hasPrefix("/"), FileManager.default.isExecutableFile(atPath: p) else { return nil }
        return URL(fileURLWithPath: p)
    }

    /// Tempo and key in the form the model was trained on (0.3 `caption_with_hints`).
    static func captionWithHints(prompt: String, bpm: Int?, key: String?, instrumental: Bool) -> String {
        let base = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        var hints: [String] = []
        if instrumental { hints.append("Instrumental, no vocals.") }
        func mentions(_ word: String) -> Bool { base.range(of: "\\b\(word)\\b", options: [.regularExpression, .caseInsensitive]) != nil }
        // A structured caption states its own tempo and key: appended hints would contradict it.
        if let bpm, !mentions("bpm") { hints.append("bpm is \(bpm).") }
        if let key, !key.isEmpty, !mentions("key") {
            let tonic = key.split(separator: " ", maxSplits: 1).first.map(String.init) ?? key
            let rest = key.split(separator: " ", maxSplits: 1).dropFirst().first.map(String.init) ?? ""
            hints.append("key is \(tonic), and scale is \(rest.isEmpty ? "major" : rest).")
        }
        if hints.isEmpty { return base }
        // In a structured caption they belong on the "Basic Attributes" line; in prose, last.
        if let r = basicAttributesLine(base) {
            var line = String(base[r])
            while line.last == " " || line.last == "\t" { line.removeLast() }
            return base.replacingCharacters(in: r, with: line + " " + hints.joined(separator: " "))
        }
        return ([base] + hints).joined(separator: base.contains("\n") ? "\n" : " ")
    }

    /// The first `Basic Attributes:` line anywhere in the text (a multi-line `^…$` match).
    private static func basicAttributesLine(_ s: String) -> Range<String.Index>? {
        guard let re = try? NSRegularExpression(pattern: "^Basic Attributes:[^\\n]*$", options: [.anchorsMatchLines]),
              let m = re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) else { return nil }
        return Range(m.range, in: s)
    }

    /// Checks the GGUF directory: every file there and not cut short. A directory with a `qmc-model.json` (the app's installer
    /// writes one) must also match it: family, and every listed file at its recorded size.
    static func validateWeights(_ dir: URL) throws {
        let fm = FileManager.default
        func size(_ u: URL) -> Int64? { (try? fm.attributesOfItem(atPath: u.path)[.size] as? NSNumber)?.int64Value }
        for name in files {
            let u = dir.appendingPathComponent(name)
            guard let n = size(u) else { throw ProtoError("weights", "MiniMax weights: \(name) is missing in \(dir.path)") }
            guard n > 32, let h = try? FileHandle(forReadingFrom: u), (try? h.read(upToCount: 4)) == Data("GGUF".utf8) else {
                throw ProtoError("weights", "MiniMax weights: \(name) is not a GGUF file (\(n) bytes)")
            }
            try? h.close()
        }
        let manifest = dir.appendingPathComponent("qmc-model.json")
        guard let data = try? Data(contentsOf: manifest) else { return }
        guard let m = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any], (m["family"] as? String) == "minimax3",
              let listed = m["files"] as? [[String: Any]] else {
            throw ProtoError("weights", "MiniMax weights: \(manifest.path) is not a minimax3 manifest")
        }
        for f in listed {
            guard let name = f["name"] as? String, let bytes = (f["bytes"] as? NSNumber)?.int64Value else { continue }
            let got = size(dir.appendingPathComponent(name))
            if got != bytes { throw ProtoError("weights", "MiniMax weights: \(name) has \(got.map(String.init) ?? "no") bytes, \(bytes) expected (an interrupted copy? reinstall MiniMax)") }
        }
    }
}

/// A validated `generate` request for family `minimax3`.
struct MiniMaxGenerateRequest {
    static let knownParams: Set<String> = ["steps", "lmCfg", "ditCfg", "topK"]

    let id: String
    let weights: URL
    /// The description with tempo and key worked in (`MiniMax.captionWithHints`).
    let caption: String
    let lyrics: String
    let duration: Double
    let takes: [GenerateRequest.Take]
    let steps: Int
    let lmCfg: Double
    let ditCfg: Double
    let topK: Int
    let format: String

    static func parse(_ o: [String: Any]) throws -> MiniMaxGenerateRequest {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("generate needs a string id") }
        guard let w = o["weights"] as? [String: Any] else { throw bad("generate needs weights") }
        for (k, v) in w { guard let s = v as? String, s.hasPrefix("/") else { throw bad("weights.\(k) must be an absolute path") } }
        guard let gguf = w["gguf"] as? String else { throw ProtoError("weights", "weights needs {gguf} (the directory of the MiniMax GGUF files)") }
        let prompt = ((o["prompt"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let lyrics = (o["lyrics"] as? String) ?? ""
        if (o["prompt"] as? String ?? "").count > 1000 { throw bad("prompt is longer than 1000 characters") }
        if lyrics.count > 4096 { throw bad("lyrics are longer than 4096 characters") }
        if prompt.isEmpty { throw bad("MiniMax Music 3 needs a description") }
        for k in ["timeSignature", "language"] where !(o[k] == nil || o[k] is NSNull) { throw bad("\(k) does not apply to minimax3") }
        var instrumental = false
        if let v = o["instrumental"], !(v is NSNull) {
            guard isBool(v), let b = v as? Bool else { throw bad("instrumental must be a boolean") }
            instrumental = b
        }
        func int(_ k: String) throws -> Int? {
            guard let v = o[k], !(v is NSNull) else { return nil }
            guard let n = v as? NSNumber, n.doubleValue == n.doubleValue.rounded(), !isBool(v) else { throw bad("\(k) must be an integer") }
            return n.intValue
        }
        let bpm = try int("bpm")
        if let b = bpm, !(30 ... 300).contains(b) { throw bad("bpm must be 30...300") }
        let key = (o["key"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        var duration = MiniMax.defaultSeconds
        if let v = o["duration"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v) else { throw bad("duration must be a number") }
            duration = n.doubleValue
            if !(MiniMax.minSeconds ... MiniMax.maxSeconds).contains(duration) {
                throw bad("duration must be \(Int(MiniMax.minSeconds))...\(Int(MiniMax.maxSeconds)) seconds for minimax3")
            }
        }
        guard let rawTakes = o["takes"] as? [[String: Any]], (1 ... 8).contains(rawTakes.count) else { throw bad("takes must hold 1 to 8 entries") }
        var takes: [GenerateRequest.Take] = []
        for t in rawTakes {
            guard let n = t["seed"] as? NSNumber, !isBool(t["seed"] as Any), n.doubleValue >= 0, let out = t["out"] as? String, out.hasPrefix("/") else {
                throw bad("each take needs a uint64 seed and an absolute out path")
            }
            takes.append(GenerateRequest.Take(seed: n.uint64Value, out: out))
        }
        let format = (o["format"] as? String) ?? "wav"
        guard ["wav", "flac"].contains(format) else { throw bad("format must be wav or flac") }
        let p = (o["params"] as? [String: Any]) ?? [:]
        for k in p.keys where !knownParams.contains(k) { throw bad("unknown param \(k)") }
        func num(_ k: String, _ r: ClosedRange<Double>, default d: Double, integer: Bool = false) throws -> Double {
            guard let v = p[k], !(v is NSNull) else { return d }
            guard let n = v as? NSNumber, !isBool(v), r.contains(n.doubleValue) else { throw bad("params.\(k) must be a number in \(r.lowerBound)...\(r.upperBound)") }
            if integer && n.doubleValue != n.doubleValue.rounded() { throw bad("params.\(k) must be an integer") }
            return n.doubleValue
        }
        let caption = MiniMax.captionWithHints(prompt: prompt, bpm: bpm, key: key, instrumental: instrumental || lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        let noWords = instrumental || lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return MiniMaxGenerateRequest(
            id: id, weights: URL(fileURLWithPath: gguf, isDirectory: true), caption: caption, lyrics: noWords ? MiniMax.instrumentalLyrics : lyrics,
            duration: duration, takes: takes, steps: Int(try num("steps", 4 ... 60, default: 30, integer: true)),
            lmCfg: try num("lmCfg", 1 ... 4, default: 1.5), ditCfg: try num("ditCfg", 1 ... 4, default: 1.7),
            topK: Int(try num("topK", 1 ... 200, default: 50, integer: true)), format: format)
    }

    /// The request file `mm-synth --request` reads (0.3's job file). One seed for both stages: the planner (structure, melody)
    /// and the sound (noise) are replayed together.
    func job(seed: UInt64) -> [String: Any] {
        [
            "caption": caption, "lyrics": lyrics, "duration": duration, "steps": steps, "seed": seed, "lm_seed": seed,
            "lm_cfg": lmCfg, "dit_cfg": ditCfg, "lm_top_k": topK, "output_format": "wav24",
        ]
    }
}

/// What the child's log means for the protocol.
enum MiniMaxLine: Equatable {
    case plan(step: Int, steps: Int)
    /// `[DiT] Window i/n …` is printed when window `i` is finished (it carries the window's time).
    case window(done: Int, of: Int)
    case decode
    case other
}

enum MiniMaxProgress {
    private static let frame = try! NSRegularExpression(pattern: "^\\[AR\\] Frame (\\d+)/(\\d+)")
    private static let window = try! NSRegularExpression(pattern: "^\\[DiT\\] Window (\\d+)/(\\d+)")
    private static let decode = try! NSRegularExpression(pattern: "^\\[VAE\\] Graph")
    /// Lines that are understood but not progress: not worth keeping as the error message.
    private static let planned = try! NSRegularExpression(pattern: "^\\[AR\\] Song \\d+: (\\d+) frames")

    static func parse(_ line: String) -> MiniMaxLine {
        let r = NSRange(line.startIndex..., in: line)
        func ints(_ m: NSTextCheckingResult) -> (Int, Int)? {
            guard let a = Range(m.range(at: 1), in: line).flatMap({ Int(line[$0]) }), let b = Range(m.range(at: 2), in: line).flatMap({ Int(line[$0]) }) else { return nil }
            return (a, b)
        }
        if let m = frame.firstMatch(in: line, range: r), let (a, b) = ints(m) { return .plan(step: a, steps: b) }
        if let m = window.firstMatch(in: line, range: r), let (a, b) = ints(m) { return .window(done: a, of: b) }
        if decode.firstMatch(in: line, range: r) != nil { return .decode }
        return .other
    }

    static func isKnownNoise(_ line: String) -> Bool { planned.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) != nil }
}

/// One `mm-synth` run: its own process group (cancel = kill the group), output of both streams on one pipe, a watchdog that
/// takes the group down when the engine itself dies without cleaning up (SIGKILL), so the child never outlives the engine.
final class MiniMaxChild: @unchecked Sendable {
    enum Exit: Equatable { case exited(Int32), signaled(Int32), stopped }

    let pid: pid_t
    private let readFD: Int32
    private let done = DispatchSemaphore(value: 0)
    private(set) var peakFootprintBytes: UInt64 = 0

    /// The watchdog runs inside the group (so killing the group kills it too) and exits when the child does. `$PPID` is the
    /// engine's pid; `$1` the scratch directory it removes with the group when the engine died; `exec` makes the shell become `mm-synth`.
    private static let wrapper = """
    P=$PPID; S=$$; SCRATCH=$1; shift
    ( while kill -0 $P 2>/dev/null && kill -0 $S 2>/dev/null; do sleep 0.5; done
      kill -0 $P 2>/dev/null || { rm -rf "$SCRATCH"; kill -KILL 0; } ) >/dev/null 2>&1 </dev/null &
    exec "$@"
    """

    private init(pid: pid_t, readFD: Int32) { self.pid = pid; self.readFD = readFD }

    static func spawn(_ argv: [String], scratch: String, onLine: @escaping @Sendable (String) -> Void) throws -> MiniMaxChild {
        var fds: [Int32] = [0, 0]
        guard pipe(&fds) == 0 else { throw ProtoError("runtime", "cannot start mm-synth: pipe: errno \(errno)") }
        for fd in fds { _ = fcntl(fd, F_SETFD, FD_CLOEXEC) }
        var fa: posix_spawn_file_actions_t? = nil
        posix_spawn_file_actions_init(&fa)
        defer { posix_spawn_file_actions_destroy(&fa) }
        posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0)
        posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO)
        posix_spawn_file_actions_adddup2(&fa, fds[1], STDERR_FILENO)
        var attr: posix_spawnattr_t? = nil
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        // Own group (cancel kills the group), default dispositions (the engine ignores SIGTERM for its own handler; an ignored
        // signal would survive `exec`), no inherited descriptors but the three above (the host's pipes must not leak).
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_CLOEXEC_DEFAULT))
        posix_spawnattr_setpgroup(&attr, 0)
        var all = sigset_t(); sigfillset(&all)
        posix_spawnattr_setsigdefault(&attr, &all)
        var none = sigset_t(); sigemptyset(&none)
        posix_spawnattr_setsigmask(&attr, &none)

        let args = ["/bin/sh", "-c", wrapper, "mm-synth", scratch] + argv
        let cArgs = args.map { strdup($0) } + [nil]
        let cEnv = ProcessInfo.processInfo.environment.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer { cArgs.forEach { free($0) }; cEnv.forEach { free($0) } }
        var pid: pid_t = 0
        let rc = posix_spawn(&pid, "/bin/sh", &fa, &attr, cArgs, cEnv)
        Darwin.close(fds[1])
        guard rc == 0 else {
            Darwin.close(fds[0])
            throw ProtoError("runtime", "cannot start mm-synth: \(String(cString: strerror(rc)))")
        }
        let child = MiniMaxChild(pid: pid, readFD: fds[0])
        Thread.detachNewThread { child.read(onLine) }
        return child
    }

    private func read(_ onLine: @Sendable (String) -> Void) {
        var buffer = Data()
        let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536)
        defer { chunk.deallocate(); Darwin.close(readFD); done.signal() }
        func flush(upTo end: Int) {
            let text = String(decoding: buffer[buffer.startIndex ..< end], as: UTF8.self)
            if !text.isEmpty { onLine(text) }
        }
        while true {
            let n = Darwin.read(readFD, chunk, 65536)
            if n < 0 { if errno == EINTR { continue }; break }
            if n == 0 { break }
            buffer.append(chunk, count: n)
            while let i = buffer.firstIndex(where: { $0 == 0x0A || $0 == 0x0D }) {
                flush(upTo: i)
                buffer.removeSubrange(buffer.startIndex ... i)
            }
        }
        if !buffer.isEmpty { flush(upTo: buffer.endIndex) }
    }

    /// Waits for the child, polling `shouldStop` every 50 ms; on stop the whole group is terminated (SIGTERM, SIGKILL after 5 s).
    /// Whatever happens, no process of the group is left when this returns.
    func wait(shouldStop: () -> Bool) -> Exit {
        var status: Int32 = 0
        var stopped = false
        var lastSample = Date.distantPast
        while true {
            let r = waitpid(pid, &status, WNOHANG)
            if r == pid { break }
            if r < 0 && errno != EINTR { status = 0; break }
            if !stopped && shouldStop() {
                stopped = true
                killpg(pid, SIGTERM)
                let deadline = Date().addingTimeInterval(5)
                while waitpid(pid, &status, WNOHANG) == 0 {
                    if Date() > deadline { killpg(pid, SIGKILL); waitpid(pid, &status, 0); break }
                    usleep(20_000)
                }
                break
            }
            if Date().timeIntervalSince(lastSample) > 0.25 { lastSample = Date(); sample() }
            usleep(50_000)
        }
        killpg(pid, SIGKILL)  // the watchdog, a grandchild: nothing of the group outlives the request
        _ = done.wait(timeout: .now() + 3)
        if stopped { return .stopped }
        if status & 0x7f == 0 { return .exited((status >> 8) & 0xff) }
        return .signaled(status & 0x7f)
    }

    /// The child's lifetime peak `phys_footprint` (kernel counter, read while it runs).
    private func sample() {
        var info = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
        }
        if rc == 0 { peakFootprintBytes = max(peakFootprintBytes, info.ri_lifetime_max_phys_footprint) }
    }
}

/// Reads the WAV `mm-synth` wrote (24-bit PCM, 44.1 kHz stereo today) into interleaved floats, for the FLAC output.
enum WAVReader {
    struct Audio { var samples: [Float]; var channels: Int; var sampleRate: Int }

    static func header(_ d: Data) -> (format: Int, channels: Int, rate: Int, bits: Int, dataOffset: Int, dataBytes: Int)? {
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        guard d.count > 44, String(decoding: d[0 ..< 4], as: UTF8.self) == "RIFF", String(decoding: d[8 ..< 12], as: UTF8.self) == "WAVE" else { return nil }
        var o = 12
        var fmt: (Int, Int, Int, Int)?
        while o + 8 <= d.count {
            let id = String(decoding: d[o ..< o + 4], as: UTF8.self), size = u32(o + 4)
            if id == "fmt " { fmt = (u16(o + 8), u16(o + 10), u32(o + 12), u16(o + 22)) }
            if id == "data", let f = fmt { return (f.0, f.1, f.2, f.3, o + 8, min(size, d.count - o - 8)) }
            o += 8 + size + (size & 1)
        }
        return nil
    }

    static func read(_ url: URL) throws -> Audio {
        let d = try Data(contentsOf: url)
        guard let h = header(d) else { throw ProtoError("runtime", "mm-synth wrote a file that is not a WAV") }
        let bytes = h.bits / 8
        guard h.channels > 0, [16, 24, 32].contains(h.bits), h.format == 1 || (h.format == 3 && h.bits == 32) || h.format == 0xFFFE else {
            throw ProtoError("runtime", "mm-synth wrote a WAV this engine cannot read (format \(h.format), \(h.bits) bits)")
        }
        let frames = h.dataBytes / (bytes * h.channels)
        var out = [Float](repeating: 0, count: frames * h.channels)
        d.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: h.dataOffset)
            for i in 0 ..< out.count {
                let p = base.advanced(by: i * bytes)
                switch h.bits {
                case 16: out[i] = Float(p.loadUnaligned(as: Int16.self)) / 32768
                case 24:
                    let b = p.assumingMemoryBound(to: UInt8.self)
                    var v = Int32(b[0]) | Int32(b[1]) << 8 | Int32(b[2]) << 16
                    if v & 0x800000 != 0 { v -= 0x1000000 }
                    out[i] = Float(v) / 8_388_608
                default:
                    out[i] = h.format == 3 ? p.loadUnaligned(as: Float.self) : Float(p.loadUnaligned(as: Int32.self)) / 2_147_483_648
                }
            }
        }
        return Audio(samples: out, channels: h.channels, sampleRate: h.rate)
    }
}

extension Server {
    func runGenerateMiniMax(_ o: [String: Any]) async -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        var completed: [Int] = []
        var peakFootprint: UInt64 = 0
        do {
            let req = try MiniMaxGenerateRequest.parse(o)
            guard let synth = MiniMax.synth else {
                throw ProtoError("runtime", "The MiniMax Music 3 runtime (mm-synth) was not found: the app carries it in Contents/Helpers; from a checkout run `make mm` and set QMC_MM_SYNTH")
            }
            try MiniMax.validateWeights(req.weights)
            let t0 = Date()
            pipeline.unload()  // one family resident at a time: nothing of another family stays while mm-synth uses the GPU
            for (i, take) in req.takes.enumerated() {
                if shouldStop { throw QMCError.cancelled }
                let tt = Date()
                let seconds = try await renderMiniMaxTake(req, synth: synth, index: i, take: take, id: id, peak: &peakFootprint)
                completed.append(i)
                Out.emit([
                    "event": "take", "id": id, "take": i, "seed": take.seed, "out": take.out, "seconds": Date().timeIntervalSince(tt),
                    "duration": seconds, "sampleRate": MiniMax.sampleRate,
                ])
            }
            return ["event": "done", "id": id, "seconds": Date().timeIntervalSince(t0), "peakFootprintGB": Double(peakFootprint) / 1e9]
        } catch {
            removePart()
            return terminal(error, id: id, completed: completed)
        }
    }

    /// One take: `mm-synth` in a scratch directory, its WAV moved (or encoded to FLAC) to `<out>.part`, then renamed. Returns the
    /// seconds of audio written.
    private func renderMiniMaxTake(_ req: MiniMaxGenerateRequest, synth: URL, index i: Int, take: GenerateRequest.Take, id: String,
                                   peak: inout UInt64) async throws -> Double {
        let fm = FileManager.default
        // `$TMPDIR` first: Foundation's `temporaryDirectory` ignores it on macOS (it asks the system for the per-user directory).
        let tmpRoot = ProcessInfo.processInfo.environment["TMPDIR"].flatMap { $0.hasPrefix("/") ? URL(fileURLWithPath: $0, isDirectory: true) : nil } ?? fm.temporaryDirectory
        let scratch = tmpRoot.appendingPathComponent("qmc-minimax-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: scratch, withIntermediateDirectories: true)
        setScratch(scratch.path)
        defer { try? fm.removeItem(at: scratch); setScratch(nil) }
        let job = scratch.appendingPathComponent("request.json")
        try JSONSerialization.data(withJSONObject: req.job(seed: take.seed)).write(to: job)
        let wav = scratch.appendingPathComponent("song.wav")

        @Sendable func stage(_ s: String) { Out.emit(["event": "stage", "id": id, "stage": s, "take": i]) }
        @Sendable func progress(_ s: String, _ step: Int, _ steps: Int) { Out.emit(["event": "progress", "id": id, "stage": s, "step": step, "steps": steps, "take": i]) }
        // Lines come from the reader thread, in order; the state is touched by that thread only until the child is reaped.
        let state = MiniMaxRunState()
        stage("plan")
        let child = try MiniMaxChild.spawn(["\(synth.path)", "--models", req.weights.path, "--request", job.path, "--out", wav.path], scratch: scratch.path) { line in
            switch MiniMaxProgress.parse(line) {
            case .plan(let step, let steps):
                progress("plan", step, steps)
            case .window(let done, let n):
                if !state.diffusing { state.diffusing = true; stage("diffuse") }
                state.windows = n
                progress("diffuse", done, n)
            case .decode:
                if !state.decoding { state.decoding = true; stage("decode") }
                progress("decode", state.chunks, max(state.windows, 1))
                state.chunks += 1
            case .other:
                if !MiniMaxProgress.isKnownNoise(line), !line.trimmingCharacters(in: .whitespaces).isEmpty {
                    state.noise.append(line.trimmingCharacters(in: .whitespaces))
                    if state.noise.count > 25 { state.noise.removeFirst() }
                    Out.log("mm-synth: \(line)")
                }
            }
        }
        setChild(child.pid)
        let exit = child.wait(shouldStop: { self.shouldStop })
        setChild(nil)
        peak = max(peak, child.peakFootprintBytes)
        switch exit {
        case .stopped: throw QMCError.cancelled
        case .signaled(let sig): throw ProtoError("runtime", "mm-synth was terminated by signal \(sig)" + state.tail)
        case .exited(let code) where code != 0: throw ProtoError("runtime", "mm-synth failed (exit \(code))" + state.tail)
        case .exited: break
        }
        guard fm.fileExists(atPath: wav.path) else { throw ProtoError("runtime", "MiniMax Music 3 finished without writing audio" + state.tail) }

        let out = take.out
        let part = out + ".part"
        setPart(part)
        defer { setPart(nil) }
        try fm.createDirectory(atPath: (out as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try? fm.removeItem(atPath: part)
        let length: Double
        if req.format == "flac" {
            let a = try WAVReader.read(wav)
            try AudioFile.writeFLAC(url: URL(fileURLWithPath: part), interleaved: a.samples, channels: a.channels, sampleRate: a.sampleRate)
            length = Double(a.samples.count / max(a.channels, 1)) / Double(a.sampleRate)
        } else {
            let data = try Data(contentsOf: wav, options: .alwaysMapped)
            guard let h = WAVReader.header(data), h.channels > 0, h.rate > 0 else { throw ProtoError("runtime", "mm-synth wrote a file that is not a WAV") }
            length = Double(h.dataBytes / (h.channels * h.bits / 8)) / Double(h.rate)
            try fm.moveItem(atPath: wav.path, toPath: part)
        }
        if shouldStop { throw QMCError.cancelled }
        if fm.fileExists(atPath: out) { try fm.removeItem(atPath: out) }
        try fm.moveItem(atPath: part, toPath: out)
        return length
    }
}

/// What the log reader keeps for one take.
final class MiniMaxRunState: @unchecked Sendable {
    var diffusing = false
    var decoding = false
    var windows = 0
    var chunks = 0
    var noise: [String] = []

    /// The last lines the child said that were not progress: what failed comes last (a crash report, a missing file).
    var tail: String { noise.isEmpty ? "" : ": " + noise.suffix(4).joined(separator: " | ") }
}

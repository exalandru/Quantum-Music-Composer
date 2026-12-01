import Darwin
import Foundation

// Test-only stand-in for `qmc-engine --serve` (PROTOCOL draft v1). Writes small sine WAVs, emits the protocol events,
// supports cancel / unload / quit, and can be told to crash. Environment:
//   STUB_STEPS            progress steps per take (default 4)
//   STUB_STEP_MS          sleep per step (default 20)
//   STUB_SECONDS          audio length of a take in seconds (default 0.5)
//   STUB_CRASH_AT_TAKE    SIGKILL itself while making this take index (0-based) ...
//   STUB_CRASH_MARKER     ... but only when this file does not exist yet (it is created first): "crash once"
//   STUB_NO_PLANNER       do not emit `planned`
//   STUB_LOG              append every received command line to this file
//   STUB_IGNORE_QUIT      "quit": ignore `quit` and stdin EOF (the host must send SIGTERM);
//                         "all": also ignore SIGTERM (the host must escalate to SIGKILL)
//   STUB_EXIT_BEFORE_READY  exit(42) before printing `ready`

signal(SIGPIPE, SIG_IGN)
let env = ProcessInfo.processInfo.environment
func envInt(_ k: String, _ d: Int) -> Int { env[k].flatMap(Int.init) ?? d }
let steps = envInt("STUB_STEPS", 4)
let stepMs = envInt("STUB_STEP_MS", 20)
let seconds = env["STUB_SECONDS"].flatMap(Double.init) ?? 0.5
let crashAt = env["STUB_CRASH_AT_TAKE"].flatMap(Int.init)
let ignoreQuit = env["STUB_IGNORE_QUIT"] != nil

if env["STUB_EXIT_BEFORE_READY"] != nil { exit(42) }
if env["STUB_IGNORE_QUIT"] == "all" { signal(SIGTERM, SIG_IGN) }

let outLock = NSLock()
func emit(_ o: [String: Any]) {
    outLock.lock(); defer { outLock.unlock() }
    guard let d = try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]) else { return }
    var line = d
    line.append(0x0A)
    line.withUnsafeBytes { _ = fwrite($0.baseAddress, 1, line.count, stdout) }
    fflush(stdout)
}

let stateLock = NSLock()
var cancelRequested = false
var quitRequested = false
var busy = false
var warm = false

func sineWAV(seed: UInt64, seconds: Double) -> Data {
    let rate = 8000
    let n = max(1, Int(seconds * Double(rate)))
    let freq = 220.0 + Double(seed % 440)
    var pcm = Data()
    pcm.reserveCapacity(n * 2)
    for i in 0..<n {
        // A slow swell so peaks differ along the file.
        let amp = 0.2 + 0.7 * Double(i) / Double(n)
        let v = Int16(amp * 30000 * sin(2 * .pi * freq * Double(i) / Double(rate)))
        pcm.append(UInt8(truncatingIfNeeded: v)); pcm.append(UInt8(truncatingIfNeeded: v >> 8))
    }
    func le32(_ x: UInt32) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 4) }
    func le16(_ x: UInt16) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 2) }
    var h = Data("RIFF".utf8)
    h += le32(UInt32(36 + pcm.count)); h += Data("WAVEfmt ".utf8); h += le32(16); h += le16(1); h += le16(1)
    h += le32(UInt32(rate)); h += le32(UInt32(rate * 2)); h += le16(2); h += le16(16)
    h += Data("data".utf8); h += le32(UInt32(pcm.count))
    return h + pcm
}

func shouldStop() -> Bool { stateLock.lock(); defer { stateLock.unlock() }; return cancelRequested || quitRequested }

func generate(_ cmd: [String: Any]) {
    let id = cmd["id"] as? String ?? ""
    let takes = (cmd["takes"] as? [[String: Any]]) ?? []
    var completed: [Int] = []
    let started = Date()
    var currentPart: String?

    func finishCancelled() {
        if let p = currentPart { try? FileManager.default.removeItem(atPath: p) }
        emit(["event": "cancelled", "id": id, "completed": completed])
        stateLock.lock(); busy = false; cancelRequested = false; let q = quitRequested; stateLock.unlock()
        if q { exit(0) }
    }

    if !warm {
        for c in ["text_encoder", "dit", "vae"] {
            emit(["event": "loading", "id": id, "component": c])
            emit(["event": "loaded", "id": id, "component": c, "seconds": 0.01])
        }
        warm = true
    }
    if env["STUB_NO_PLANNER"] == nil {
        emit(["event": "stage", "id": id, "stage": "plan"])
        emit(["event": "planned", "id": id, "meta": [
            "bpm": 96, "key": "D minor", "timeSignature": 4, "duration": seconds, "language": "en",
            "caption": "stub caption for \((cmd["prompt"] as? String) ?? "")", "lyrics": "[Verse]\nla la la",
        ] as [String: Any]])
    }
    if shouldStop() { finishCancelled(); return }

    for (i, t) in takes.enumerated() {
        let seed = (t["seed"] as? NSNumber)?.uint64Value ?? 0
        let out = t["out"] as? String ?? ""
        let part = out + ".part"
        currentPart = part
        emit(["event": "stage", "id": id, "stage": "diffuse", "take": i])
        let takeStart = Date()
        for s in 1...steps {
            usleep(UInt32(stepMs * 1000))
            if let c = crashAt, c == i, s == steps / 2 + 1 {
                if let marker = env["STUB_CRASH_MARKER"] {
                    if !FileManager.default.fileExists(atPath: marker) {
                        FileManager.default.createFile(atPath: marker, contents: Data())
                        // A half-written file, as a real crash would leave.
                        FileManager.default.createFile(atPath: part, contents: Data([1, 2, 3]))
                        kill(getpid(), SIGKILL)
                    }
                } else {
                    FileManager.default.createFile(atPath: part, contents: Data([1, 2, 3]))
                    kill(getpid(), SIGKILL)
                }
            }
            emit(["event": "progress", "id": id, "take": i, "stage": "diffuse", "step": s, "steps": steps])
            if shouldStop() { finishCancelled(); return }
        }
        emit(["event": "stage", "id": id, "stage": "decode", "take": i])
        let dur = (cmd["duration"] as? NSNumber)?.doubleValue ?? seconds
        let wav = sineWAV(seed: seed, seconds: min(dur, 2))
        do {
            try FileManager.default.createDirectory(atPath: (out as NSString).deletingLastPathComponent,
                                                    withIntermediateDirectories: true)
            try wav.write(to: URL(fileURLWithPath: part))
            if FileManager.default.fileExists(atPath: out) { try FileManager.default.removeItem(atPath: out) }
            try FileManager.default.moveItem(atPath: part, toPath: out)
        } catch {
            emit(["event": "error", "id": id, "code": "runtime", "message": "cannot write \(out): \(error)",
                  "completed": completed])
            stateLock.lock(); busy = false; stateLock.unlock()
            return
        }
        currentPart = nil
        completed.append(i)
        emit(["event": "take", "id": id, "take": i, "seed": seed, "out": out,
              "seconds": Date().timeIntervalSince(takeStart), "duration": min(dur, 2), "sampleRate": 8000])
    }
    emit(["event": "done", "id": id, "seconds": Date().timeIntervalSince(started), "peakMemoryGB": 0.1, "peakFootprintGB": 1.5])
    stateLock.lock(); busy = false; let q = quitRequested; stateLock.unlock()
    if q { exit(0) }
}

/// `convert`: writes `<out>.partial/{weights.safetensors,qmc-model.json}` then renames it, like the real engine (no weights read).
func convert(_ cmd: [String: Any]) {
    let id = cmd["id"] as? String ?? ""
    let out = cmd["out"] as? String ?? ""
    let part = cmd["part"] as? String ?? "dit"
    let bits = (cmd["bits"] as? NSNumber)?.intValue ?? 8
    let variant = cmd["variant"] as? String ?? "turbo"
    let sa3 = (cmd["family"] as? String) == "stableaudio3"
    if sa3 && (((cmd["weights"] as? [String: Any])?["snapshot"] as? String) ?? "").isEmpty {
        emit(["event": "error", "id": id, "code": "invalid", "message": "convert stableaudio3 needs weights.snapshot", "completed": []]); stateLock.lock(); busy = false; stateLock.unlock(); return
    }
    let fm = FileManager.default
    let partial = out + ".partial"
    func idle() { stateLock.lock(); busy = false; cancelRequested = false; let q = quitRequested; stateLock.unlock(); if q { exit(0) } }
    if fm.fileExists(atPath: out) {
        emit(["event": "error", "id": id, "code": "invalid", "message": "out exists: \(out)", "completed": []]); idle(); return
    }
    let total = envInt("STUB_CONVERT_TENSORS", 6)
    let started = Date()
    try? fm.createDirectory(atPath: partial, withIntermediateDirectories: true)
    var written: Int64 = 0
    for t in 1...total {
        usleep(UInt32(stepMs * 1000))
        if shouldStop() {
            try? fm.removeItem(atPath: partial)
            emit(["event": "cancelled", "id": id, "completed": []]); idle(); return
        }
        written += 1000
        emit(["event": "convert_progress", "id": id, "component": part == "shared" ? (sa3 ? "text_encoder" : "planner") : "dit", "tensor": t,
              "tensors": total, "bytesWritten": written])
    }
    let bytes = 1000 * total
    fm.createFile(atPath: partial + "/weights.safetensors", contents: Data(count: bytes))
    var m: [String: Any] = ["format": 1, "family": sa3 ? "stableaudio3" : "acestep", "part": part, "bits": bits, "group": 64,
                            "files": [["name": "weights.safetensors", "bytes": bytes]], "sourceRevision": cmd["revision"] ?? [:]]
    if part == "dit" && !sa3 { m["variant"] = variant }
    try? JSONSerialization.data(withJSONObject: m).write(to: URL(fileURLWithPath: partial + "/qmc-model.json"))
    try? fm.moveItem(atPath: partial, toPath: out)
    emit(["event": "converted", "id": id, "out": out, "bytes": bytes, "seconds": Date().timeIntervalSince(started),
          "peakMemoryGB": 0.1, "peakFootprintGB": 0.2])
    idle()
}

/// `enhance`: answers `done` with the description rewritten as "<prompt> [enhanced for <target>]". The prompt steers it: containing
/// "FAILURE" the answer is a refusal, "UNCHANGED" the description is left as it was, "SLOW" it takes 1.5 s (progress events, cancellable),
/// "NOWEIGHTS" a `weights` error. `STUB_ENHANCE_LOG` appends one line per request (id, target, hasLyrics, instrumental).
func enhance(_ cmd: [String: Any]) {
    let id = cmd["id"] as? String ?? ""
    let prompt = cmd["prompt"] as? String ?? ""
    let target = cmd["target"] as? String ?? ""
    func idle() { stateLock.lock(); busy = false; cancelRequested = false; let q = quitRequested; stateLock.unlock(); if q { exit(0) } }
    if let log = env["STUB_ENHANCE_LOG"] {
        let line = "\(id) \(target) hasLyrics=\(cmd["hasLyrics"] ?? "-") instrumental=\(cmd["instrumental"] ?? "-") prompt=\(prompt)\n"
        if let h = FileHandle(forWritingAtPath: log) ?? { FileManager.default.createFile(atPath: log, contents: nil); return FileHandle(forWritingAtPath: log) }() {
            h.seekToEndOfFile(); h.write(Data(line.utf8)); try? h.close()
        }
    }
    if prompt.contains("NOWEIGHTS") {
        emit(["event": "error", "id": id, "code": "weights", "message": "rewriter weights incomplete: model.safetensors is missing", "completed": []]); idle(); return
    }
    emit(["event": "loading", "id": id, "component": "rewriter"])
    emit(["event": "loaded", "id": id, "component": "rewriter", "seconds": 0.01])
    emit(["event": "stage", "id": id, "stage": "rewrite"])
    let slow = prompt.contains("SLOW")
    for n in 1...(slow ? 30 : 2) {
        usleep(UInt32((slow ? 50 : 5) * 1000))
        emit(["event": "progress", "id": id, "stage": "rewrite", "step": n * 8, "steps": 450, "attempt": 1])
        if shouldStop() {
            emit(["event": "cancelled", "id": id, "completed": []]); idle(); return
        }
    }
    if prompt.contains("FAILURE") {
        emit(["event": "error", "id": id, "code": "runtime", "message": "The enhancer could not write a valid description this time: it uses markdown (bold, bullets, numbering, headers or backticks).", "completed": []]); idle(); return
    }
    if prompt.contains("UNCHANGED") {
        emit(["event": "done", "id": id, "seconds": 0.1, "prompt": prompt.trimmingCharacters(in: .whitespacesAndNewlines), "changed": false,
              "note": "The description is already as full as the limit allows.", "attempts": 0]); idle(); return
    }
    emit(["event": "done", "id": id, "seconds": 0.1, "prompt": "\(prompt) [enhanced for \(target)]", "changed": true, "note": "", "attempts": 1,
          "peakMemoryGB": 0.1, "peakFootprintGB": 1.0])
    idle()
}

emit(["event": "ready", "protocol": 1, "pid": Int(getpid()),
      "families": ["acestep", "stableaudio3", "heartmula", "minimax3"]])

while let line = readLine(strippingNewline: true) {
    if let log = env["STUB_LOG"] {
        if let h = FileHandle(forWritingAtPath: log) ?? { FileManager.default.createFile(atPath: log, contents: nil); return FileHandle(forWritingAtPath: log) }() {
            h.seekToEndOfFile(); h.write(Data((line + "\n").utf8)); try? h.close()
        }
    }
    guard let d = line.data(using: .utf8), let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any],
          let cmd = o["cmd"] as? String else { continue }
    switch cmd {
    case "generate":
        stateLock.lock()
        if busy { stateLock.unlock(); emit(["event": "error", "id": o["id"] ?? "", "code": "busy", "message": "busy", "completed": []]); continue }
        busy = true; cancelRequested = false
        stateLock.unlock()
        Thread.detachNewThread { generate(o) }
    case "convert":
        stateLock.lock()
        if busy { stateLock.unlock(); emit(["event": "error", "id": o["id"] ?? "", "code": "busy", "message": "busy", "completed": []]); continue }
        busy = true; cancelRequested = false
        stateLock.unlock()
        Thread.detachNewThread { convert(o) }
    case "enhance":
        stateLock.lock()
        if busy { stateLock.unlock(); emit(["event": "error", "id": o["id"] ?? "", "code": "busy", "message": "busy", "completed": []]); continue }
        busy = true; cancelRequested = false
        stateLock.unlock()
        Thread.detachNewThread { enhance(o) }
    case "cancel":
        stateLock.lock(); if busy { cancelRequested = true }; stateLock.unlock()
    case "unload":
        stateLock.lock(); let b = busy; stateLock.unlock()
        if b { emit(["event": "error", "code": "busy", "message": "busy", "completed": []]) }
        else { warm = false; emit(["event": "unloaded"]) }
    case "quit":
        if ignoreQuit { continue }
        stateLock.lock(); quitRequested = true; let b = busy; stateLock.unlock()
        if !b { exit(0) }
    default: break
    }
}
// stdin EOF = quit
if !ignoreQuit {
    stateLock.lock(); quitRequested = true; let b = busy; stateLock.unlock()
    if !b { exit(0) }
    while true { sleep(1) }
}
while true { sleep(1) }

import AppKit
import Foundation
import QMCCore
import QMCUI
import SwiftUI

/// Dev-only verification tool (never shipped, no flag in the app).
///   QMCVerify shots <out-dir> [--reuse]   renders every state off-screen to PNG, asserts behaviours, dumps control frames
///   QMCVerify smoke-prepare               seeds QMC_DATA_ROOT with a generated library and persists a 2-take request in the queue
///   QMCVerify counts                      prints the library counts of QMC_DATA_ROOT
/// `QMC_DATA_ROOT` is required: this tool never touches the real library. Engine: the sibling `StubQMCEngine`.

final class VerifyWindow: NSWindow {
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }
}

func fail(_ s: String) -> Never { fputs("QMCVerify: \(s)\n", stderr); exit(2) }

func dataRoot() -> URL {
    guard let r = ProcessInfo.processInfo.environment["QMC_DATA_ROOT"], !r.isEmpty else { fail("QMC_DATA_ROOT is required") }
    if r.contains("Application Support/com.exalandru.qmc") { fail("refusing to use the real library") }
    return URL(fileURLWithPath: r, isDirectory: true)
}

/// A converted directory as `convert` leaves it (a manifest listing one small file): the install state the sheets read.
func fakeConverted(_ models: URL, part: String, variant: String?, bits: Int, family: Family = .acestep) {
    let dir = part == "shared" || part == "codec" ? ModelLayout.sharedDir(models, bits: bits, family: family) : ModelLayout.ditDir(models, variant: variant ?? "turbo", bits: bits)
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    try? Data(count: 16).write(to: dir.appendingPathComponent("weights.safetensors"))
    var m: [String: Any] = ["format": 1, "family": ModelLayout.manifestFamily(family), "part": part, "bits": family == .heartmula && part == "codec" ? 0 : bits, "group": 64,
                            "files": [["name": "weights.safetensors", "bytes": 16]]]
    if let variant, family == .acestep { m["variant"] = variant }
    try? JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
}

/// A scratch library that needs no outside data: two projects, finished requests of every family with a tone as audio, favourites and
/// lyrics. Written through `Store`, the way the queue leaves a finished request.
func seedLibrary(store: Store, paths: Paths) throws {
    func wav(_ url: URL, seconds: Double, hz: Double) throws {
        let rate = 8000
        var pcm = Data()
        for i in 0..<Int(seconds * Double(rate)) {
            let v = Int16(10000 * sin(2 * .pi * hz * Double(i) / Double(rate)))
            pcm.append(UInt8(truncatingIfNeeded: v)); pcm.append(UInt8(truncatingIfNeeded: v >> 8))
        }
        func le32(_ x: UInt32) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 4) }
        func le16(_ x: UInt16) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 2) }
        var h = Data("RIFF".utf8)
        h += le32(UInt32(36 + pcm.count)); h += Data("WAVEfmt ".utf8); h += le32(16); h += le16(1); h += le16(1)
        h += le32(UInt32(rate)); h += le32(UInt32(rate * 2)); h += le16(2); h += le16(16)
        h += Data("data".utf8); h += le32(UInt32(pcm.count)); h += pcm
        try h.write(to: url)
    }
    let synth = try store.createProject(title: "Synthwave")
    let calm = try store.createProject(title: "Ambient")
    let rows: [(Project, Family, String, String, String, Bool)] = [
        (synth, .acestep, "sft", "Melancholic synthwave ballad: warm Juno pads, gated-reverb snare, slow analog bassline, airy female vocal",
         "[Verse]\nNeon on the water, engines in the rain\n\n[Chorus]\nDrive me to the morning, drive me out of time", false),
        (synth, .acestep, "turbo", "Driving synthwave instrumental, pulsing bass, bright arpeggios", "", true),
        (synth, .minimax3, "music-3", "Cinematic synthwave with a rising lead and a long outro", "", true),
        (calm, .stableaudio3, "medium", "Slow ambient pads, distant bells, tape hiss, no drums", "", true),
        (calm, .heartmula, "happy-new-year", "soft piano, warm, nostalgic, slow", "[Verse]\nLights go down along the shore", false),
    ]
    var seed: UInt64 = 9000
    for (n, row) in rows.enumerated() {
        let (project, family, variant, prompt, lyrics, instrumental) = row
        var r = ComposeRequest(projectID: project.id, family: family, variant: variant, prompt: prompt, lyrics: lyrics,
                               instrumental: instrumental, bpm: 92, key: "D minor", duration: 2, params: [:],
                               createdAt: 1_700_000_000 + Double(n) * 600, status: .done)
        r.id = "seed-req-\(n)"
        var takes: [Take] = []
        for i in 0..<2 {
            seed += 1
            let id = "seed-take-\(n)-\(i)"
            try wav(paths.audioURL(fileName: "\(id).wav"), seconds: 2, hz: 220 + 55 * Double(n + i))
            takes.append(Take(id: id, requestID: r.id, index: i, seed: seed, status: .done, audioFile: "\(id).wav", duration: 2,
                              sampleRate: 8000, meta: ["bpm": .int(92), "key": .string("D minor")], favourite: n == 0 && i == 0,
                              createdAt: r.createdAt))
        }
        try store.insert(request: r, takes: takes)
    }
}

/// A rewriter directory as the installer leaves it (one small file and the manifest): the Settings row's "installed" state.
func writeFakeRewriter(models: URL) {
    let dir = ModelLayout.rewriterDir(models)
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    try? Data(count: 16).write(to: dir.appendingPathComponent("model.safetensors"))
    let m: [String: Any] = ["format": 1, "family": "rewriter", "part": "model", "bits": 4, "files": [["name": "model.safetensors", "bytes": 16]]]
    try? JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
}

func stubURL() -> URL {
    let u = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
        .appendingPathComponent("StubQMCEngine")
    guard FileManager.default.isExecutableFile(atPath: u.path) else { fail("StubQMCEngine not found next to the tool: \(u.path)") }
    return u
}

@main
@MainActor
enum VerifyMain {
    static var delegate: VerifyDelegate?
    static func main() {
        let args = CommandLine.arguments
        guard args.count >= 2 else { fail("usage: QMCVerify shots <out-dir> [--reuse] | smoke-prepare | counts") }
        switch args[1] {
        case "counts":
            let store = try! Store(paths: Paths(root: dataRoot()))
            let c = try! store.counts()
            let audio = (try? FileManager.default.contentsOfDirectory(atPath: store.paths.audioDir.path))?.filter { !$0.hasPrefix(".") }.count ?? 0
            print("library \(dataRoot().path): projects=\(c.projects) requests=\(c.requests) takes=\(c.takes) audio_files=\(audio)")
            exit(0)
        case "smoke-prepare":
            smokePrepare()
        case "shots":
            guard args.count >= 3 else { fail("usage: QMCVerify shots <out-dir> [--reuse]") }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            let d = VerifyDelegate(out: URL(fileURLWithPath: args[2], isDirectory: true), reuse: args.contains("--reuse"))
            delegate = d
            app.delegate = d
            app.run()
        case "install-real":
            installReal()
        case "real-prepare":
            realPrepare()
        case "sa3-real":
            sa3Real()
        case "heart-real":
            heartReal()
        case "minimax-real":
            minimaxReal()
        case "minimax-cancel":
            minimaxCancel()
        case "capture-heart-real":
            guard args.count >= 3 else { fail("usage: QMCVerify capture-heart-real <out-dir>") }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            let d = VerifyDelegate(out: URL(fileURLWithPath: args[2], isDirectory: true), reuse: true)
            d.capture = "capture-heart-real"
            delegate = d
            app.delegate = d
            app.run()
        case "keychain-clear":
            KeychainTokenStore(service: p6bService).clear()
            print("test Keychain item \(p6bService): \(KeychainTokenStore(service: p6bService).read() == nil ? "deleted" : "STILL THERE")")
            exit(0)
        case "capture-sa3-real":
            guard args.count >= 3 else { fail("usage: QMCVerify capture-sa3-real <out-dir>") }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            let d = VerifyDelegate(out: URL(fileURLWithPath: args[2], isDirectory: true), reuse: true)
            d.capture = "capture-sa3-real"
            delegate = d
            app.delegate = d
            app.run()
        case "capture-enhance-real":
            guard args.count >= 3 else { fail("usage: QMC_P9_ENGINE=… QMC_P9_MODELS=… QMC_P9_HF=… QMCVerify capture-enhance-real <out-dir>") }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            let d = VerifyDelegate(out: URL(fileURLWithPath: args[2], isDirectory: true), reuse: true)
            d.capture = "capture-enhance-real"
            delegate = d
            app.delegate = d
            app.run()
        case "capture-install-c", "capture-feed", "readme-shots":
            guard args.count >= 3 else { fail("usage: QMCVerify \(args[1]) <out-dir>") }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            let d = VerifyDelegate(out: URL(fileURLWithPath: args[2], isDirectory: true), reuse: true)
            d.capture = args[1]
            delegate = d
            app.delegate = d
            app.run()
        default: fail("unknown mode \(args[1])")
        }
    }

    /// `QMCVerify install-real <qmc-engine>`: the real installer on the real engine. Models folder `QMC_P5_MODELS`, local source
    /// `QMC_P5_HF` (a hub cache; its files are used in place), scratch library `QMC_DATA_ROOT` (its settings.json gets both).
    /// Installs ACE-Step Turbo at 8 bits, then proves the HTTP path with one small real download of each pinned repository.
    static func installReal() {
        let env = ProcessInfo.processInfo.environment
        guard CommandLine.arguments.count >= 3 else { fail("usage: QMCVerify install-real <qmc-engine>") }
        let engine = URL(fileURLWithPath: CommandLine.arguments[2])
        guard let m = env["QMC_P5_MODELS"], let hf = env["QMC_P5_HF"] else { fail("QMC_P5_MODELS and QMC_P5_HF are required") }
        let models = URL(fileURLWithPath: m, isDirectory: true)
        let paths = Paths(root: dataRoot())
        try? paths.ensureDirectories()
        var settings = QMCCore.Settings.load(from: paths.settingsURL)
        settings.modelsFolder = models.path
        settings.localHFCache = hf
        try! settings.save(to: paths.settingsURL)
        let host = EngineHost(config: .init(executable: engine, environment: ["QMC_MLX_METALLIB": engine.deletingLastPathComponent().appendingPathComponent("mlx.metallib").path],
                                            logURL: paths.engineLogURL))
        let inst = ModelInstaller(config: .init(models: models, localHFCache: URL(fileURLWithPath: hf, isDirectory: true)), converter: host)
        let plan = inst.plan(variant: "turbo", bits: 8)
        print("plan: fetch=\(plan.fetchBytes) B, local files=\(plan.localFiles), converted~\(plan.convertedBytes) B, shared=\(plan.needShared) dit=\(plan.needDit)")
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        let started = Date()
        Task.detached {
            let lastPrint = LockedBox(Date.distantPast)
            do {
                try await inst.install(variant: "turbo", bits: 8) { p in
                    if Date().timeIntervalSince(lastPrint.get) > 5 || p.phase == .done {
                        lastPrint.set(Date())
                        print("  [\(Int(Date().timeIntervalSince(started))) s] \(p.phase.rawValue) download \(p.downloadedBytes)/\(p.downloadTotal) convert \(p.component) \(p.tensor)/\(p.tensors) freed \(p.freedBytes)")
                    }
                }
            } catch { failure = error }
            sem.signal()
        }
        sem.wait()
        if let failure { fail("install failed: \(failure)") }
        print("install: done in \(Int(Date().timeIntervalSince(started))) s")
        print("install: bytesDownloaded=\(inst.bytesDownloaded) bytesFromLocal=\(inst.bytesFromLocal)")
        precondition(inst.bytesDownloaded == 0, "the big files must not be downloaded")
        let state = InstalledModels.scan(models: models)
        print("install: usable bits turbo = \(state.usableBits(variant: "turbo")), components = \(state.componentIDs.sorted())")
        // Real HTTP path: one small file of each pinned repository (config / tokenizer), through the redirect from the old ids.
        let probe = ModelInstaller(config: .init(models: models), converter: host)
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-p5-http-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let files: [(SourceRepo, String)] = [(ModelSources.aceStepRoot, "vae/config.json"), (ModelSources.aceStepPlanner, "config.json"),
                                             (ModelSources.aceStepTurbo, "config.json"), (ModelSources.aceStepSFT, "config.json")]
        for (r, path) in files {
            guard let f = r.files.first(where: { $0.path == path }) else { fail("catalogue lacks \(path)") }
            let dest = tmp.appendingPathComponent(r.hubDirectoryName).appendingPathComponent(path)
            let sem2 = DispatchSemaphore(value: 0)
            nonisolated(unsafe) var err: Error?
            Task.detached { do { try await probe.fetchFile(repo: r, file: f, to: dest) } catch { err = error }; sem2.signal() }
            sem2.wait()
            if let err { fail("download of \(r.id)/\(path) failed: \(err)") }
            let got = (try? Data(contentsOf: dest)) ?? Data()
            let local = (try? Data(contentsOf: URL(fileURLWithPath: hf).appendingPathComponent("hub/\(r.hubDirectoryName)/snapshots/\(r.revision)/\(path)"))) ?? Data()
            print("http: \(r.id)@\(r.revision.prefix(8)) \(path): \(got.count) bytes, identical to the hub-cache copy: \(got == local)")
            precondition(got.count == Int(f.bytes) && got == local)
        }
        // Resume over the real redirect: keep the first 1000 bytes of a 1.6 MB file, let the installer finish it with Range.
        let big = ModelSources.aceStepRoot.files.first { $0.path == "Qwen3-Embedding-0.6B/merges.txt" }!
        let rdest = tmp.appendingPathComponent("resume/merges.txt")
        let localBig = try! Data(contentsOf: URL(fileURLWithPath: hf).appendingPathComponent("hub/\(ModelSources.aceStepRoot.hubDirectoryName)/snapshots/\(ModelSources.aceStepRoot.revision)/\(big.path)"))
        try? FileManager.default.createDirectory(at: rdest.deletingLastPathComponent(), withIntermediateDirectories: true)
        try! localBig.prefix(1000).write(to: URL(fileURLWithPath: rdest.path + ".incomplete"))
        let before = probe.bytesDownloaded
        let sem3 = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var err3: Error?
        Task.detached { do { try await probe.fetchFile(repo: ModelSources.aceStepRoot, file: big, to: rdest) } catch { err3 = error }; sem3.signal() }
        sem3.wait()
        if let err3 { fail("resume failed: \(err3)") }
        let wire = probe.bytesDownloaded - before
        print("http resume: \(big.path) finished from byte 1000: wire bytes \(wire) (expected \(big.bytes - 1000)), identical: \((try? Data(contentsOf: rdest)) == localBig)")
        precondition(wire == big.bytes - 1000 && (try? Data(contentsOf: rdest)) == localBig)
        print("http total bytes over the network: \(probe.bytesDownloaded)")
        exit(0)
    }

    /// The test-only Keychain item of the end-to-end run (the product's item is `com.exalandru.qmc.hf`).
    static let p6bService = "com.exalandru.qmc.hf.test-p6b"

    /// `QMCVerify sa3-real <qmc-engine>`: Stable Audio 3 Medium through the real installer and the real engine from the local hub
    /// cache (`QMC_P6B_HF`) into `QMC_P6B_MODELS` at 8 bits (0 bytes downloaded), then one real access check against
    /// huggingface.co. The token is read from `~/.cache/huggingface/token` HERE, put into the test-only Keychain item and read back
    /// from it; it is never printed or written anywhere else.
    static func sa3Real() {
        let env = ProcessInfo.processInfo.environment
        guard CommandLine.arguments.count >= 3 else { fail("usage: QMCVerify sa3-real <qmc-engine>") }
        let engine = URL(fileURLWithPath: CommandLine.arguments[2])
        guard let m = env["QMC_P6B_MODELS"], let hf = env["QMC_P6B_HF"] else { fail("QMC_P6B_MODELS and QMC_P6B_HF are required") }
        let models = URL(fileURLWithPath: m, isDirectory: true)
        let paths = Paths(root: dataRoot())
        try? paths.ensureDirectories()
        var settings = QMCCore.Settings.load(from: paths.settingsURL)
        settings.modelsFolder = models.path
        settings.localHFCache = hf
        try! settings.save(to: paths.settingsURL)
        let host = EngineHost(config: .init(executable: engine, environment: ["QMC_MLX_METALLIB": engine.deletingLastPathComponent().appendingPathComponent("mlx.metallib").path],
                                            logURL: paths.engineLogURL))
        let inst = ModelInstaller(config: .init(models: models, localHFCache: URL(fileURLWithPath: hf, isDirectory: true)), converter: host)
        let plan = inst.plan(variant: "medium", bits: 8)
        print("plan: fetch=\(plan.fetchBytes) B, local files=\(plan.localFiles) (\(plan.localBytes) B), converted~\(plan.convertedBytes) B, shared=\(plan.needShared) dit=\(plan.needDit)")
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        let started = Date()
        Task.detached {
            let lastPrint = LockedBox(Date.distantPast)
            do {
                try await inst.install(variant: "medium", bits: 8) { p in
                    if Date().timeIntervalSince(lastPrint.get) > 3 || p.phase == .done {
                        lastPrint.set(Date())
                        print("  [\(Int(Date().timeIntervalSince(started))) s] \(p.phase.rawValue) download \(p.downloadedBytes)/\(p.downloadTotal) convert \(p.component) \(p.tensor)/\(p.tensors) freed \(p.freedBytes)")
                    }
                }
            } catch { failure = error }
            sem.signal()
        }
        sem.wait()
        if let failure { fail("install failed: \(failure)") }
        print("install: done in \(Int(Date().timeIntervalSince(started))) s")
        print("install: bytesDownloaded=\(inst.bytesDownloaded) bytesFromLocal=\(inst.bytesFromLocal)")
        precondition(inst.bytesDownloaded == 0, "nothing may be downloaded from a local source")
        let state = InstalledModels.scan(models: models)
        print("install: usable bits medium = \(state.usableBits(variant: "medium")), components = \(state.componentIDs.sorted()), kept \(state.keptBytes(variant: "medium", bits: 8)) B")
        for sub in ["stableaudio3/medium-8bit", "stableaudio3/shared-8bit"] {
            let mf = (try? Data(contentsOf: models.appendingPathComponent(sub + "/qmc-model.json"))).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
            print("manifest \(sub): family=\(mf["family"] ?? "-") part=\(mf["part"] ?? "-") bits=\(mf["bits"] ?? "-") sourceRevision=\(mf["sourceRevision"] ?? "-")")
        }
        // The access check, with the token from Hugging Face's own file, through the test-only Keychain item.
        let tokenPath = NSHomeDirectory() + "/.cache/huggingface/token"
        guard let raw = try? String(contentsOfFile: tokenPath, encoding: .utf8) else { fail("no token file") }
        let token = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let store = KeychainTokenStore(service: p6bService)
        precondition(store.write(token), "the test Keychain item could not be written")
        precondition(store.read() == token, "the test Keychain item does not round-trip")
        print("keychain: test item \(p6bService) written and read back (\(token.count) characters, not shown)")
        let gate = Catalogue.info(.stableaudio3).gate!
        let semA = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var good: AccessResult?
        nonisolated(unsafe) var bad: AccessResult?
        nonisolated(unsafe) var none: AccessResult?
        Task.detached {
            good = await HFAccess.checkDetailed(gate: gate, token: store.read())
            bad = await HFAccess.checkDetailed(gate: gate, token: "hf_" + String(repeating: "x", count: 34))
            none = await HFAccess.checkDetailed(gate: gate, token: nil)
            semA.signal()
        }
        semA.wait()
        func line(_ r: AccessResult) -> String {
            "state=\(r.state) http=\(r.status.map(String.init) ?? "-") answered by \(r.host ?? "-") hops=" + r.hops.map { "[\($0.host) \($0.status.map(String.init) ?? "-") bearer-header=\($0.authorization ? "YES" : "NO")]" }.joined(separator: " → ")
        }
        print("access check (real token, HEAD \(gate.repo.id)@\(gate.repo.revision.prefix(8))/\(gate.probeFile)): \(line(good!))")
        print("access check (invalid token): \(line(bad!))")
        print("access check (no token): \(line(none!))")
        precondition(good!.state == .ok && good!.status == 200, "the real token must resolve a weight file (200)")
        exit(0)
    }

    static let heartTags = "synthwave, synthesizer, nostalgic, driving, female vocal"
    static let heartLyrics = "[Verse]\nNeon on the water, engines in the rain\nYou left the radio playing our refrain\n\n[Chorus]\nDrive me to the morning, drive me out of time\nEvery light is falling into line"

    /// `QMCVerify heart-real <qmc-engine>`: HeartMuLa 3B happy-new-year through the real installer and the real engine from the local hub
    /// cache (`QMC_P7B_HF`) into `QMC_P7B_MODELS` at 8 bits: 0 bytes downloaded, the converted directories and their manifests.
    static func heartReal() {
        let env = ProcessInfo.processInfo.environment
        guard CommandLine.arguments.count >= 3 else { fail("usage: QMCVerify heart-real <qmc-engine>") }
        let engine = URL(fileURLWithPath: CommandLine.arguments[2])
        guard let m = env["QMC_P7B_MODELS"], let hf = env["QMC_P7B_HF"] else { fail("QMC_P7B_MODELS and QMC_P7B_HF are required") }
        let models = URL(fileURLWithPath: m, isDirectory: true)
        let paths = Paths(root: dataRoot())
        try? paths.ensureDirectories()
        var settings = QMCCore.Settings.load(from: paths.settingsURL)
        settings.modelsFolder = models.path
        settings.localHFCache = hf
        try! settings.save(to: paths.settingsURL)
        let host = EngineHost(config: .init(executable: engine, environment: ["QMC_MLX_METALLIB": engine.deletingLastPathComponent().appendingPathComponent("mlx.metallib").path],
                                            logURL: paths.engineLogURL))
        let inst = ModelInstaller(config: .init(models: models, localHFCache: URL(fileURLWithPath: hf, isDirectory: true)), converter: host)
        let precisions = (env["QMC_P7B_BITS"] ?? "8").split(separator: ",").compactMap { Int($0) }  // P7c: "8,6" installs both LMs, one codec
        for bits in precisions {
        let plan = inst.plan(variant: "happy-new-year", bits: bits)
        print("plan: repos=\(plan.repos.map(\.id)) fetch=\(plan.fetchBytes) B, local files=\(plan.localFiles) (\(plan.localBytes) B), converted~\(plan.convertedBytes) B, codec=\(plan.needShared) lm=\(plan.needDit)")
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        let started = Date()
        Task.detached {
            let lastPrint = LockedBox(Date.distantPast)
            do {
                try await inst.install(variant: "happy-new-year", bits: bits) { p in
                    if Date().timeIntervalSince(lastPrint.get) > 3 || p.phase == .done {
                        lastPrint.set(Date())
                        print("  [\(Int(Date().timeIntervalSince(started))) s] \(p.phase.rawValue) download \(p.downloadedBytes)/\(p.downloadTotal) convert \(p.component) \(p.tensor)/\(p.tensors) freed \(p.freedBytes)")
                    }
                }
            } catch { failure = error }
            sem.signal()
        }
        sem.wait()
        if let failure { fail("install failed: \(failure)") }
        print("install: done in \(Int(Date().timeIntervalSince(started))) s")
        print("install: bytesDownloaded=\(inst.bytesDownloaded) bytesFromLocal=\(inst.bytesFromLocal)")
        precondition(inst.bytesDownloaded == 0, "nothing may be downloaded from a local source")
        let state = InstalledModels.scan(models: models)
        print("install: usable bits = \(state.usableBits(variant: "happy-new-year")), components = \(state.componentIDs.sorted()), kept \(state.keptBytes(variant: "happy-new-year", bits: bits)) B")
        for sub in ["heartmula/codec", "heartmula/lm-\(bits)bit"] {
            let mf = (try? Data(contentsOf: models.appendingPathComponent(sub + "/qmc-model.json"))).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
            print("manifest \(sub): family=\(mf["family"] ?? "-") part=\(mf["part"] ?? "-") bits=\(mf["bits"] ?? "-") sourceRevision=\(mf["sourceRevision"] ?? "-")")
        }
        }
        exit(0)
    }

    /// `QMCVerify minimax-real`: MiniMax Music 3 through the real installer (no engine involved: nothing is converted) from the local hub cache
    /// (`QMC_P8_HF`) into `QMC_P8_MODELS`: the five GGUF files placed as published, the manifest, 0 bytes downloaded.
    static func minimaxReal() {
        let env = ProcessInfo.processInfo.environment
        guard let m = env["QMC_P8_MODELS"], let hf = env["QMC_P8_HF"] else { fail("QMC_P8_MODELS and QMC_P8_HF are required") }
        let models = URL(fileURLWithPath: m, isDirectory: true)
        let paths = Paths(root: dataRoot())
        try? paths.ensureDirectories()
        var settings = QMCCore.Settings.load(from: paths.settingsURL)
        settings.modelsFolder = models.path
        settings.localHFCache = hf
        try! settings.save(to: paths.settingsURL)
        struct NoConvert: ModelConverter {
            func convert(_ cmd: ConvertCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
                fail("MiniMax must not ask the engine to convert anything")
            }
            func cancel(id: String) {}
        }
        let inst = ModelInstaller(config: .init(models: models, localHFCache: URL(fileURLWithPath: hf, isDirectory: true)), converter: NoConvert())
        let plan = inst.plan(variant: "music-3", bits: 8)
        print("plan: repos=\(plan.repos.map(\.id)) fetch=\(plan.fetchBytes) B, local files=\(plan.localFiles) (\(plan.localBytes) B), kept~\(plan.convertedBytes) B, shared=\(plan.needShared) dit=\(plan.needDit)")
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        let started = Date()
        Task.detached {
            let lastPrint = LockedBox(Date.distantPast)
            do {
                try await inst.install(variant: "music-3", bits: 8) { p in
                    if Date().timeIntervalSince(lastPrint.get) > 2 || p.phase == .done {
                        lastPrint.set(Date())
                        print("  [\(Int(Date().timeIntervalSince(started))) s] \(p.phase.rawValue) download \(p.downloadedBytes)/\(p.downloadTotal) place file \(p.tensor)/\(p.tensors) \(p.convertedBytes) B freed \(p.freedBytes)")
                    }
                }
            } catch { failure = error }
            sem.signal()
        }
        sem.wait()
        if let failure { fail("install failed: \(failure)") }
        print("install: done in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        print("install: bytesDownloaded=\(inst.bytesDownloaded) bytesFromLocal=\(inst.bytesFromLocal)")
        precondition(inst.bytesDownloaded == 0, "nothing may be downloaded from a local source")
        let state = InstalledModels.scan(models: models)
        print("install: usable bits = \(state.usableBits(variant: "music-3")), components = \(state.componentIDs.sorted()), kept \(state.keptBytes(variant: "music-3", bits: 8)) B, weights = \(state.weights(models: models, variant: "music-3") ?? [:])")
        let dir = ModelLayout.ditDir(models, variant: "music-3", bits: 8)
        let mf = (try? Data(contentsOf: dir.appendingPathComponent("qmc-model.json"))).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        print("manifest: family=\(mf["family"] ?? "-") part=\(mf["part"] ?? "-") bits=\(mf["bits"] ?? "-") sourceRevision=\(mf["sourceRevision"] ?? "-")")
        exit(0)
    }

    nonisolated static func pgrep(_ pattern: String) -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        p.arguments = ["-fl", pattern]
        let out = Pipe()
        p.standardOutput = out
        try? p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// `QMCVerify minimax-cancel <qmc-engine> <mm-synth>`: the real engine and the real runtime, one 30 s MiniMax request queued through the
    /// app's Queue; once synthesis has started the request is cancelled (what the cancel button does). Prints how long the engine took to
    /// answer `cancelled` and what `pgrep` finds right after it, and after the engine was stopped.
    static func minimaxCancel() {
        let env = ProcessInfo.processInfo.environment
        guard CommandLine.arguments.count >= 4, let m = env["QMC_P8_MODELS"] else { fail("usage: QMC_P8_MODELS=… QMCVerify minimax-cancel <qmc-engine> <mm-synth>") }
        let engine = URL(fileURLWithPath: CommandLine.arguments[2]), synth = CommandLine.arguments[3]
        let models = URL(fileURLWithPath: m, isDirectory: true)
        let paths = Paths(root: dataRoot())
        try? paths.ensureDirectories()
        let store = try! Store(paths: paths)
        let host = EngineHost(config: .init(executable: engine, environment: ["QMC_MLX_METALLIB": engine.deletingLastPathComponent().appendingPathComponent("mlx.metallib").path,
                                                                             "QMC_MM_SYNTH": synth], logURL: paths.engineLogURL))
        let q = try! Queue(store: store, runner: host, weights: { _ in InstalledModels.scan(models: models).weights(models: models, variant: "music-3") ?? [:] })
        let project = try! store.createProject(title: "MiniMax cancel")
        let stage = LockedBox("")
        let cancelAt = LockedBox(Date.distantPast)
        let finishedAt = LockedBox(Date.distantPast)
        let status = LockedBox("")
        let seenPids = LockedBox("")
        let sem = DispatchSemaphore(value: 0)
        let cancelled = LockedBox(false)
        q.onEvent = { e in
            switch e {
            case .progress(_, _, let s, let step, let steps):
                if s != stage.get { stage.set(s); print("stage \(s) (step \(step)/\(steps))") }
                if s == "diffuse" && !cancelled.get {
                    cancelled.set(true)
                    seenPids.set(VerifyMain.pgrep("mm-synth|qmc-engine --serve"))
                    print("pgrep while running:\n\(seenPids.get)")
                    cancelAt.set(Date())
                    q.cancelRunning()
                }
            case .finished(_, let st):
                finishedAt.set(Date()); status.set("\(st)"); sem.signal()
            default: break
            }
        }
        let d = DraftRequest(family: .minimax3, variant: "music-3", prompt: "Synthwave, driving, nostalgic, instrumental", lyrics: "", instrumental: true, duration: 30, takes: 1)
        _ = try! q.enqueue(projectID: project.id, draft: d, seeds: [8101])
        if sem.wait(timeout: .now() + 600) == .timedOut { fail("the request did not finish") }
        let answered = finishedAt.get.timeIntervalSince(cancelAt.get)
        print("request ended \(status.get) \(String(format: "%.2f", answered)) s after the cancel")
        print("pgrep after the terminal event (engine still running, no job):\n\(VerifyMain.pgrep("mm-synth|qmc-engine --serve"))")
        let stopped = DispatchSemaphore(value: 0)
        Task.detached { await host.stopAndWait(); stopped.signal() }
        stopped.wait()
        print("pgrep after the engine was stopped: [\(VerifyMain.pgrep("mm-synth|qmc-engine --serve"))]")
        exit(0)
    }

    /// `QMCVerify real-prepare`: a project in the scratch library and one persisted request (2 takes of 30 s, planner on,
    /// no lyrics: the model writes them). The queue is paused while it is written; the app binary then works it off.
    static func realPrepare() {
        let paths = Paths(root: dataRoot())
        let store = try! Store(paths: paths)
        struct NoRun: EngineRunner {
            func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
                .died(reason: "prepare only", exitCode: nil, signal: nil)
            }
            func cancel(id: String) {}
        }
        let q = try! Queue(store: store, runner: NoRun())
        try! q.pause()
        // QMC_P5_LYRICS (text): a second request with typed lyrics in the same project (the planner does not write lyrics).
        let typed = ProcessInfo.processInfo.environment["QMC_P5_LYRICS"] ?? ""
        if ProcessInfo.processInfo.environment["QMC_P8_MINIMAX"] == "1" {
            let env = ProcessInfo.processInfo.environment
            let mp = try! store.projectSummaries().first { $0.project.title == "MiniMax real" }?.project ?? store.createProject(title: "MiniMax real")
            let md = DraftRequest(family: .minimax3, variant: "music-3",
                                  prompt: "Synthwave, driving, nostalgic: warm analog pads, a pulsing bassline, gated-reverb drums",
                                  lyrics: "", instrumental: true, bpm: 100, key: "D minor", duration: Double(env["QMC_P8_SECONDS"] ?? "") ?? 30,
                                  takes: Int(env["QMC_P8_TAKES"] ?? "") ?? 1)
            let mr = try! q.enqueue(projectID: mp.id, draft: md, seeds: Array([8201, 8202].prefix(md.takes)))
            try! store.setMeta(Queue.pausedKey, nil)
            print("queued request \(mr.id) (MiniMax Music 3, \(md.takes) take(s), \(Int(md.duration ?? 0)) s) in project \(mp.id)")
            exit(0)
        }
        if ProcessInfo.processInfo.environment["QMC_P7B_HEART"] == "1" {
            let hp = try! store.projectSummaries().first { $0.project.title == "HeartMuLa real" }?.project ?? store.createProject(title: "HeartMuLa real")
            let hd = DraftRequest(family: .heartmula, variant: "happy-new-year", prompt: heartTags, lyrics: heartLyrics, duration: 30, takes: Int(ProcessInfo.processInfo.environment["QMC_P7C_TAKES"] ?? "") ?? 2)
            let hr = try! q.enqueue(projectID: hp.id, draft: hd, seeds: Array([7101, 7102].prefix(hd.takes)))
            try! store.setMeta(Queue.pausedKey, nil)
            print("queued request \(hr.id) (HeartMuLa 3B, 2 takes, 30 s, typed lyrics) in project \(hp.id)")
            exit(0)
        }
        if ProcessInfo.processInfo.environment["QMC_P6B_SA3"] == "1" {
            let sp = try! store.projectSummaries().first { $0.project.title == "SA3 real" }?.project ?? store.createProject(title: "SA3 real")
            let sd = DraftRequest(family: .stableaudio3, variant: "medium",
                                  prompt: "A nostalgic synthwave instrumental for a night drive: warm analog pads, a pulsing bassline, gated-reverb drums and a soaring lead",
                                  bpm: 100, key: "A minor", duration: 30, takes: 2)
            let sr = try! q.enqueue(projectID: sp.id, draft: sd, seeds: [6101, 6102])
            try! store.setMeta(Queue.pausedKey, nil)
            print("queued request \(sr.id) (Stable Audio 3 Medium, 2 takes, 30 s) in project \(sp.id)")
            exit(0)
        }
        let p = try! store.projectSummaries().first { $0.project.title == "Real engine" }?.project ?? store.createProject(title: "Real engine")
        let d = DraftRequest(family: .acestep, variant: "turbo",
                             prompt: typed.isEmpty ? "Warm synthwave with an airy female vocal, gated-reverb snare, analog bassline, nostalgic night drive"
                                                   : "Melancholic synthwave ballad, warm Juno pads, airy female vocal with tape echo",
                             lyrics: typed, duration: 30, takes: typed.isEmpty ? 2 : 1)
        let r = try! q.enqueue(projectID: p.id, draft: d, seeds: typed.isEmpty ? [4101, 4102] : [4201])
        try! store.setMeta(Queue.pausedKey, nil)
        print("queued request \(r.id) (2 takes, 30 s, planner on) in project \(p.id)")
        exit(0)
    }

    /// Seeds the scratch library (`seedLibrary`) and persists one 2-take request in the queue (paused while it is written, so
    /// nothing runs here). The real app binary then works it off with the stub.
    static func smokePrepare() {
        let paths = Paths(root: dataRoot())
        let store = try! Store(paths: paths)
        try! seedLibrary(store: store, paths: paths)
        struct NoRun: EngineRunner {
            func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
                .died(reason: "prepare only", exitCode: nil, signal: nil)
            }
            func cancel(id: String) {}
        }
        let q = try! Queue(store: store, runner: NoRun())
        try! q.pause()
        let pid = try! store.projectSummaries().first { $0.project.title == "Synthwave" }?.id ?? store.projectSummaries()[0].id
        let d = DraftRequest(family: .acestep, variant: "turbo", prompt: "Smoke test: warm analog pads, slow tempo", bpm: 90,
                             key: "D minor", duration: 12, takes: 2)
        let r = try! q.enqueue(projectID: pid, draft: d)
        try! store.setMeta(Queue.pausedKey, nil)
        print("queued request \(r.id) (2 takes) in project \(pid)")
        exit(0)
    }
}

@MainActor
final class VerifyDelegate: NSObject, NSApplicationDelegate {
    let out: URL
    let reuse: Bool
    var window: VerifyWindow!
    var app: AppModel!
    var failures: [String] = []
    var controlLog: [String] = []
    var totalControls = 0
    var badControls: [String] = []

    init(out: URL, reuse: Bool) { self.out = out; self.reuse = reuse }

    var capture: String?

    func applicationDidFinishLaunching(_ n: Notification) {
        Task { @MainActor in
            if let c = capture { await runCapture(c); exit(failures.isEmpty ? 0 : 1) }
            await run()
            exit(failures.isEmpty ? 0 : 1)
        }
    }

    /// `capture-install-c`: install sheet state C driven by the real engine's recorded `convert_progress` numbers and the real
    /// download size; `capture-feed`: the scratch library of the real end-to-end run (two real takes, the lyrics the model wrote).
    func runCapture(_ which: String) async {
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let root = dataRoot()
        let model = AppModel(paths: Paths(root: root), engineURL: nil, tokens: MemoryTokenStore(), startTimers: false)
        model.player.outputGain = 0
        app = model
        show(model)
        if which == "capture-enhance-real" { await captureEnhanceReal(root: root); return }
        if which == "readme-shots" { model.shutdown(); await readmeShots(root: root); return }
        if which == "capture-heart-real" {
            // The real scratch library of the end-to-end run (two real takes) with the converted models of the same run.
            let real = AppModel(paths: Paths(root: root), engineURL: nil, tokens: MemoryTokenStore(), startTimers: false)
            real.player.outputGain = 0
            app = real
            show(real)
            if let t = real.projects.first(where: { $0.project.title == "HeartMuLa real" }) { real.selectProject(t.id) }
            real.reloadFeed()
            let done = real.entries.flatMap(\.takes).filter { $0.status == .done }
            check(done.count >= 2, "the feed shows \(done.count) finished HeartMuLa takes")
            if let t = done.first { real.playTake(t); real.player.seek(fraction: 0.3) }
            real.selectModel(.heartmula, "happy-new-year")
            real.draft.prompt = VerifyMain.heartTags
            real.draft.lyrics = VerifyMain.heartLyrics
            real.draft.bpmText = "92"; real.draft.key = "D minor"; real.draft.language = "en"; real.draft.lengthText = "0:30"
            real.expandedLyrics = Set(real.entries.prefix(1).map(\.id))
            real.refreshStatus()
            check(real.modelState(.heartmula, "happy-new-year") != .notDownloaded(bytes: 0), "HeartMuLa is on disk in the scratch models folder")
            await shot("heart-real-feed", settle: 1.5)
            real.popup = .models
            await shot("heart-real-picker", settle: 1.0)
            real.popup = .none
            await shot("heart-real-composer", settle: 1.0)
            // The install sheet on an empty models folder (what a Mac without the model sees), then with the local cache.
            let models = real.settings.modelsURL(in: real.paths)
            let spare = models.deletingLastPathComponent().appendingPathComponent("models-p7b-sheet-\(UUID().uuidString)")
            try? FileManager.default.createDirectory(at: spare, withIntermediateDirectories: true)
            let cache = real.settings.localHFCache
            real.setLocalHFCache(nil)
            real.setModelsFolder(spare)
            real.openInstall(.heartmula, "happy-new-year")
            real.installSheet?.freeBytes = 113_000_000_000
            await shot("heart-real-sheet-a")
            real.installSheet = nil
            real.setLocalHFCache(cache)
            real.openInstall(.heartmula, "happy-new-year")
            real.installSheet?.freeBytes = 113_000_000_000
            await shot("heart-real-sheet-a-local")
            real.installSheet = nil
            real.setModelsFolder(models)
            try? FileManager.default.removeItem(at: spare)
            return
        }
        if which == "capture-sa3-real" {
            // The real scratch library of the end-to-end run, the real token (test Keychain item) and the real access check.
            let real = AppModel(paths: Paths(root: root), engineURL: nil, tokens: KeychainTokenStore(service: VerifyMain.p6bService), startTimers: false)
            real.player.outputGain = 0
            app = real
            show(real)
            if let t = real.projects.first(where: { $0.project.title == "SA3 real" }) { real.selectProject(t.id) }
            real.reloadFeed()
            let done = real.entries.flatMap(\.takes).filter { $0.status == .done }
            check(done.count >= 2, "the feed shows \(done.count) finished Stable Audio 3 takes")
            if let t = done.first { real.playTake(t) }
            real.selectModel(.stableaudio3, "medium")
            real.draft.prompt = "A nostalgic synthwave instrumental for a night drive: warm analog pads, a pulsing bassline, gated-reverb drums and a soaring lead."
            real.draft.bpmText = "100"; real.draft.key = "A minor"; real.draft.lengthText = "0:30"
            await shot("sa3-real-composer", settle: 1.5)
            // Sheet E with the real access check (no local cache for this view: the gate applies).
            real.setLocalHFCache(nil)
            let models = real.settings.modelsURL(in: real.paths)
            let spare = models.deletingLastPathComponent().appendingPathComponent("models-p6b-sheet-\(UUID().uuidString)")
            try? FileManager.default.createDirectory(at: spare, withIntermediateDirectories: true)
            real.setModelsFolder(spare)
            real.openInstall(.stableaudio3, "medium")
            real.installSheet?.freeBytes = 113_000_000_000
            await shot("sa3-real-sheet-e-before")
            real.checkAccess()
            let t0 = Date().addingTimeInterval(30)
            while Date() < t0, real.installSheet?.accessState != .ok { await settle(0.25) }
            check(real.installSheet?.accessState == .ok, "the real access check says ok (\(String(describing: real.installSheet?.accessState)))")
            await shot("sa3-real-sheet-e-ok")
            real.installSheet = nil
            real.setModelsFolder(models)
            try? FileManager.default.removeItem(at: spare)
            // Settings: the token row after a passed check.
            window.contentView = NSView()
            let sw = VerifyWindow(contentRect: NSRect(x: 0, y: 0, width: 680, height: 620), styleMask: [.titled, .closable], backing: .buffered, defer: false)
            sw.title = "Settings"; sw.appearance = NSAppearance(named: .darkAqua)
            sw.backgroundColor = NSColor(red: 0.082, green: 0.106, blue: 0.141, alpha: 1)
            let host = NSHostingView(rootView: SettingsView(app: real))
            sw.contentView = host; sw.makeKeyAndOrderFront(nil)
            let fit = host.fittingSize
            sw.setFrame(NSRect(x: 60, y: 60, width: 680, height: fit.height + 28), display: true)
            await settle(0.8)
            png(of: sw, to: out.appendingPathComponent("sa3-real-settings.png"))
            print("shot sa3-real-settings; token row: tokenIsSet=\(real.tokenIsSet) tokenAccess=\(real.tokenAccess)")
            check(real.tokenAccess == .ok && real.tokenIsSet, "Settings row: Set · access ok")
            sw.orderOut(nil)
            return
        }
        if which == "capture-install-c" {
            let session = ProcessInfo.processInfo.environment["QMC_REAL_SESSION"] ?? ""
            let events = ((try? String(contentsOfFile: session, encoding: .utf8)) ?? "").split(separator: "\n").compactMap { EngineEventParser.parse(String($0)) }
            let conv = events.compactMap { e -> (String, Int, Int, Int64)? in
                if case .convertProgress(_, let c, let t, let n, let b) = e { return (c, t, n, b) }; return nil }
            check(conv.count > 100, "the recorded real session has \(conv.count) convert_progress events")
            model.openInstall(.acestep, "turbo")
            guard var s = model.installSheet else { fail("no sheet") }
            s.bits = 8
            s.freeBytes = 113_000_000_000
            let total = s.downloadBytes
            var p = InstallProgress()
            p.phase = .downloading; p.downloadTotal = total; p.downloadedBytes = Int64(Double(total) * 0.38); p.currentFile = "model-00002-of-00004.safetensors"
            s.progress = p
            model.installSheet = s
            await shot("install-c-download")
            let mid = conv[Int(Double(conv.count) * 0.55)]
            p.phase = .converting; p.downloadedBytes = total
            p.component = mid.0; p.tensor = mid.1; p.tensors = mid.2; p.convertedBytes = mid.3
            model.installSheet?.progress = p
            await shot("install-c-convert")
            print("install-c: total download \(total) bytes; convert event \(mid.1)/\(mid.2) of \(mid.0), \(mid.3) bytes written (recorded from the real engine)")
        } else {
            if let t = model.projects.first(where: { $0.project.title == "Real engine" }) { model.selectProject(t.id) }
            model.reloadFeed()
            let done = model.entries.flatMap(\.takes).filter { $0.status == .done }
            check(done.count >= 2, "the feed shows \(done.count) finished takes")
            model.expandedLyrics = Set(model.entries.map(\.id))
            if let t = done.first { model.playTake(t) }
            await shot("feed-real", settle: 1.5)
            print("feed: \(model.entries.count) request(s), \(done.count) done takes; lyrics: \(model.entries.first?.request.lyrics.prefix(40) ?? "")")
        }
        let log = out.appendingPathComponent("controls.txt")
        try? controlLog.joined(separator: "\n\n").write(to: log, atomically: true, encoding: .utf8)
    }

    /// P9 end to end through the app's own code (`AppModel`, the Settings row, the Enhance button) with the built app's engine and the real
    /// rewriter: install it from Hugging Face into `QMC_P9_MODELS`, then Enhance one ACE-Step description and one HeartMuLa tag list (with
    /// lyrics beside it), each shot before / busy / after / after Undo. Scratch library `QMC_DATA_ROOT`; never the user's.
    func captureEnhanceReal(root: URL) async {
        let env = ProcessInfo.processInfo.environment
        guard let engine = env["QMC_P9_ENGINE"], let models = env["QMC_P9_MODELS"] else { fail("QMC_P9_ENGINE and QMC_P9_MODELS are required") }
        let engineURL = URL(fileURLWithPath: engine)
        let paths = Paths(root: root)
        try? paths.ensureDirectories()
        var st = QMCCore.Settings.load(from: paths.settingsURL)
        st.modelsFolder = models
        st.localHFCache = env["QMC_P9_HF"]
        try! st.save(to: paths.settingsURL)
        check(root.path.contains("qmc-p9"), "the library is the scratch one: \(root.path)")
        let real = AppModel(paths: paths, engineURL: engineURL, tokens: MemoryTokenStore(),
                            startTimers: false, engineEnvironment: ["QMC_MLX_METALLIB": engineURL.deletingLastPathComponent().appendingPathComponent("mlx.metallib").path])
        real.player.outputGain = 0
        app = real
        real.ensureProject()
        show(real)

        // Settings → Prompt enhancer: absent, installing, installed.
        let sw = VerifyWindow(contentRect: NSRect(x: 0, y: 0, width: 680, height: 620), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        sw.title = "Settings"; sw.appearance = NSAppearance(named: .darkAqua)
        sw.backgroundColor = NSColor(red: 0.082, green: 0.106, blue: 0.141, alpha: 1)
        let host = NSHostingView(rootView: SettingsView(app: real))
        sw.contentView = host; sw.makeKeyAndOrderFront(nil)
        func shotSettings(_ name: String) async {
            let fit = host.fittingSize
            sw.setFrame(NSRect(x: 60, y: 60, width: 680, height: fit.height + 28), display: true)
            await settle(0.8)
            png(of: sw, to: out.appendingPathComponent("\(name).png"))
            print("shot \(name) 680x\(Int(sw.frame.height))")
        }
        print("enhancer installed at start: \(real.rewriterInstalled)")
        if !real.rewriterInstalled {
            await shotSettings("enhance-settings-absent")
            let t0 = Date()
            real.installEnhancer()
            var last = Date.distantPast, shotMid = false
            while real.rewriterInstall != nil {
                if Date().timeIntervalSince(last) > 5 { last = Date(); print("  [\(Int(Date().timeIntervalSince(t0))) s] \(real.rewriterInstallStatus ?? "-")") }
                if !shotMid, (real.rewriterInstall?.downloadedBytes ?? 0) > 200_000_000 { shotMid = true; await shotSettings("enhance-settings-installing") }
                await settle(0.25)
            }
            print("install: finished in \(Int(Date().timeIntervalSince(t0))) s, error=\(real.rewriterError ?? "none")")
        }
        real.refreshStatus()
        check(real.rewriterInstalled, "the enhancer is installed (manifest read back: \(real.installedModels.rewriterBytes ?? 0) bytes)")
        await shotSettings("enhance-settings-installed")
        sw.orderOut(nil)
        show(real)

        func run(_ title: String, family: Family, variant: String, prompt: String, lyrics: String, instrumental: Bool) async {
            real.selectModel(family, variant)
            real.draft.prompt = prompt; real.draft.lyrics = lyrics; real.draft.instrumental = instrumental
            real.draft.bpmText = ""; real.draft.key = ""
            let before = real.draft.prompt
            await shot("enhance-\(title)-1-before", settle: 0.8)
            let t0 = Date()
            real.enhance()
            check(real.enhanceBusy, "\(title): Enhance is busy right after the press")
            await settle(0.6)
            await shot("enhance-\(title)-2-busy", settle: 0.2)
            while real.enhanceBusy { await settle(0.25); if Date().timeIntervalSince(t0) > 240 { break } }
            let secs = Date().timeIntervalSince(t0)
            print("\(title): \(String(format: "%.1f", secs)) s; note=\(real.enhanceNote ?? "-") error=\(real.enhanceNoteIsError)")
            print("\(title) BEFORE: \(before.debugDescription)")
            print("\(title) AFTER : \(real.draft.prompt.debugDescription)")
            check(!real.enhanceBusy && !real.enhanceNoteIsError, "\(title): finished without an error")
            check(real.draft.prompt != before && real.draft.undoPrompt == before, "\(title): the description was rewritten and Undo holds the exact text before")
            check(real.draft.lyrics == lyrics, "\(title): the lyrics are unchanged")
            await shot("enhance-\(title)-3-after", settle: 0.8)
            real.undoEnhance()
            check(real.draft.prompt == before && real.draft.undoPrompt == nil, "\(title): Undo restored exactly the text before")
            await shot("enhance-\(title)-4-undo", settle: 0.8)
        }
        await run("ace", family: .acestep, variant: "sft",
                  prompt: "melancholic synthwave night drive, juno pads, linndrum, saxophone solo", lyrics: "", instrumental: true)
        await run("heart", family: .heartmula, variant: "happy-new-year",
                  prompt: "synthwave, night drive, female voice, nostalgic", lyrics: VerifyMain.heartLyrics, instrumental: false)
        // a second press with the rewriter already resident, and a refusal said in place for an empty description
        real.selectModel(.acestep, "sft")
        real.draft.prompt = "  "
        real.enhance()
        check(real.enhanceNote == "Write a few words first: there is nothing to build on" && real.enhanceNoteIsError, "an empty description is refused in place")
        await shot("enhance-empty-note", settle: 0.5)
        print("engine pid \(real.engineProcessID.map(String.init) ?? "-")")
        real.shutdown()
        print("shutdown done")
    }

    /// `readme-shots`: the README screenshots (`assets/screenshots/*.png`, 1440x900 pt) from a COPY of a real library
    /// (`QMC_DATA_ROOT`, see `scripts/readme-shots.sh`). The project `QMC_README_PROJECT` (default "Synthwave") is shown while the
    /// stub engine runs a 2-take request; the copy's models folder gets install manifests so the picker reads as a set-up Mac.
    func readmeShots(root: URL) async {
        let env = ProcessInfo.processInfo.environment
        setenv("STUB_STEPS", "32", 1); setenv("STUB_STEP_MS", "1000", 1); setenv("STUB_SECONDS", "1.0", 1)
        let paths = Paths(root: root)
        let models = QMCCore.Settings.load(from: paths.settingsURL).modelsURL(in: paths)
        check(models.path.hasPrefix(root.path), "the models folder is inside the copy: \(models.path)")
        fakeConverted(models, part: "shared", variant: nil, bits: 8)
        for v in ["turbo", "sft"] { fakeConverted(models, part: "dit", variant: v, bits: 8) }
        fakeConverted(models, part: "shared", variant: nil, bits: 8, family: .stableaudio3)
        fakeConverted(models, part: "dit", variant: "medium", bits: 8, family: .stableaudio3)
        fakeConverted(models, part: "codec", variant: nil, bits: 0, family: .heartmula)
        fakeConverted(models, part: "lm", variant: "happy-new-year", bits: 8, family: .heartmula)
        fakeConverted(models, part: "gguf", variant: "music-3", bits: ModelLayout.miniMaxBits, family: .minimax3)
        writeFakeRewriter(models: models)

        let real = AppModel(paths: paths, engineURL: stubURL(), tokens: MemoryTokenStore(), startTimers: true)
        real.player.outputGain = 0
        app = real
        show(real)
        real.refreshStatus()
        real.reloadAll()
        let title = env["QMC_README_PROJECT"] ?? "Synthwave"
        guard let p = real.projects.first(where: { $0.project.title == title }) else { fail("no project titled \(title)") }
        real.selectProject(p.id)
        real.reloadFeed()
        for (f, v) in [(Family.acestep, "sft"), (.stableaudio3, "medium"), (.heartmula, "happy-new-year"), (.minimax3, "music-3")] {
            check(real.modelState(f, v) != .notDownloaded(bytes: 0), "\(v) reads as installed")
        }

        real.draft = ComposerDraft()
        real.draft.family = .acestep; real.draft.variant = "sft"
        real.draft.prompt = "Melancholic synthwave ballad, 1986 night drive: warm Juno pads, gated-reverb snare, slow analog bassline, airy female vocal with tape echo, wide chorus lift."
        real.draft.bpmText = "92"; real.draft.key = "D minor"; real.draft.language = "en"; real.draft.lengthText = "3:00"
        real.draft.lyrics = "[Verse 1]\nNeon on the water, engines in the rain\nYou left the radio playing our refrain\n\n[Chorus]\nDrive me to the morning, drive me out of time\nEvery light is falling into line"
        real.draft.takes = 2
        real.generate()
        check(real.generateProblem == nil, "the request is queued")
        let deadline = Date().addingTimeInterval(90)
        while Date() < deadline, (real.progress?.step ?? 0) < 12 { await settle(0.25) }
        check((real.progress?.step ?? 0) >= 12, "the running take is at step \(real.progress?.step ?? -1)")

        let done = real.entries.flatMap(\.takes).filter { $0.status == .done }
        check(done.count > 2, "the project has \(done.count) finished takes")
        if done.count > 2 { real.playTake(done[1]) }
        real.player.seek(fraction: 0.37)
        if !real.player.isPlaying { real.player.play() }
        if let e = real.entries.first(where: { !$0.request.lyrics.isEmpty && $0.takes.contains { $0.status == .done } }) {
            real.expandedLyrics = [e.id]
        }
        await shot("main", settle: 1.5)
        real.popup = .models; await shot("models", settle: 1.0)
        real.popup = .settings; await shot("generation-settings", settle: 1.0)
        real.popup = .none

        // The install sheet as a Mac without the model sees it.
        let spare = root.appendingPathComponent("models-empty")
        try? FileManager.default.createDirectory(at: spare, withIntermediateDirectories: true)
        real.setModelsFolder(spare)
        real.openInstall(.minimax3, "music-3")
        await shot("install", settle: 1.0)
        real.installSheet = nil
        real.setModelsFolder(models)
        real.cancelRunning()
        real.shutdown()
        print(failures.isEmpty ? "ALL CHECKS PASSED" : "FAILURES: \(failures.count)")
    }

    // MARK: Window + capture

    func show(_ model: AppModel, w: CGFloat = 1440, h: CGFloat = 900) {
        let hosting = NSHostingView(rootView: MainView(app: model))
        if window == nil {
            window = VerifyWindow(contentRect: NSRect(x: 0, y: 0, width: w, height: h),
                                  styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                                  backing: .buffered, defer: false)
            window.titlebarAppearsTransparent = true
            window.titleVisibility = .hidden
        }
        window.contentView = hosting
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        resize(w, h)
    }

    func resize(_ w: CGFloat, _ h: CGFloat) {
        window.setFrame(NSRect(x: 20, y: 40, width: w, height: h), display: true, animate: false)
        WindowConfigurator.configure(window)
    }

    func settle(_ s: Double = 0.8) async {
        try? await Task.sleep(nanoseconds: UInt64(s * 1e9))
    }

    func png(of window: NSWindow, to url: URL) {
        let view = window.contentView!.superview ?? window.contentView!
        view.layoutSubtreeIfNeeded()
        guard let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
        view.cacheDisplay(in: view.bounds, to: rep)
        try? rep.representation(using: .png, properties: [:])?.write(to: url)
    }

    func shot(_ name: String, w: CGFloat = 1440, h: CGFloat = 900, settle s: Double = 0.9) async {
        if window.frame.width != w || window.frame.height != h { resize(w, h) }
        await settle(s)
        let url = out.appendingPathComponent("\(name).png")
        png(of: window, to: url)
        record(name)
        print("shot \(name) \(Int(w))x\(Int(h)) -> \(url.lastPathComponent)")
    }

    /// Dumps every measured control of the current state; anything not 32 or 28 pt tall is a failure.
    func record(_ name: String) {
        let recs = ControlFrameRegistry.shared.records.values.filter { ControlFrameRegistry.measuredKinds.contains($0.kind) }
        var lines: [String] = []
        for r in recs.sorted(by: { ($0.frame.minY, $0.frame.minX) < ($1.frame.minY, $1.frame.minX) }) {
            let h = r.frame.height.rounded()
            let ok = ControlFrameRegistry.allowedHeights.contains(h)
            totalControls += 1
            if !ok { badControls.append("\(name): \(r.kind) '\(r.label)' h=\(h)") }
            lines.append("\(ok ? "ok " : "BAD") \(r.kind.padding(toLength: 9, withPad: " ", startingAt: 0)) \(r.label.padding(toLength: 24, withPad: " ", startingAt: 0)) x=\(Int(r.frame.minX)) y=\(Int(r.frame.minY)) w=\(Int(r.frame.width)) h=\(r.frame.height) pointer=\(r.pointer ? "yes" : "no")")
        }
        controlLog.append("## \(name) (\(recs.count) controls)\n" + lines.joined(separator: "\n"))
    }

    func check(_ ok: Bool, _ what: String) {
        print("\(ok ? "PASS" : "FAIL"): \(what)")
        if !ok { failures.append(what) }
    }

    func records(label: String) -> [ControlRecord] { ControlFrameRegistry.shared.records.values.filter { $0.label == label } }

    // MARK: Run

    func run() async {
        let fm = FileManager.default
        try? fm.createDirectory(at: out, withIntermediateDirectories: true)
        let root = dataRoot()
        let env = ProcessInfo.processInfo.environment
        setenv("STUB_STEPS", "32", 1)
        setenv("STUB_STEP_MS", env["STUB_STEP_MS"] ?? "1000", 1)
        setenv("STUB_SECONDS", "1.0", 1)
        let paths = Paths(root: root)
        if !reuse { try? fm.removeItem(at: root) }
        try? paths.ensureDirectories()

        // 1. The working library: generated into the scratch root (`seedLibrary`).
        app = AppModel(paths: paths, engineURL: stubURL(), tokens: MemoryTokenStore(token: "hf_test"), startTimers: true)
        app.player.outputGain = 0
        show(app)
        if reuse, ((try? app.store.counts().takes) ?? 0) > 0 {
            print("reusing the seeded scratch library")
        } else {
            try! seedLibrary(store: app.store, paths: paths)
            let c = try! app.store.counts()
            print("seeded: projects=\(c.projects) requests=\(c.requests) takes=\(c.takes)")
            check(c.takes > 0, "the scratch library holds takes (\(c.takes))")
        }
        for b in [8] {
            fakeConverted(paths.modelsDir, part: "shared", variant: nil, bits: b)
            for v in ["turbo", "sft"] { fakeConverted(paths.modelsDir, part: "dit", variant: v, bits: b) }
        }
        fakeConverted(paths.modelsDir, part: "shared", variant: nil, bits: 8, family: .stableaudio3)
        fakeConverted(paths.modelsDir, part: "dit", variant: "medium", bits: 8, family: .stableaudio3)
        fakeConverted(paths.modelsDir, part: "gguf", variant: "music-3", bits: ModelLayout.miniMaxBits, family: .minimax3)
        app.refreshStatus()
        app.reloadAll()
        if let s = app.projects.first(where: { $0.project.title == "Synthwave" }) ?? app.projects.first { app.selectProject(s.id) }
        app.reloadFeed()

        // Composer as in the mockup.
        let aceText = "Melancholic synthwave ballad, 1986 night drive: warm Juno pads, gated-reverb snare, slow analog bassline, airy female vocal with tape echo, wide chorus lift."
        app.draft = ComposerDraft()
        app.draft.family = .acestep; app.draft.variant = "sft"
        app.draft.prompt = aceText
        app.draft.bpmText = "92"; app.draft.key = "D minor"; app.draft.lengthText = "3:00"
        app.draft.lyrics = "[Verse 1]\nNeon on the water, engines in the rain\nYou left the radio playing our refrain\n\n[Chorus]\nDrive me to the morning, drive me out of time\nEvery light is falling into line"
        app.draft.takes = 2
        app.generate()
        check(app.generateProblem == nil, "Generate with a complete description queues the request")

        let deadline = Date().addingTimeInterval(90)
        while Date() < deadline, (app.progress?.step ?? 0) < 12 { await settle(0.25) }
        check((app.progress?.step ?? 0) >= 12, "per-take progress from engine events reaches step 12 / 32 (step \(app.progress?.step ?? -1))")
        check(app.generatingCount == 1 && app.waitingCount == 1, "queue pill counts: \(app.generatingCount) generating, \(app.waitingCount) waiting")

        // Player on a finished take of the third entry.
        let done = app.entries.flatMap(\.takes).filter { $0.status == .done }
        if done.count > 2 { app.playTake(done[2]) }
        check(app.player.isLoaded, "player loaded a take (\(app.player.duration) s)")
        app.player.seek(fraction: 0.37)
        if !app.player.isPlaying { app.player.play() }
        app.expandedLyrics = Set(app.entries.prefix(2).map(\.id))
        await shot("main")
        let titles = app.projects.map(\.project.title)
        check(app.projects.contains { $0.isGenerating } && titles == titles.sorted { $0.localizedCaseInsensitiveCompare($1) == .orderedAscending },
              "the rail is alphabetical while a project generates: \(titles)")
        check(app.queueEstimate.map { $0.hasPrefix("est. ") && !$0.hasSuffix(" s") } == true, "queue estimate wording: \(app.queueEstimate ?? "-")")
        check(Display.stageLabel(app.progress?.stage) == "Diffusion", "stage word of the running take: \(Display.stageLabel(app.progress?.stage))")
        let entryW = records(label: "entry.first").first?.frame.width ?? 0
        print("feed entry width at 1440 pt: \(entryW)")
        await behaviours()

        // Popover states.
        app.popup = .models; await shot("picker")
        app.popup = .settings; await shot("settings")
        app.popup = .none; await shot("lyrics")
        app.popup = .key; await shot("music")
        app.popup = .queue; await shot("queue")
        app.popup = .none

        app.selectModel(.stableaudio3, "medium"); await shot("sa3")

        // Missing model + empty description (Generate says what is missing).
        app.requireInstalledModels = true
        app.refreshStatus()
        app.draft.family = .heartmula; app.draft.variant = "happy-new-year"; app.draft.prompt = ""
        check(app.generateLabel.hasPrefix("Download"), "a model that is not on disk makes the button say \"\(app.generateLabel)\"")
        app.generate()
        check(app.generateProblem?.field == "prompt" && app.generateProblem?.message.contains("tags") == true,
              "Generate says what is missing: \"\(app.generateProblem?.message ?? "-")\"")
        await shot("missing")
        app.draft.prompt = "synthwave, synthesizer, nostalgic"
        app.generate()
        check(app.installSheet?.family == .heartmula, "with the description written, Generate opens the install sheet")
        app.installSheet = nil
        app.requireInstalledModels = false
        app.draft.family = .acestep; app.draft.variant = "sft"
        app.draft.prompt = aceText

        app.toggleRail(); await shot("collapsed"); app.toggleRail()
        app.searchQuery = "drive"; await shot("search"); app.searchQuery = ""
        // The mockup's empty project has nothing running: the queue pill and Pause are hidden because the queue is empty.
        app.cancelRunning()
        let drained = Date().addingTimeInterval(30)
        while Date() < drained, app.queueActive { await settle(0.25) }
        check(!app.queueActive, "the queue drained before the empty-project capture")
        app.closePlayer()  // the mockup's empty state has no player
        let before = app.selectedProjectID
        if let id = app.createProject() { app.selectProject(id) }
        await shot("empty")
        check(records(label: "queue").isEmpty && records(label: "pause").isEmpty, "the empty project with an empty queue shows no queue pill and no Pause")
        if let b = before { app.selectProject(b) }
        app.expandedLyrics = []

        // Install sheet: A (first ACE-Step model), B (second), D (not enough disk).
        let emptyModels = root.deletingLastPathComponent().appendingPathComponent("models-empty-\(UUID().uuidString)")
        try? fm.createDirectory(at: emptyModels, withIntermediateDirectories: true)
        app.setModelsFolder(emptyModels)
        app.openInstall(.acestep, "sft")
        app.installSheet?.freeBytes = 113_000_000_000
        await shot("install-a")
        fakeConverted(emptyModels, part: "shared", variant: nil, bits: 8)
        fakeConverted(emptyModels, part: "dit", variant: "sft", bits: 8)
        app.refreshStatus()
        app.openInstall(.acestep, "turbo")
        app.installSheet?.freeBytes = 113_000_000_000
        await shot("install-b")
        try? fm.removeItem(at: ModelLayout.familyDir(emptyModels))
        app.refreshStatus()
        app.openInstall(.acestep, "sft")
        app.installSheet?.freeBytes = 21_000_000_000
        await shot("install-d")
        app.install()
        check(app.installSheet?.message?.contains("Not enough space") == true && app.installSheet?.isInstalling == false,
              "Install with too little disk is refused before anything is downloaded: \(app.installSheet?.message ?? "-")")
        app.installSheet = nil

        // Install sheet E: Stable Audio 3 is licence-gated. No token (Install says what is missing and outlines the field), the
        // licence refused (403), access confirmed.
        let tokenStore = app.tokens as? MemoryTokenStore
        let savedToken = tokenStore?.token
        tokenStore?.token = nil
        app.refreshStatus()
        app.openInstall(.stableaudio3, "medium")
        app.installSheet?.freeBytes = 113_000_000_000
        check(app.installSheet?.gate != nil, "Stable Audio 3 with nothing on disk and no local cache is gated")
        await shot("sheet-e-notoken")
        check(!records(label: "check access").isEmpty, "the sheet draws the Check access button")
        app.install()
        check(app.installSheet?.tokenOutlined == true && app.installSheet?.isInstalling == false && app.installSheet?.accessState == .noToken,
              "Install without a token stays clickable, says what is missing and outlines the token field")
        await shot("sheet-e-install-notoken")
        tokenStore?.token = "hf_test"
        app.installSheet?.accessState = .licenceNotAccepted; app.installSheet?.tokenOutlined = true
        await shot("sheet-e-403")
        app.installSheet?.accessState = .ok; app.installSheet?.tokenOutlined = false
        await shot("sheet-e-ok")
        tokenStore?.token = savedToken
        app.installSheet = nil
        app.setModelsFolder(nil)
        try? fm.removeItem(at: emptyModels)

        // Settings window, both enhancer states (the main window's views are removed first so only its controls are measured).
        window.contentView = NSView()
        await settle(0.3)
        // A second model over the same scratch library, its settings file saying the enhancer is installed.
        writeFakeRewriter(models: QMCCore.Settings.load(from: paths.settingsURL).modelsURL(in: paths))
        let sApp = AppModel(paths: paths, engineURL: nil, tokens: MemoryTokenStore(token: "hf_test"), startTimers: false)
        let sw = VerifyWindow(contentRect: NSRect(x: 0, y: 0, width: 680, height: 620), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        sw.title = "Settings"
        sw.appearance = NSAppearance(named: .darkAqua)
        sw.backgroundColor = NSColor(red: 0.082, green: 0.106, blue: 0.141, alpha: 1)
        let host = NSHostingView(rootView: SettingsView(app: sApp))
        sw.contentView = host
        sw.makeKeyAndOrderFront(nil)
        func shotSettings(_ name: String) async {
            let fit = host.fittingSize
            sw.setFrame(NSRect(x: 60, y: 60, width: 680, height: fit.height + 28), display: true)
            await settle(0.8)
            png(of: sw, to: out.appendingPathComponent("\(name).png"))
            record(name)
            print("shot \(name) 680x\(Int(sw.frame.height))")
        }
        await shotSettings("settings-window")
        check(!records(label: "remove enhancer").isEmpty && records(label: "install enhancer").isEmpty, "Settings, enhancer installed: Remove is drawn, Install is not")
        sApp.removeEnhancer()
        await shotSettings("settings-window-absent")
        check(!records(label: "install enhancer").isEmpty && records(label: "remove enhancer").isEmpty, "Settings, enhancer absent: Install is drawn, Remove is not")
        (sApp.tokens as? MemoryTokenStore)?.token = nil
        sApp.refreshStatus()
        await shotSettings("settings-window-notoken")
        sApp.shutdown()
        sw.orderOut(nil)
        sw.contentView = NSView()

        // ~2800 pt wide.
        app.toast = nil
        show(app, w: 2800, h: 1200)
        await shot("main-wide", w: 2800, h: 1200)
        let wideEntry = records(label: "entry.first").first?.frame.width ?? 0
        print("feed entry width at 2800 pt: \(wideEntry)")
        check(wideEntry > 0 && wideEntry <= Double(1100) + 0.5, "the entry follows the mockup's 1100 pt cap at 2800 pt (\(wideEntry))")

        try? controlLog.joined(separator: "\n\n").write(to: out.appendingPathComponent("controls.txt"), atomically: true, encoding: .utf8)
        print("controls measured: \(totalControls); not 32/28: \(badControls.count)")
        for b in badControls { print("  BAD \(b)") }
        check(badControls.isEmpty, "every control height is 32 or 28 pt (\(totalControls) controls in \(controlLog.count) states)")
        let engineBefore = app.engineProcessID
        app.shutdown()
        print("engine pid at quit: \(engineBefore.map(String.init) ?? "none")")
        if let pid = engineBefore {
            try? await Task.sleep(nanoseconds: 500_000_000)
            check(kill(pid, 0) != 0, "the engine process \(pid) is gone after shutdown")
        }
        print(failures.isEmpty ? "ALL CHECKS PASSED" : "FAILURES: \(failures.count)")
    }

    // MARK: Behaviours (not visible in a capture)

    func behaviours() async {
        let take = app.entries.prefix(3).flatMap(\.takes).first { $0.status == .done }!
        let entry = app.entries.first { $0.takes.contains { $0.id == take.id } }!
        let proj = app.projects.first!
        app.hoveredTakeID = nil; app.hoveredEntryID = nil; app.hoveredProjectID = nil
        await settle(0.5)
        check(records(label: "take.finder.\(take.id)").isEmpty && records(label: "reuse prompt").isEmpty && records(label: "project.rename").isEmpty,
              "without hover no take / entry / project actions are shown")
        app.hoveredTakeID = take.id; app.hoveredEntryID = entry.id; app.hoveredProjectID = proj.id
        await settle(0.5)
        check(!records(label: "take.finder.\(take.id)").isEmpty && !records(label: "take.delete.\(take.id)").isEmpty, "hovering a take reveals Show in Finder and Delete")
        check(!records(label: "reuse prompt").isEmpty && !records(label: "reuse settings").isEmpty && !records(label: "delete request").isEmpty,
              "hovering an entry reveals Reuse prompt / Reuse settings / Delete")
        check(!records(label: "project.rename").isEmpty && !records(label: "project.delete").isEmpty, "hovering a project reveals rename and delete")
        for r in ControlFrameRegistry.shared.records.values where r.label.hasPrefix("take.finder") || r.label == "reuse prompt" || r.label == "project.rename" {
            check(ControlFrameRegistry.allowedHeights.contains(r.frame.height.rounded()), "hover action '\(r.label)' is \(r.frame.height) pt (S = 28)")
        }
        app.hoveredTakeID = nil; app.hoveredEntryID = nil; app.hoveredProjectID = nil

        app.draft.bpmText = "92"; app.draft.key = "D minor"; app.draft.language = "en"; app.draft.lengthText = "3:00"
        app.selectModel(.heartmula, "happy-new-year")
        let d = app.makeDraftRequest()
        check(app.draft.bpmText == "92" && app.draft.key == "D minor" && app.draft.language == "en", "greyed fields keep their value on HeartMuLa")
        check(d.bpm == nil && d.key.isEmpty && d.language.isEmpty, "…and are not sent to a model that cannot use them")
        app.selectModel(.stableaudio3, "medium")
        check(app.makeDraftRequest().bpm == 92 && app.makeDraftRequest().language.isEmpty, "Stable Audio 3 sends tempo and key, not language")
        let lyricsBefore = app.draft.lyrics
        check(app.lyricsGreyed && app.draft.lyrics == lyricsBefore && app.makeDraftRequest().lyrics.isEmpty, "lyrics with an instrumental-only model: kept, greyed, not sent")
        app.selectModel(.acestep, "sft")
        check(app.draft.bpmText == "92" && app.draft.key == "D minor" && !app.lyricsGreyed, "values are still there after switching back")

        let p = app.dragProvider(for: take)
        let url = app.audioURL(take)!
        let provided: URL? = await withCheckedContinuation { c in
            p.loadItem(forTypeIdentifier: "public.file-url", options: nil) { item, _ in
                if let d = item as? Data { c.resume(returning: URL(dataRepresentation: d, relativeTo: nil)) }
                else if let u = item as? URL { c.resume(returning: u) } else { c.resume(returning: nil) }
            }
        }
        check(provided != nil && provided!.standardizedFileURL.path == url.standardizedFileURL.path,
              "dragging a take provides the URL of its audio file (\(url.lastPathComponent); provider gave \(provided?.lastPathComponent ?? "nil"))")

        let wasPlaying = app.player.isPlaying
        check(!app.handleKey(character: " ", firstResponder: NSTextView()) && app.player.isPlaying == wasPlaying, "Space is ignored while a text view has focus")
        check(!app.handleKey(character: " ", firstResponder: NSTextField()) && app.player.isPlaying == wasPlaying, "Space is ignored while a text field has focus")
        check(app.handleKey(character: " ", firstResponder: nil) && app.player.isPlaying != wasPlaying, "Space toggles the player otherwise")
        if app.player.isPlaying != wasPlaying { app.player.toggle() }
        if !app.player.isPlaying { app.player.play() }

        app.resizeRail(to: 5000); let hi = app.railWidth
        app.resizeRail(to: 10); let lo = app.railWidth
        app.resizeRail(to: 312); app.commitRail()
        let saved = UIPrefs.load(from: app.paths.root.appendingPathComponent("ui.json")).railWidth
        check(hi == 420 && lo == 220 && saved == 312, "rail width is clamped (\(lo)…\(hi)) and remembered (ui.json: \(saved))")
        app.resetRail()
        check(app.railWidth == 280 && UIPrefs.load(from: app.paths.root.appendingPathComponent("ui.json")).railWidth == 280, "resetting the rail returns to 280 and is remembered")
        await settle(0.5)

        let measured = ControlFrameRegistry.shared.records.values.filter { ["button", "icon", "segmented", "stepper"].contains($0.kind) }
        let noPointer = measured.filter { !$0.pointer }
        print("pointer: \(measured.count - noPointer.count) of \(measured.count) buttons/icons/segmented/steppers have the pointing hand; without (disabled): \(noPointer.map(\.label))")
        check(measured.count > 10, "controls report their cursor (\(measured.count) measured)")
    }
}

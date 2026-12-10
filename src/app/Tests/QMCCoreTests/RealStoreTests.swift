import Foundation
import QuantumModels
import QuantumStore
import XCTest
@testable import QMCCore

/// OPT-IN, real network, real GPU: QMC's own `ModelSource` / `AppModels` install the real models into a scratch store, and the real
/// `qmc-engine --serve` renders through QMC's `Queue` + `StoreJobModels` (the job the app builds). Every test skips unless
/// `QMC_REAL_STORE=1`. Env: `QP_STORE_ROOT` (scratch store, required, never the dev store), `QMC_ENGINE_PATH` (release engine),
/// `QMC_MM_SYNTH` (MiniMax), `QMC_REAL_OUT` (output folder, default `build/agents/a3/renders`).
/// Run one test at a time through `scripts/swift-test-guarded.sh --filter RealStoreTests/<name>`.
@MainActor
final class RealStoreTests: XCTestCase {
    private var env: [String: String] { ProcessInfo.processInfo.environment }

    private func requireOptIn() throws {
        try XCTSkipUnless(env["QMC_REAL_STORE"] == "1", "set QMC_REAL_STORE=1 (real downloads and GPU)")
        let root = try XCTUnwrap(env[StoreLocation.environmentKey], "QP_STORE_ROOT must name the scratch store")
        let path = URL(fileURLWithPath: root).standardized.path
        // Safety guard: the legacy development store literal stays here on purpose; the scratch root must never be it,
        // nor the resolved per-user default.
        XCTAssertNotEqual(path, "$QUANTUM_DEV_DATA/QuantumStore", "never the dev store")
        XCTAssertNotEqual(path, StoreLocation.resolve(environment: [:]).standardized.path, "never the per-user store")
    }

    private var outDir: URL {
        URL(fileURLWithPath: env["QMC_REAL_OUT"] ?? FileManager.default.currentDirectoryPath + "/../../build/agents/a3/renders", isDirectory: true).standardized
    }
    private func log(_ s: String) {
        print("A3| " + s)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let f = outDir.deletingLastPathComponent().appendingPathComponent("real-store.log")
        if let h = try? FileHandle(forWritingTo: f) { h.seekToEndOfFile(); h.write(Data((s + "\n").utf8)); try? h.close() }
        else { try? (s + "\n").write(to: f, atomically: true, encoding: .utf8) }
    }

    private func blobBytes(_ source: ModelSource) -> Int64 {
        let dir = source.storeRoot.appendingPathComponent("blobs", isDirectory: true)
        let keys: [URLResourceKey] = [.fileSizeKey, .isRegularFileKey]
        guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: keys) else { return 0 }
        var n: Int64 = 0
        for case let u as URL in e {
            if let v = try? u.resourceValues(forKeys: Set(keys)), v.isRegularFile == true { n += Int64(v.fileSize ?? 0) }
        }
        return n
    }

    private func leaseFiles(_ source: ModelSource) -> [String] {
        let dir = source.storeRoot.appendingPathComponent("leases", isDirectory: true)
        return ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).filter { !$0.hasPrefix(".") }
    }

    // MARK: installs

    /// Installs the six rows at q8 (native where the row has only that) through the Models controller, accepting a click-through licence.
    func testInstallEverything() async throws {
        try requireOptIn()
        let source = ModelSource.standard(env: env)
        await source.start()
        let models = source.models
        XCTAssertNotNil(models.catalogue, "the catalogue could not be fetched")
        var totalDownloaded: Int64 = 0
        for id in ["acestep-15-xl-turbo", "acestep-15-xl-sft", "sa3-medium", "HeartMuLa", "minimax-music3-gguf", "gemma-4-e4b-it"] {
            let row = try XCTUnwrap(models.row(id), "no Models row \(id)")
            let v: QuantumStore.Variant = row.variants.contains(.q8) ? .q8 : (row.variants.first ?? .native)
            models.select(id, v)
            let expected = row.modelIds.reduce(Int64(0)) { sum, mid in
                let mv: QuantumStore.Variant = mid == "heartmula-tokenizer" ? .native : v
                return sum + (models.catalogue?.models.first { $0.modelId == mid }?.variants[mv.rawValue].flatMap { $0.totalBytes ?? $0.estimatedBytes } ?? 0)
            }
            let before = blobBytes(source), t0 = Date()
            models.get(id)
            if models.licenseRequest == nil && !models.isInstalling {
                // the licence sheet content loads asynchronously
                for _ in 0..<200 where models.licenseRequest == nil && !models.isInstalling { try await Task.sleep(nanoseconds: 50_000_000) }
            }
            if models.licenseRequest != nil { log("licence click-through accepted for \(id) (test only)"); models.acceptLicense() }
            await models.waitForInstall()
            await source.refreshInstalled()
            let got = blobBytes(source) - before
            totalDownloaded += got
            log("install \(id) variant=\(v.rawValue) catalogueBytes=\(expected) downloadedBytes=\(got) seconds=\(Int(Date().timeIntervalSince(t0))) models=\(row.modelIds)")
            for mid in row.modelIds { XCTAssertNotNil(source.installedVariants[mid], "\(mid) not installed after install: \(String(describing: models.activities[id]))") }
        }
        log("install total downloadedBytes=\(totalDownloaded) storeBlobBytes=\(blobBytes(source)) installed=\(source.installedVariants.mapValues(\.rawValue))")
        XCTAssertEqual(Set(source.installedVariants.keys), Set(["acestep-15-xl-turbo", "acestep-15-xl-sft", "sa3-medium", "heartmula-3b", "heartmula-tokenizer", "minimax-music3-gguf", "gemma-4-e4b-it"]))
    }

    // MARK: renders

    func testRenderAceTurbo() async throws { try await render(.acestep, "turbo", "ace-turbo", instrumental: false) }
    func testRenderAceSFT() async throws { try await render(.acestep, "sft", "ace-sft", instrumental: false) }
    func testRenderSA3() async throws { try await render(.stableaudio3, nil, "sa3", instrumental: true) }
    func testRenderHeartMuLa() async throws { try await render(.heartmula, nil, "heartmula", instrumental: false) }
    func testRenderMiniMax() async throws { try await render(.minimax3, nil, "minimax", instrumental: true) }

    private func engineHost() throws -> EngineHost {
        let path = try XCTUnwrap(env["QMC_ENGINE_PATH"], "QMC_ENGINE_PATH = the release qmc-engine")
        var e: [String: String] = [:]
        if let s = env["QMC_MM_SYNTH"] { e["QMC_MM_SYNTH"] = s }
        if let m = env["QMC_MLX_METALLIB"] { e["QMC_MLX_METALLIB"] = m }
        return EngineHost(config: .init(executable: URL(fileURLWithPath: path), environment: e,
                                        logURL: outDir.deletingLastPathComponent().appendingPathComponent("engine-stderr.log"), readyTimeout: 120))
    }

    final class Recording: EngineRunner, @unchecked Sendable {
        let host: EngineHost
        let lock = NSLock()
        var events: [EngineEvent] = []
        var outcome: GenerateOutcome?
        var seconds = 0.0
        init(_ h: EngineHost) { host = h }
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            let t0 = Date()
            let o = await host.generate(cmd) { ev in self.lock.withLock { self.events.append(ev) }; onEvent(ev) }
            lock.withLock { outcome = o; seconds = Date().timeIntervalSince(t0) }
            return o
        }
        func cancel(id: String) { host.cancel(id: id) }
    }

    private func render(_ family: Family, _ variant: String?, _ tag: String, instrumental: Bool) async throws {
        try requireOptIn()
        let source = ModelSource.standard(env: env)
        await source.start()
        let need = ModelNeed.music(family: family, variant: variant)
        XCTAssertTrue(source.isInstalled(need), "not installed: \(source.missing(need))")
        let root = outDir.appendingPathComponent(tag, isDirectory: true)
        try? FileManager.default.removeItem(at: root)
        let store = try Store(paths: Paths(root: root))
        let host = try engineHost()
        let runner = Recording(host)
        let q = try Queue(store: store, runner: runner, models: StoreJobModels(source))
        let pid = try store.createProject(title: "A3 \(tag)", id: "a3-\(tag)").id
        var draft = DraftRequest(family: family, variant: variant, prompt: "calm piano and strings, slow, warm", instrumental: instrumental, duration: 20, takes: 1)
        if !instrumental && family != .stableaudio3 { draft.lyrics = "[verse]\nsoft light over the water\n[chorus]\nwe are carried home" }
        let t0 = Date()
        let req = try q.enqueue(projectID: pid, draft: draft, format: .wav, seeds: [1234])
        let idle = await q.waitUntilIdle(timeout: 1500)
        XCTAssertTrue(idle)
        while q.runningRequestID != nil { try await Task.sleep(nanoseconds: 100_000_000) }
        let wall = Date().timeIntervalSince(t0)
        let takes = try store.takes(requestID: req.id)
        let outcome = runner.lock.withLock { runner.outcome }
        var line = "render \(tag) family=\(family.rawValue) variant=\(variant ?? "-") wall=\(String(format: "%.1f", wall))s outcome=\(String(describing: outcome))"
        for t in takes {
            let url = root.appendingPathComponent("audio/\(t.id).wav")
            let d = Self.wavDuration(url)
            let dest = outDir.appendingPathComponent("\(tag)-seed1234.wav")
            try? FileManager.default.removeItem(at: dest); try? FileManager.default.copyItem(at: url, to: dest)
            line += " take=\(t.status.rawValue) file=\(dest.path) wavSeconds=\(d.map { String(format: "%.2f", $0) } ?? "nil")"
            XCTAssertNotNil(d)
        }
        log(line)
        log("render \(tag) events: " + runner.lock.withLock { runner.events }.map { String(describing: $0) }.filter { $0.hasPrefix("done") || $0.hasPrefix("take") || $0.hasPrefix("error") }.joined(separator: " | "))
        guard case .done = outcome else { XCTFail("not done: \(String(describing: outcome))"); await source.warm.releaseAll(); await host.stopAndWait(); return }
        // The lease: held while the engine keeps the weights, released when it is gone.
        log("render \(tag) leases while engine warm: warm.held=\(source.warm.heldCount) leaseFiles=\(leaseFiles(source))")
        await host.stopAndWait()
        source.warm.engineGone()
        await source.warm.releaseAll()
        let left = leaseFiles(source)
        log("render \(tag) leases after release: \(left)")
        XCTAssertTrue(left.isEmpty, "leases left: \(left)")
    }

    // MARK: enhance

    final class Box: @unchecked Sendable {
        private let l = NSLock(); private var v: EngineEvent?
        func set(_ e: EngineEvent) { l.withLock { v = e } }
        var get: EngineEvent? { l.withLock { v } }
    }

    func testEnhance() async throws {
        try requireOptIn()
        let source = ModelSource.standard(env: env)
        await source.start()
        XCTAssertTrue(source.isInstalled(.rewriter))
        let host = try engineHost()
        let jobs = StoreJobModels(source)
        let handle = try await jobs.beginRewriter()
        let cmd = EnhanceCommand(id: "a3-enhance", weights: handle.weights, target: .acestep, prompt: "calm piano and strings, slow, warm", instrumental: true, hasLyrics: false)
        let t0 = Date()
        let box = Box()
        let outcome = await host.enhance(cmd) { ev in if case .enhanced = ev { box.set(ev) } }
        let wall = Date().timeIntervalSince(t0)
        log("enhance (host) wall=\(String(format: "%.1f", wall))s outcome=\(outcome) result=\(String(describing: box.get))")
        guard case .done = outcome, case .enhanced(_, let text, _, _, _, _)? = box.get else { XCTFail("enhance failed: \(outcome)"); await handle.end(outcome); await host.stopAndWait(); source.warm.engineGone(); await source.warm.releaseAll(); return }
        XCTAssertFalse(text.isEmpty)
        await handle.end(outcome)
        await host.stopAndWait()
        source.warm.engineGone(); await source.warm.releaseAll()
        // The same job once more (greedy, seed 1: the engine's deterministic mode) against a raw engine process, to read the terminal `done`
        // (peakMemoryGB, peakFootprintGB) that the host drops, and the process footprint before / after / after unload.
        let handle2 = try await jobs.beginRewriter()
        let cmdFile = outDir.deletingLastPathComponent().appendingPathComponent("enhance-cmd.json")
        let json = EnhanceCommand(id: "a3-enhance-raw", weights: handle2.weights, target: .acestep, prompt: "calm piano and strings, slow, warm", instrumental: true, hasLyrics: false, greedy: true, seed: 1).json()
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: cmdFile)
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        p.arguments = [env["QMC_ENHANCE_RAW"] ?? "", try XCTUnwrap(env["QMC_ENGINE_PATH"]), cmdFile.path]
        let out = Pipe(); p.standardOutput = out
        try p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        log("enhance raw exit=\(p.terminationStatus) \(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))")
        XCTAssertEqual(p.terminationStatus, 0)
        await handle2.end(.died(reason: "raw run finished", exitCode: nil, signal: nil))
        source.warm.engineGone(); await source.warm.releaseAll()
        let left = leaseFiles(source)
        log("enhance leases after release: \(left)")
        XCTAssertTrue(left.isEmpty)
    }

    // MARK: WAV header

    /// Duration in seconds from a RIFF/WAVE header (data chunk size / byte rate); nil when it is not a WAV.
    static func wavDuration(_ url: URL) -> Double? {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? h.close() }
        let head = h.readData(ofLength: 4096)
        guard head.count > 44, String(decoding: head[0..<4], as: UTF8.self) == "RIFF", String(decoding: head[8..<12], as: UTF8.self) == "WAVE" else { return nil }
        func u32(_ o: Int) -> Int { Int(head[o]) | Int(head[o + 1]) << 8 | Int(head[o + 2]) << 16 | Int(head[o + 3]) << 24 }
        var o = 12, byteRate = 0
        while o + 8 <= head.count {
            let id = String(decoding: head[o..<o + 4], as: UTF8.self), size = u32(o + 4)
            if id == "fmt " { byteRate = u32(o + 16) }
            if id == "data" {
                let total = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
                let n = (size == 0 || size == 0xFFFF_FFFF || o + 8 + size > total) ? total - (o + 8) : size
                return byteRate > 0 ? Double(n) / Double(byteRate) : nil
            }
            o += 8 + size + (size & 1)
        }
        return nil
    }
}

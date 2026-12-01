import XCTest
@testable import QMCCore

/// The protocol as the real engine speaks it (`real-engine-session.jsonl`: recorded from `qmc-engine --serve` on the converted
/// fixtures: a 2-take generate with the planner, a cancelled generate, errors, an unload, and a real `convert`).
final class RealProtocolTests: XCTestCase {
    static var lines: [String] {
        let u = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("real-engine-session.jsonl")
        return ((try? String(contentsOf: u, encoding: .utf8)) ?? "").split(separator: "\n").map(String.init)
    }

    func testEveryEventOfTheRealSessionIsParsed() throws {
        let lines = Self.lines
        XCTAssertGreaterThan(lines.count, 700)
        var kinds: [String: Int] = [:]
        for l in lines {
            let name = (try JSONSerialization.jsonObject(with: Data(l.utf8)) as! [String: Any])["event"] as! String
            let ev = EngineEventParser.parse(l)
            XCTAssertNotNil(ev, "not parsed: \(l.prefix(120))")
            kinds[name, default: 0] += 1
        }
        for k in ["ready", "loading", "loaded", "stage", "progress", "planned", "take", "done", "convert_progress", "converted",
                  "cancelled", "error", "unloaded"] {
            XCTAssertGreaterThan(kinds[k] ?? 0, 0, "the recorded session has no \(k)")
        }
        let events = lines.compactMap(EngineEventParser.parse)
        guard case .ready(let proto, _, let fams) = events[0] else { return XCTFail("first line is ready") }
        XCTAssertEqual(proto, 1); XCTAssertEqual(fams, ["acestep"])
        // plan progress carries no take (and steps 0 while unknown)
        let plan = events.compactMap { e -> (Int?, Int, Int)? in if case .progress(_, let t, "plan", let s, let n) = e { return (t, s, n) }; return nil }
        XCTAssertFalse(plan.isEmpty)
        XCTAssertTrue(plan.allSatisfy { $0.0 == nil })
        // done carries the kernel footprint peak
        let done = events.compactMap { e -> Double? in if case .done(_, _, _, let f) = e { return f }; return nil }
        XCTAssertEqual(done.count, 1); XCTAssertGreaterThan(done[0], 1)
        // convert events
        let cp = events.compactMap { e -> (String, Int, Int, Int64)? in
            if case .convertProgress(_, let c, let t, let n, let b) = e { return (c, t, n, b) }; return nil }
        XCTAssertGreaterThan(cp.count, 100)
        XCTAssertTrue(cp.allSatisfy { $0.2 > 0 && $0.1 <= $0.2 })
        XCTAssertTrue(events.contains { if case .converted(_, _, let bytes, _, _, let f) = e2(e: $0) { return bytes > 0 && f != nil }; return false })
        // the planned meta is the lyrics-bearing object
        guard let meta = events.compactMap({ e -> JSONObject? in if case .planned(_, let m) = e { return m }; return nil }).first else { return XCTFail("planned") }
        XCTAssertNotNil(meta["lyrics"]?.stringValue)
        XCTAssertNotNil(meta["bpm"]); XCTAssertNotNil(meta["key"])
        // error events keep their code
        let codes = events.compactMap { e -> String? in if case .error(_, let c, _, _) = e { return c }; return nil }
        XCTAssertFalse(codes.isEmpty)
    }
    private func e2(e: EngineEvent) -> EngineEvent { e }

    /// The generate part of the recorded session replayed into the Queue: the real events drive take state, planned meta, outcome.
    func testReplayingTheRecordedGenerateThroughTheQueue() async throws {
        struct Replay: EngineRunner {
            let events: [EngineEvent]
            let dir: URL
            func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
                for (i, t) in cmd.takes.enumerated() { try? Support.writeWAV(to: URL(fileURLWithPath: t.out), frames: 4000 + i) { i, n in sin(Double(i) / 9) } }
                var outcome: GenerateOutcome = .died(reason: "no terminal", exitCode: nil, signal: nil)
                for ev in events {
                    var e = ev
                    switch ev {
                    case .take(_, let i, let seed, _, let s, let d, let r):
                        e = .take(id: cmd.id, take: i, seed: seed, out: cmd.takes[i].out, seconds: s, duration: d, sampleRate: r)
                    case .stage(_, let s, let t): e = .stage(id: cmd.id, stage: s, take: t)
                    case .planned(_, let m): e = .planned(id: cmd.id, meta: m)
                    case .done(_, let s, let m, let f): e = .done(id: cmd.id, seconds: s, peakMemoryGB: m, peakFootprintGB: f); outcome = .done(seconds: s, peakMemoryGB: m, peakFootprintGB: f)
                    default: break
                    }
                    onEvent(e)
                }
                return outcome
            }
            func cancel(id: String) {}
        }
        // Only the first request of the session: lines up to and including its `done`.
        var gen: [EngineEvent] = []
        for l in Self.lines {
            guard let e = EngineEventParser.parse(l) else { continue }
            if e.id == "cap-gen" { gen.append(e) }
            if case .done = e { break }
        }
        let (store, root) = try Support.makeStore()
        defer { try? FileManager.default.removeItem(at: root) }
        let q = try Queue(store: store, runner: Replay(events: gen, dir: root), weights: { _ in ["converted": "/m/dit", "shared": "/m/shared"] })
        let p = try store.createProject(title: "real")
        let r = try q.enqueue(projectID: p.id, draft: Support.draft(takes: 2, lyrics: ""), seeds: [11, 12])
        let idle = await q.waitUntilIdle(timeout: 30)
        XCTAssertTrue(idle)
        let takes = try store.takes(requestID: r.id)
        XCTAssertEqual(takes.map(\.status), [.done, .done])
        XCTAssertEqual(takes.map(\.sampleRate), [48000, 48000])
        for t in takes {
            XCTAssertNotNil(t.meta["lyrics"]?.stringValue, "the lyrics the model wrote are stored with the take")
            XCTAssertNotNil(t.meta["bpm"]?.intValue)
            XCTAssertEqual(t.meta["plannedOnce"]?.boolValue, true)
        }
        XCTAssertEqual(try store.request(id: r.id)?.status, .done)
    }
}

final class ModelStoreTests: XCTestCase {
    func testManifestDecidesWhatIsInstalledNotTheFolder() throws {
        let models = try Support.tempDir("qmc-models")
        try FileManager.default.createDirectory(at: ModelLayout.ditDir(models, variant: "turbo", bits: 8), withIntermediateDirectories: true)
        XCTAssertTrue(InstalledModels.scan(models: models).componentIDs.isEmpty, "an empty folder is not an install")
        try ModelInstallerTests.writeConverted(models, part: "shared", variant: nil, bits: 8)
        try ModelInstallerTests.writeConverted(models, part: "dit", variant: "turbo", bits: 8)
        var s = InstalledModels.scan(models: models)
        XCTAssertEqual(s.usableBits(variant: "turbo"), [8])
        XCTAssertEqual(s.componentIDs, ["acestep-shared", "acestep-turbo"])
        let w = try XCTUnwrap(s.weights(models: models, variant: "turbo"))
        XCTAssertEqual(Set(w.keys), ["converted", "shared"])
        XCTAssertNil(s.weights(models: models, variant: "sft"))
        // a file of the wrong size (an interrupted copy) invalidates the directory
        try Data(count: 3).write(to: ModelLayout.ditDir(models, variant: "turbo", bits: 8).appendingPathComponent("w.safetensors"))
        s = InstalledModels.scan(models: models)
        XCTAssertTrue(s.usableBits(variant: "turbo").isEmpty)
        // a DiT without a shared part at the same precision is not usable (the engine needs both at the same bits)
        try ModelInstallerTests.writeConverted(models, part: "dit", variant: "sft", bits: 6)
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "sft").isEmpty)
    }

    func testRemoveKeepsSharedPartsWhileAnotherVariantUsesThem() throws {
        let models = try Support.tempDir("qmc-models")
        try ModelInstallerTests.writeConverted(models, part: "shared", variant: nil, bits: 8)
        try ModelInstallerTests.writeConverted(models, part: "dit", variant: "turbo", bits: 8)
        try ModelInstallerTests.writeConverted(models, part: "dit", variant: "sft", bits: 8)
        InstalledModels.remove(variant: "turbo", models: models)
        var s = InstalledModels.scan(models: models)
        XCTAssertEqual(s.componentIDs, ["acestep-shared", "acestep-sft"], "SFT still works: the shared parts stay")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "turbo", bits: 8).path))
        let freed = InstalledModels.remove(variant: "sft", models: models)
        XCTAssertGreaterThan(freed, 0)
        s = InstalledModels.scan(models: models)
        XCTAssertTrue(s.componentIDs.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8).path), "the last variant takes the shared parts with it")
    }

    func testChangingPrecisionDropsTheOldOne() throws {
        let models = try Support.tempDir("qmc-models")
        for b in [8, 6] {
            try ModelInstallerTests.writeConverted(models, part: "shared", variant: nil, bits: b)
            try ModelInstallerTests.writeConverted(models, part: "dit", variant: "turbo", bits: b)
        }
        InstalledModels.removeOtherPrecisions(variant: "turbo", keeping: 6, models: models)
        let s = InstalledModels.scan(models: models)
        XCTAssertEqual(s.usableBits(variant: "turbo"), [6])
        XCTAssertFalse(s.shared.contains(8))
    }

    func testPrecisionRecommendationFromTheMeasuredFootprints() {
        func rec(_ v: String, _ gb: UInt64) -> ModelFootprints.Recommendation? { ModelFootprints.recommendation(variant: v, ramBytes: gb << 30) }
        XCTAssertEqual(rec("turbo", 96), .bits(8))
        XCTAssertEqual(rec("turbo", 20), .bits(8), "11.99 + 8 = 19.99 fits 20 GB")
        XCTAssertEqual(rec("sft", 20), .bits(6), "12.99 + 8 does not fit 20 GB, 11.98 + 8 does")
        XCTAssertEqual(rec("turbo", 16), .doesNotFit(peakGB: 11.98))
        XCTAssertEqual(ModelFootprints.doesNotFitSentence(peakGB: 11.98, ramBytes: 16 << 30), "needs ~12 GB plus 8 GB kept free; this Mac has 16 GB")
        XCTAssertNil(ModelFootprints.recommendation(variant: "nope", ramBytes: 96 << 30))
        // the figures are the measured file's
        let u = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("tools/bench/footprints-acestep.json")
        if let data = try? Data(contentsOf: u), let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let variants = j["variants"] as? [String: Any] {
            for v in ["turbo", "sft"] {
                let prec = ((variants[v] as? [String: Any])?["precisions"] as? [String: Any]) ?? [:]
                for b in [8, 6] {
                    let p = prec["\(b)"] as? [String: Any]
                    let peak = ((p?["generate30s"] as? [String: Any])?["peakFootprintGB"] as? NSNumber)?.doubleValue
                    let bytes = p?["convertedBytes"] as? [String: Any]
                    let f = ModelFootprints.footprint(variant: v, bits: b)
                    XCTAssertEqual(f?.peakGB, peak, "\(v) \(b)")
                    XCTAssertEqual(f?.ditBytes, (bytes?["dit"] as? NSNumber)?.int64Value)
                    XCTAssertEqual(f?.sharedBytes, (bytes?["shared"] as? NSNumber)?.int64Value)
                }
            }
        } else { XCTFail("footprints-acestep.json not found at \(u.path)") }
    }

    func testPinnedRevisionsAreFullShasAndTheCatalogueSumsTheirFiles() {
        for r in [ModelSources.aceStepRoot, ModelSources.aceStepPlanner, ModelSources.aceStepTurbo, ModelSources.aceStepSFT] {
            XCTAssertEqual(r.revision.count, 40, r.id)
            XCTAssertNotNil(r.revision.range(of: "^[0-9a-f]{40}$", options: .regularExpression))
            XCTAssertFalse(r.files.isEmpty)
        }
        XCTAssertEqual(Catalogue.component("acestep-turbo")?.downloadBytes, ModelSources.aceStepTurbo.totalBytes)
    }

    func testLocalHFCacheIsAHiddenSettingNilByDefault() throws {
        XCTAssertNil(Settings().localHFCache)
        let dir = try Support.tempDir()
        let url = dir.appendingPathComponent("settings.json")
        try Settings(localHFCache: "$QUANTUM_DEV_DATA/QMC/hf").save(to: url)
        XCTAssertEqual(Settings.load(from: url).localHFCache, "$QUANTUM_DEV_DATA/QMC/hf")
        try Data("{\"localHFCache\": 5}".utf8).write(to: url)
        XCTAssertNil(Settings.load(from: url).localHFCache)
    }
}

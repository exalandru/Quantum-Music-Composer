import XCTest
@testable import QMCCore

/// HeartMuLa 3B happy-new-year in the app: catalogue entry (the engine's contract), request mapping, the generalised installer with
/// its three repositories, the codec removal rule, and how a song the model ended early is shown.
final class HeartMuLaTests: XCTestCase {
    // Small stand-ins with the real layout: song model (shards + index + config), tokenizer repo, codec (shards + index + config).
    static let lm = ModelInstallerTests.repo("T/mula", role: "mula", rev: String(repeating: "1", count: 40), files: [
        ("config.json", 90, false), ("model-00001-of-00002.safetensors", 30_000, true),
        ("model-00002-of-00002.safetensors", 12_000, true), ("model.safetensors.index.json", 300, false)])
    static let gen = ModelInstallerTests.repo("T/gen", role: "gen", rev: String(repeating: "2", count: 40), files: [
        ("gen_config.json", 60, false), ("tokenizer.json", 700, false)])
    static let codec = ModelInstallerTests.repo("T/codec", role: "codec", rev: String(repeating: "3", count: 40), files: [
        ("config.json", 80, false), ("model-00001-of-00001.safetensors", 25_000, true), ("model.safetensors.index.json", 200, false)])
    static var sources: ModelSourceSet {
        var s = ModelInstallerTests.sources
        s.heartLM = lm; s.heartGen = gen; s.heartCodec = codec
        return s
    }
    static var fixtureBytes: Int64 { lm.totalBytes + gen.totalBytes + codec.totalBytes }

    func installer(models: URL, converter: ModelConverter, local: URL? = nil) -> ModelInstaller {
        let cfg = ModelInstaller.Config(models: models, localHFCache: local, sources: Self.sources,
                                        freeBytes: { _ in 1 << 50 }, volumeName: { _ in "Fixture" })
        return ModelInstaller(config: cfg, converter: converter)
    }

    /// A hub cache holding the three fixture repositories.
    func localCache(_ root: URL) throws -> URL {
        let cache = root.appendingPathComponent("hf-cache")
        let fm = FileManager.default
        for r in [Self.lm, Self.gen, Self.codec] {
            let base = cache.appendingPathComponent("hub/\(r.hubDirectoryName)")
            try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
            for (i, f) in r.files.enumerated() {
                let name = f.sha256 ?? "git\(i)"
                try ModelInstallerTests.content(r.id, f.path, Int(f.bytes)).write(to: base.appendingPathComponent("blobs/\(name)"))
                let link = base.appendingPathComponent("snapshots/\(r.revision)/\(f.path)")
                try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
                try fm.createSymbolicLink(atPath: link.path, withDestinationPath: String(repeating: "../", count: f.path.split(separator: "/").count + 1) + "blobs/\(name)")
            }
        }
        return cache
    }

    /// A converted HeartMuLa directory as the engine's `convert` leaves it.
    static func fakeHeart(_ models: URL, part: String, bits: Int, bytes: Int = 16) throws {
        let dir = part == "codec" ? ModelLayout.sharedDir(models, bits: bits, family: .heartmula)
            : ModelLayout.ditDir(models, variant: "happy-new-year", bits: bits)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("w.safetensors"))
        let m: [String: Any] = ["format": 1, "family": "heartmula", "part": part, "bits": part == "codec" ? 0 : bits, "group": 64,
                                "files": [["name": "w.safetensors", "bytes": bytes]]]  // P7c: the codec is unquantized, `bits` 0, shared by every LM precision
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }

    // MARK: Catalogue = the engine's contract

    func testCatalogueEntryFollowsTheEnginesContract() throws {
        let info = Catalogue.info(.heartmula)
        XCTAssertEqual(info.fields, [.lyrics, .instrumental, .duration], "no bpm / key / time signature / language")
        XCTAssertEqual(info.promptLabel, "Tags")
        XCTAssertEqual(info.promptPlaceholder, "synthwave, synthesizer, nostalgic, driving")
        XCTAssertTrue(info.promptHelp.hasPrefix("Comma-separated tags (genre, instruments, mood), not a description."))
        XCTAssertTrue(info.promptHelp.contains("instrumental is a request, not a guarantee"))
        XCTAssertEqual(info.licence.name, "Apache-2.0")
        XCTAssertNil(info.gate, "the three repositories are public")
        let v = try XCTUnwrap(Catalogue.variant(.heartmula, "happy-new-year"))
        XCTAssertEqual(v.minDuration, 1); XCTAssertEqual(v.maxDuration, 360)
        // the engine's `HeartGenerateRequest.knownParams` and ranges (src/engine PROTOCOL.md item 10)
        XCTAssertEqual(Set(v.controls.map(\.key)), ["temperature", "topK", "cfgScale"])
        func c(_ k: String) -> ParamControl { v.controls.first { $0.key == k }! }
        XCTAssertEqual([c("temperature").min, c("temperature").max], [0.1, 2])
        XCTAssertEqual([c("topK").min, c("topK").max], [1, 200]); XCTAssertEqual(c("topK").kind, .int)
        XCTAssertEqual([c("cfgScale").min, c("cfgScale").max], [1, 10])
        XCTAssertEqual(v.defaults, ["temperature": .double(1.0), "topK": .int(50), "cfgScale": .double(3.0)], "QMC 0.3 defaults")
        XCTAssertEqual(v.memoryGB, [8: 13.68, 6: 13.86]); XCTAssertTrue(v.memoryMeasured)
        XCTAssertEqual(v.components, ["heartmula-codec", "heartmula-3b-happy-new-year"])
        // three pinned repositories at P7a's revisions (40-hex commits, never `main`)
        XCTAssertEqual(ModelSources.heartMuLaLM.revision, "41d4faafc5bde6990bf8505daa70840fb3c4a3e7")
        XCTAssertEqual(ModelSources.heartMuLaCodec.revision, "58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f")
        XCTAssertEqual(ModelSources.heartMuLaGen.revision, "6f76e891c10ef8ae50fa6f2fb48fab783f3ce1d7")
        for r in [ModelSources.heartMuLaLM, ModelSources.heartMuLaCodec, ModelSources.heartMuLaGen] { XCTAssertEqual(r.revision.count, 40) }
        // download sizes are the files' sizes, nothing estimated
        let parts = Catalogue.components.filter { $0.id.hasPrefix("heartmula-") }
        XCTAssertTrue(parts.allSatisfy { !$0.approximate })
        XCTAssertEqual(parts.reduce(Int64(0)) { $0 + $1.downloadBytes },
                       ModelSources.heartMuLaLM.totalBytes + ModelSources.heartMuLaGen.totalBytes + ModelSources.heartMuLaCodec.totalBytes)
        XCTAssertEqual(Catalogue.component("heartmula-codec")?.isShared, true)
        XCTAssertEqual(Catalogue.component("heartmula-3b-happy-new-year")?.isShared, false)
    }

    func testFootprintsAreTheMeasuredJSON() throws {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        url.appendPathComponent("tools/bench/footprints-heartmula.json")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let prec = try XCTUnwrap(((json["variants"] as? [String: Any])?["happy-new-year"] as? [String: Any])?["precisions"] as? [String: [String: Any]])
        for bits in [8, 6] {
            let p = try XCTUnwrap(prec[String(bits)])
            let cb = try XCTUnwrap(p["convertedBytes"] as? [String: Any])
            let f = try XCTUnwrap(ModelFootprints.footprint(variant: "happy-new-year", bits: bits))
            XCTAssertEqual(f.ditBytes, (cb["lm"] as? NSNumber)?.int64Value, "lm \(bits)")
            XCTAssertEqual(f.sharedBytes, (cb["codec"] as? NSNumber)?.int64Value, "codec \(bits)")
            XCTAssertEqual(f.peakGB, ((p["generate120s"] as? [String: Any])?["peakFootprintGB"] as? NSNumber)?.doubleValue, "peak \(bits)")
        }
        let src = try XCTUnwrap(json["sourceBytes"] as? [String: NSNumber])
        let lmShards = ModelSources.heartMuLaLM.files.filter { $0.path.hasSuffix(".safetensors") }.reduce(Int64(0)) { $0 + $1.bytes }
        XCTAssertEqual(lmShards, src["lm"]?.int64Value)
        let codecShards = ModelSources.heartMuLaCodec.files.filter { $0.path.hasSuffix(".safetensors") }.reduce(Int64(0)) { $0 + $1.bytes }
        XCTAssertEqual(codecShards, 6_638_383_908, "the codec shards of the pinned table are the measured source bytes")
        XCTAssertEqual(codecShards, src["codec"]?.int64Value)
        XCTAssertEqual(ModelFootprints.recommendation(variant: "happy-new-year", ramBytes: 96 << 30), .bits(8))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "happy-new-year", ramBytes: 24 << 30), .bits(8), "13.68 + 8 fits 24 GB (P7c: the codec is loaded fp32, 0.6.0 measured 10.92 with a bf16 codec)")
        XCTAssertEqual(ModelFootprints.recommendation(variant: "happy-new-year", ramBytes: 16 << 30), .doesNotFit(peakGB: 13.86), "not even 6 bits leaves 8 GB free on 16 GB")
    }

    // MARK: Request mapping

    func testInvalidRangesAreCaughtByValidateBeforeTheEngine() throws {
        func d(duration: Double? = 120, params: JSONObject = [:], prompt: String = "synthwave") -> DraftRequest {
            DraftRequest(family: .heartmula, variant: "happy-new-year", prompt: prompt, lyrics: "[Verse]\nla", duration: duration, params: params)
        }
        XCTAssertTrue(Catalogue.validate(d()).isEmpty)
        XCTAssertTrue(Catalogue.validate(d(duration: 1)).isEmpty, "1 s is the engine's floor")
        XCTAssertTrue(Catalogue.validate(d(duration: 360)).isEmpty)
        XCTAssertEqual(Catalogue.validate(d(duration: 0.5)).map(\.code), [.durationTooShort])
        XCTAssertEqual(Catalogue.validate(d(duration: 361)).map(\.code), [.durationTooLong], "the engine refuses > 360 (0.3 clamped silently)")
        XCTAssertEqual(Catalogue.validate(d(prompt: "  ")).first?.message, "Write some tags first")
        for (k, v, bad) in [("topK", JSONValue.int(0), true), ("topK", .int(201), true), ("topK", .int(200), false),
                            ("cfgScale", .double(0.5), true), ("cfgScale", .double(10.5), true), ("cfgScale", .double(1), false),
                            ("temperature", .double(0.05), true), ("temperature", .double(2.1), true), ("temperature", .double(2), false)] {
            XCTAssertEqual(Catalogue.validate(d(params: [k: v])).map(\.code), bad ? [.paramOutOfRange] : [], "\(k)=\(v)")
        }
        XCTAssertEqual(Catalogue.validate(d(params: ["guidance": .double(3)])).map(\.code), [.unknownParam],
                       "the engine's key is cfgScale: `guidance` would be refused by it")
        // and the queue refuses before anything reaches the engine
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "P", id: "p")
        let q = try Queue(store: store, runner: CapturingRunner(), weights: { _ in [:] })
        XCTAssertThrowsError(try q.enqueue(projectID: p.id, draft: d(duration: 400)))
        XCTAssertThrowsError(try q.enqueue(projectID: p.id, draft: d(params: ["topK": .int(0)])))
    }

    final class CapturingRunner: EngineRunner, @unchecked Sendable {
        let lock = NSLock(); var cmds: [GenerateCommand] = []
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            lock.withLock { cmds.append(cmd) }
            return .failed(code: "runtime", message: "captured", completed: [])
        }
        func cancel(id: String) {}
    }

    /// What the queue sends: tags, the lyrics as typed, `instrumental`, a duration, the three params with their defaults — and nothing else.
    func testGenerateCommandCarriesWhatHeartMuLaTakes() async throws {
        let (store, _) = try Support.makeStore()
        let cap = CapturingRunner()
        let w = ["converted": "/m/heartmula/lm-8bit", "shared": "/m/heartmula/codec"]
        let q = try Queue(store: store, runner: cap, weights: { _ in w })
        let p = try store.createProject(title: "P", id: "p")
        let d = DraftRequest(family: .heartmula, variant: "happy-new-year", prompt: "synthwave, nostalgic", lyrics: "[Verse]\nla la",
                             instrumental: false, duration: 30, params: ["topK": .int(40)], takes: 2)
        _ = try q.enqueue(projectID: p.id, draft: d, seeds: [21, 22])
        _ = await q.waitUntilIdle()
        let j = try XCTUnwrap(cap.cmds.first).json()
        XCTAssertEqual(j["family"] as? String, "heartmula")
        XCTAssertEqual(j["weights"] as? [String: String], w)
        XCTAssertEqual(j["prompt"] as? String, "synthwave, nostalgic")
        XCTAssertEqual(j["lyrics"] as? String, "[Verse]\nla la")
        XCTAssertEqual(j["instrumental"] as? Bool, false)
        XCTAssertEqual((j["duration"] as? NSNumber)?.doubleValue, 30)
        let params = try XCTUnwrap(j["params"] as? [String: Any])
        XCTAssertEqual(params.keys.sorted(), ["cfgScale", "temperature", "topK"])
        XCTAssertEqual((params["topK"] as? NSNumber)?.intValue, 40)
        XCTAssertEqual((params["cfgScale"] as? NSNumber)?.doubleValue, 3.0)
        for k in ["bpm", "key", "timeSignature", "language", "guidance"] { XCTAssertNil(j[k], k) }
        // instrumental: the app sends the switch and the lyrics as typed; the engine substitutes its own
        let i = DraftRequest(family: .heartmula, variant: "happy-new-year", prompt: "ambient", lyrics: "[Verse]\nkept", instrumental: true, duration: 10)
        _ = try q.enqueue(projectID: p.id, draft: i, seeds: [1])
        _ = await q.waitUntilIdle()
        let j2 = try XCTUnwrap(cap.cmds.last).json()
        XCTAssertEqual(j2["instrumental"] as? Bool, true)
        XCTAssertEqual(j2["lyrics"] as? String, "[Verse]\nkept")
    }

    func testStageWordsAndTheEarlyEnd() {
        XCTAssertEqual(["encode", "generate", "decode"].map { Display.stageLabel($0) }, ["Encoding", "Composing", "Decoding"])
        // P7a: a 120 s request ended at 70.88 s
        XCTAssertEqual(Display.earlyEnd(family: .heartmula, requested: 120, actual: 70.88), "ended at 1:11 of 2:00")
        XCTAssertNil(Display.earlyEnd(family: .heartmula, requested: 30, actual: 30.08), "the engine writes whole frames, a hair over")
        XCTAssertNil(Display.earlyEnd(family: .heartmula, requested: 30, actual: 29.5), "under a second short is not an early end")
        XCTAssertNil(Display.earlyEnd(family: .heartmula, requested: nil, actual: 70), "no length asked for")
        XCTAssertNil(Display.earlyEnd(family: .acestep, requested: 120, actual: 70), "only HeartMuLa ends songs by itself")
        XCTAssertEqual(Display.earlyEnd(family: .heartmula, requested: 120, actual: 119), "ended at 1:59 of 2:00")
    }

    // MARK: Layout and installer

    func testLayoutAndManifestRules() throws {
        let models = try Support.tempDir("qmc-heart-layout")
        XCTAssertEqual(ModelLayout.ditDir(models, variant: "happy-new-year", bits: 8).path, models.appendingPathComponent("heartmula/lm-8bit").path)
        XCTAssertEqual(ModelLayout.sharedDir(models, bits: 8, family: .heartmula).path, models.appendingPathComponent("heartmula/codec").path)
        XCTAssertEqual(ModelLayout.sharedDir(models, bits: 6, family: .heartmula).path, models.appendingPathComponent("heartmula/codec").path, "one codec directory")
        XCTAssertEqual(ModelLayout.family(ofVariant: "happy-new-year"), .heartmula)
        XCTAssertEqual(ModelLayout.family(ofVariant: "medium"), .stableaudio3)
        XCTAssertEqual(ModelLayout.family(ofVariant: "turbo"), .acestep)
        try Self.fakeHeart(models, part: "lm", bits: 8)
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "happy-new-year").isEmpty, "an LM without its codec is not installed")
        try Self.fakeHeart(models, part: "codec", bits: 8)
        let s = InstalledModels.scan(models: models)
        XCTAssertEqual(s.usableBits(variant: "happy-new-year"), [8])
        XCTAssertEqual(s.componentIDs, ["heartmula-3b-happy-new-year", "heartmula-codec"])
        XCTAssertEqual(s.weights(models: models, variant: "happy-new-year"),
                       ["converted": models.appendingPathComponent("heartmula/lm-8bit").path, "shared": models.appendingPathComponent("heartmula/codec").path])
        // P7c: the codec is not tied to an LM precision (0.6.0 paired equal bits only): an LM at 6 beside the same codec is usable too
        try Self.fakeHeart(models, part: "lm", bits: 6)
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "happy-new-year"), [8, 6])
        // a codec of the 0.6.0 format (stamped with an LM's bits) is refused by the engine, so it is not an install: it is converted again
        let old = try Support.tempDir("qmc-heart-oldcodec")
        try Self.fakeHeart(old, part: "lm", bits: 8)
        try Self.fakeHeart(old, part: "codec", bits: 8)
        let dir = ModelLayout.sharedDir(old, bits: 8, family: .heartmula).appendingPathComponent(ModelLayout.manifestName)
        var mf = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: dir)) as? [String: Any])
        mf["bits"] = 8
        try JSONSerialization.data(withJSONObject: mf).write(to: dir)
        XCTAssertTrue(InstalledModels.scan(models: old).usableBits(variant: "happy-new-year").isEmpty)
    }

    func testInstallPlanListsOnlyTheFilesTheEngineReads() throws {
        let models = try Support.tempDir("qmc-heart-plan")
        let inst = installer(models: models, converter: FakeConverter())
        let plan = inst.plan(variant: "happy-new-year", bits: 8)
        XCTAssertEqual(plan.repos.map(\.id), ["T/mula", "T/gen", "T/codec"])
        XCTAssertTrue(plan.needShared && plan.needDit)
        XCTAssertEqual(plan.fetchBytes, Self.fixtureBytes)
        let f = try XCTUnwrap(ModelFootprints.footprint(variant: "happy-new-year", bits: 8))
        XCTAssertEqual(plan.convertedBytes, f.ditBytes + f.sharedBytes)
        // the pinned table lists exactly what `convert --family heartmula` opens: no README, no .gitattributes
        for r in [ModelSources.heartMuLaLM, ModelSources.heartMuLaCodec, ModelSources.heartMuLaGen] {
            XCTAssertFalse(r.files.contains { $0.path == "README.md" || $0.path == ".gitattributes" })
        }
        XCTAssertEqual(ModelSources.heartMuLaGen.files.map(\.path), ["gen_config.json", "tokenizer.json"])
        // codec installed at 8: an 8-bit LM needs only the song model and the tokenizer
        try Self.fakeHeart(models, part: "codec", bits: 8)
        let lmOnly = inst.plan(variant: "happy-new-year", bits: 8)
        XCTAssertEqual(lmOnly.repos.map(\.id), ["T/mula", "T/gen"])
        XCTAssertEqual(lmOnly.convertedBytes, f.ditBytes)
        // P7c: the one codec serves the 6-bit LM as well: a 6-bit install needs the song model and the tokenizer, not the codec again
        let six = inst.plan(variant: "happy-new-year", bits: 6)
        XCTAssertFalse(six.needShared)
        XCTAssertEqual(six.repos.map(\.id), ["T/mula", "T/gen"])
        XCTAssertEqual(six.convertedBytes, try XCTUnwrap(ModelFootprints.footprint(variant: "happy-new-year", bits: 6)).ditBytes)
        try Self.fakeHeart(models, part: "lm", bits: 8)
        XCTAssertTrue(inst.plan(variant: "happy-new-year", bits: 8).repos.isEmpty)
    }

    func testPinnedFileTableMatchesTheLocalHubCache() throws {
        let cache = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QMC/hf", isDirectory: true)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: cache.appendingPathComponent("hub/models--HeartMuLa--HeartMuLaGen").path),
                          "no local Hugging Face cache with HeartMuLa on this machine")
        let models = try Support.tempDir("qmc-heart-pinned")
        var cfg = ModelInstaller.Config(models: models, localHFCache: cache)
        cfg.sources = .pinned
        let plan = ModelInstaller(config: cfg, converter: FakeConverter()).plan(variant: "happy-new-year", bits: 8)
        let all = ModelSources.heartMuLaLM.files.count + ModelSources.heartMuLaCodec.files.count + ModelSources.heartMuLaGen.files.count
        XCTAssertEqual(plan.localFiles, all, "every pinned file is in the cache at its exact size and oid")
        XCTAssertEqual(plan.fetchBytes, 0)
    }

    func testInstallFromALocalSourceDownloadsNothingAndConvertsBothParts() async throws {
        let root = try Support.tempDir("qmc-heart-local")
        let models = root.appendingPathComponent("models")
        let cache = try localCache(root)
        let fake = FakeConverter()
        let inst = installer(models: models, converter: fake, local: cache)
        FixtureHF.reset { _ in .init(status: 500) }
        let plan = try await inst.install(variant: "happy-new-year", bits: 8) { _ in }
        XCTAssertEqual(inst.bytesDownloaded, 0)
        XCTAssertEqual(inst.bytesFromLocal, Self.fixtureBytes)
        XCTAssertTrue(FixtureHF.seen.isEmpty)
        XCTAssertEqual(plan.localFiles, Self.lm.files.count + Self.gen.files.count + Self.codec.files.count)
        XCTAssertEqual(fake.commands.map(\.part), ["codec", "lm"])
        for c in fake.commands {
            XCTAssertEqual(c.family, .heartmula)
            XCTAssertEqual(c.weights.keys.sorted(), ["codec", "gen", "mula"])
            XCTAssertTrue(c.weights["mula"]!.hasSuffix("/models--T--mula/snapshots/\(Self.lm.revision)"), c.weights["mula"]!)
            XCTAssertTrue(c.weights["codec"]!.hasSuffix("/models--T--codec/snapshots/\(Self.codec.revision)"))
            XCTAssertTrue(c.weights["gen"]!.hasSuffix("/models--T--gen/snapshots/\(Self.gen.revision)"))
            let j = c.json()
            XCTAssertEqual(j["family"] as? String, "heartmula")
            XCTAssertNil(j["variant"]); XCTAssertEqual(j["bits"] as? Int, 8)
        }
        XCTAssertEqual(fake.commands.map(\.out), [models.appendingPathComponent("heartmula/codec").path, models.appendingPathComponent("heartmula/lm-8bit").path])
        // the codec part sees the codec files, the LM part the song model + tokenizer, through the links
        XCTAssertEqual(fake.seenWeightSizes[0]["codec"], Self.codec.totalBytes)
        XCTAssertEqual(fake.seenWeightSizes[1]["mula"], Self.lm.totalBytes)
        XCTAssertEqual(fake.seenWeightSizes[1]["gen"], Self.gen.totalBytes)
        let state = InstalledModels.scan(models: models)
        XCTAssertEqual(state.usableBits(variant: "happy-new-year"), [8])
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: cache.appendingPathComponent("hub/models--T--mula/snapshots/\(Self.lm.revision)/config.json").path),
                      "the local source is untouched")
    }

    /// P7c: the codec is one part shared by every LM precision (the engine no longer pairs equal `bits`): the other precision converts only the LM.
    func testInstallingTheOtherPrecisionConvertsOnlyTheLM() async throws {
        let root = try Support.tempDir("qmc-heart-other")
        let models = root.appendingPathComponent("models")
        let cache = try localCache(root)
        let fake = FakeConverter()
        let inst = installer(models: models, converter: fake, local: cache)
        try await inst.install(variant: "happy-new-year", bits: 8) { _ in }
        try await inst.install(variant: "happy-new-year", bits: 6) { _ in }
        XCTAssertEqual(fake.commands.map(\.part), ["codec", "lm", "lm"], "the codec is converted once")
        XCTAssertEqual(fake.commands.map(\.bits), [8, 8, 6])
        let s = InstalledModels.scan(models: models)
        XCTAssertEqual(s.usableBits(variant: "happy-new-year"), [8, 6], "both LM directories, one codec")
        XCTAssertTrue(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "happy-new-year", bits: 8).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 6, family: .heartmula).path))
        // an install that is already complete does nothing
        try await inst.install(variant: "happy-new-year", bits: 6) { _ in }
        XCTAssertEqual(fake.commands.count, 3)
    }

    func testCodecIsRemovedOnlyWhenNoLMRemains() throws {
        let models = try Support.tempDir("qmc-heart-remove")
        try Self.fakeHeart(models, part: "codec", bits: 8)
        try Self.fakeHeart(models, part: "lm", bits: 8)
        try Self.fakeHeart(models, part: "lm", bits: 6)    // a second precision on disk
        try Support.fakeSA3(models, part: "shared", bits: 8)   // another family's part must never be touched
        let codec = ModelLayout.sharedDir(models, bits: 8, family: .heartmula)
        // dropping the 6-bit LM (keeping 8): the codec stays, with the LM that uses it
        InstalledModels.removeOtherPrecisions(variant: "happy-new-year", keeping: 8, models: models)
        XCTAssertTrue(FileManager.default.fileExists(atPath: codec.path), "the kept precision's LM needs the codec")
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "happy-new-year"), [8])
        // removing a precision while another LM remains keeps the codec
        try Self.fakeHeart(models, part: "lm", bits: 6)
        let freedPartial = InstalledModels.removeOtherPrecisions(variant: "happy-new-year", keeping: 6, models: models)
        XCTAssertGreaterThan(freedPartial, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: codec.path), "an LM directory remains")
        // the last LM goes: the codec goes with it
        let freed = InstalledModels.remove(variant: "happy-new-year", models: models)
        XCTAssertGreaterThan(freed, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: codec.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "happy-new-year", bits: 6).path))
        XCTAssertTrue(InstalledModels.scan(models: models).sharedSA3 == [8], "Stable Audio 3's shared part stays")
    }

    func testImportedLegacyHeartMuLaGuidanceKeepsTheEnginesKey() {
        let p = LegacyImporter.mapParams(["cfg_scale": .double(3), "topk": .int(50), "temperature": .double(1), "model": .string("3B")], family: .heartmula)
        XCTAssertEqual(p, ["cfgScale": .double(3), "topK": .int(50), "temperature": .double(1)])
        XCTAssertEqual(LegacyImporter.mapParams(["cfg_scale": .double(4)], family: .acestep), ["guidance": .double(4)])
    }
}

import CryptoKit
import XCTest
@testable import QMCCore

/// MiniMax Music 3 in the app (interim runtime, plan D9): the catalogue entry follows the engine's contract (src/engine PROTOCOL.md item 12),
/// the installer downloads / copies the Q8 GGUF set as published and converts nothing, the layout and the install state, the request the
/// queue sends, and how the 0.3 takes map onto the entry.
final class MiniMaxTests: XCTestCase {
    // Small stand-ins with the real layout: five GGUF files, the first one is the planner.
    static let repo: SourceRepo = {
        let names = ModelSources.miniMaxQ8.files.map(\.path)
        let sizes = [30_000, 9_000, 20_000, 700, 1_300]
        return ModelInstallerTests.repo("T/minimax-gguf", role: "gguf", rev: String(repeating: "5", count: 40),
                                        files: zip(names, sizes).map { ($0, $1, true) })
    }()
    static var sources: ModelSourceSet {
        var s = ModelInstallerTests.sources
        s.miniMax = repo
        return s
    }

    func installer(models: URL, converter: ModelConverter = FakeConverter(), local: URL? = nil, free: Int64 = 1 << 50) -> ModelInstaller {
        let cfg = ModelInstaller.Config(models: models, baseURL: URL(string: "https://hf.test")!, localHFCache: local, sources: Self.sources,
                                        sessionConfiguration: { let c = URLSessionConfiguration.ephemeral; c.protocolClasses = [FixtureHF.self]; return c },
                                        freeBytes: { _ in free }, volumeName: { _ in "Fixture" })
        return ModelInstaller(config: cfg, converter: converter)
    }

    func serve() {
        let repo = Self.repo
        FixtureHF.reset { req in
            let comps = req.url!.pathComponents.filter { $0 != "/" }
            guard comps.count >= 5, comps[2] == "resolve", comps[0] + "/" + comps[1] == repo.id, comps[3] == repo.revision,
                  let f = repo.files.first(where: { $0.path == comps[4...].joined(separator: "/") }) else { return .init(status: 404) }
            let body = ModelInstallerTests.content(repo.id, f.path, Int(f.bytes))
            return .init(status: 200, headers: ["X-Linked-Size": "\(body.count)"], body: body)
        }
    }

    func localCache(_ root: URL) throws -> URL {
        let cache = root.appendingPathComponent("hf-cache")
        let fm = FileManager.default
        let base = cache.appendingPathComponent("hub/\(Self.repo.hubDirectoryName)")
        try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        for f in Self.repo.files {
            let name = f.sha256!
            try ModelInstallerTests.content(Self.repo.id, f.path, Int(f.bytes)).write(to: base.appendingPathComponent("blobs/\(name)"))
            let link = base.appendingPathComponent("snapshots/\(Self.repo.revision)/\(f.path)")
            try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "../../blobs/\(name)")
        }
        return cache
    }

    /// An installed MiniMax directory as the installer leaves it.
    static func fakeInstalled(_ models: URL, bytes: Int = 16) throws {
        let dir = ModelLayout.ditDir(models, variant: "music-3", bits: 8)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("a.gguf"))
        let m: [String: Any] = ["format": 1, "family": "minimax3", "part": "gguf", "bits": 8, "files": [["name": "a.gguf", "bytes": bytes]]]
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }

    // MARK: Catalogue = the engine's contract

    func testCatalogueEntryFollowsTheEnginesContract() throws {
        let info = Catalogue.info(.minimax3)
        XCTAssertEqual(info.fields, [.lyrics, .instrumental, .bpm, .key, .duration], "0.3 FIELDS; the engine refuses timeSignature and language")
        XCTAssertEqual(info.licence.name, "MiniMax-Music3 Community")
        XCTAssertNil(info.gate, "the GGUF repository is public (no account)")
        XCTAssertNotNil(info.interimNote)
        XCTAssertTrue(info.interimNote!.contains("its own bundled runtime"))
        XCTAssertTrue(info.interimNote!.contains("no conversion"))
        let v = try XCTUnwrap(Catalogue.variant(.minimax3, "music-3"))
        // the engine's ranges (PROTOCOL.md item 12) = 0.3's ParamSpecs
        XCTAssertEqual(v.minDuration, 10); XCTAssertEqual(v.maxDuration, 360)
        XCTAssertEqual(Set(v.controls.map(\.key)), ["steps", "lmCfg", "ditCfg", "topK"])
        func c(_ k: String) -> ParamControl { v.controls.first { $0.key == k }! }
        XCTAssertEqual([c("steps").min, c("steps").max], [4, 60]); XCTAssertEqual(c("steps").kind, .int)
        XCTAssertEqual([c("lmCfg").min, c("lmCfg").max], [1, 4])
        XCTAssertEqual([c("ditCfg").min, c("ditCfg").max], [1, 4])
        XCTAssertEqual([c("topK").min, c("topK").max], [1, 200]); XCTAssertEqual(c("topK").kind, .int)
        XCTAssertEqual(v.defaults, ["steps": .int(30), "lmCfg": .double(1.5), "ditCfg": .double(1.7), "topK": .int(50)], "QMC 0.3 defaults")
        XCTAssertEqual(v.speedNote, "slow (~6× real time)")
        XCTAssertEqual(v.memoryGB.keys.sorted(), [8], "one precision only")
        XCTAssertTrue(v.memoryMeasured)
        XCTAssertEqual(v.components, ["minimax3-planner", "minimax3-synth"])
        // the pin of 0.3 (`engines/minimax.py REPO`), five files of the Q8 set, real sizes and LFS oids
        let r = ModelSources.miniMaxQ8
        XCTAssertEqual(r.id, "Serveurperso/MiniMax-Music3-GGUF")
        XCTAssertEqual(r.revision, "d4f7a6402a4ca10c8b3ca2f648c8a46c103558bc")
        XCTAssertEqual(r.files.map(\.path), ["MiniMax-Music3-language_model-Q8_0.gguf", "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf",
                                              "MiniMax-Music3-transformer-Q8_0.gguf", "MiniMax-Music3-condition_encoder-F32.gguf", "MiniMax-Music3-vocoder-F32.gguf"])
        XCTAssertTrue(r.files.allSatisfy { $0.sha256?.count == 64 })
        XCTAssertEqual(r.totalBytes, 12_822_947_200)
        let parts = Catalogue.components.filter { $0.id.hasPrefix("minimax3-") }
        XCTAssertTrue(parts.allSatisfy { !$0.approximate && !$0.isShared })
        XCTAssertEqual(parts.reduce(Int64(0)) { $0 + $1.downloadBytes }, r.totalBytes)
        XCTAssertEqual(parts[0].downloadBytes, 9_127_257_376, "the planner row")
    }

    /// The sizes and oids of the pinned table are those of the files in the local hub cache (skipped without it).
    func testPinnedFileTableMatchesTheLocalHubCache() throws {
        let cache = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QMC/hf", isDirectory: true)
        let dir = cache.appendingPathComponent("hub/\(ModelSources.miniMaxQ8.hubDirectoryName)/snapshots/\(ModelSources.miniMaxQ8.revision)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: dir.path), "MiniMax is not in the local Hugging Face cache on this machine")
        let inst = installer(models: try Support.tempDir("qmc-mm-pin"), local: cache)
        var real = Self.sources
        real.miniMax = ModelSources.miniMaxQ8
        let plan = ModelInstaller(config: { var c = inst.config; c.sources = real; return c }(), converter: FakeConverter()).plan(variant: "music-3", bits: 8)
        XCTAssertEqual(plan.localFiles, 5, "every pinned file is in the cache at its pinned size and oid")
        XCTAssertEqual(plan.localBytes, ModelSources.miniMaxQ8.totalBytes)
        XCTAssertEqual(plan.fetchBytes, 0)
    }

    func testFootprintIsTheMeasuredRun() throws {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        url.appendPathComponent("tools/bench/footprints-minimax.json")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let run = try XCTUnwrap(json["generate30s"] as? [String: Any])
        XCTAssertEqual(ModelFootprints.miniMaxPeakGB, (run["peakFootprintGB"] as? NSNumber)?.doubleValue)
        XCTAssertGreaterThan(ModelFootprints.miniMaxPeakGB, 5, "a measured peak, not the 0.0 placeholder")
        XCTAssertEqual(ModelFootprints.footprint(variant: "music-3", bits: 8)?.ditBytes, ModelSources.miniMaxQ8.totalBytes)
        XCTAssertEqual(ModelFootprints.footprint(variant: "music-3", bits: 8)?.sharedBytes, 0)
        XCTAssertEqual((json["convertedBytes"] as? NSNumber)?.int64Value, ModelSources.miniMaxQ8.totalBytes, "nothing is converted: kept = downloaded")
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 96 << 30), .bits(8))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 16 << 30), .doesNotFit(peakGB: ModelFootprints.miniMaxPeakGB),
                       "one precision: when 8 does not fit there is no smaller one")
    }

    // MARK: Request mapping

    final class CapturingRunner: EngineRunner, @unchecked Sendable {
        let lock = NSLock(); var cmds: [GenerateCommand] = []
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            lock.withLock { cmds.append(cmd) }
            return .failed(code: "runtime", message: "captured", completed: [])
        }
        func cancel(id: String) {}
    }

    func testGenerateCommandCarriesWhatTheEngineTakes() async throws {
        let (store, _) = try Support.makeStore()
        let cap = CapturingRunner()
        let w = ["gguf": "/m/minimax3/gguf"]
        let q = try Queue(store: store, runner: cap, weights: { _ in w })
        let p = try store.createProject(title: "P", id: "p")
        let d = DraftRequest(family: .minimax3, variant: "music-3", prompt: "Synthwave, driving", lyrics: "[Verse]\nla", instrumental: false,
                             bpm: 92, key: "D minor", timeSignature: nil, duration: 30, language: "", params: ["steps": .int(12)], takes: 2)
        _ = try q.enqueue(projectID: p.id, draft: d, seeds: [31, 32])
        _ = await q.waitUntilIdle()
        let j = try XCTUnwrap(cap.cmds.first).json()
        XCTAssertEqual(j["family"] as? String, "minimax3")
        XCTAssertEqual(j["weights"] as? [String: String], w)
        XCTAssertEqual(j["prompt"] as? String, "Synthwave, driving")
        XCTAssertEqual(j["lyrics"] as? String, "[Verse]\nla")
        XCTAssertEqual(j["bpm"] as? Int, 92); XCTAssertEqual(j["key"] as? String, "D minor")
        XCTAssertEqual((j["duration"] as? NSNumber)?.doubleValue, 30)
        let params = try XCTUnwrap(j["params"] as? [String: Any])
        XCTAssertEqual(params.keys.sorted(), ["ditCfg", "lmCfg", "steps", "topK"])
        XCTAssertEqual((params["steps"] as? NSNumber)?.intValue, 12)
        XCTAssertEqual((params["lmCfg"] as? NSNumber)?.doubleValue, 1.5); XCTAssertEqual((params["ditCfg"] as? NSNumber)?.doubleValue, 1.7)
        XCTAssertEqual((params["topK"] as? NSNumber)?.intValue, 50)
        for k in ["timeSignature", "language"] { XCTAssertNil(j[k], k) }
        XCTAssertEqual((j["takes"] as? [[String: Any]])?.map { ($0["seed"] as? NSNumber)?.intValue }, [31, 32])
    }

    func testRangesAreCaughtBeforeTheEngine() {
        func d(duration: Double? = 120, params: JSONObject = [:], prompt: String = "synthwave") -> DraftRequest {
            DraftRequest(family: .minimax3, variant: "music-3", prompt: prompt, lyrics: "[Verse]\nla", duration: duration, params: params)
        }
        XCTAssertTrue(Catalogue.validate(d()).isEmpty)
        XCTAssertEqual(Catalogue.validate(d(duration: 5)).map(\.code), [.durationTooShort])
        XCTAssertEqual(Catalogue.validate(d(duration: 361)).map(\.code), [.durationTooLong])
        for (k, v, bad) in [("steps", JSONValue.int(3), true), ("steps", .int(61), true), ("steps", .int(4), false), ("steps", .int(60), false),
                            ("lmCfg", .double(0.9), true), ("lmCfg", .double(4.1), true), ("ditCfg", .double(4), false),
                            ("topK", .int(0), true), ("topK", .int(201), true)] {
            XCTAssertEqual(Catalogue.validate(d(params: [k: v])).map(\.code), bad ? [.paramOutOfRange] : [], "\(k)=\(v)")
        }
        XCTAssertEqual(Catalogue.validate(d(params: ["guidance": .double(3)])).map(\.code), [.unknownParam])
    }

    // MARK: 0.3 takes

    /// The 0.3 MiniMax takes map onto this entry: family, variant, and every param key 0.3 stored is a control of the entry.
    func testImportedTakesMapToTheEntry() throws {
        let m = try XCTUnwrap(LegacyImporter.map(engine: "minimax-music-3", model: nil))
        XCTAssertEqual(m.family, .minimax3); XCTAssertEqual(m.variant, "music-3"); XCTAssertNil(m.legacyModel)
        XCTAssertNotNil(Catalogue.variant(m.family, m.variant), "the mapped request resolves to the catalogue entry")
        let v = try XCTUnwrap(Catalogue.variant(.minimax3, "music-3"))
        // the params 0.3's engine wrote (`ParamSpec` keys of engines/minimax.py), as the importer maps them
        let mapped = LegacyImporter.mapParams(["model": .string("music-3"), "steps": .int(30), "lm_cfg": .double(1.5), "dit_cfg": .double(1.7),
                                               "lm_top_k": .int(50), "format": .string("wav")], family: .minimax3)
        XCTAssertEqual(mapped.keys.sorted(), ["ditCfg", "lmCfg", "steps", "topK"])
        XCTAssertTrue(Set(mapped.keys).isSubset(of: Set(v.controls.map(\.key))))
        XCTAssertEqual(mapped, v.defaults, "0.3's defaults are the entry's defaults")
    }

    // MARK: Layout and install state

    func testLayoutAndManifestRules() throws {
        let models = try Support.tempDir("qmc-mm-layout")
        XCTAssertEqual(ModelLayout.family(ofVariant: "music-3"), .minimax3)
        XCTAssertEqual(ModelLayout.ditDir(models, variant: "music-3", bits: 8).path, models.appendingPathComponent("minimax3/gguf").path)
        XCTAssertEqual(ModelLayout.ditDir(models, variant: "music-3", bits: 6).path, models.appendingPathComponent("minimax3/gguf").path, "one directory")
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "music-3").isEmpty)
        try Self.fakeInstalled(models)
        var s = InstalledModels.scan(models: models)
        XCTAssertEqual(s.usableBits(variant: "music-3"), [8])
        XCTAssertEqual(s.componentIDs, ["minimax3-planner", "minimax3-synth"])
        XCTAssertEqual(s.weights(models: models, variant: "music-3"), ["gguf": models.appendingPathComponent("minimax3/gguf").path])
        XCTAssertEqual(s.keptBytes(variant: "music-3", bits: 8), 16)
        // a file cut short (an interrupted copy) or a manifest of another family is not an install
        try Data(count: 3).write(to: ModelLayout.ditDir(models, variant: "music-3", bits: 8).appendingPathComponent("a.gguf"))
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "music-3").isEmpty)
        try Self.fakeInstalled(models)
        let mf = ModelLayout.ditDir(models, variant: "music-3", bits: 8).appendingPathComponent(ModelLayout.manifestName)
        var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: mf)) as? [String: Any])
        obj["bits"] = 6
        try JSONSerialization.data(withJSONObject: obj).write(to: mf)
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "music-3").isEmpty, "the engine runs the 8-bit set")
        // removing it
        try Self.fakeInstalled(models)
        s = InstalledModels.scan(models: models)
        XCTAssertGreaterThan(InstalledModels.remove(variant: "music-3", models: models), 0, "the directory's allocated size is freed")
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "music-3").isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "music-3", bits: 8).path))
        // the other families are not affected by the new family in the scan
        XCTAssertTrue(InstalledModels.scan(models: models).componentIDs.isEmpty)
    }

    // MARK: Installer

    func testPlanListsTheFivePublishedFilesAndNoConversion() throws {
        let models = try Support.tempDir("qmc-mm-plan")
        let inst = installer(models: models)
        let plan = inst.plan(variant: "music-3", bits: 8)
        XCTAssertEqual(plan.repos.map(\.id), ["T/minimax-gguf"])
        XCTAssertTrue(plan.needDit); XCTAssertFalse(plan.needShared, "there is no shared part")
        XCTAssertEqual(plan.fetchBytes, Self.repo.totalBytes)
        XCTAssertEqual(plan.fetch.count, 5)
        // whatever precision the caller names, the plan is for the one the files are published at
        XCTAssertEqual(inst.plan(variant: "music-3", bits: 6), plan)
        try Self.fakeInstalled(models)
        XCTAssertTrue(inst.plan(variant: "music-3", bits: 8).repos.isEmpty, "installed: nothing to do")
    }

    func testInstallDownloadsVerifiesAndPlacesTheFilesAsPublished() async throws {
        let models = try Support.tempDir("qmc-mm-install").appendingPathComponent("models")
        serve()
        let conv = FakeConverter()
        let inst = installer(models: models, converter: conv)
        let seen = Box<InstallProgress>()
        // asked for 6 bits by a stale caller: the files only exist at 8
        try await inst.install(variant: "music-3", bits: 6) { seen.append($0) }
        XCTAssertEqual(inst.bytesDownloaded, Self.repo.totalBytes, "every byte once")
        XCTAssertTrue(conv.commands.isEmpty, "the engine is not asked to convert anything")
        let dir = ModelLayout.ditDir(models, variant: "music-3", bits: 8)
        for f in Self.repo.files {
            XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(f.path)), ModelInstallerTests.content(Self.repo.id, f.path, Int(f.bytes)), f.path)
        }
        let state = InstalledModels.scan(models: models)
        XCTAssertEqual(state.usableBits(variant: "music-3"), [8])
        XCTAssertEqual(state.keptBytes(variant: "music-3", bits: 8), Self.repo.totalBytes)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: models.path).sorted(), ["minimax3"], "no staging folder left")
        let mf = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent(ModelLayout.manifestName))) as? [String: Any])
        XCTAssertEqual(mf["family"] as? String, "minimax3"); XCTAssertEqual(mf["part"] as? String, "gguf"); XCTAssertEqual(mf["bits"] as? Int, 8)
        XCTAssertEqual((mf["sourceRevision"] as? [String: String]), [Self.repo.id: Self.repo.revision])
        for r in FixtureHF.seen { XCTAssertTrue(r.url!.path.contains("/resolve/" + Self.repo.revision), r.url!.path) }
        let phases = seen.all.map(\.phase)
        XCTAssertTrue(phases.contains(.downloading) && phases.contains(.converting) && phases.last == .done)
        XCTAssertEqual(seen.all.filter { $0.phase == .converting && $0.tensors == 5 }.map(\.tensor).max(), 5, "file n / 5")
        // a second installation has nothing to do
        FixtureHF.reset { _ in .init(status: 500) }
        let again = try await installer(models: models).install(variant: "music-3", bits: 8) { _ in }
        XCTAssertTrue(again.repos.isEmpty)
    }

    func testInstallFromTheLocalCacheDownloadsNothingAndLeavesTheCacheAlone() async throws {
        let root = try Support.tempDir("qmc-mm-local")
        let models = root.appendingPathComponent("models")
        let cache = try localCache(root)
        let inst = installer(models: models, local: cache)
        FixtureHF.reset { _ in .init(status: 500) }
        let plan = try await inst.install(variant: "music-3", bits: 8) { _ in }
        XCTAssertEqual(inst.bytesDownloaded, 0)
        XCTAssertEqual(inst.bytesFromLocal, Self.repo.totalBytes)
        XCTAssertTrue(FixtureHF.seen.isEmpty)
        XCTAssertEqual(plan.localFiles, 5)
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "music-3"), [8])
        let dir = ModelLayout.ditDir(models, variant: "music-3", bits: 8)
        for f in Self.repo.files {
            let installed = dir.appendingPathComponent(f.path)
            var st = stat(); XCTAssertEqual(lstat(installed.path, &st), 0)
            XCTAssertEqual(st.st_mode & mode_t(S_IFMT), mode_t(S_IFREG), "\(f.path) is a real file of the models folder, not a link into the cache")
            XCTAssertEqual(try Data(contentsOf: installed), ModelInstallerTests.content(Self.repo.id, f.path, Int(f.bytes)))
            // the cache is as it was
            let src = cache.appendingPathComponent("hub/\(Self.repo.hubDirectoryName)/snapshots/\(Self.repo.revision)/\(f.path)")
            XCTAssertEqual(ModelInstaller.size(of: src), f.bytes)
        }
        // removing the model from the app leaves the cache's blobs alone
        InstalledModels.remove(variant: "music-3", models: models)
        for f in Self.repo.files {
            XCTAssertEqual(ModelInstaller.size(of: cache.appendingPathComponent("hub/\(Self.repo.hubDirectoryName)/snapshots/\(Self.repo.revision)/\(f.path)")), f.bytes)
        }
    }

    func testCancelLeavesNothingAndARefusedDiskCheckWritesNothing() async throws {
        let models = try Support.tempDir("qmc-mm-cancel").appendingPathComponent("models")
        serve()
        let inst = installer(models: models)
        do {
            try await inst.install(variant: "music-3", bits: 8) { p in if p.phase == .converting { inst.cancel() } }
            XCTFail("cancelled")
        } catch let e as InstallError { XCTAssertEqual(e, .cancelled) }
        XCTAssertEqual((try? FileManager.default.contentsOfDirectory(atPath: models.path))?.filter { $0 != "minimax3" }, [], "no staging folder")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "music-3", bits: 8).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "music-3", bits: 8).path + ".partial"))
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "music-3").isEmpty)
        // not enough disk: refused before a byte is written
        FixtureHF.reset { _ in .init(status: 500) }
        let tight = installer(models: models, free: 10_000)
        do { try await tight.install(variant: "music-3", bits: 8) { _ in }; XCTFail("refused") }
        catch let e as InstallError { if case .notEnoughDisk = e {} else { XCTFail("\(e)") } }
        XCTAssertTrue(FixtureHF.seen.isEmpty)
        // a damaged download is discarded, not installed
        FixtureHF.reset { req in
            var r = FixtureHF.Reply(status: 200, body: ModelInstallerTests.content(Self.repo.id, req.url!.lastPathComponent, Int(Self.repo.files[0].bytes)))
            r.body[0] ^= 0xFF
            return r
        }
        do { try await installer(models: models).install(variant: "music-3", bits: 8) { _ in }; XCTFail("checksum") }
        catch { XCTAssertTrue(error is InstallError, "\(error)") }
        XCTAssertTrue(InstalledModels.scan(models: models).usableBits(variant: "music-3").isEmpty)
    }
}

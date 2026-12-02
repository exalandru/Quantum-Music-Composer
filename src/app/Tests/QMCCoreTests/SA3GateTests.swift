import CryptoKit
import XCTest
@testable import QMCCore

/// Stable Audio 3 Medium in the app: catalogue entry, the generalised installer, the licence gate (token, access check, redirects).
final class SA3GateTests: XCTestCase {
    static let rev = ModelSources.stableAudio3Medium.revision
    static let secret = "hf_SECRET0123456789abcdefghijklmnopqrstuv"

    // MARK: Fixture repository (small stand-in with the real layout) and its server

    static let fixture = ModelInstallerTests.repo("T/sa3", role: "snapshot", rev: String(repeating: "e", count: 40), files: [
        ("model.safetensors", 60_000, true), ("model_config.json", 120, false),
        ("t5gemma-b-b-ul2/config.json", 80, false), ("t5gemma-b-b-ul2/model.safetensors", 20_000, true),
        ("t5gemma-b-b-ul2/tokenizer.json", 400, false),
    ])
    static var sources: ModelSourceSet {
        var s = ModelInstallerTests.sources
        s.sa3 = fixture
        return s
    }

    /// Serves the fixture repository at `https://huggingface.co/<id>/resolve/<rev>/<path>` (GET with Range, HEAD).
    func serveFixture() {
        FixtureHF.reset { req in
            let comps = req.url!.pathComponents.filter { $0 != "/" }
            guard comps.count >= 5, comps[2] == "resolve", comps[0] + "/" + comps[1] == Self.fixture.id,
                  let f = Self.fixture.files.first(where: { $0.path == comps[4...].joined(separator: "/") }) else { return .init(status: 404) }
            let body = ModelInstallerTests.content(Self.fixture.id, f.path, Int(f.bytes))
            if let range = req.value(forHTTPHeaderField: "Range"), range.hasPrefix("bytes=") {
                let start = Int(range.dropFirst(6).split(separator: "-")[0]) ?? 0
                return .init(status: 206, headers: ["Content-Range": "bytes \(start)-\(body.count - 1)/\(body.count)"], body: body.subdata(in: start..<body.count))
            }
            return .init(status: 200, headers: ["X-Linked-Size": "\(body.count)"], body: body)
        }
    }

    func session() -> URLSessionConfiguration { let c = URLSessionConfiguration.ephemeral; c.protocolClasses = [FixtureHF.self]; return c }

    func installer(models: URL, converter: ModelConverter, local: URL? = nil, token: String? = nil, free: Int64 = 1 << 50) -> ModelInstaller {
        let sc: @Sendable () -> URLSessionConfiguration = { let c = URLSessionConfiguration.ephemeral; c.protocolClasses = [FixtureHF.self]; return c }
        var cfg = ModelInstaller.Config(models: models, baseURL: URL(string: "https://huggingface.co")!, localHFCache: local, sources: Self.sources,
                                        sessionConfiguration: sc, freeBytes: { _ in free }, volumeName: { _ in "Fixture" })
        cfg.token = { token }
        return ModelInstaller(config: cfg, converter: converter)
    }

    /// A hub cache holding the fixture repository (LFS files named after their sha256, as the hub does).
    func localCache(_ root: URL) throws -> URL {
        let cache = root.appendingPathComponent("hf-cache")
        let fm = FileManager.default
        let r = Self.fixture
        let base = cache.appendingPathComponent("hub/\(r.hubDirectoryName)")
        try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        for (i, f) in r.files.enumerated() {
            let data = ModelInstallerTests.content(r.id, f.path, Int(f.bytes))
            let name = f.sha256 ?? "git\(i)"
            try data.write(to: base.appendingPathComponent("blobs/\(name)"))
            let link = base.appendingPathComponent("snapshots/\(r.revision)/\(f.path)")
            try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: String(repeating: "../", count: f.path.split(separator: "/").count + 1) + "blobs/\(name)")
        }
        return cache
    }

    // MARK: Catalogue and request mapping

    func testSA3CatalogueEntryFollowsTheEnginesContract() throws {
        let info = Catalogue.info(.stableaudio3)
        let v = try XCTUnwrap(Catalogue.variant(.stableaudio3, "medium"))
        XCTAssertEqual(v.maxDuration, 380)
        XCTAssertEqual(v.controls.map(\.key), ["steps"], "steps only: no guidance, no negative prompt")
        XCTAssertEqual(v.defaults, ["steps": .int(8)], "the 0.3 default (qmc/engines/stableaudio.py, commit c25d628)")
        XCTAssertEqual(v.controls[0].min, 1); XCTAssertEqual(v.controls[0].max, 100)
        XCTAssertEqual(info.fields, [.bpm, .key, .duration], "no lyrics, no language, no time signature")
        XCTAssertEqual(info.licences.map(\.name), ["Stability AI Community", "Gemma Terms of Use"])
        XCTAssertTrue(info.licences.allSatisfy { URL(string: $0.url)?.scheme == "https" })
        XCTAssertEqual(v.components, ["stableaudio3-medium", "stableaudio3-shared"])
        XCTAssertTrue(v.memoryMeasured, "measured footprints: no ~")
        XCTAssertEqual(v.memoryGB[8], 5.18); XCTAssertEqual(v.memoryGB[6], 4.81)
        XCTAssertEqual(ModelSources.stableAudio3Medium.revision, "d4d3579395a8ac0df4ab13b5b1d7138ce7290f81")
        XCTAssertEqual(info.gate?.repo, ModelSources.stableAudio3Medium)
        XCTAssertEqual(info.gate?.probeFile, "model.safetensors", "a weight file, not the README")
        let parts = Catalogue.components.filter { $0.id.hasPrefix("stableaudio3-") }
        let sum = parts.reduce(Int64(0)) { $0 + $1.downloadBytes }
        XCTAssertEqual(sum, ModelSources.stableAudio3Medium.totalBytes)
        XCTAssertEqual(sum, 10_439_562_006)
        XCTAssertTrue(parts.allSatisfy { !$0.approximate })
        XCTAssertNil(Catalogue.info(.acestep).gate)
    }

    /// Sizes and peaks are the measured JSON, not memory.
    func testSA3FootprintsAreTheMeasuredJSON() throws {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        url.appendPathComponent("tools/bench/footprints-stableaudio3.json")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let prec = try XCTUnwrap(((json["variants"] as? [String: Any])?["medium"] as? [String: Any])?["precisions"] as? [String: [String: Any]])
        for bits in [8, 6] {
            let p = try XCTUnwrap(prec[String(bits)])
            let cb = try XCTUnwrap(p["convertedBytes"] as? [String: Any])
            let f = try XCTUnwrap(ModelFootprints.footprint(variant: "medium", bits: bits))
            XCTAssertEqual(f.ditBytes, (cb["dit"] as? NSNumber)?.int64Value, "dit \(bits)")
            XCTAssertEqual(f.sharedBytes, (cb["shared"] as? NSNumber)?.int64Value, "shared \(bits)")
            XCTAssertEqual(f.peakGB, ((p["generate180s"] as? [String: Any])?["peakFootprintGB"] as? NSNumber)?.doubleValue, "peak \(bits)")
        }
        // the pinned source table is the sourceBytes of the same measurement
        let src = try XCTUnwrap(json["sourceBytes"] as? [String: NSNumber])
        for f in ModelSources.stableAudio3Medium.files where src[f.path] != nil { XCTAssertEqual(f.bytes, src[f.path]?.int64Value, f.path) }
        XCTAssertEqual(ModelFootprints.recommendation(variant: "medium", ramBytes: 96 << 30), .bits(8))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "medium", ramBytes: 16 << 30), .bits(8), "5.18 + 8 headroom fits 16 GB")
        XCTAssertEqual(ModelFootprints.recommendation(variant: "medium", ramBytes: 13 << 30), .bits(6))
    }

    /// The request the queue sends: steps only, nothing the model does not take, converted + shared weights.
    func testSA3GenerateCommandCarriesStepsOnly() async throws {
        final class Capture: EngineRunner, @unchecked Sendable {
            let lock = NSLock(); var cmds: [GenerateCommand] = []
            func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
                lock.withLock { cmds.append(cmd) }
                return .failed(code: "runtime", message: "captured", completed: [])
            }
            func cancel(id: String) {}
        }
        let (store, _) = try Support.makeStore()
        let cap = Capture()
        let q = try Queue(store: store, runner: cap, weights: { _ in ["converted": "/m/medium-8bit", "shared": "/m/shared-8bit"] })
        let p = try store.createProject(title: "P", id: "p")
        var d = DraftRequest(family: .stableaudio3, variant: "medium", prompt: "lofi beat", bpm: 90, key: "D minor", duration: 30, takes: 2)
        _ = try q.enqueue(projectID: p.id, draft: d, seeds: [11, 12])
        d.params = ["guidance": .double(4)]
        XCTAssertThrowsError(try q.enqueue(projectID: p.id, draft: d), "guidance is not a setting of SA3 Medium")
        d.params = ["negativePrompt": .string("noise")]
        XCTAssertThrowsError(try q.enqueue(projectID: p.id, draft: d))
        _ = await q.waitUntilIdle()
        let cmd = try XCTUnwrap(cap.cmds.first)
        let j = cmd.json()
        XCTAssertEqual(j["family"] as? String, "stableaudio3")
        XCTAssertEqual(j["weights"] as? [String: String], ["converted": "/m/medium-8bit", "shared": "/m/shared-8bit"])
        XCTAssertEqual((j["params"] as? [String: Any])?.keys.sorted(), ["steps"])
        XCTAssertEqual(((j["params"] as? [String: Any])?["steps"] as? NSNumber)?.intValue, 8)
        XCTAssertEqual((j["duration"] as? NSNumber)?.doubleValue, 30); XCTAssertEqual((j["bpm"] as? NSNumber)?.intValue, 90); XCTAssertEqual(j["key"] as? String, "D minor")
        for k in ["lyrics", "language", "timeSignature", "guidance", "negativePrompt"] { XCTAssertNil(j[k], k) }
        XCTAssertEqual((j["takes"] as? [[String: Any]])?.map { ($0["seed"] as? NSNumber)?.intValue }, [11, 12])
    }

    // MARK: Installer plan and install

    func testSA3InstallPlanListsOnlyTheFilesTheEngineReads() throws {
        let models = try Support.tempDir("qmc-sa3-plan")
        let inst = installer(models: models, converter: FakeConverter())
        let plan = inst.plan(variant: "medium", bits: 8)
        XCTAssertEqual(plan.repos.map(\.id), ["T/sa3"])
        XCTAssertTrue(plan.needShared && plan.needDit)
        XCTAssertEqual(plan.fetch.map(\.file.path).sorted(), Self.fixture.files.map(\.path).sorted())
        XCTAssertEqual(plan.fetchBytes, Self.fixture.totalBytes)
        XCTAssertEqual(plan.localFiles, 0)
        let f = try XCTUnwrap(ModelFootprints.footprint(variant: "medium", bits: 8))
        XCTAssertEqual(plan.convertedBytes, f.ditBytes + f.sharedBytes)
        // the shared part installed at 8 bits: only the DiT is missing, so only the top-level files are needed
        try Support.fakeSA3(models, part: "shared", bits: 8)
        let dit = inst.plan(variant: "medium", bits: 8)
        XCTAssertFalse(dit.needShared); XCTAssertTrue(dit.needDit)
        XCTAssertEqual(dit.fetch.map(\.file.path).sorted(), ["model.safetensors", "model_config.json"])
        XCTAssertEqual(dit.convertedBytes, f.ditBytes)
        // everything installed: nothing to do
        try Support.fakeSA3(models, part: "dit", bits: 8)
        let none = inst.plan(variant: "medium", bits: 8)
        XCTAssertTrue(none.repos.isEmpty); XCTAssertEqual(none.fetchBytes, 0)
    }

    func testSA3PinnedFileTableMatchesTheLocalHubCache() throws {
        let cache = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QMC/hf", isDirectory: true)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: cache.appendingPathComponent("hub/models--stabilityai--stable-audio-3-medium").path),
                          "no local Hugging Face cache on this machine")
        let models = try Support.tempDir("qmc-sa3-pinned")
        var cfg = ModelInstaller.Config(models: models, localHFCache: cache)
        cfg.sources = .pinned
        let inst = ModelInstaller(config: cfg, converter: FakeConverter())
        let plan = inst.plan(variant: "medium", bits: 8)
        XCTAssertEqual(plan.localFiles, ModelSources.stableAudio3Medium.files.count, "every pinned file is in the cache at its exact size and oid")
        XCTAssertEqual(plan.fetchBytes, 0)
        XCTAssertEqual(plan.localBytes, ModelSources.stableAudio3Medium.totalBytes)
    }

    func testSA3InstallFromALocalSourceDownloadsNothingAndConvertsBothParts() async throws {
        let root = try Support.tempDir("qmc-sa3-local")
        let models = root.appendingPathComponent("models")
        let cache = try localCache(root)
        let fake = FakeConverter()
        let inst = installer(models: models, converter: fake, local: cache)
        FixtureHF.reset { _ in .init(status: 500) }
        let plan = try await inst.install(variant: "medium", bits: 8) { _ in }
        XCTAssertEqual(inst.bytesDownloaded, 0)
        XCTAssertEqual(inst.bytesFromLocal, Self.fixture.totalBytes)
        XCTAssertTrue(FixtureHF.seen.isEmpty, "no request at all")
        XCTAssertEqual(plan.localFiles, 5)
        // shared then dit, both for family stableaudio3 with ONE snapshot directory under snapshots/<revision>
        XCTAssertEqual(fake.commands.map(\.part), ["shared", "dit"])
        for c in fake.commands {
            XCTAssertEqual(c.family, .stableaudio3)
            let snap = try XCTUnwrap(c.weights["snapshot"])
            XCTAssertEqual(c.weights.keys.sorted(), ["snapshot"])
            XCTAssertTrue(snap.hasSuffix("/models--T--sa3/snapshots/\(Self.fixture.revision)"), snap)
            let j = c.json()
            XCTAssertEqual(j["family"] as? String, "stableaudio3")
            XCTAssertNil(j["variant"]); XCTAssertNil(j["revision"])
            XCTAssertEqual(j["bits"] as? Int, 8)
        }
        XCTAssertEqual(fake.seenWeightSizes.map { $0["snapshot"] }, [Self.fixture.totalBytes, Self.fixture.totalBytes], "the engine reads all five files through the links")
        let state = InstalledModels.scan(models: models)
        XCTAssertEqual(state.usableBits(variant: "medium"), [8])
        XCTAssertEqual(state.componentIDs, ["stableaudio3-medium", "stableaudio3-shared"])
        XCTAssertEqual(state.weights(models: models, variant: "medium"),
                       ["converted": ModelLayout.ditDir(models, variant: "medium", bits: 8).path,
                        "shared": models.appendingPathComponent("stableaudio3/shared-8bit").path])
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: cache.appendingPathComponent("hub/models--T--sa3/snapshots/\(Self.fixture.revision)/model.safetensors").path),
                      "the local source is untouched")
    }

    func testSA3DownloadSendsTheTokenAndStagesTheRevisionFolder() async throws {
        let models = try Support.tempDir("qmc-sa3-net")
        serveFixture()
        let fake = FakeConverter()
        let inst = installer(models: models, converter: fake, token: Self.secret)
        try await inst.install(variant: "medium", bits: 6) { _ in }
        XCTAssertEqual(inst.bytesDownloaded, Self.fixture.totalBytes)
        let seen = FixtureHF.seen
        XCTAssertEqual(seen.count, 5)
        for r in seen { XCTAssertEqual(r.value(forHTTPHeaderField: "Authorization"), "Bearer " + Self.secret, r.url!.path) }
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "medium"), [6])
        XCTAssertEqual(fake.commands.first?.bits, 6)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path), "originals deleted")
    }

    func testSA3RemoveAndChangePrecisionKeepTheFamilyTidy() throws {
        let models = try Support.tempDir("qmc-sa3-remove")
        for b in [8, 6] { try Support.fakeSA3(models, part: "shared", bits: b); try Support.fakeSA3(models, part: "dit", bits: b) }
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "medium"), [8, 6])
        // an ACE-Step directory next to it is never touched by SA3's cleanup
        try Support.fakeAce(models, part: "shared", variant: nil, bits: 8)
        InstalledModels.removeOtherPrecisions(variant: "medium", keeping: 6, models: models)
        let after = InstalledModels.scan(models: models)
        XCTAssertEqual(after.usableBits(variant: "medium"), [6])
        XCTAssertEqual(after.shared, [8], "ACE-Step's shared part stays")
        XCTAssertEqual(after.sharedSA3, [6])
        let freed = InstalledModels.remove(variant: "medium", models: models)
        XCTAssertGreaterThan(freed, 0)
        let gone = InstalledModels.scan(models: models)
        XCTAssertTrue(gone.sharedSA3.isEmpty); XCTAssertTrue((gone.dits["medium"] ?? []).isEmpty)
        XCTAssertEqual(gone.shared, [8])
    }

    // MARK: Access check

    private func check(_ token: String?, base: String = "https://huggingface.co") async -> AccessState {
        await HFAccess.check(gate: Catalogue.info(.stableaudio3).gate!, token: token, baseURL: URL(string: base)!, sessionConfiguration: session())
    }

    func testAccessCheckStates200_401_403_network_other() async throws {
        let probePath = "/stabilityai/stable-audio-3-medium/resolve/\(Self.rev)/model.safetensors"
        FixtureHF.reset { _ in .init(status: 200) }
        let ok = await check(Self.secret)
        XCTAssertEqual(ok, .ok)
        let req = try XCTUnwrap(FixtureHF.seen.first)
        XCTAssertEqual(req.httpMethod, "HEAD")
        XCTAssertEqual(req.url?.path, probePath, "a weight file of the pinned revision, not the README")
        XCTAssertEqual(req.value(forHTTPHeaderField: "Authorization"), "Bearer " + Self.secret)

        FixtureHF.reset { _ in .init(status: 401) }
        let invalid = await check(Self.secret)
        XCTAssertEqual(invalid, .tokenInvalid)
        FixtureHF.reset { _ in .init(status: 403) }
        let refused = await check(Self.secret)
        XCTAssertEqual(refused, .licenceNotAccepted)
        FixtureHF.reset { _ in .init(status: 404) }
        let missing = await check(Self.secret)
        XCTAssertEqual(missing, .unexpected(status: 404, host: "huggingface.co"))
        FixtureHF.reset { _ in .init(error: .notConnectedToInternet) }
        let offline = await check(Self.secret)
        guard case .network(let message) = offline else { return XCTFail("\(offline)") }
        XCTAssertFalse(message.isEmpty)
        // no token: no request at all
        FixtureHF.reset { _ in .init(status: 200) }
        let none = await check(nil)
        XCTAssertEqual(none, .noToken)
        let blank = await check("")
        XCTAssertEqual(blank, .noToken)
        XCTAssertTrue(FixtureHF.seen.isEmpty)
    }

    /// The hub answers a weight file with a redirect to a CDN: it is followed, and a 403 from the CDN is not "licence not accepted".
    func testAccessCheckFollowsTheRedirectToTheCDN() async throws {
        FixtureHF.reset { req in
            req.url?.host == "huggingface.co" ? .init(status: 302, headers: ["Location": "https://cdn-lfs.hf.co/signed/abc?X-Amz-Signature=1"]) : .init(status: 200)
        }
        let ok = await check(Self.secret)
        XCTAssertEqual(ok, .ok)
        XCTAssertEqual(FixtureHF.seen.count, 2)
        FixtureHF.reset { req in
            req.url?.host == "huggingface.co" ? .init(status: 302, headers: ["Location": "https://cdn-lfs.hf.co/signed/abc"]) : .init(status: 403)
        }
        let cdn403 = await check(Self.secret)
        XCTAssertEqual(cdn403, .unexpected(status: 403, host: "cdn-lfs.hf.co"))
    }

    // MARK: The token stays on Hugging Face's hosts

    /// THE witness: huggingface.co → 302 → another host. The first request carries `Authorization`, the signed CDN request does not.
    func testAuthorizationIsAbsentOnTheCrossHostRedirect() async throws {
        FixtureHF.reset { req in
            req.url?.host == "huggingface.co" ? .init(status: 302, headers: ["Location": "https://cdn-lfs.hf.co/signed/abc?X-Amz-Signature=1"]) : .init(status: 200)
        }
        let state = await check(Self.secret)
        XCTAssertEqual(state, .ok)
        let seen = FixtureHF.seen
        XCTAssertEqual(seen.map { $0.url?.host }, ["huggingface.co", "cdn-lfs.hf.co"])
        XCTAssertEqual(seen[0].value(forHTTPHeaderField: "Authorization"), "Bearer " + Self.secret)
        XCTAssertNil(seen[1].value(forHTTPHeaderField: "Authorization"), "the signed CDN URL is fetched WITHOUT the header")
        XCTAssertFalse(seen[1].allHTTPHeaderFields?.values.contains { $0.contains(Self.secret) } ?? false)
    }

    /// The same for a real download (GET): the bytes arrive from the CDN host without the token.
    func testDownloadRedirectToAnotherHostDropsTheToken() async throws {
        let models = try Support.tempDir("qmc-sa3-redirect")
        let repo = Self.fixture
        let file = repo.files[1]   // model_config.json
        let body = ModelInstallerTests.content(repo.id, file.path, Int(file.bytes))
        FixtureHF.reset { req in
            if req.url?.host == "huggingface.co" { return .init(status: 302, headers: ["Location": "https://cdn-lfs.hf.co/signed/cfg"]) }
            return .init(status: 200, headers: [:], body: body)
        }
        let inst = installer(models: models, converter: FakeConverter(), token: Self.secret)
        let dest = models.appendingPathComponent("out/model_config.json")
        try await inst.fetchFile(repo: repo, file: file, to: dest)
        XCTAssertEqual(try Data(contentsOf: dest), body)
        let seen = FixtureHF.seen
        XCTAssertEqual(seen.map { $0.url?.host }, ["huggingface.co", "cdn-lfs.hf.co"])
        XCTAssertEqual(seen[0].value(forHTTPHeaderField: "Authorization"), "Bearer " + Self.secret)
        XCTAssertNil(seen[1].value(forHTTPHeaderField: "Authorization"))
    }

    func testTheTokenGoesOnlyToHuggingFaceHosts() {
        func u(_ s: String) -> URL { URL(string: s)! }
        XCTAssertTrue(HFHosts.mayReceiveToken(u("https://huggingface.co/a/b")))
        XCTAssertTrue(HFHosts.mayReceiveToken(u("https://cdn-lfs.huggingface.co/x")), "a huggingface.co subdomain")
        XCTAssertFalse(HFHosts.mayReceiveToken(u("https://cdn-lfs.hf.co/x")))
        XCTAssertFalse(HFHosts.mayReceiveToken(u("https://cas-bridge.xethub.hf.co/x")))
        XCTAssertFalse(HFHosts.mayReceiveToken(u("https://evilhuggingface.co/x")), "a suffix is not a subdomain")
        XCTAssertFalse(HFHosts.mayReceiveToken(u("https://huggingface.co.evil.example/x")))
        XCTAssertFalse(HFHosts.mayReceiveToken(u("http://huggingface.co/x")), "never over plain HTTP")
        XCTAssertNil(HFHosts.authorization(token: nil, for: u("https://huggingface.co/x")))
        XCTAssertNil(HFHosts.authorization(token: "", for: u("https://huggingface.co/x")))
        XCTAssertEqual(HFHosts.authorization(token: "t", for: u("https://huggingface.co/x")), "Bearer t")
        var r = URLRequest(url: u("https://cdn-lfs.hf.co/x")); r.setValue("Bearer t", forHTTPHeaderField: "Authorization"); r.setValue("bytes=5-", forHTTPHeaderField: "Range")
        let moved = HFHosts.redirected(r)
        XCTAssertNil(moved.value(forHTTPHeaderField: "Authorization")); XCTAssertEqual(moved.value(forHTTPHeaderField: "Range"), "bytes=5-")
        r.url = u("https://cdn-lfs.huggingface.co/x")
        XCTAssertEqual(HFHosts.redirected(r).value(forHTTPHeaderField: "Authorization"), "Bearer t", "same family of hosts: kept")
    }

    func testAnUnauthorisedDownloadSaysWhat403And401Mean() async throws {
        let models = try Support.tempDir("qmc-sa3-403")
        for (status, word) in [(403, "licence"), (401, "token")] {
            FixtureHF.reset { _ in .init(status: status) }
            let inst = installer(models: models, converter: FakeConverter(), token: Self.secret)
            do { try await inst.install(variant: "medium", bits: 8) { _ in }; XCTFail("must fail") }
            catch let e as InstallError {
                XCTAssertEqual(e, .http(status: status, file: "model.safetensors"))
                XCTAssertTrue(e.localizedDescription.contains(word), e.localizedDescription)
                XCTAssertFalse(e.localizedDescription.contains(Self.secret))
            }
            XCTAssertTrue(InstalledModels.scan(models: models).componentIDs.isEmpty)
        }
    }
}

extension Support {
    /// A converted Stable Audio 3 directory as the engine's `convert` leaves it.
    static func fakeSA3(_ models: URL, part: String, bits: Int, bytes: Int = 16) throws {
        let dir = part == "shared" ? ModelLayout.sharedDir(models, bits: bits, family: .stableaudio3) : ModelLayout.ditDir(models, variant: "medium", bits: bits)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("w.safetensors"))
        let m: [String: Any] = ["format": 1, "family": "stableaudio3", "part": part, "bits": bits, "group": 64, "files": [["name": "w.safetensors", "bytes": bytes]]]
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }

    static func fakeAce(_ models: URL, part: String, variant: String?, bits: Int, bytes: Int = 16) throws {
        let dir = part == "shared" ? ModelLayout.sharedDir(models, bits: bits) : ModelLayout.ditDir(models, variant: variant ?? "turbo", bits: bits)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("w.safetensors"))
        var m: [String: Any] = ["format": 1, "family": "acestep", "part": part, "bits": bits, "group": 64, "files": [["name": "w.safetensors", "bytes": bytes]]]
        if let variant { m["variant"] = variant }
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }
}

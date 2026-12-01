import CryptoKit
import XCTest
@testable import QMCCore

// MARK: - HTTP fixture (URLProtocol stub standing in for huggingface.co)

final class FixtureHF: URLProtocol, @unchecked Sendable {
    struct Reply {
        var status = 200
        var headers: [String: String] = [:]
        var body = Data()
        /// Deliver only this many bytes of `body`, then fail the connection (an interruption).
        var failAfter: Int?
        /// Fail the request before any response (offline, DNS, TLS…).
        var error: URLError.Code?
    }
    nonisolated(unsafe) static var handler: ((URLRequest) -> Reply)?
    nonisolated(unsafe) static var requests: [URLRequest] = []
    static let lock = NSLock()

    static func reset(_ h: @escaping (URLRequest) -> Reply) {
        lock.lock(); handler = h; requests = []; lock.unlock()
    }
    static var seen: [URLRequest] { lock.lock(); defer { lock.unlock() }; return requests }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lock.lock(); Self.requests.append(request); let h = Self.handler; Self.lock.unlock()
        let r = h?(request) ?? Reply(status: 404)
        if let e = r.error { client?.urlProtocol(self, didFailWithError: URLError(e)); return }
        let resp = HTTPURLResponse(url: request.url!, statusCode: r.status, httpVersion: "HTTP/1.1", headerFields: r.headers)!
        // A redirect: continue with the SAME request headers on the new URL, the worst case for the token (the delegate must drop it).
        if (300..<400).contains(r.status), let loc = r.headers["Location"], let to = URL(string: loc) {
            var next = request
            next.url = to
            client?.urlProtocol(self, wasRedirectedTo: next, redirectResponse: resp)
            return
        }
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        let n = r.failAfter.map { min($0, r.body.count) } ?? r.body.count
        var i = 0
        while i < n {
            let j = min(n, i + 4096)
            client?.urlProtocol(self, didLoad: r.body.subdata(in: i..<j))
            i = j
        }
        if r.failAfter != nil {
            Thread.sleep(forTimeInterval: 0.1)   // let the delegate drain what was delivered, as a real cut connection would
            client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
        }
        else { client?.urlProtocolDidFinishLoading(self) }
    }
    override func stopLoading() {}
}

/// Converter double: writes valid converted directories (manifest + one file), can wait for a cancel.
final class FakeConverter: ModelConverter, @unchecked Sendable {
    let lock = NSLock()
    var commands: [ConvertCommand] = []
    var seenWeightSizes: [[String: Int64]] = []
    var blockOn: String?          // part name that waits for `cancel`
    var started: (() -> Void)?
    private var cancelledIDs: Set<String> = []

    func convert(_ cmd: ConvertCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
        lock.lock(); commands.append(cmd); lock.unlock()
        // The installer must hand over readable snapshot directories (symlinks into the local source included).
        var sizes: [String: Int64] = [:]
        for (k, dir) in cmd.weights {
            let e = FileManager.default.enumerator(atPath: dir)
            var n: Int64 = 0
            while let f = e?.nextObject() as? String {
                var st = stat()
                if stat(dir + "/" + f, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG { n += Int64(st.st_size) }   // follows links
            }
            sizes[k] = n
        }
        lock.lock(); seenWeightSizes.append(sizes); lock.unlock()
        for t in 1...3 { onEvent(.convertProgress(id: cmd.id, component: cmd.part, tensor: t, tensors: 3, bytesWritten: Int64(t * 100))) }
        if blockOn == cmd.part {
            started?()
            while true {
                lock.lock(); let c = cancelledIDs.contains(cmd.id); lock.unlock()
                if c { return .cancelled(completed: []) }
                try? await Task.sleep(nanoseconds: 5_000_000)
            }
        }
        let out = URL(fileURLWithPath: cmd.out)
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        try? Data(count: 64).write(to: out.appendingPathComponent("w.safetensors"))
        var m: [String: Any] = ["format": 1, "family": ModelLayout.manifestFamily(cmd.family), "part": cmd.part, "bits": cmd.family == .heartmula && cmd.part == "codec" ? 0 : cmd.bits,  // P7c: the engine stamps the codec bits 0
                                "files": [["name": "w.safetensors", "bytes": 64]]]
        if cmd.part == "dit", cmd.family == .acestep { m["variant"] = cmd.variant }
        try? JSONSerialization.data(withJSONObject: m).write(to: out.appendingPathComponent(ModelLayout.manifestName))
        return .converted(out: cmd.out, bytes: 64, seconds: 0.01, peakFootprintGB: 1)
    }

    func cancel(id: String) { lock.lock(); cancelledIDs.insert(id); lock.unlock() }
}

final class ModelInstallerTests: XCTestCase {
    // Small stand-ins for the four repositories, with real sha256 values.
    static func content(_ repo: String, _ path: String, _ n: Int) -> Data {
        var d = Data(); var i = 0
        let seed = Array((repo + path).utf8)
        while d.count < n { d.append(seed[i % seed.count] &+ UInt8(truncatingIfNeeded: i / seed.count)); i += 1 }
        return d
    }
    static func sha(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }

    static func repo(_ id: String, role: String, rev: String, files: [(String, Int, Bool)]) -> SourceRepo {
        SourceRepo(id: id, role: role, revision: rev, files: files.map { f in
            let d = content(id, f.0, f.1)
            return SourceFile(f.0, Int64(d.count), sha256: f.2 ? sha(d) : nil)
        })
    }

    static let sources = ModelSourceSet(
        root: repo("T/root", role: "root", rev: String(repeating: "a", count: 40), files: [("vae/config.json", 300, false), ("vae/w.safetensors", 50_000, true)]),
        planner: repo("T/planner", role: "planner", rev: String(repeating: "b", count: 40), files: [("config.json", 200, false), ("model.safetensors", 90_000, true)]),
        turbo: repo("T/turbo", role: "dit", rev: String(repeating: "c", count: 40), files: [("config.json", 100, false), ("model.safetensors", 70_000, true)]),
        sft: repo("T/sft", role: "dit", rev: String(repeating: "d", count: 40), files: [("config.json", 100, false), ("model.safetensors", 80_000, true)]))

    var all: [SourceRepo] { [Self.sources.root, Self.sources.planner, Self.sources.turbo, Self.sources.sft] }

    /// The server: `/<org>/<name>/resolve/<rev>/<path>` with Range support.
    func serve(tamper: Set<String> = [], failFirstOf: String? = nil, failAt: Int = 0) {
        var failed = false
        let repos = all
        FixtureHF.reset { req in
            let comps = req.url!.pathComponents.filter { $0 != "/" }
            guard comps.count >= 5, comps[2] == "resolve" else { return .init(status: 404) }
            let id = comps[0] + "/" + comps[1]
            let path = comps[4...].joined(separator: "/")
            guard let r = repos.first(where: { $0.id == id && $0.revision == comps[3] }), let f = r.files.first(where: { $0.path == path }) else {
                return .init(status: 404)
            }
            var body = Self.content(id, path, Int(f.bytes))
            if tamper.contains(path) { body[0] ^= 0xFF }
            if let range = req.value(forHTTPHeaderField: "Range"), range.hasPrefix("bytes=") {
                let start = Int(range.dropFirst(6).split(separator: "-")[0]) ?? 0
                return .init(status: 206, headers: ["Content-Range": "bytes \(start)-\(body.count - 1)/\(body.count)"],
                             body: body.subdata(in: start..<body.count))
            }
            var rep = FixtureHF.Reply(status: 200, headers: ["X-Linked-Size": "\(body.count)"], body: body)
            if let name = failFirstOf, id + "/" + path == name, !failed { failed = true; rep.failAfter = failAt }
            return rep
        }
    }

    func installer(models: URL, converter: ModelConverter, local: URL? = nil, free: Int64 = 1 << 50) -> ModelInstaller {
        var cfg = ModelInstaller.Config(models: models, baseURL: URL(string: "https://hf.test")!, localHFCache: local,
                                        sources: Self.sources,
                                        sessionConfiguration: { let c = URLSessionConfiguration.ephemeral; c.protocolClasses = [FixtureHF.self]; return c },
                                        freeBytes: { _ in free }, volumeName: { _ in "Fixture" })
        cfg.sources = Self.sources
        return ModelInstaller(config: cfg, converter: converter)
    }

    func total(_ repos: [SourceRepo]) -> Int64 { repos.reduce(0) { $0 + $1.totalBytes } }

    func listing(_ dir: URL) -> [String] {
        ((FileManager.default.enumerator(atPath: dir.path)?.allObjects as? [String]) ?? []).sorted()
    }

    // MARK: Tests

    func testInstallDownloadsConvertsAndDeletesTheOriginals() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        serve()
        let conv = FakeConverter()
        let inst = installer(models: models, converter: conv)
        let phases = Box<InstallProgress.Phase>()
        try await inst.install(variant: "turbo", bits: 8) { phases.append($0.phase) }
        let want = total([Self.sources.turbo, Self.sources.root, Self.sources.planner])
        XCTAssertEqual(inst.bytesDownloaded, want, "every byte once, nothing else")
        XCTAssertEqual(inst.bytesFromLocal, 0)
        // pinned revisions in every URL, never a branch
        for r in FixtureHF.seen {
            XCTAssertTrue(r.url!.path.contains("/resolve/" + String(repeating: "a", count: 40)) || r.url!.path.contains(String(repeating: "b", count: 40))
                          || r.url!.path.contains(String(repeating: "c", count: 40)), r.url!.path)
            XCTAssertFalse(r.url!.path.contains("/main/"))
        }
        // the engine was asked for shared then dit, with the staged snapshot directories and the revisions
        XCTAssertEqual(conv.commands.map(\.part), ["shared", "dit"])
        XCTAssertEqual(conv.commands[0].weights.keys.sorted(), ["dit", "planner", "root"])
        XCTAssertEqual(conv.commands[1].weights.keys.sorted(), ["dit"])
        XCTAssertEqual(conv.commands[0].revision["dit"], Self.sources.turbo.revision)
        XCTAssertEqual(conv.commands[0].out, ModelLayout.sharedDir(models, bits: 8).path)
        XCTAssertEqual(conv.commands[1].out, ModelLayout.ditDir(models, variant: "turbo", bits: 8).path)
        // install state = the manifests; the originals are gone
        let state = InstalledModels.scan(models: models)
        XCTAssertEqual(state.usableBits(variant: "turbo"), [8])
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
        XCTAssertEqual(listing(models), ["acestep", "acestep/shared-8bit", "acestep/shared-8bit/qmc-model.json", "acestep/shared-8bit/w.safetensors",
                                         "acestep/turbo-8bit", "acestep/turbo-8bit/qmc-model.json", "acestep/turbo-8bit/w.safetensors"])
        XCTAssertTrue(phases.all.contains(.downloading) && phases.all.contains(.converting) && phases.all.last == .done)
        // a second variant adds only its own repo (the shared parts exist)
        let conv2 = FakeConverter()
        let inst2 = installer(models: models, converter: conv2)
        FixtureHF.reset { _ in .init(status: 500) }
        serve()
        try await inst2.install(variant: "sft", bits: 8) { _ in }
        XCTAssertEqual(inst2.bytesDownloaded, Self.sources.sft.totalBytes)
        XCTAssertEqual(conv2.commands.map(\.part), ["dit"])
        XCTAssertEqual(InstalledModels.scan(models: models).componentIDs, ["acestep-shared", "acestep-turbo", "acestep-sft"])
    }

    func testResumeAfterAnInterruptionUsesRangeAndKeepsTheBytes() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        let big = Self.sources.planner.files[1]   // model.safetensors, 90 000 bytes
        serve(failFirstOf: "T/planner/" + big.path, failAt: 40_000)
        let conv = FakeConverter()
        let first = installer(models: models, converter: conv)
        do { try await first.install(variant: "turbo", bits: 8) { _ in }; XCTFail("the connection was cut") }
        catch let e as InstallError { if case .network = e {} else { XCTFail("\(e)") } }
        let partial = ModelLayout.stagingDir(models).appendingPathComponent("models--T--planner/model.safetensors.incomplete")
        XCTAssertEqual(ModelInstaller.size(of: partial), 40_000, "the partial download is kept for the next try")
        XCTAssertTrue(conv.commands.isEmpty)

        FixtureHF.reset { _ in .init(status: 500) }
        serve()
        let second = installer(models: models, converter: conv)
        let plan = second.plan(variant: "turbo", bits: 8)
        XCTAssertEqual(plan.fetchBytes, 50_000, "what is still to fetch: the 90 000-byte file minus its 40 000 partial bytes")
        try await second.install(variant: "turbo", bits: 8) { _ in }
        let ranged = FixtureHF.seen.first { $0.url!.path.hasSuffix("model.safetensors") && $0.url!.path.contains("planner") }
        XCTAssertEqual(ranged?.value(forHTTPHeaderField: "Range"), "bytes=40000-")
        XCTAssertEqual(second.bytesDownloaded, big.bytes - 40_000, "only the missing tail came over the wire")
        XCTAssertEqual(conv.commands.map(\.part), ["shared", "dit"])
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "turbo"), [8])
    }

    func testAShaMismatchIsRefusedAndNothingIsKept() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        serve(tamper: ["model.safetensors"])   // same size, one flipped byte
        let conv = FakeConverter()
        let inst = installer(models: models, converter: conv)
        do { try await inst.install(variant: "turbo", bits: 8) { _ in }; XCTFail("must refuse") }
        catch let e as InstallError { guard case .checksumMismatch = e else { return XCTFail("\(e)") } }
        XCTAssertTrue(conv.commands.isEmpty, "a refused file is never converted")
        let staged = listing(ModelLayout.stagingDir(models)).filter { $0.contains("model.safetensors") }
        XCTAssertTrue(staged.isEmpty, "the bad file is deleted, not parked: \(staged)")
        XCTAssertTrue(InstalledModels.scan(models: models).componentIDs.isEmpty)
    }

    func testCancelDuringConversionDeletesWhatThisInstallationWrote() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        // SFT is installed already (shared at 8 bits exists, written by someone else).
        try Self.writeConverted(models, part: "shared", variant: nil, bits: 8)
        try Self.writeConverted(models, part: "dit", variant: "sft", bits: 8)
        serve()
        let conv = FakeConverter()
        conv.blockOn = "dit"
        let inst = installer(models: models, converter: conv)
        conv.started = { inst.cancel() }
        do { try await inst.install(variant: "turbo", bits: 8) { _ in }; XCTFail("cancelled") }
        catch let e as InstallError { XCTAssertEqual(e, .cancelled) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path), "downloads removed")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "turbo", bits: 8).path))
        let state = InstalledModels.scan(models: models)
        XCTAssertEqual(state.usableBits(variant: "sft"), [8], "what existed before is untouched")
        XCTAssertNil(state.dits["turbo"])
    }

    func testCancelWhileDownloadingRemovesTheStagingFolderAndTheSharedPartItConverted() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        serve()
        let conv = FakeConverter()
        conv.blockOn = "dit"           // shared converts first and is written; the dit conversion is cancelled
        let inst = installer(models: models, converter: conv)
        conv.started = { inst.cancel() }
        do { try await inst.install(variant: "sft", bits: 6) { _ in }; XCTFail("cancelled") }
        catch let e as InstallError { XCTAssertEqual(e, .cancelled) }
        XCTAssertEqual(listing(models).filter { $0 != "acestep" }, [],
                       "nothing of this installation is left (not even the shared part it had converted)")
        // and a cancel before the first byte
        let inst2 = installer(models: models, converter: FakeConverter())
        do {
            try await inst2.install(variant: "sft", bits: 6) { p in if p.phase == .downloading { inst2.cancel() } }
            XCTFail("cancelled")
        } catch let e as InstallError { XCTAssertEqual(e, .cancelled) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
    }

    /// A hub cache holding the fixture repositories at the pinned revisions (blobs named by sha256, snapshots are symlinks).
    func makeHubCache(skip: Set<String> = []) throws -> URL {
        let cache = try Support.tempDir("qmc-hf")
        let hub = cache.appendingPathComponent("hub")
        let fm = FileManager.default
        for r in all {
            let base = hub.appendingPathComponent(r.hubDirectoryName)
            try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
            for f in r.files where !skip.contains(f.path) {
                let d = Self.content(r.id, f.path, Int(f.bytes))
                let blob = base.appendingPathComponent("blobs/" + (f.sha256 ?? Self.sha(d)))
                try d.write(to: blob)
                let link = base.appendingPathComponent("snapshots/\(r.revision)/\(f.path)")
                try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
                try fm.createSymbolicLink(atPath: link.path, withDestinationPath: String(repeating: "../", count: f.path.split(separator: "/").count + 1) + "blobs/" + blob.lastPathComponent)
            }
        }
        return cache
    }

    func snapshot(_ dir: URL) throws -> [String: Data] {
        var out: [String: Data] = [:]
        for f in listing(dir) {
            var isDir: ObjCBool = false
            let u = dir.appendingPathComponent(f)
            if FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir), !isDir.boolValue { out[f] = try Data(contentsOf: u) }
        }
        return out
    }

    func testTheLocalSourceIsUsedInPlaceAndNeverDeleted() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        let cache = try makeHubCache()
        let before = try snapshot(cache)
        serve()
        let conv = FakeConverter()
        let inst = installer(models: models, converter: conv, local: cache)
        XCTAssertEqual(inst.plan(variant: "turbo", bits: 8).fetchBytes, 0)
        try await inst.install(variant: "turbo", bits: 8) { _ in }
        XCTAssertEqual(inst.bytesDownloaded, 0, "no download when the local source holds the files")
        XCTAssertTrue(FixtureHF.seen.isEmpty)
        XCTAssertEqual(inst.bytesFromLocal, total([Self.sources.turbo, Self.sources.root, Self.sources.planner]))
        XCTAssertEqual(conv.seenWeightSizes.first?["planner"], Self.sources.planner.totalBytes, "the engine could read the local files")
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "turbo"), [8])
        XCTAssertEqual(try snapshot(cache), before, "the local source is read only: every file still there, unchanged")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))

        // also after a cancelled installation
        let models2 = try Support.tempDir("qmc-models").appendingPathComponent("models")
        let conv2 = FakeConverter(); conv2.blockOn = "shared"
        let inst2 = installer(models: models2, converter: conv2, local: cache)
        conv2.started = { inst2.cancel() }
        do { try await inst2.install(variant: "sft", bits: 8) { _ in }; XCTFail() } catch {}
        XCTAssertEqual(try snapshot(cache), before)
    }

    func testALocalFileWithTheWrongSizeIsNotUsed() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        let cache = try makeHubCache()
        // truncate one blob in the cache: the file is then downloaded instead
        let r = Self.sources.turbo
        let f = r.files[1]
        let blob = cache.appendingPathComponent("hub/\(r.hubDirectoryName)/blobs/\(f.sha256!)")
        try Data(count: 10).write(to: blob)
        serve()
        let inst = installer(models: models, converter: FakeConverter(), local: cache)
        try await inst.install(variant: "turbo", bits: 8) { _ in }
        XCTAssertEqual(inst.bytesDownloaded, f.bytes)
        XCTAssertEqual(try Data(contentsOf: blob).count, 10, "the cache is left as it was found")
    }

    func testTheDiskCheckRefusesBeforeAnythingIsWritten() async throws {
        let parent = try Support.tempDir("qmc-models")
        let models = parent.appendingPathComponent("models")
        serve()
        let conv = FakeConverter()
        let inst = installer(models: models, converter: conv, free: 1_000_000)   // the real converted sizes are ~11.8 GB
        do { try await inst.install(variant: "turbo", bits: 8) { _ in }; XCTFail("refused") }
        catch let e as InstallError {
            guard case .notEnoughDisk(let needed, let free, let volume) = e else { return XCTFail("\(e)") }
            XCTAssertEqual(free, 1_000_000)
            XCTAssertEqual(volume, "Fixture")
            XCTAssertGreaterThan(needed, 11_000_000_000)
            XCTAssertTrue(e.localizedDescription.contains("needed"))
        }
        XCTAssertTrue(FixtureHF.seen.isEmpty, "no request was made")
        XCTAssertTrue(conv.commands.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: models.path), "not even the models folder was created")
    }

    /// The refusal sits exactly at the plan's need: one byte short is refused, exactly enough is accepted.
    func testTheDiskCheckBoundaryIsTheExactNeed() async throws {
        let probe = installer(models: try Support.tempDir("qmc-models").appendingPathComponent("models"), converter: FakeConverter())
        let needed = probe.plan(variant: "turbo", bits: 8).neededBytes
        XCTAssertGreaterThan(needed, 0)

        serve()
        let short = installer(models: try Support.tempDir("qmc-models").appendingPathComponent("models"),
                              converter: FakeConverter(), free: needed - 1)
        do { try await short.install(variant: "turbo", bits: 8) { _ in }; XCTFail("one byte short must be refused") }
        catch let e as InstallError {
            guard case .notEnoughDisk = e else { return XCTFail("\(e)") }
        }

        serve()
        let exact = installer(models: try Support.tempDir("qmc-models").appendingPathComponent("models"),
                              converter: FakeConverter(), free: needed)
        do { try await exact.install(variant: "turbo", bits: 8) { _ in } }
        catch let e as InstallError {
            if case .notEnoughDisk = e { XCTFail("exactly enough space must not be refused") }
        }
    }

    func testRealEngineHostConvertThroughTheStub() async throws {
        let models = try Support.tempDir("qmc-models").appendingPathComponent("models")
        serve()
        let logs = try Support.tempDir("qmc-logs")
        let host = EngineHost(config: .init(executable: try Support.stubURL(for: self), environment: ["STUB_STEP_MS": "1"],
                                            logURL: logs.appendingPathComponent("e.log")))
        defer { Task { await host.stopAndWait() } }
        let inst = installer(models: models, converter: host)
        let seen = Box<InstallProgress>()
        try await inst.install(variant: "turbo", bits: 8) { seen.append($0) }
        XCTAssertTrue(seen.all.contains { $0.phase == .converting && $0.tensors == 6 && $0.tensor > 0 })
        XCTAssertEqual(InstalledModels.scan(models: models).usableBits(variant: "turbo"), [8])
        // the same engine process answers a following generate with the {converted, shared} weights of the install
        let w = InstalledModels.scan(models: models).weights(models: models, variant: "turbo")
        XCTAssertEqual(w?["converted"], ModelLayout.ditDir(models, variant: "turbo", bits: 8).path)
        XCTAssertEqual(w?["shared"], ModelLayout.sharedDir(models, bits: 8).path)
    }

    static func writeConverted(_ models: URL, part: String, variant: String?, bits: Int, bytes: Int = 64) throws {
        let dir = part == "shared" ? ModelLayout.sharedDir(models, bits: bits) : ModelLayout.ditDir(models, variant: variant ?? "turbo", bits: bits)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(count: bytes).write(to: dir.appendingPathComponent("w.safetensors"))
        var m: [String: Any] = ["format": 1, "family": "acestep", "part": part, "bits": bits, "files": [["name": "w.safetensors", "bytes": bytes]]]
        if let variant { m["variant"] = variant }
        try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent(ModelLayout.manifestName))
    }
}

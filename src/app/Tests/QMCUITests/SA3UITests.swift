import Foundation
import XCTest
@testable import QMCCore
@testable import QMCUI

/// URLProtocol standing in for huggingface.co in the model-level tests.
final class UIHF: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) -> (Int, Data))?
    nonisolated(unsafe) static var requests: [URLRequest] = []
    static let lock = NSLock()
    static func reset(_ h: @escaping (URLRequest) -> (Int, Data)) { lock.lock(); handler = h; requests = []; lock.unlock() }
    static var seen: [URLRequest] { lock.lock(); defer { lock.unlock() }; return requests }
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        Self.lock.lock(); Self.requests.append(request); let h = Self.handler; Self.lock.unlock()
        let (status, body) = h?(request) ?? (404, Data())
        let resp = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: nil)!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        if request.httpMethod != "HEAD" && !body.isEmpty { client?.urlProtocol(self, didLoad: body) }
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}

@MainActor
final class SA3UITests: XCTestCase {
    static let secret = "hf_UISECRET0123456789abcdefghijklmnopqrstu"
    static let fixture = SourceRepo(id: "T/sa3", role: "snapshot", revision: String(repeating: "e", count: 40),
                                    files: [SourceFile("model.safetensors", 6000), SourceFile("model_config.json", 120),
                                            SourceFile("t5gemma-b-b-ul2/config.json", 80), SourceFile("t5gemma-b-b-ul2/model.safetensors", 2000),
                                            SourceFile("t5gemma-b-b-ul2/tokenizer.json", 400)])

    override func setUp() {
        setenv("STUB_STEPS", "3", 1); setenv("STUB_STEP_MS", "5", 1); setenv("STUB_SECONDS", "0.5", 1)
    }

    private func makeModel(stub: Bool = false, token: String? = nil, env: [String: String] = [:]) throws -> (AppModel, URL, MemoryTokenStore) {
        let root = try UISupport.tempRoot()
        let tokens = MemoryTokenStore(token: token)
        let m = AppModel(paths: Paths(root: root), engineURL: stub ? try UISupport.stubURL(for: self) : nil, tokens: tokens, startTimers: false,
                         engineEnvironment: env)
        m.ensureProject()
        var sources = UISupport.fixtureSources
        sources.sa3 = Self.fixture
        m.installSources = sources
        m.installBaseURL = URL(string: "https://huggingface.co")!
        m.installSession = { let c = URLSessionConfiguration.ephemeral; c.protocolClasses = [UIHF.self]; return c }
        return (m, root, tokens)
    }

    /// The server: the gate's weight-file probe answers `probe`, the fixture repository is served as is.
    private func serve(probe: Int) {
        let gate = Catalogue.info(.stableaudio3).gate!
        UIHF.reset { req in
            let path = req.url!.path
            if path == "/\(gate.repo.id)/resolve/\(gate.repo.revision)/\(gate.probeFile)" { return (probe, Data()) }
            let comps = req.url!.pathComponents.filter { $0 != "/" }
            guard comps.count >= 5, comps[0] + "/" + comps[1] == Self.fixture.id,
                  let f = Self.fixture.files.first(where: { $0.path == comps[4...].joined(separator: "/") }) else { return (404, Data()) }
            return (200, UISupport.content(Self.fixture.id, f.path, Int(f.bytes)))
        }
    }

    // MARK: Keychain

    func testKeychainRoundTripInATestOnlyService() {
        let service = "com.exalandru.qmc.hf.test-\(UUID().uuidString)"
        let store = KeychainTokenStore(service: service)
        defer { store.clear() }
        XCTAssertNotEqual(service, KeychainTokenStore.defaultService)
        XCTAssertEqual(KeychainTokenStore.defaultService, "com.exalandru.qmc.hf", "the product's service name")
        XCTAssertNil(store.read())
        XCTAssertTrue(store.write("hf_first"))
        XCTAssertEqual(store.read(), "hf_first")
        XCTAssertTrue(store.write("hf_second"), "writing again replaces")
        XCTAssertEqual(store.read(), "hf_second")
        XCTAssertNil(KeychainTokenStore(service: service + "-other").read(), "another service does not see it")
        store.clear()
        XCTAssertNil(store.read())
    }

    // MARK: Composer

    func testComposerGreysWhatSA3DoesNotTakeAndKeepsTheValues() throws {
        let (m, _, _) = try makeModel()
        m.draft.lyrics = "[Verse]\nla la"; m.draft.language = "fr"; m.draft.instrumental = true
        m.draft.bpmText = "96"; m.draft.key = "D minor"; m.draft.lengthText = "0:45"; m.draft.prompt = "dub techno"
        m.selectModel(.stableaudio3, "medium")
        XCTAssertFalse(m.fieldEnabled(.lyrics)); XCTAssertFalse(m.fieldEnabled(.language))
        XCTAssertFalse(m.fieldEnabled(.timeSignature)); XCTAssertFalse(m.fieldEnabled(.instrumental))
        XCTAssertTrue(m.fieldEnabled(.bpm)); XCTAssertTrue(m.fieldEnabled(.key)); XCTAssertTrue(m.fieldEnabled(.duration))
        XCTAssertTrue(m.lyricsGreyed)
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nla la", "greyed fields keep their values")
        XCTAssertEqual(m.draft.language, "fr")
        let d = m.makeDraftRequest()
        XCTAssertEqual(d.lyrics, ""); XCTAssertEqual(d.language, ""); XCTAssertFalse(d.instrumental); XCTAssertNil(d.timeSignature)
        XCTAssertEqual(d.bpm, 96); XCTAssertEqual(d.key, "D minor"); XCTAssertEqual(d.duration, 45)
        XCTAssertTrue(Catalogue.validate(d).isEmpty)
        m.draft.lengthText = "6:21"
        XCTAssertEqual(Catalogue.validate(m.makeDraftRequest()).first?.code, .durationTooLong, "380 s is the limit")
        m.draft.lengthText = "6:20"
        XCTAssertTrue(Catalogue.validate(m.makeDraftRequest()).isEmpty)
        m.selectModel(.acestep, "sft")
        XCTAssertEqual(m.draft.lyrics, "[Verse]\nla la", "and are back on a model that uses them")
        XCTAssertEqual(m.settingsSummary, "32 steps · guidance 4 · planner on · random seed")
        m.selectModel(.stableaudio3, "medium")
        XCTAssertEqual(m.settingsSummary, "8 steps · random seed")
    }

    // MARK: Install sheet

    func testSA3SheetShowsRealSizesRowsAndTheGateOnlyWhenSomethingIsDownloaded() throws {
        let (m, root, _) = try makeModel()
        m.openInstall(.stableaudio3, "medium")
        var s = try XCTUnwrap(m.installSheet)
        XCTAssertEqual(s.components.map(\.id), ["stableaudio3-medium", "stableaudio3-shared"])
        XCTAssertEqual(s.bits, 8)
        XCTAssertTrue(s.sizesMeasured, "no ~ on measured rows")
        let f8 = try XCTUnwrap(ModelFootprints.footprint(variant: "medium", bits: 8))
        XCTAssertEqual(s.keptBytes(bits: 8), f8.ditBytes + f8.sharedBytes)
        XCTAssertEqual(s.keptBytes(of: s.components[0], bits: 8), f8.ditBytes)
        XCTAssertEqual(s.keptBytes(of: s.components[1], bits: 8), f8.sharedBytes)
        XCTAssertEqual(s.downloadBytes, Self.fixture.totalBytes)
        XCTAssertNotNil(s.gate, "files must come over the network: the licence gate applies")
        XCTAssertEqual(s.variantInfo.memoryGB[8], 5.18)
        XCTAssertNil(s.doesNotFitSentence)
        // a local cache holds every file: no download, no gate, no token needed
        let cache = try localCache(root)
        m.setLocalHFCache(cache.path)
        m.openInstall(.stableaudio3, "medium")
        s = try XCTUnwrap(m.installSheet)
        XCTAssertEqual(s.downloadBytes, 0)
        XCTAssertNil(s.gate, "the local Hugging Face cache needs no token")
        XCTAssertEqual(s.headerTagText, "nothing to download")
    }

    private func localCache(_ root: URL) throws -> URL {
        let cache = root.appendingPathComponent("hf-cache")
        let fm = FileManager.default
        let r = Self.fixture
        let base = cache.appendingPathComponent("hub/\(r.hubDirectoryName)")
        try fm.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        for (i, f) in r.files.enumerated() {
            try UISupport.content(r.id, f.path, Int(f.bytes)).write(to: base.appendingPathComponent("blobs/b\(i)"))
            let link = base.appendingPathComponent("snapshots/\(r.revision)/\(f.path)")
            try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: String(repeating: "../", count: f.path.split(separator: "/").count + 1) + "blobs/b\(i)")
        }
        return cache
    }

    // MARK: The gate through the model

    func testInstallWithoutATokenSaysSoOutlinesTheFieldAndTouchesNothing() async throws {
        let (m, root, _) = try makeModel(stub: true)
        serve(probe: 200)
        m.openInstall(.stableaudio3, "medium")
        m.install()
        XCTAssertFalse(m.installSheet?.isInstalling ?? true)
        XCTAssertEqual(m.installSheet?.accessState, .noToken)
        XCTAssertEqual(m.installSheet?.tokenOutlined, true)
        XCTAssertNil(m.installSheet?.message, "the gate note itself says what is missing; the generic note is not repeated")
        XCTAssertTrue(UIHF.seen.isEmpty, "no request without a token")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(root.appendingPathComponent("models")).path))
        m.shutdown()
    }

    func testCheckAccessStatesAndTheTokenGoesToTheKeychain() async throws {
        let (m, _, tokens) = try makeModel()
        m.openInstall(.stableaudio3, "medium")
        m.checkAccess()
        XCTAssertEqual(m.installSheet?.accessState, .noToken)
        for (status, want) in [(200, AccessState.ok), (401, .tokenInvalid), (403, .licenceNotAccepted)] {
            serve(probe: status)
            m.installSheet?.tokenField = Self.secret
            m.checkAccess()
            let done = await UISupport.eventually(10) { m.installSheet?.accessState == want }
            XCTAssertTrue(done, "\(status) → \(want), got \(String(describing: m.installSheet?.accessState))")
            XCTAssertEqual(tokens.token, Self.secret, "the typed token was put into the token store")
            XCTAssertEqual(m.installSheet?.tokenField, "", "and the field was emptied")
            XCTAssertEqual(m.installSheet?.tokenOutlined, want != .ok)
            XCTAssertEqual(UIHF.seen.last?.httpMethod, "HEAD")
            XCTAssertEqual(UIHF.seen.last?.value(forHTTPHeaderField: "Authorization"), "Bearer " + Self.secret)
        }
        XCTAssertEqual(m.tokenAccess, .licenceNotAccepted)
        // network error, said as such
        UIHF.reset { _ in (0, Data()) }
        let c = URLSessionConfiguration.ephemeral
        final class Dead: URLProtocol, @unchecked Sendable {
            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
            override func startLoading() { client?.urlProtocol(self, didFailWithError: URLError(.notConnectedToInternet)) }
            override func stopLoading() {}
        }
        c.protocolClasses = [Dead.self]
        m.installSession = { c }
        m.checkAccess()
        let net = await UISupport.eventually(10) { if case .network = m.installSheet?.accessState { return true }; return false }
        XCTAssertTrue(net)
    }

    func testInstallIsBlockedBy403AndNothingIsDownloadedThenWorksOnceAccessIsGiven() async throws {
        let (m, root, _) = try makeModel(stub: true, token: Self.secret)
        let models = root.appendingPathComponent("models")
        serve(probe: 403)
        m.openInstall(.stableaudio3, "medium")
        m.install()
        let blocked = await UISupport.eventually(20) { m.installRun == nil && m.installSheet?.accessState == .licenceNotAccepted }
        XCTAssertTrue(blocked)
        XCTAssertEqual(m.installSheet?.isInstalling, false)
        XCTAssertEqual(m.installSheet?.tokenOutlined, true)
        XCTAssertEqual(UIHF.seen.map { $0.httpMethod }, ["HEAD"], "only the access probe left the app")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.stagingDir(models).path))
        XCTAssertTrue(m.installedModels.componentIDs.isEmpty)

        serve(probe: 200)
        m.install()
        let done = await UISupport.eventually(30) { m.installRun == nil && m.installSheet == nil }
        XCTAssertTrue(done)
        XCTAssertEqual(m.installedModels.usableBits(variant: "medium"), [8])
        XCTAssertTrue(m.installedComponents.isSuperset(of: ["stableaudio3-medium", "stableaudio3-shared"]))
        let seen = UIHF.seen
        XCTAssertEqual(seen.filter { $0.httpMethod == "GET" }.count, 5)
        for r in seen { XCTAssertEqual(r.value(forHTTPHeaderField: "Authorization"), "Bearer " + Self.secret) }
        XCTAssertEqual(m.modelState(.stableaudio3, "medium"), .onDisk)
        m.shutdown()
    }

    /// Nothing the app writes or logs holds the token: library, models folder, engine log, the stub's command log.
    func testTheTokenNeverAppearsInAnyFileOrLog() async throws {
        let stubLog = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root, _) = try makeModel(stub: true, token: Self.secret, env: ["STUB_LOG": stubLog.path])
        serve(probe: 200)
        m.openInstall(.stableaudio3, "medium")
        m.install()
        let done = await UISupport.eventually(30) { m.installRun == nil && m.installSheet == nil }
        XCTAssertTrue(done)
        // a typed token also goes only to the token store
        m.openInstall(.stableaudio3, "medium", changingPrecision: true)
        m.installSheet?.tokenField = Self.secret + "-typed"
        m.checkAccess()
        _ = await UISupport.eventually(10) { m.installSheet?.accessState == .ok }
        m.persistPrefs(); m.saveSettings()
        m.shutdown()
        var scanned = 0
        for base in [root, stubLog.deletingLastPathComponent()] {
            let e = FileManager.default.enumerator(at: base, includingPropertiesForKeys: [.isRegularFileKey])
            while let u = e?.nextObject() as? URL {
                guard (try? u.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true else { continue }
                let data = try Data(contentsOf: u)
                scanned += 1
                XCTAssertNil(data.range(of: Data("hf_UISECRET".utf8)), "token found in \(u.path)")
            }
        }
        XCTAssertGreaterThan(scanned, 4)
        XCTAssertTrue(FileManager.default.fileExists(atPath: m.paths.engineLogURL.path), "the engine log exists and was scanned")
        XCTAssertTrue(FileManager.default.fileExists(atPath: stubLog.path), "the command log exists and was scanned")
    }

    // MARK: Generate, remove, change precision

    func testGenerateWithSA3SendsConvertedAndSharedAndSetsThePeak() async throws {
        let log = try UISupport.tempRoot().appendingPathComponent("commands.log")
        let (m, root, _) = try makeModel(stub: true, env: ["STUB_LOG": log.path])
        let models = root.appendingPathComponent("models")
        try UISupport.fakeConverted(models, part: "shared", variant: nil, bits: 6, family: .stableaudio3)
        try UISupport.fakeConverted(models, part: "dit", variant: "medium", bits: 6, family: .stableaudio3)
        m.refreshStatus()
        m.requireInstalledModels = true
        XCTAssertEqual(m.modelState(.stableaudio3, "medium"), .onDisk)
        XCTAssertTrue(m.generateLabel.hasPrefix("Download"), "ACE-Step is still the selected model and is not installed")
        m.selectModel(.stableaudio3, "medium")
        XCTAssertEqual(m.generateLabel, "Generate")
        m.draft.prompt = "soft piano"; m.draft.lengthText = "0:30"; m.draft.takes = 2
        m.generate()
        XCTAssertNil(m.generateProblem)
        let ok = await UISupport.eventually(30) { m.entries.first?.takes.filter { $0.status == .done }.count == 2 }
        XCTAssertTrue(ok)
        XCTAssertEqual(m.peakFootprintGB, 1.5, "status bar memory comes from the done event's peakFootprintGB")
        XCTAssertEqual(m.loadedModel, "SA3 Medium")
        XCTAssertEqual(m.entries.first?.request.params, ["steps": .int(8)])
        let sent = try String(contentsOf: log).split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
            .first { $0["cmd"] as? String == "generate" }
        let cmd = try XCTUnwrap(sent)
        XCTAssertEqual(cmd["family"] as? String, "stableaudio3")
        XCTAssertEqual(cmd["weights"] as? [String: String], ["converted": ModelLayout.ditDir(models, variant: "medium", bits: 6).path,
                                                             "shared": ModelLayout.sharedDir(models, bits: 6, family: .stableaudio3).path])
        XCTAssertNil(cmd["lyrics"]); XCTAssertNil(cmd["language"]); XCTAssertNil(cmd["timeSignature"])
        XCTAssertEqual((cmd["duration"] as? NSNumber)?.doubleValue, 30)
        XCTAssertEqual((cmd["takes"] as? [[String: Any]])?.count, 2)
        m.shutdown()
    }

    func testRemoveAndChangePrecisionFromThePickerRowWorkForSA3() throws {
        let (m, root, _) = try makeModel()
        let models = root.appendingPathComponent("models")
        try UISupport.fakeConverted(models, part: "shared", variant: nil, bits: 8, family: .stableaudio3)
        try UISupport.fakeConverted(models, part: "dit", variant: "medium", bits: 8, family: .stableaudio3)
        try UISupport.fakeConverted(models, part: "shared", variant: nil, bits: 8)   // ACE-Step's, must stay
        m.refreshStatus()
        m.changePrecision(.stableaudio3, "medium")
        XCTAssertEqual(m.installSheet?.changing, true)
        XCTAssertEqual(m.installSheet?.bits, 6, "the other precision is offered first")
        XCTAssertEqual(m.installSheet?.missing.map(\.id), ["stableaudio3-medium", "stableaudio3-shared"])
        m.installSheet = nil
        m.removeModel(.stableaudio3, "medium")
        XCTAssertNotNil(m.pendingRemoveModel)
        XCTAssertFalse(m.installedComponents.isEmpty)
        m.confirmRemoveModel()
        XCTAssertFalse(m.installedComponents.contains("stableaudio3-medium"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.ditDir(models, variant: "medium", bits: 8).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8, family: .stableaudio3).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: ModelLayout.sharedDir(models, bits: 8).path), "ACE-Step's shared part is not SA3's business")
    }
}

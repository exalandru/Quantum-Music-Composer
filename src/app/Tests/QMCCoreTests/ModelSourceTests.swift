import Foundation
import QMCTestSupport
import QuantumModels
import QuantumStore
import XCTest
@testable import QMCCore

/// `ModelSource` (QMC's door to the store, on `AppModels`) against an in-memory transport and a temp store root: the requirements, the
/// sheet's rows, installing, the job JSON of each family under leases (golden), lease lifetime (job, warm engine, removal), and the
/// I1 gate (no model URL and no models folder in the app's sources). Never the network, never the user's store.
@MainActor
final class ModelSourceTests: XCTestCase {
    private let bundle = "com.exalandru.qmc"

    /// Golden job JSONs live next to the tests; `UPDATE_GOLDENS=1` rewrites them.
    private static let goldens = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Goldens", isDirectory: true)

    // MARK: requirements

    func testRequirementsFileIsTheBrief() throws {
        let r = ModelSource.bundledRequirements()
        XCTAssertEqual(r.schema, "quantum-requirements/1")
        XCTAssertEqual(r.models.map(\.modelId), ["acestep-15-xl-turbo", "acestep-15-xl-sft", "sa3-medium", "heartmula-3b", "heartmula-tokenizer", "minimax-music3-gguf", "gemma-4-e4b-it"])
        XCTAssertTrue(r.models.allSatisfy { $0.optional }, "nothing is needed by every job: every model is optional")
        let byId = Dictionary(uniqueKeysWithValues: r.models.map { ($0.modelId, $0) })
        for id in ["acestep-15-xl-turbo", "acestep-15-xl-sft", "sa3-medium", "heartmula-3b", "gemma-4-e4b-it"] { XCTAssertEqual(byId[id]?.defaultVariant, .q8, id) }
        for id in ["heartmula-tokenizer", "minimax-music3-gguf"] { XCTAssertEqual(byId[id]?.defaultVariant, .native, id) }
        for m in r.models.dropLast() {
            XCTAssertEqual(m.section, "Music models", m.modelId); XCTAssertEqual(m.sectionHint, "install the ones you compose with", m.modelId)
        }
        XCTAssertEqual(byId["gemma-4-e4b-it"]?.section, "Enhance")
        XCTAssertEqual(byId["acestep-15-xl-turbo"]?.role, "ACE-Step XL Turbo — fast, songs with vocals")
        XCTAssertEqual(byId["acestep-15-xl-sft"]?.role, "ACE-Step XL SFT — slower, more faithful")
        XCTAssertEqual(byId["sa3-medium"]?.role, "Stable Audio 3 — instrumentals and sound")
        XCTAssertEqual(byId["heartmula-3b"]?.role, "HeartMuLa 3B — songs with vocals")
        XCTAssertEqual(byId["minimax-music3-gguf"]?.role, "MiniMax Music 3 — songs with vocals")
        XCTAssertEqual(byId["gemma-4-e4b-it"]?.role, "rewrites your description before composing")
        XCTAssertEqual(byId["heartmula-3b"]?.group, "HeartMuLa"); XCTAssertEqual(byId["heartmula-tokenizer"]?.group, "HeartMuLa")
        XCTAssertNil(byId["sa3-medium"]?.group)
        // minRelease = the release of the live catalogue (sequence 13) for the five published models; 1 for the two not published yet
        XCTAssertEqual(byId["acestep-15-xl-turbo"]?.minRelease, 2); XCTAssertEqual(byId["acestep-15-xl-sft"]?.minRelease, 2)
        XCTAssertEqual(byId["sa3-medium"]?.minRelease, 1); XCTAssertEqual(byId["heartmula-3b"]?.minRelease, 2); XCTAssertEqual(byId["gemma-4-e4b-it"]?.minRelease, 2)
        XCTAssertEqual(byId["heartmula-tokenizer"]?.minRelease, 1); XCTAssertEqual(byId["minimax-music3-gguf"]?.minRelease, 1)
        XCTAssertEqual(SuiteApp.qmc.bundleId, bundle, "the requirement key is the bundle id (store spec §5)")
        // the build script ships the same file next to the icon
        let shipped = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/QMCCore/Resources/quantum-requirements.json")
        XCTAssertTrue(FileManager.default.fileExists(atPath: shipped.path))
    }

    func testRowsAreTheRequirementsGroupedBySection() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        await fx.source.refreshCatalogue()
        let models = fx.source.models
        XCTAssertEqual(models.requirementKey, bundle)
        XCTAssertEqual(models.sections.map(\.title), ["Music models", "Enhance"])
        XCTAssertEqual(models.sections[0].hint, "install the ones you compose with")
        XCTAssertEqual(models.rows.map(\.id), ["acestep-15-xl-turbo", "acestep-15-xl-sft", "sa3-medium", "HeartMuLa", "minimax-music3-gguf", "gemma-4-e4b-it"])
        XCTAssertEqual(models.row("acestep-15-xl-turbo")?.variants, [.q8, .q6, .q4])
        XCTAssertEqual(models.row("minimax-music3-gguf")?.variants, [.native]); XCTAssertEqual(models.row("minimax-music3-gguf")?.isFixed, true)
        XCTAssertEqual(models.row("gemma-4-e4b-it")?.role, "rewrites your description before composing")
        XCTAssertTrue(models.rows.allSatisfy { !$0.isRequired && $0.installedVariant == nil })
        // the RAM rule is the hook: 8 bits where the measured peak plus the headroom fits, else 6
        let turbo = try XCTUnwrap(models.catalogue?.models.first { $0.modelId == "acestep-15-xl-turbo" })
        let rec = ModelSource.recommendedVariant(turbo)
        XCTAssertEqual(rec, ProcessInfo.processInfo.physicalMemory >= UInt64(20) << 30 ? .q8 : .q6)
        XCTAssertNil(ModelSource.recommendedVariant(try XCTUnwrap(models.catalogue?.models.first { $0.modelId == "gemma-4-e4b-it" })), "no measured footprint: no recommendation")
    }

    // MARK: install

    func testInstallThroughTheSheetRecordsTheRequirementUnderTheBundleIdAndTheStateFollows() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        await fx.source.refreshCatalogue()
        let m = fx.source.models
        XCTAssertFalse(fx.source.isInstalled(.music(family: .acestep, variant: "turbo")))
        m.select("acestep-15-xl-turbo", .q6)
        m.get("acestep-15-xl-turbo")
        await m.waitForInstall()
        await fx.source.reload()
        let installs = try await fx.store.installs()
        XCTAssertEqual(installs.requirements, [InstallRequirement(app: bundle, modelId: "acestep-15-xl-turbo", variant: .q6, minRelease: 2)])
        XCTAssertEqual(fx.source.installedVariants, ["acestep-15-xl-turbo": .q6])
        XCTAssertTrue(fx.source.isInstalled(.music(family: .acestep, variant: "turbo")))
        XCTAssertFalse(fx.source.isInstalled(.music(family: .acestep, variant: "sft")))
        XCTAssertEqual(m.row("acestep-15-xl-turbo")?.installedVariant, .q6)
        XCTAssertEqual(fx.source.downloadBytes(.music(family: .acestep, variant: "turbo")), 0)
        XCTAssertGreaterThan(fx.source.downloadBytes(.music(family: .acestep, variant: "sft")), 0)
        // acquiring takes the variant the app installed
        let lease = try await fx.source.acquire(.music(family: .acestep, variant: "turbo"))
        let w = try lease.weights()
        XCTAssertEqual(w.models.map(\.variant), ["q6"]); XCTAssertEqual(w.models.map(\.bits), [6])
        await lease.release()
    }

    func testTheClickThroughLicenceIsAskedBeforeStableAudioInstalls() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        await fx.source.refreshCatalogue()
        let m = fx.source.models
        m.select("sa3-medium", .q8); m.get("sa3-medium")
        let asked = await UISupport2.eventually { m.licenseRequest != nil }
        XCTAssertTrue(asked)
        XCTAssertEqual(m.licenseRequest?.modelId, "sa3-medium")
        let none = try await fx.store.installs(); XCTAssertTrue(none.requirements.isEmpty, "nothing is written before the licence is accepted")
        m.acceptLicense()
        await m.waitForInstall()
        await fx.source.reload()
        XCTAssertTrue(fx.source.isInstalled(.music(family: .stableaudio3, variant: "medium")))
    }

    func testACancelledInstallLeavesNoRequirementAndGetResumes() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        await fx.source.refreshCatalogue()
        let m = fx.source.models
        let firstBlob = StoreFixture.remote("acestep-15-xl-turbo/q8/dit/model-00001.safetensors")
        fx.transport.pauseOnce(firstBlob, afterBytes: 100)
        m.select("acestep-15-xl-turbo", .q8); m.get("acestep-15-xl-turbo")
        let running = await UISupport2.eventually { fx.transport.calls(to: firstBlob).count == 1 }
        XCTAssertTrue(running)
        m.cancel(); await m.waitForInstall()
        await fx.source.reload()
        let installs = try await fx.store.installs()
        XCTAssertTrue(installs.requirements.isEmpty, "a cancelled install leaves no requirement")
        XCTAssertTrue(installs.installed.isEmpty)
        XCTAssertTrue(fx.source.installedVariants.isEmpty)
        // Get again: it finishes
        m.get("acestep-15-xl-turbo"); await m.waitForInstall(); await fx.source.reload()
        XCTAssertEqual(fx.source.installedVariants.keys.sorted(), ["acestep-15-xl-turbo"])
    }

    func testAnotherAppsRequirementDoesNotCountAsInstalledForQMC() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        await fx.source.refreshCatalogue()
        let cached = try await fx.source.models.catalogueClient.cached(store: fx.store)
        let entry = try XCTUnwrap(cached?.models.first { $0.modelId == "sa3-medium" })
        _ = try await fx.store.install(entry: entry, variant: .q8, app: "com.exalandru.qu", minRelease: 1, transport: fx.transport, acceptLicense: { _ in true })
        await fx.source.reload()
        XCTAssertFalse(fx.source.isInstalled(.music(family: .stableaudio3, variant: "medium")), "the store has it, not on QMC's requirements")
        do { _ = try await fx.source.acquire(.music(family: .stableaudio3, variant: "medium")); XCTFail("must throw") }
        catch { XCTAssertEqual(error as? ModelSourceError, .notInstalled("Stable Audio 3 Medium")) }
        let held = await fx.store.currentLease(); XCTAssertNil(held, "a failed acquire leaves no lease")
        XCTAssertEqual(fx.source.models.row("sa3-medium")?.alsoUsedBy.map(\.id), ["qu"])
    }

    /// The HeartMuLa row groups `heartmula-3b` (q8 q6 q4) with `heartmula-tokenizer` (native only). QuantumKit offers the song
    /// model's variants for the row and installs the tokenizer at its only variant, whatever the row's selection.
    func testHeartMuLaRowInstallsTheSongModelAtTheChosenVariantAndTheTokenizerAtNative() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        await fx.source.refreshCatalogue()
        let m = fx.source.models
        let row = try XCTUnwrap(m.row("HeartMuLa"))
        XCTAssertEqual(row.modelIds, ["heartmula-3b", "heartmula-tokenizer"])
        XCTAssertEqual(row.variants, [.q8, .q6, .q4], "the choices are the song model's")
        m.select("HeartMuLa", .q6)
        m.get("HeartMuLa")
        await m.waitForInstall()
        await fx.source.reload()
        XCTAssertNil(m.activities["HeartMuLa"])
        let installs = try await fx.store.installs()
        XCTAssertEqual(installs.requirements.map { "\($0.modelId):\($0.variant.rawValue)" }.sorted(),
                       ["heartmula-3b:q6", "heartmula-tokenizer:native"])
        XCTAssertEqual(m.row("HeartMuLa")?.installedVariant, .q6)
        XCTAssertTrue(fx.source.isInstalled(.music(family: .heartmula, variant: "happy-new-year")))
    }

    // MARK: the job JSON (golden)

    /// Every job of a family on the store: install what it reads (as the Portal would), enqueue through the real queue with
    /// `StoreJobModels`, capture the command the engine gets, normalise the volatile parts and compare with the golden file.
    private func golden(_ name: String, family: Family, variant: String, installs: [(String, QuantumStore.Variant)]) async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        for (id, v) in installs { try await fx.install(id, v) }
        let (store, root) = try Support.makeStore(); defer { try? FileManager.default.removeItem(at: root) }
        let cap = CapturingRunner()
        let q = try Queue(store: store, runner: cap, models: StoreJobModels(fx.source))
        let p = try store.createProject(title: "P", id: "p")
        _ = try q.enqueue(projectID: p.id, draft: DraftRequest(family: family, variant: variant, prompt: "synthwave", lyrics: "[Verse]\nla", duration: 30), seeds: [7])
        _ = await q.waitUntilIdle()
        let cmd = try XCTUnwrap(cap.cmds.first)
        var json = String(decoding: try JSONSerialization.data(withJSONObject: cmd.json(), options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes]), as: UTF8.self)
        json = json.replacingOccurrences(of: fx.root.resolvingSymlinksInPath().path, with: "<STORE>").replacingOccurrences(of: fx.root.path, with: "<STORE>")
            .replacingOccurrences(of: cmd.id, with: "<REQUEST>").replacingOccurrences(of: store.paths.audioDir.resolvingSymlinksInPath().path, with: "<AUDIO>")
            .replacingOccurrences(of: store.paths.audioDir.path, with: "<AUDIO>")
        json = json.replacingOccurrences(of: #"<AUDIO>/[0-9A-Fa-f-]+\.wav"#, with: "<AUDIO>/<TAKE>.wav", options: .regularExpression)
        XCTAssertFalse(json.contains(NSTemporaryDirectory()), "no machine path in a golden")
        let file = Self.goldens.appendingPathComponent("\(name).json")
        if ProcessInfo.processInfo.environment["UPDATE_GOLDENS"] == "1" {
            try FileManager.default.createDirectory(at: Self.goldens, withIntermediateDirectories: true)
            try Data((json + "\n").utf8).write(to: file)
        }
        let expected = try String(contentsOf: file, encoding: .utf8)
        XCTAssertEqual(json + "\n", expected, name)
        // and the held lease: the engine files are blobs of the store
        XCTAssertTrue(json.contains("<STORE>/blobs/"), name)
    }

    func testJobJSONAceStepTurbo() async throws {
        try await golden("generate-acestep-turbo", family: .acestep, variant: "turbo", installs: [(StoreModels.aceStepTurbo, .q8)])
    }
    func testJobJSONStableAudio() async throws {
        try await golden("generate-stableaudio3", family: .stableaudio3, variant: "medium", installs: [(StoreModels.stableAudio3, .q6)])
    }
    func testJobJSONHeartMuLaTwoModels() async throws {
        try await golden("generate-heartmula", family: .heartmula, variant: "happy-new-year", installs: [(StoreModels.heartMuLa, .q8), (StoreModels.heartMuLaTokenizer, .native)])
    }
    func testJobJSONMiniMax() async throws {
        try await golden("generate-minimax3", family: .minimax3, variant: "music-3", installs: [(StoreModels.miniMax, .native)])
    }

    func testJobJSONEnhance() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        try await fx.install(StoreModels.rewriter, .q4)
        let jobs = StoreJobModels(fx.source)
        let h = try await jobs.beginRewriter()
        let cmd = EnhanceCommand(id: "e1", weights: h.weights, target: .acestep, prompt: "synthwave", hasLyrics: false)
        var json = String(decoding: try JSONSerialization.data(withJSONObject: cmd.json(), options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes]), as: UTF8.self)
        json = json.replacingOccurrences(of: fx.root.resolvingSymlinksInPath().path, with: "<STORE>").replacingOccurrences(of: fx.root.path, with: "<STORE>")
        let file = Self.goldens.appendingPathComponent("enhance-gemma.json")
        if ProcessInfo.processInfo.environment["UPDATE_GOLDENS"] == "1" { try Data((json + "\n").utf8).write(to: file) }
        XCTAssertEqual(json + "\n", try String(contentsOf: file, encoding: .utf8))
        XCTAssertEqual(h.weights.models.first?.bits, 4)
        await h.end(.cancelled(completed: []))
        await fx.source.warm.releaseAll()
    }

    func testAJobNeedsEveryModelOfItsFamily() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        try await fx.install(StoreModels.heartMuLa, .q8)       // the tokenizer is missing
        let jobs = StoreJobModels(fx.source)
        do { _ = try await jobs.begin(family: .heartmula, variant: "happy-new-year"); XCTFail("must throw") }
        catch { XCTAssertEqual(error as? ModelSourceError, .notInstalled("HeartMuLa 3B")) }
        let held = await fx.store.currentLease(); XCTAssertNil(held, "all or nothing: the song model's lease was given back")
    }

    // MARK: lease lifetime (I5)

    /// A runner that holds the job until released, then ends it as told.
    final class Held: EngineRunner, @unchecked Sendable {
        let lock = NSLock(); var go = false; var started = false
        let outcome: GenerateOutcome
        init(_ o: GenerateOutcome) { outcome = o }
        var hasStarted: Bool { lock.withLock { started } }
        func release() { lock.withLock { go = true } }
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            lock.withLock { started = true }
            while !lock.withLock({ go }) { try? await Task.sleep(nanoseconds: 5_000_000) }
            return outcome
        }
        func cancel(id: String) { release() }
    }
    final class CapturingRunner: EngineRunner, @unchecked Sendable {
        let lock = NSLock(); var cmds: [GenerateCommand] = []
        func generate(_ cmd: GenerateCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome {
            lock.withLock { cmds.append(cmd) }
            return .done(seconds: 0, peakMemoryGB: nil, peakFootprintGB: nil)
        }
        func cancel(id: String) {}
    }

    /// The store's lease of this process while the job runs, then after it ended: returns (during, after) counts of leased manifests.
    private func leaseCounts(family: Family, variant: String, installs: [(String, QuantumStore.Variant)], outcome: GenerateOutcome,
                             then: (StoreFixture) async -> Void = { _ in }) async throws -> (during: Int, after: Int, afterEngineGone: Int) {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        for (id, v) in installs { try await fx.install(id, v) }
        let (store, root) = try Support.makeStore(); defer { try? FileManager.default.removeItem(at: root) }
        let runner = Held(outcome)
        let q = try Queue(store: store, runner: runner, models: StoreJobModels(fx.source))
        let p = try store.createProject(title: "P", id: "p")
        let before = await fx.store.currentLease(); XCTAssertNil(before)
        _ = try q.enqueue(projectID: p.id, draft: DraftRequest(family: family, variant: variant, prompt: "x", duration: 30), seeds: [1])
        let started = await UISupport2.eventually { runner.hasStarted }
        XCTAssertTrue(started)
        let during = await fx.store.currentLease()?.manifests.count ?? 0
        runner.release()
        _ = await q.waitUntilIdle()
        let after = await fx.store.currentLease()?.manifests.count ?? 0
        fx.source.warm.engineGone()          // the engine unloads, quits or dies
        await fx.source.warm.releaseAll()
        let gone = await fx.store.currentLease()?.manifests.count ?? 0
        await then(fx)
        return (during, after, gone)
    }

    func testTheLeaseIsHeldDuringAJobAndGivenBackWhenItEnds() async throws {
        let ace: [(String, QuantumStore.Variant)] = [(StoreModels.aceStepTurbo, .q8)]
        // success of a family the engine keeps resident: the lease moves to the warm hold; released when the engine lets go
        var r = try await leaseCounts(family: .acestep, variant: "turbo", installs: ace, outcome: .done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil))
        XCTAssertEqual(r.during, 1, "held while the job runs"); XCTAssertEqual(r.after, 1, "kept by the warm engine"); XCTAssertEqual(r.afterEngineGone, 0, "released on unload / quit / death")
        // cancelled: the engine may hold what it loaded: the warm hold, released with the engine
        r = try await leaseCounts(family: .acestep, variant: "turbo", installs: ace, outcome: .cancelled(completed: []))
        XCTAssertEqual([r.during, r.after, r.afterEngineGone], [1, 1, 0])
        // failed after the load began: same
        r = try await leaseCounts(family: .acestep, variant: "turbo", installs: ace, outcome: .failed(code: "runtime", message: "boom", completed: []))
        XCTAssertEqual([r.during, r.after, r.afterEngineGone], [1, 1, 0])
        // refused before anything was loaded: released at once
        r = try await leaseCounts(family: .acestep, variant: "turbo", installs: ace, outcome: .failed(code: "weights", message: "missing dit/config.json", completed: []))
        XCTAssertEqual([r.during, r.after, r.afterEngineGone], [1, 0, 0])
        // the engine died: released at once
        r = try await leaseCounts(family: .acestep, variant: "turbo", installs: ace, outcome: .died(reason: "crash", exitCode: 1, signal: nil))
        XCTAssertEqual([r.during, r.after, r.afterEngineGone], [1, 0, 0])
        // MiniMax: the child process holds nothing afterwards, and the engine dropped the other families: released at once
        r = try await leaseCounts(family: .minimax3, variant: "music-3", installs: [(StoreModels.miniMax, .native)], outcome: .done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil))
        XCTAssertEqual([r.during, r.after, r.afterEngineGone], [1, 0, 0])
        // HeartMuLa: two models, two manifests under lease
        r = try await leaseCounts(family: .heartmula, variant: "happy-new-year", installs: [(StoreModels.heartMuLa, .q8), (StoreModels.heartMuLaTokenizer, .native)],
                                  outcome: .done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil))
        XCTAssertEqual([r.during, r.after, r.afterEngineGone], [2, 2, 0])
    }

    func testAnotherFamilyReplacesTheWarmLeaseAndMiniMaxDropsIt() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        try await fx.install(StoreModels.aceStepTurbo, .q8); try await fx.install(StoreModels.stableAudio3, .q8); try await fx.install(StoreModels.miniMax, .native)
        let jobs = StoreJobModels(fx.source)
        let ok = GenerateOutcome.done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil)
        let a = try await jobs.begin(family: .acestep, variant: "turbo"); await a.end(ok)
        XCTAssertEqual(fx.source.warm.heldCount, 1); XCTAssertTrue(fx.source.warm.holds(anyOf: ["acestep-15-xl-turbo"]))
        let s = try await jobs.begin(family: .stableaudio3, variant: "medium")
        let both = await fx.store.currentLease()?.manifests.count; XCTAssertEqual(both, 2, "the new job is leased before the engine swaps")
        await s.end(ok)
        XCTAssertFalse(fx.source.warm.holds(anyOf: ["acestep-15-xl-turbo"]), "one family resident at a time: the other's lease went")
        XCTAssertTrue(fx.source.warm.holds(anyOf: ["sa3-medium"]))
        let mm = try await jobs.begin(family: .minimax3, variant: "music-3"); await mm.end(ok)
        XCTAssertEqual(fx.source.warm.heldCount, 0, "a MiniMax request unloads the resident family")
        let none = await fx.store.currentLease(); XCTAssertNil(none)
    }

    func testAStopBetweenTheStartOfAJobAndItsEndDoesNotKeepTheLease() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        try await fx.install(StoreModels.aceStepTurbo, .q8)
        let jobs = StoreJobModels(fx.source)
        let h = try await jobs.begin(family: .acestep, variant: "turbo")
        fx.source.warm.engineGone()                   // the engine was stopped while the job ended
        await h.end(.done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil))
        await fx.source.warm.releaseAll()
        let none = await fx.store.currentLease(); XCTAssertNil(none, "the weights were gone: no lease kept for them")
    }

    /// Quit: `releaseAll` runs while the engine's stop callback calls `engineGone` from another thread. Whichever takes the hold first,
    /// nothing may be left under lease when `releaseAll` returns (the flake of testTheWarmEngineHoldsTheLeaseUntilItUnloadsOrQuits).
    func testReleaseAllRacingEngineGoneLeavesNothingUnderLease() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        try await fx.install(StoreModels.aceStepTurbo, .q8)
        let jobs = StoreJobModels(fx.source)
        let warm = fx.source.warm
        for round in 0..<150 {
            let h = try await jobs.begin(family: .acestep, variant: "turbo")
            await h.end(.done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil))
            XCTAssertEqual(warm.heldCount, 1)
            async let gone: Void = Task.detached { warm.engineGone() }.value
            async let all: Void = Task.detached { await warm.releaseAll() }.value
            _ = await (gone, all)
            let left = await fx.store.currentLease()
            XCTAssertNil(left, "round \(round): a release started by engineGone was still running when releaseAll returned")
            if left != nil { break }
        }
    }

    func testRemovingAModelFirstLetsTheWarmEngineGoThenCollects() async throws {
        let fx = try await StoreFixture.make(); defer { fx.cleanUp() }
        try await fx.install(StoreModels.aceStepTurbo, .q8)
        let jobs = StoreJobModels(fx.source)
        let h = try await jobs.begin(family: .acestep, variant: "turbo")
        await h.end(.done(seconds: 1, peakMemoryGB: nil, peakFootprintGB: nil))
        XCTAssertEqual(fx.source.warm.heldCount, 1)
        let released = Box<[String]>()
        let warm = fx.source.warm
        fx.source.models.willRelease = { ids in released.append(ids); await warm.release(anyOf: ids) }   // what AppModel wires (plus the engine's unload)
        let m = fx.source.models
        m.requestRemoval("acestep-15-xl-turbo")
        XCTAssertNotNil(m.removalPrompt)
        _ = try await m.confirmRemoval()
        XCTAssertEqual(released.all, [["acestep-15-xl-turbo"]], "asked before the requirement went")
        XCTAssertEqual(warm.heldCount, 0)
        await fx.source.refreshInstalled()
        XCTAssertTrue(fx.source.installedVariants.isEmpty)
        let blobs = try FileManager.default.contentsOfDirectory(atPath: fx.root.appendingPathComponent("blobs/sha256").path)
        XCTAssertTrue(blobs.isEmpty || blobs.allSatisfy { (try? FileManager.default.contentsOfDirectory(atPath: fx.root.appendingPathComponent("blobs/sha256/\($0)").path))?.isEmpty ?? true },
                      "nothing leased, nothing required: the blobs are collected")
    }

    // MARK: I1: no model URL and no models folder in the app

    func testNoModelURLAndNoModelsFolderInTheAppSources() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Sources")
        var files: [URL] = []
        let e = try XCTUnwrap(FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil))
        for case let u as URL in e where ["swift", "json", "md"].contains(u.pathExtension) { files.append(u) }
        XCTAssertGreaterThan(files.count, 20, "the gate scans the app")
        let forbidden = ["huggingface.co", "hf.co/", "hf.co\"", "modelsDir", "modelsFolder", "localHFCache", "HF_HOME", "KeychainTokenStore", "SecItemAdd"]
        var hits: [String] = []
        for f in files {
            let text = try String(contentsOf: f, encoding: .utf8)
            for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                for k in forbidden where line.contains(k) { hits.append("\(f.lastPathComponent):\(i + 1): \(k)") }
                // a models directory built from the data root: `appendingPathComponent("models")`
                if line.contains("appendingPathComponent(\"models") { hits.append("\(f.lastPathComponent):\(i + 1): models dir") }
            }
        }
        XCTAssertEqual(hits, [], "licence pages and model files come from the catalogue and the manifest; no listed exception is needed")
    }

    /// The app's store root is `StoreLocation`'s answer for the same environment and home (variable set, variable absent).
    @MainActor
    func testStoreRootFollowsStoreLocation() {
        let home = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-home-\(UUID().uuidString)", isDirectory: true)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-scratch-\(UUID().uuidString)", isDirectory: true).path
        let set = [StoreLocation.environmentKey: scratch]
        let withVariable = ModelSource.standard(env: set, home: home).storeRoot
        let withoutVariable = ModelSource.standard(env: [:], home: home).storeRoot
        XCTAssertEqual(withVariable, StoreLocation.resolve(environment: set, home: home))
        XCTAssertEqual(withVariable.path, scratch)
        XCTAssertEqual(withoutVariable, StoreLocation.resolve(environment: [:], home: home))
        XCTAssertEqual(withoutVariable.path, home.appendingPathComponent(StoreLocation.defaultRelativePath).path)
    }
}

/// Polling helper of this file (the suite's `Support.eventually` is not main-actor).
@MainActor
enum UISupport2 {
    static func eventually(_ timeout: TimeInterval = 10, _ condition: @MainActor () -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        return condition()
    }

}

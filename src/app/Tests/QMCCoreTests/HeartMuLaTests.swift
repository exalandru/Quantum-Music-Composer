import XCTest
@testable import QMCCore

/// HeartMuLa 3B happy-new-year in the app: catalogue entry (the engine's contract), request mapping, and how a song the model ended
/// early is shown. Installing and resolving its two store models: `ModelSourceTests`.
final class HeartMuLaTests: XCTestCase {
    // MARK: Catalogue = the engine's contract

    func testCatalogueEntryFollowsTheEnginesContract() throws {
        let info = Catalogue.info(.heartmula)
        XCTAssertEqual(info.fields, [.lyrics, .instrumental, .duration], "no bpm / key / time signature / language")
        XCTAssertEqual(info.promptLabel, "Tags")
        XCTAssertEqual(info.promptPlaceholder, "synthwave, synthesizer, nostalgic, driving")
        XCTAssertTrue(info.promptHelp.hasPrefix("Comma-separated tags (genre, instruments, mood), not a description."))
        XCTAssertTrue(info.promptHelp.contains("instrumental is a request, not a guarantee"))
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
        XCTAssertEqual(StoreModels.ids(family: .heartmula, variant: "happy-new-year"), ["heartmula-3b", "heartmula-tokenizer"], "two store models: the song model + codec and the tokenizer")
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
        let q = try Queue(store: store, runner: CapturingRunner())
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
        let q = try Queue(store: store, runner: cap)
        let p = try store.createProject(title: "P", id: "p")
        let d = DraftRequest(family: .heartmula, variant: "happy-new-year", prompt: "synthwave, nostalgic", lyrics: "[Verse]\nla la",
                             instrumental: false, duration: 30, params: ["topK": .int(40)], takes: 2)
        _ = try q.enqueue(projectID: p.id, draft: d, seeds: [21, 22])
        _ = await q.waitUntilIdle()
        let j = try XCTUnwrap(cap.cmds.first).json()
        XCTAssertEqual(j["family"] as? String, "heartmula")
        XCTAssertEqual((j["weights"] as? [String: Any])?.isEmpty, true, "no store attached: a development engine needs no weights")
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

}

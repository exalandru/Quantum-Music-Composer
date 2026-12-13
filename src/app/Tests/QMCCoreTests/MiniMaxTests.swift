import CryptoKit
import XCTest
@testable import QMCCore

/// MiniMax-Music3 in the app (the engine's own MLX pipeline): the catalogue entry follows the engine's contract (src/engine PROTOCOL.md item 12),
/// the request the queue sends, and how the 0.3 takes map onto the entry. Installing and resolving `minimax-music3`: `ModelSourceTests`.
final class MiniMaxTests: XCTestCase {
    // MARK: Catalogue = the engine's contract

    func testCatalogueEntryFollowsTheEnginesContract() throws {
        let info = Catalogue.info(.minimax3)
        XCTAssertEqual(info.fields, [.lyrics, .instrumental, .bpm, .key, .duration], "0.3 FIELDS; the engine refuses timeSignature and language")
        XCTAssertEqual(info.label, "MiniMax-Music3", "the licence asks for the name in the interface")
        let note = try XCTUnwrap(info.usageNote, "the Acceptable Use Policy is stated next to the composer")
        XCTAssertTrue(note.contains("Acceptable Use Policy") && note.contains("machine-generated"))
        for f in Catalogue.families where f.family != .minimax3 { XCTAssertNil(f.usageNote, f.label) }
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
        XCTAssertEqual(v.speedNote, "slow (~4.5× real time)")
        XCTAssertEqual(v.memoryGB.keys.sorted(), [4, 6, 8], "q8, q6, q4")
        XCTAssertTrue(v.memoryMeasured)
        XCTAssertEqual(StoreModels.ids(family: .minimax3, variant: "music-3"), ["minimax-music3"])
        XCTAssertEqual(StoreModels.footprintVariant("minimax-music3"), "music-3")
    }

    func testFootprintIsTheMeasuredRun() throws {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        url.appendPathComponent("tools/bench/footprints-minimax.json")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let run = try XCTUnwrap(json["generate120s"] as? [String: Any])
        // q8 is the longest song measured (161.76 s, 15.82 GB), not the 120 s run: the highest measured peak
        let longest = try XCTUnwrap(((json["longestSongMeasured"] as? [String: Any])?["q8"] as? [String: Any])?["peakFootprintGB"] as? NSNumber).doubleValue
        let q8At120 = try XCTUnwrap(((run["q8"] as? [String: Any])?["peakFootprintGB"]) as? NSNumber).doubleValue
        XCTAssertGreaterThan(longest, q8At120)
        XCTAssertEqual(try XCTUnwrap(ModelFootprints.footprint(variant: "music-3", bits: 8)).peakGB, longest, "q8 uses the highest measured peak")
        let bytes = try XCTUnwrap(json["convertedBytes"] as? [String: [String: Any]])
        let v = try XCTUnwrap(Catalogue.variant(.minimax3, "music-3"))
        for bits in [8, 6, 4] {
            let key = "q\(bits)"
            // q6 / q4 were only measured at 120 s; their longer-song peaks are not in the repo and are not guessed
            let peak = bits == 8 ? longest : ((run[key] as? [String: Any])?["peakFootprintGB"] as? NSNumber)?.doubleValue
            let fp = try XCTUnwrap(ModelFootprints.footprint(variant: "music-3", bits: bits), key)
            XCTAssertEqual(fp.peakGB, peak, key)
            XCTAssertEqual(v.memoryGB[bits], peak, key)
            XCTAssertGreaterThan(fp.peakGB, 5, "a measured peak, not a placeholder")
            XCTAssertEqual(fp.ditBytes, (bytes[key]?["own"] as? NSNumber)?.int64Value, key)
            XCTAssertEqual(fp.sharedBytes, (bytes[key]?["shared"] as? NSNumber)?.int64Value, key)
        }
        // the recommendation: 8 bits when the peak plus 8 GB fits, else 6, else 4; below that nothing fits
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 96 << 30), .bits(8))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 24 << 30), .bits(8))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 20 << 30), .bits(6))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 18 << 30), .bits(4))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 16 << 30), .doesNotFit(peakGB: 9.93))
        // other models keep their two-precision rule
        XCTAssertEqual(ModelFootprints.recommendation(variant: "turbo", ramBytes: 16 << 30), .doesNotFit(peakGB: 11.98))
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
        let q = try Queue(store: store, runner: cap)
        let p = try store.createProject(title: "P", id: "p")
        let d = DraftRequest(family: .minimax3, variant: "music-3", prompt: "Synthwave, driving", lyrics: "[Verse]\nla", instrumental: false,
                             bpm: 92, key: "D minor", timeSignature: nil, duration: 30, language: "", params: ["steps": .int(12)], takes: 2)
        _ = try q.enqueue(projectID: p.id, draft: d, seeds: [31, 32])
        _ = await q.waitUntilIdle()
        let j = try XCTUnwrap(cap.cmds.first).json()
        XCTAssertEqual(j["family"] as? String, "minimax3")
        XCTAssertEqual((j["weights"] as? [String: Any])?.isEmpty, true, "no store attached: a development engine needs no weights")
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

}

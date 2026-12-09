import CryptoKit
import XCTest
@testable import QMCCore

/// MiniMax Music 3 in the app (interim runtime, plan D9): the catalogue entry follows the engine's contract (src/engine PROTOCOL.md item 12),
/// the request the queue sends, and how the 0.3 takes map onto the entry. Installing and resolving `minimax-music3-gguf`: `ModelSourceTests`.
final class MiniMaxTests: XCTestCase {
    // MARK: Catalogue = the engine's contract

    func testCatalogueEntryFollowsTheEnginesContract() throws {
        let info = Catalogue.info(.minimax3)
        XCTAssertEqual(info.fields, [.lyrics, .instrumental, .bpm, .key, .duration], "0.3 FIELDS; the engine refuses timeSignature and language")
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
        XCTAssertEqual(StoreModels.ids(family: .minimax3, variant: "music-3"), ["minimax-music3-gguf"])
        // the five GGUF files of the Q8 set (QMC 0.3 `engines/minimax.py FILES`), logical paths `gguf/<name>`
        XCTAssertEqual(StoreModels.miniMaxFiles, ["MiniMax-Music3-language_model-Q8_0.gguf", "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf",
                                                  "MiniMax-Music3-transformer-Q8_0.gguf", "MiniMax-Music3-condition_encoder-F32.gguf", "MiniMax-Music3-vocoder-F32.gguf"])
        XCTAssertEqual(ModelFootprints.miniMaxQ8Bytes, 12_822_947_200, "the sum of the five files at the pinned revision")
    }

    func testFootprintIsTheMeasuredRun() throws {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        url.appendPathComponent("tools/bench/footprints-minimax.json")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let run = try XCTUnwrap(json["generate30s"] as? [String: Any])
        XCTAssertEqual(ModelFootprints.miniMaxPeakGB, (run["peakFootprintGB"] as? NSNumber)?.doubleValue)
        XCTAssertGreaterThan(ModelFootprints.miniMaxPeakGB, 5, "a measured peak, not the 0.0 placeholder")
        XCTAssertEqual(ModelFootprints.footprint(variant: "music-3", bits: 8)?.ditBytes, ModelFootprints.miniMaxQ8Bytes)
        XCTAssertEqual(ModelFootprints.footprint(variant: "music-3", bits: 8)?.sharedBytes, 0)
        XCTAssertEqual((json["convertedBytes"] as? NSNumber)?.int64Value, ModelFootprints.miniMaxQ8Bytes, "nothing is converted: kept = downloaded")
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

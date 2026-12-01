import Foundation
import MLX
import Tokenizers
import XCTest

@testable import QMCEngine

/// Shared planner fixtures (tokenizer + vocabulary tables are built once per test process).
enum PlannerFixtures {
    nonisolated(unsafe) static var cachedVocab: PlannerVocab?

    static func directory() throws -> URL {
        guard let s = TestSupport.snapshot("ACE-Step/acestep-5Hz-lm-4B") else {
            throw XCTSkip("acestep-5Hz-lm-4B not downloaded under \(TestSupport.hub.path)")
        }
        return s
    }

    static func vocab() async throws -> PlannerVocab {
        if let v = cachedVocab { return v }
        let planner = Planner(directory: try directory())
        let v = try await planner.vocab(maxDuration: 600)
        cachedVocab = v
        return v
    }

    static func json(_ name: String) throws -> [String: Any] {
        let url = TestSupport.goldens.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("golden \(name) missing in \(TestSupport.goldens.path); run tools/goldens/acestep_xl_capture.py planner / planner-misc / planner-edge")
        }
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    }

    static func ints(_ a: MLXArray) -> [Int] { a.asType(.int32).asArray(Int32.self).map { Int($0) } }
}

/// Replays the scores the reference saw: the two data-dependent decisions come from the recording.
struct RecordedOracle: ScoreOracle {
    let top: Int
    let lang: Int
    func top1() -> Int { top }
    func best(among candidates: [Int]) -> Int { lang }
}

final class PlannerTests: XCTestCase {
    // MARK: prompts and tokenizer

    func testPromptTextAndIdsMatchPython() async throws {
        let g = try PlannerFixtures.json("planner.json")
        let main = try XCTUnwrap(g["main"] as? [String: Any])
        let prompts = try XCTUnwrap(main["prompts"] as? [String: String])
        let ids = try XCTUnwrap(main["ids"] as? [String: [Int]])
        let caption = try XCTUnwrap(g["caption"] as? String), lyrics = try XCTUnwrap(g["lyrics"] as? String)
        let cot = try XCTUnwrap(main["cot_text"] as? String)
        let vocab = try await PlannerFixtures.vocab()

        let swift: [String: String] = [
            "p1_cond": PlannerPrompts.phase1(caption: caption, lyrics: lyrics),
            "p1_uncond": PlannerPrompts.phase1Uncond(lyrics: lyrics),
            "p2_cond": PlannerPrompts.phase2(caption: caption, lyrics: lyrics, cot: cot),
            "p2_uncond": PlannerPrompts.phase2Uncond(),
        ]
        for (k, text) in swift {
            XCTAssertEqual(text, prompts[k], "prompt text \(k)")
            XCTAssertEqual(vocab.encode(text), ids[k], "prompt ids \(k)")
            print("PLANNER prompt \(k): \(ids[k]!.count) ids equal")
        }
        // the CoT block the Python flow built from the parsed metadata
        let md = try XCTUnwrap(main["metadata"] as? [String: Any])
        let m = PlannerMetadata(
            bpm: md["bpm"] as? Int, caption: md["caption"] as? String, duration: md["duration"] as? Int, keyscale: md["keyscale"] as? String,
            language: md["language"] as? String, timesignature: md["timesignature"] as? String)
        XCTAssertEqual(PlannerPrompts.cotText(m), cot, "CoT YAML of the main flow")

        // vocabulary facts the FSM relies on
        let tokInfo = try XCTUnwrap(g["tok"] as? [String: Int])
        XCTAssertEqual(vocab.eos, tokInfo["eos"])
        XCTAssertEqual(vocab.vocabSize, tokInfo["len"])
        XCTAssertEqual(vocab.audioCodeIds.first, tokInfo["audio_code_0"])
        XCTAssertEqual(vocab.audioCodeIds.last, tokInfo["audio_code_63999"])
        XCTAssertEqual(vocab.audioCodeIds.count, 64000)
        XCTAssertEqual(vocab.newline, g["newline"] as? Int)
        XCTAssertEqual(vocab.audioCodeIds.last! - vocab.audioCodeIds.first! + 1, 64000, "audio code ids are contiguous")
    }

    // MARK: YAML and parser

    func testYAMLChainOfThoughtMatchesPyYAML() throws {
        let g = try PlannerFixtures.json("planner-misc.json")
        let cases = try XCTUnwrap(g["yaml"] as? [[String: Any]])
        var bad: [String] = []
        for c in cases {
            let md = try XCTUnwrap(c["metadata"] as? [String: Any])
            let m = PlannerMetadata(
                bpm: md["bpm"] as? Int, caption: md["caption"] as? String, duration: md["duration"] as? Int, keyscale: md["keyscale"] as? String,
                language: md["language"] as? String, timesignature: md["timesignature"] as? String)
            let got = PlannerPrompts.cotText(m)
            if got != (c["cot"] as? String) { bad.append("got \(got.debugDescription) want \((c["cot"] as? String ?? "").debugDescription)") }
        }
        XCTAssertTrue(bad.isEmpty, "\(bad.count) of \(cases.count) YAML cases differ:\n" + bad.prefix(5).joined(separator: "\n"))
        print("PLANNER yaml cases equal: \(cases.count)")
    }

    func testParseLMOutputMatchesPython() throws {
        let g = try PlannerFixtures.json("planner.json")
        let scenarios = try XCTUnwrap(g["scenarios"] as? [String: [String: Any]])
        for (name, s) in scenarios {
            let text = try XCTUnwrap(s["text"] as? String)
            let md = try XCTUnwrap(s["metadata"] as? [String: Any])
            let got = PlannerParser.metadata(from: text)
            let want = PlannerMetadata(
                bpm: md["bpm"] as? Int, caption: md["caption"] as? String, duration: md["duration"] as? Int, genres: md["genres"] as? String,
                keyscale: md["keyscale"] as? String, language: md["language"] as? String, timesignature: md["timesignature"] as? String)
            XCTAssertEqual(got, want, "parse_lm_output \(name)")
        }
    }

    // MARK: sampler

    func testSamplerMatchesMLXLM() throws {
        TestSupport.configureMetal()
        let g = try PlannerFixtures.json("planner-misc.json")
        let draws = try XCTUnwrap(g["draws"] as? [Int])
        let kept = try XCTUnwrap(g["kept"] as? [Int])
        let V = try XCTUnwrap(g["V"] as? Int)
        MLXRandom.seed(777)
        var got: [Int] = []
        for i in 0 ..< draws.count {
            let logits = MLXRandom.normal([1, V], key: MLXRandom.key(UInt64(100 + i))) * Float(3.0)
            let lp = logits - logSumExp(logits, keepDims: true)
            let t = PlannerSampler.sample(logprobs: lp, temperature: 0.85, topP: 0.9, topK: 0)
            eval(t)
            got.append(t.item(Int.self))
        }
        XCTAssertEqual(got, draws, "categorical draws after mx.random.seed(777)")
        for (i, k) in kept.enumerated() {
            let logits = MLXRandom.normal([1, V], key: MLXRandom.key(UInt64(100 + i))) * Float(3.0)
            let lp = logits - logSumExp(logits, keepDims: true)
            let f = PlannerSampler.topP(lp, 0.9)
            XCTAssertEqual(MLX.sum(f .> -Float.infinity).item(Int.self), k, "top-p kept set \(i)")
        }
        // repetition penalty: the pinned loop's formula
        let rin = try XCTUnwrap(g["rep_in"] as? [Double]).map { Float($0) }
        let rout = try XCTUnwrap(g["rep_out"] as? [Double]).map { Float($0) }
        let ids = try XCTUnwrap(g["rep_ids"] as? [Int])
        let r = PlannerSampler.repetitionPenalty(MLXArray(rin).reshaped(1, -1), tokens: ids, penalty: 1.3)
        let rv = hostFloats(r)
        for i in 0 ..< rout.count { XCTAssertEqual(rv[i], rout[i], accuracy: 1e-6, "repetition penalty [\(i)]") }
    }

    // MARK: FSM

    /// Runs one recorded sequence through the Swift FSM and compares the allowed set at every step.
    private func replay(
        _ name: String, arrays a: [String: MLXArray], config: PlannerFSMConfig, vocab: PlannerVocab, expectCompleted: Bool = true
    ) throws -> (steps: Int, mismatches: [String]) {
        let tokens = PlannerFixtures.ints(a["\(name)_tokens"]!), top1 = PlannerFixtures.ints(a["\(name)_top1"]!)
        let lang = PlannerFixtures.ints(a["\(name)_lang"]!), setIdx = PlannerFixtures.ints(a["\(name)_set"]!)
        let flat = PlannerFixtures.ints(a["sets_flat"]!), off = PlannerFixtures.ints(a["sets_off"]!)
        let fsm = PlannerFSM(vocab: vocab, config: config)
        var mismatches: [String] = []
        for i in 0 ..< tokens.count {
            let want = Set(flat[off[setIdx[i]] ..< off[setIdx[i] + 1]])
            let before = fsm.state
            let decision = fsm.decide(oracle: RecordedOracle(top: top1[i], lang: lang[i]))
            let got = fsm.allowedSet(decision)
            if got != want {
                let extra = got.subtracting(want).sorted().prefix(6), missing = want.subtracting(got).sorted().prefix(6)
                mismatches.append("\(name) step \(i) state \(before.rawValue): swift-only \(extra) python-only \(missing) (sizes \(got.count) vs \(want.count))")
            }
            if tokens[i] >= 0 { fsm.update(token: tokens[i]) }
        }
        if expectCompleted && fsm.state != .completed { mismatches.append("\(name): final state \(fsm.state.rawValue), expected COMPLETED") }
        return (tokens.count, mismatches)
    }

    private func config(from json: [String: Any]) -> PlannerFSMConfig {
        var c = PlannerFSMConfig()
        let user = (json["user"] as? [String: Any]) ?? [:]
        c.userMetadata = PlannerUserMetadata(
            bpm: user["bpm"] as? Int, caption: user["caption"] as? String, duration: user["duration"] as? Int, genres: user["genres"] as? String,
            keyscale: user["keyscale"] as? String, language: user["language"] as? String, timesignature: user["timesignature"] as? String)
        c.skipCaption = json["skip_caption"] as? Bool ?? false
        c.skipLanguage = json["skip_language"] as? Bool ?? false
        c.skipGenres = json["skip_genres"] as? Bool ?? true
        c.stopAtReasoning = true
        return c
    }

    /// The allowed-token sets of the Swift FSM equal the Python processor's at every step of the four recorded CoT generations
    /// (free, user-forced fields, genres on, the QMC flow) and of the two scripted edge walks (bpm 300 / 30, duration 600 / 10,
    /// sharp / flat keyscale, `yue`, genres trie).
    func testFSMAllowedSetsEqualPythonProcessor() async throws {
        let vocab = try await PlannerFixtures.vocab()
        let g = try PlannerFixtures.json("planner.json")
        let scenarios = try XCTUnwrap(g["scenarios"] as? [String: [String: Any]])
        let arrays = try TestSupport.golden("planner-fsm.safetensors")
        var all: [String] = []
        var steps = 0
        for name in ["free", "forced", "genres", "qmc"] {
            let cfg = config(from: try XCTUnwrap(scenarios[name]?["cfg"] as? [String: Any]))
            let r = try replay(name, arrays: arrays, config: cfg, vocab: vocab)
            print("PLANNER fsm \(name): \(r.steps) steps, \(r.mismatches.count) mismatches")
            steps += r.steps
            all += r.mismatches
        }
        let edge = try TestSupport.golden("planner-fsm-edge.safetensors")
        let edgeJSON = try PlannerFixtures.json("planner-fsm-edge.json")
        for name in ["edge_max", "edge_min"] {
            var cfg = PlannerFSMConfig()
            cfg.skipGenres = (edgeJSON[name] as? [String: Any])?["skip_genres"] as? Bool ?? true
            cfg.stopAtReasoning = true
            let r = try replay(name, arrays: edge, config: cfg, vocab: vocab)
            print("PLANNER fsm \(name): \(r.steps) steps, \(r.mismatches.count) mismatches")
            steps += r.steps
            all += r.mismatches
        }
        print("PLANNER fsm total steps compared: \(steps)")
        XCTAssertTrue(all.isEmpty, "\(all.count) allowed-set mismatches:\n" + all.prefix(10).joined(separator: "\n"))
    }

    // MARK: teacher-forced logits

    private struct Seq { let name: String; let head: Bool }

    private func compareLogits(_ net: PlannerModel, tag: String, tolRel: Double?, yard: [String: Double]?) throws -> [String: Double] {
        let g = try TestSupport.golden("planner-logits.safetensors")
        var results: [String: Double] = [:]
        for s in [Seq(name: "p1", head: true), Seq(name: "p2c", head: true), Seq(name: "p2u", head: false)] {
            let ids = g["\(s.name)_ids"]!.reshaped(1, -1)
            let plen = PlannerFixtures.ints(g["\(s.name)_plen"]!)[0]
            let logits = net.logits(ids)[0]  // [L, V]
            eval(logits)
            let parts: [(String, MLXArray)] = (s.head ? [("head", logits[0 ..< 64])] : []) + [("gen", logits[(plen - 1) ..< (plen + 63)])]
            for (part, got) in parts {
                let ref = g["\(s.name)_\(part)_f32"]!
                let r = TestSupport.rel(got, ref)
                // greedy agreement on every row (what the sampler's top-1 would be)
                let agree = zip(PlannerFixtures.ints(MLX.argMax(got, axis: -1)), PlannerFixtures.ints(MLX.argMax(ref, axis: -1))).filter { $0 == $1 }.count
                let key = "\(s.name)_\(part)"
                results[key] = r.relL2
                TestSupport.log("planner logits \(tag) \(key) (64 rows x 217204)", r, tolRel: tolRel ?? (yard?[key].map { $0 * 1.5 } ?? 0))
                print("PLANNER logits \(tag) \(key): argmax agreement \(agree)/64")
                if let tol = tolRel { XCTAssertLessThanOrEqual(r.relL2, tol, "\(tag) \(key)") }
                if yard != nil, let py = g["\(s.name)_\(part)_bf16"] {
                    // the same bf16 network in mlx-lm: the two bf16 paths should agree far more closely than either does with fp32
                    let d = TestSupport.rel(got, py)
                    TestSupport.log("planner logits bf16 vs mlx-lm bf16 \(key)", d, tolRel: 1e-6)
                    XCTAssertLessThanOrEqual(d.relL2, 1e-6, "\(key) Swift bf16 vs mlx-lm bf16")
                }
                if let y = yard?[key] { XCTAssertLessThanOrEqual(r.relL2, 1.5 * y, "\(tag) \(key) vs 1.5 x python bf16 distance \(y)") }
            }
        }
        return results
    }

    /// fp32 compute, bf16-rounded weights (as shipped) against torch fp32 on the same bf16 weights.
    func testTeacherForcedLogitsFP32() throws {
        TestSupport.configureMetal()
        let dir = try PlannerFixtures.directory()
        _ = try TestSupport.golden("planner-logits.safetensors")
        let net = try PlannerModel(directory: dir, precision: .fp32)
        _ = try compareLogits(net, tag: "fp32", tolRel: 3e-5, yard: nil)
        MLX.Memory.clearCache()
    }

    /// bf16 compute against the fp32 reference, with mlx-lm's own bf16 distance as the yardstick (as the DiT was asserted in P1a).
    func testTeacherForcedLogitsBF16() throws {
        TestSupport.configureMetal()
        let dir = try PlannerFixtures.directory()
        let g = try TestSupport.golden("planner-logits.safetensors")
        var yard: [String: Double] = [:]
        for (key, ref) in [("p1_head", "p1_head"), ("p1_gen", "p1_gen"), ("p2c_head", "p2c_head"), ("p2c_gen", "p2c_gen"), ("p2u_gen", "p2u_gen")] {
            yard[key] = TestSupport.rel(g["\(ref)_bf16"]!, g["\(ref)_f32"]!).relL2
        }
        print("PLANNER python bf16 vs fp32 yardstick: \(yard.sorted { $0.key < $1.key }.map { "\($0.key)=\(String(format: "%.3e", $0.value))" }.joined(separator: " "))")
        let net = try PlannerModel(directory: dir, precision: .bf16)
        _ = try compareLogits(net, tag: "bf16", tolRel: nil, yard: yard)
        MLX.Memory.clearCache()
    }

    // MARK: generation with the real model

    /// 10 s -> exactly 50 codes then EOS; the fields the user fixed appear verbatim in the CoT, phase 1 ends at EOS.
    func testPlanEOSAtFiveTimesDurationAndUserFieldsVerbatim() async throws {
        TestSupport.configureMetal()
        let dir = try PlannerFixtures.directory()
        let g = try PlannerFixtures.json("planner.json")
        let caption = try XCTUnwrap(g["caption"] as? String), lyrics = try XCTUnwrap(g["lyrics"] as? String)
        let planner = Planner(directory: dir)
        var user = PlannerUserMetadata()
        user.bpm = 97
        user.keyscale = "D minor"
        user.duration = 10
        user.language = "fr"
        var opts = PlannerOptions()
        opts.seed = 99
        let out = try await planner.plan(caption: caption, lyrics: lyrics, user: user, targetDuration: 10, options: opts)
        print("PLANNER CoT:\n\(out.cotText)")
        print("PLANNER phase1 \(out.timings.phase1Tokens) tokens in \(String(format: "%.2f", out.timings.phase1))s, phase2 \(out.timings.phase2Tokens) tokens in \(String(format: "%.2f", out.timings.phase2))s")
        XCTAssertEqual(out.codes.count, 50, "10 s -> 5 x 10 codes")
        XCTAssertEqual(out.timings.phase2Tokens, 51, "50 codes + EOS")
        XCTAssertTrue(out.codes.allSatisfy { $0 >= 0 && $0 < 64000 })
        XCTAssertTrue(out.phase1Text.contains("bpm: 97\n"), out.phase1Text)
        XCTAssertTrue(out.phase1Text.contains("keyscale: D minor\n"))
        XCTAssertTrue(out.phase1Text.contains("duration: 10\n"))
        XCTAssertTrue(out.phase1Text.contains("language: fr\n"))
        XCTAssertEqual(out.metadata.bpm, 97)
        XCTAssertEqual(out.metadata.keyscale, "D minor")
        XCTAssertEqual(out.metadata.duration, 10)
        XCTAssertEqual(out.metadata.language, "fr")
        XCTAssertTrue(["2", "3", "4", "6"].contains(out.metadata.timesignature ?? ""), "generated time signature in {2,3,4,6}: \(out.metadata.timesignature ?? "nil")")
        XCTAssertTrue((out.metadata.caption ?? "").count > 20, "the planner wrote a caption")
        XCTAssertEqual(out.phase1Tokens.last, 151645, "phase 1 ends with EOS in place of </think>")
        for k in ["bpm: 97", "keyscale: D minor", "duration: 10", "language: fr"] { XCTAssertTrue(out.cotText.contains(k), "CoT for phase 2 has \(k)") }
        planner.release()
    }

    /// Phase 1 alone with every field fixed: the injected tokens come out verbatim and nothing else is generated for them.
    func testAllFieldsUserForcedPhaseOne() async throws {
        TestSupport.configureMetal()
        let dir = try PlannerFixtures.directory()
        let planner = Planner(directory: dir)
        var user = PlannerUserMetadata()
        user.bpm = 128
        user.keyscale = "A# minor"
        user.duration = 45
        user.language = "ja"
        user.timesignature = "3"
        var opts = PlannerOptions()
        opts.seed = 5
        let r = try await planner.generateCoT(caption: "Dreamy city pop with warm bass", lyrics: "[Verse]\nla la la\n", user: user, options: opts)
        let md = PlannerParser.metadata(from: r.text)
        XCTAssertEqual(md.bpm, 128)
        XCTAssertEqual(md.keyscale, "A# minor")
        XCTAssertEqual(md.duration, 45)
        XCTAssertEqual(md.language, "ja")
        XCTAssertEqual(md.timesignature, "3")
        for k in ["bpm: 128\n", "keyscale: A# minor\n", "duration: 45\n", "language: ja\n", "timesignature: 3\n"] { XCTAssertTrue(r.text.contains(k), r.text) }
        planner.release()
    }
}

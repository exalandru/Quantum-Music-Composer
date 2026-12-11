import Foundation
import XCTest

@testable import QMCEngine

/// MiniMax Music 3 prompt assembly, tokenizer and frame arithmetic against the diffusers reference @ dafe3733 (tools/goldens/minimax_capture.py).
/// The in-repo fixture (`Fixtures/minimax3-prompt.json`) carries the text rewrites and the arithmetic; the goldens volume adds the ids, the
/// Python character-class tables and the fuzz rows, the reference tokenizer folder adds the tokenizer itself. Absent inputs skip with the reason.
final class MiniMaxPromptTests: XCTestCase {
    static let goldens = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QMC/goldens/minimax3", isDirectory: true)
    static let ref = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_REF"] ?? "$QUANTUM_DEV_DATA/QMC/models/minimax-music3-ref", isDirectory: true)

    static func json(_ url: URL) throws -> [String: Any] {
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("\(url.path) missing; run tools/goldens/minimax_capture.py") }
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    }

    static func fixture() throws -> [String: Any] {
        try json(URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/minimax3-prompt.json"))
    }

    static func tokenizer() throws -> MiniMaxTokenizer {
        let dir = ref.appendingPathComponent("tokenizer", isDirectory: true)
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent("tokenizer.json").path) else { throw XCTSkip("tokenizer folder missing: \(dir.path)") }
        return try MiniMaxTokenizer(try ModelFiles(directory: dir, prefix: "tokenizer/"))
    }

    // MARK: Python str facts

    func testWhitespaceSetEqualsPythonOverAllCodePoints() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("pystr.json"))
        let space = Set((g["space"] as! [Int]).map { UInt32($0) })
        var bad: [UInt32] = []
        for v in UInt32(0) ..< 0x110000 {
            guard let s = Unicode.Scalar(v) else { continue }
            if PyStr.isSpace(s) != space.contains(v) { bad.append(v) }
        }
        XCTAssertEqual(bad, [], "isSpace differs from str.isspace()")
    }

    func testLowerEqualsPythonOverAllCodePoints() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("pystr.json"))
        let table = g["lower"] as! [String: String]
        var bad: [String] = []
        var newer = 0
        for v in UInt32(0) ..< 0x110000 {
            guard let s = Unicode.Scalar(v), v != 0x3A3 else { continue }
            let mine = PyStr.string(PyStr.lower([s]))
            let theirs = table[String(v)] ?? String(s)
            if mine != theirs {
                // Python 3.11 ships Unicode 14: code points added later may carry case mappings Swift knows. Only those are tolerated.
                if let age = s.properties.age, age.major > 14 { newer += 1 } else { bad.append(String(v, radix: 16)) }
            }
        }
        XCTAssertEqual(bad, [], "lower() differs from Python for code points that existed in Unicode 14")
        print("[minimax] lower(): \(newer) code points newer than Unicode 14 differ (tolerated)")
    }

    func testFinalSigmaLikePython() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("pystr.json"))
        for (input, expected) in g["sigma"] as! [String: String] {
            XCTAssertEqual(PyStr.string(PyStr.lower(Array(input.unicodeScalars))), expected, "lower(\(input.unicodeScalars.map { String($0.value, radix: 16) }))")
        }
    }

    func testSplitlinesAndSplit() {
        func lines(_ s: String) -> [String] { PyStr.splitlines(Array(s.unicodeScalars)).map(PyStr.string) }
        XCTAssertEqual(lines(""), [])
        XCTAssertEqual(lines("a\n"), ["a"])
        XCTAssertEqual(lines("a\n\n"), ["a", ""])
        XCTAssertEqual(lines("a\r\nb\rc\u{0B}d\u{0C}e\u{1C}f\u{1D}g\u{1E}h\u{85}i\u{2028}j\u{2029}k"), ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"])
        XCTAssertEqual(lines("\r\n\r\n"), ["", ""])
        XCTAssertEqual(lines("x\r"), ["x"])
    }

    // MARK: text rewrites (fixture + goldens)

    func testFixtureCasesEqualPython() throws {
        let f = try Self.fixture()
        for (name, any) in (f["cases"] as! [String: [String: String]]).sorted(by: { $0.key < $1.key }) {
            XCTAssertEqual(MiniMaxPrompt.cleanCaption(any["prompt"]!), any["clean_caption"], "clean_caption \(name)")
            XCTAssertEqual(MiniMaxPrompt.normalizeLyrics(any["lyrics"]!), any["normalized_lyrics"], "normalize_lyrics \(name)")
            XCTAssertEqual(MiniMaxPrompt.assemble(prompt: any["prompt"]!, lyrics: any["lyrics"]!), any["text"], "assembled text \(name)")
        }
    }

    func testFixtureRandomRewritesEqualPython() throws {
        let f = try Self.fixture()
        let rows = f["text"] as! [[String: String]]
        var failures = 0
        for r in rows {
            let mine = r["k"] == "c" ? MiniMaxPrompt.cleanCaption(r["in"]!) : MiniMaxPrompt.normalizeLyrics(r["in"]!)
            if mine != r["out"] {
                failures += 1
                if failures <= 5 { XCTFail("\(r["k"]!): \(r["in"]!.debugDescription) -> \(mine.debugDescription), Python \(r["out"]!.debugDescription)") }
            }
        }
        XCTAssertEqual(failures, 0, "of \(rows.count) rows")
    }

    func testGoldenFuzzRewritesEqualPython() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("fuzz.json"))
        let rows = g["text"] as! [[String: String]]
        var failures = 0
        for r in rows {
            let mine = r["k"] == "c" ? MiniMaxPrompt.cleanCaption(r["in"]!) : MiniMaxPrompt.normalizeLyrics(r["in"]!)
            if mine != r["out"] {
                failures += 1
                if failures <= 5 { XCTFail("\(r["k"]!): \(r["in"]!.debugDescription) -> \(mine.debugDescription), Python \(r["out"]!.debugDescription)") }
            }
        }
        XCTAssertEqual(failures, 0, "of \(rows.count) rows")
        print("[minimax] fuzz rewrites: \(rows.count) rows, \(failures) differ")
    }

    /// Hand-derived expectations (Python semantics reasoned out, then confirmed against the goldens above) that pin the awkward corners by name.
    func testNamedCorners() {
        // headings: up to three leading spaces, one to six #, whitespace required
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("   ### x"), "x")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("    #### x"), "#### x")  // four spaces: not a heading, then the 4-space removal
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("####### x"), "####### x")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("#x"), "#x")
        // bullets, twice: "* * x" loses both
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("* * x"), "x")
        // bold unwraps repeatedly; italics keep an unbalanced star
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("**a** **b**"), "a b")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("***both***"), "both")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("a *b* c"), "a b c")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("2*3*4"), "234")
        // special tags
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("<|genre rock|>"), "genre is rock")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("<|solo|>"), "solo")
        XCTAssertEqual(MiniMaxPrompt.cleanCaption("<|a  b c|>"), "a is b c")
        // lyrics: text after leading tags is dropped; separators; lower-case tags
        XCTAssertEqual(MiniMaxPrompt.normalizeLyrics("[Verse] text"), "[start]\n[verse]")
        XCTAssertEqual(MiniMaxPrompt.normalizeLyrics("a ^ b"), "[start]\na\nb")
        XCTAssertEqual(MiniMaxPrompt.normalizeLyrics("one [Chorus]"), "[start]\none\n[chorus]")
        XCTAssertEqual(MiniMaxPrompt.normalizeLyrics("[ΑΣ]"), "[start]\n[ας]")  // final sigma
        XCTAssertEqual(MiniMaxPrompt.normalizeLyrics("[]x"), "[start]\n[]x")
    }

    func testCFGIDsAndValidation() throws {
        XCTAssertEqual(MiniMaxPrompt.unconditionalIDs([1, 2, 3, 4, 5, 6]), [1, 151654, 151654, 151654, 5, 6])
        XCTAssertEqual(MiniMaxPrompt.unconditionalIDs([1, 2, 3]), [1, 2, 3])
        XCTAssertThrowsError(try MiniMaxPrompt.validate(prompt: " \n\t\u{3000}", lyrics: "x"))
        XCTAssertThrowsError(try MiniMaxPrompt.validate(prompt: "x", lyrics: ""))
        XCTAssertNoThrow(try MiniMaxPrompt.validate(prompt: "x", lyrics: "y"))
    }

    // MARK: ids

    func testGoldenIDsEqualReference() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("tokenizer.json"))
        let tok = try Self.tokenizer()
        let cases = g["cases"] as! [String: [String: Any]]
        var total = 0
        for (name, c) in cases.sorted(by: { $0.key < $1.key }) {
            let want = (c["ids"] as! [Int]), wantU = (c["uncond_ids"] as! [Int])
            XCTAssertEqual(tok.encode(c["text"] as! String), want, "ids \(name)")
            let p = try tok.ids(prompt: c["prompt"] as! String, lyrics: c["lyrics"] as! String)
            XCTAssertEqual(p.conditional, want, "block ids \(name)")
            XCTAssertEqual(p.unconditional, wantU, "uncond ids \(name)")
            total += want.count
        }
        print("[minimax] \(cases.count) golden prompts, \(total) ids equal")
        // the reference's rejections
        let rejects = g["rejects"] as! [String: Any]
        XCTAssertEqual(rejects.count, 4)
        XCTAssertThrowsError(try tok.ids(prompt: "", lyrics: "[verse]\nla"))
        XCTAssertThrowsError(try tok.ids(prompt: "x", lyrics: " \n "))
        // 5000-token limit: exactly what the reference computed for 6000 x "la "
        XCTAssertNotNil(g["limit_error"] as? String)
        XCTAssertThrowsError(try tok.ids(prompt: "x", lyrics: "[verse]\n" + String(repeating: "la ", count: 6000)))
        XCTAssertEqual(try tok.ids(prompt: "x", lyrics: "[verse]\n" + String(repeating: "la ", count: 1000)).count, g["ids_1000_la"] as? Int)
    }

    func testRandomTokenStreamsEqualReference() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("fuzz.json"))
        let tok = try Self.tokenizer()
        let rows = g["tokens"] as! [[String: Any]]
        var failures = 0
        for r in rows {
            let mine = try tok.ids(prompt: r["prompt"] as! String, lyrics: r["lyrics"] as! String).conditional
            if mine != (r["ids"] as! [Int]) {
                failures += 1
                if failures <= 5 { XCTFail("ids differ for \((r["prompt"] as! String).debugDescription) / \((r["lyrics"] as! String).debugDescription)") }
            }
        }
        XCTAssertEqual(failures, 0, "of \(rows.count) rows")
        print("[minimax] random token streams: \(rows.count) rows, \(failures) differ")
    }

    // MARK: frame / window arithmetic

    func testArithmeticEqualsReference() throws {
        let f = try Self.fixture()
        let a = f["arith"] as! [String: Any]
        XCTAssertEqual(a["frame_rate"] as? Double, MiniMaxFrames.frameRate)
        for (k, v) in a["latent_len"] as! [String: Int] { XCTAssertEqual(MiniMaxFrames.latentLength(frames: Int(k)!), v, "latent length of \(k) frames") }
        for (k, v) in a["chunk_starts"] as! [String: [Int]] { XCTAssertEqual(MiniMaxFrames.chunkStarts(frames: Int(k)!), v, "chunk starts of \(k) frames") }
        for (k, v) in a["max_frames"] as! [String: Int] { XCTAssertEqual(try MiniMaxFrames.maxFrames(seconds: Double(k)!), v, "max frames of \(k) s") }
        let nearest = a["nearest"] as! [String: [Int]]
        XCTAssertGreaterThan(nearest.count, 60)
        for (k, v) in nearest {
            let parts = k.components(separatedBy: "->").map { Int($0)! }
            XCTAssertEqual(MiniMaxFrames.nearestIndices(from: parts[0], to: parts[1]), v, "nearest \(k)")
        }
    }

    func testGoldenNearestTablesAllLengths() throws {
        let g = try Self.json(Self.goldens.appendingPathComponent("tokenizer.json"))
        let nearest = (g["arith"] as! [String: Any])["nearest"] as! [String: [Int]]
        XCTAssertGreaterThanOrEqual(nearest.count, 259)
        for (k, v) in nearest {
            let parts = k.components(separatedBy: "->").map { Int($0)! }
            XCTAssertEqual(MiniMaxFrames.nearestIndices(from: parts[0], to: parts[1]), v, "nearest \(k)")
        }
    }

    func testWindowCarryAndCropArithmetic() throws {
        XCTAssertEqual(try MiniMaxFrames.maxFrames(seconds: 360), 9000)
        XCTAssertEqual(try MiniMaxFrames.maxFrames(seconds: 1000), 9000)
        XCTAssertThrowsError(try MiniMaxFrames.maxFrames(seconds: 0.03))
        XCTAssertThrowsError(try MiniMaxFrames.maxFrames(seconds: 0))
        // 250 frames: windows [0,200) and [100,250); 689 and 516 latents
        XCTAssertEqual(MiniMaxFrames.chunkStarts(frames: 250), [0, 100])
        XCTAssertEqual(MiniMaxFrames.window(0, frames: 250), 0 ..< 200)
        XCTAssertEqual(MiniMaxFrames.window(1, frames: 250), 100 ..< 250)
        XCTAssertEqual([200, 150].map { MiniMaxFrames.latentLength(frames: $0) }, [689, 516])
        XCTAssertEqual(MiniMaxFrames.chunkStarts(frames: 7500).count, 74)
        // carry [L-344, L-172), clamped for short windows; overlap = min(previous carry, this window)
        XCTAssertEqual(MiniMaxFrames.carryRange(latents: 689), 345 ..< 517)
        XCTAssertEqual(MiniMaxFrames.carryRange(latents: 100), 0 ..< 0)
        XCTAssertEqual(MiniMaxFrames.carryRange(latents: 300), 0 ..< 128)
        XCTAssertEqual(MiniMaxFrames.overlap(previousLatents: nil, windowLatents: 689), 0)
        XCTAssertEqual(MiniMaxFrames.overlap(previousLatents: 172, windowLatents: 516), 172)
        XCTAssertEqual(MiniMaxFrames.overlap(previousLatents: 172, windowLatents: 100), 100)
        // crops: left 86*512 for windows > 0, right 258*512 for windows < last
        XCTAssertEqual(MiniMaxFrames.keptSamples(window: 0, of: 2, latents: 689), 0 ..< (689 - 258) * 512)
        XCTAssertEqual(MiniMaxFrames.keptSamples(window: 1, of: 2, latents: 516), 86 * 512 ..< 516 * 512)
        XCTAssertEqual(MiniMaxFrames.keptSamples(window: 0, of: 1, latents: 689), 0 ..< 689 * 512)
    }
}

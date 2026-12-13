import Foundation
import XCTest

@testable import QMCEngine

/// The Enhance rules (QMC 0.3 `qmc/enhance/{profiles,prompt,__init__}.py`) ported to Swift: no model, no weights.
/// `Fixtures/enhance-rules.json` and `enhance-prompts.json` are what 0.3's own Python answered for the same inputs
/// (`build/agents/p9/rules_fixture.py`); the tests after the differential ones are 0.3's own `tests/test_enhance.py`, ported.
final class EnhanceRulesTests: XCTestCase {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")

    static let minimax = """
    Global Metadata
    Basic Attributes: Melancholic instrumental synthwave, a mid-1980s night drive, glossy analog sound.
    Global Emotional Progression: A wistful opening swells into a soaring, bittersweet chorus.
    Sonics & Production Profile: Warm tape saturation, gated reverb, wide chorus on the synths.
    Vocal Details
    Vocal Gender & Timbre: None. Strictly instrumental.
    Arrangement
    Instrument Lifecycle: A portamento sawtooth lead over Juno pads; a DX7 piano opens; a saxophone solo at the peak.
    Groove & Foundation Progression: LinnDrum enters after the intro with a gated snare; a pulsing bass drives it.
    """
    static let idea = "melancholic synthwave night drive, juno pads, linndrum, saxophone solo"

    func ctx(_ family: String = "minimax3", instrumental: Bool = true, tempo: Bool = true, key: Bool = true) -> EnhanceContext {
        EnhanceContext(family: family, instrumental: instrumental, tempoField: tempo, keyField: key)
    }

    /// The fixtures are 0.3's answers, whose limit was 1000 for every family. The limit is per family now (`PromptLimits`): the length
    /// message is the family's own rule, so the golden's length message (if any) is replaced by the one that rule gives for this text
    /// (first in the list, as `check` puts it). Every other message of the goldens is unchanged.
    static func perFamilyLimit(_ want: [String], family: String, length: Int) -> [String] {
        let limit = PromptLimits.limit(family)
        let rest = want.filter { !$0.contains("over the 1000 limit") }
        return length > limit ? ["it is \(length) characters, over the \(limit) limit"] + rest : rest
    }

    func broken(_ text: String, _ source: String = EnhanceRulesTests.idea, _ c: EnhanceContext? = nil) -> String {
        EnhanceRules.check(text, source, c ?? ctx()).joined(separator: " | ")
    }

    // MARK: differential against 0.3's Python

    func testRulesAnswerLikeTheirPythonOriginals() throws {
        let data = try Data(contentsOf: Self.fixtures.appendingPathComponent("enhance-rules.json"))
        let cases = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        XCTAssertGreaterThan(cases.count, 4000)
        var counts: [String: Int] = [:]
        var failures: [String] = []
        for c in cases {
            let fn = c["fn"] as! String
            counts[fn, default: 0] += 1
            let text = c["text"] as! String
            switch fn {
            case "check":
                let x = EnhanceContext(family: c["family"] as! String, instrumental: c["instrumental"] as! Bool, tempoField: c["tempo"] as! Bool, keyField: c["key"] as! Bool)
                let got = EnhanceRules.check(text, c["source"] as! String, x), want = Self.perFamilyLimit(c["expect"] as! [String], family: x.family, length: text.enhLength)
                if got != want { failures.append("check \(x.family) inst=\(x.instrumental) \(text.prefix(50).debugDescription): \(got) != \(want)") }
            case "clean":
                let want = c["expect"] as! [String: String]
                do {
                    let got = try EnhanceRules.clean(text)
                    if got != want["ok"] { failures.append("clean \(text.prefix(50).debugDescription): \(got.debugDescription) != \(String(describing: want))") }
                } catch let e as EnhanceRejected {
                    if e.message != want["rejected"] { failures.append("clean \(text.prefix(50).debugDescription): rejected \(e.message) != \(String(describing: want))") }
                }
            case "repair":
                let got = EnhanceRules.repair(text, EnhanceRules.profiles[c["family"] as! String]!)
                if got != c["expect"] as! String { failures.append("repair \(c["family"]!) \(text.prefix(50).debugDescription): \(got.debugDescription)") }
            case "trim":
                let got = EnhanceRules.trim(text, c["limit"] as! Int)
                if got != c["expect"] as! String { failures.append("trim \(c["limit"]!) \(text.prefix(50).debugDescription)") }
            case "dropped":
                let got = EnhanceRules.dropped(c["source"] as! String, text, sings: c["sings"] as! Bool)
                if got != c["expect"] as! [String] { failures.append("dropped \((c["source"] as! String).prefix(30)) \(text.prefix(40).debugDescription): \(got) != \(c["expect"]!)") }
            default: XCTFail("unknown fixture function \(fn)")
            }
        }
        XCTAssertEqual(failures.count, 0, failures.prefix(12).joined(separator: "\n"))
        XCTAssertEqual(counts.keys.sorted(), ["check", "clean", "dropped", "repair", "trim"])
    }

    func testSystemPromptsAndRetryMessagesAreByteIdenticalToPythons() throws {
        let data = try Data(contentsOf: Self.fixtures.appendingPathComponent("enhance-prompts.json"))
        let o = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let systems = o["systems"] as! [[String: Any]]
        XCTAssertEqual(systems.count, 32)
        for s in systems {
            let c = EnhanceContext(family: s["family"] as! String, instrumental: s["instrumental"] as! Bool, tempoField: s["tempo"] as! Bool, keyField: s["key"] as! Bool, language: "en")
            XCTAssertEqual(EnhanceRules.systemPrompt(c), s["system"] as? String, "\(c)")
        }
        let r = o["retry"] as! [String: Any]
        let msgs = EnhanceRules.buildMessages(ctx("acestep"), r["prompt"] as! String, failed: r["failed"] as? String, broken: r["broken"] as! [String])
        let want = (r["messages"] as! [[String: String]]).map { EnhanceMessage($0["role"]!, $0["content"]!) }
        XCTAssertEqual(msgs, want)
    }

    // MARK: 0.3's tests/test_enhance.py, ported

    func testEveryFamilyHasAProfileAndTheContextIsReadOffTheFamily() throws {
        XCTAssertEqual(Set(EnhanceRules.families), Set(EnhanceRules.profiles.keys))
        let ace = try XCTUnwrap(EnhanceContext.forFamily("acestep", instrumental: false, hasLyrics: true, language: "en"))
        XCTAssertEqual([ace.instrumental, ace.tempoField, ace.keyField], [false, true, true])
        XCTAssertTrue(try XCTUnwrap(EnhanceContext.forFamily("acestep", instrumental: false, hasLyrics: false, language: "en")).instrumental)
        let heart = try XCTUnwrap(EnhanceContext.forFamily("heartmula", instrumental: false, hasLyrics: true, language: "en"))
        XCTAssertEqual([heart.tempoField, heart.keyField], [false, false], "HeartMuLa has no tempo or key field")
        XCTAssertTrue(try XCTUnwrap(EnhanceContext.forFamily("stableaudio3", instrumental: false, hasLyrics: true, language: "en")).instrumental,
                      "Stable Audio does not sing, whatever the page says")
        XCTAssertNil(EnhanceContext.forFamily("nope", instrumental: false, hasLyrics: true, language: "en"))
    }

    func testAGoodCaptionPassesAndTheRulesRefuseWhatTheyShould() {
        XCTAssertEqual(EnhanceRules.check(Self.minimax, Self.idea, ctx()), [])
        for t in ["A synthwave track at 100 BPM", "Synthwave, 110-120 bpm drive", "tempo of 98", "a fast bpm", "Driving synthwave at 100 beats per minute"] {
            XCTAssertTrue(broken(Self.minimax + "\n" + t).contains("tempo"), t)
        }
        for t in ["in D minor", "A# major", "Eb minor", "key of F", "the key is C", "a minor-key melody", "in the key of D"] {
            XCTAssertTrue(broken(Self.minimax + "\n" + t).contains("key"), t)
        }
        let tags = "melancholic synthwave, night drive, 100 bpm, d minor, juno pads, linndrum, saxophone solo"
        XCTAssertEqual(EnhanceRules.check(tags, Self.idea, ctx("heartmula", tempo: false, key: false)), [], "tempo and key are allowed where the engine has no field")
        XCTAssertTrue(broken(tags, Self.idea, ctx("heartmula", tempo: true, key: false)).contains("tempo"))
        for (t, rule) in [("[Verse]\nsomething", "section tag"), ("lasting 45 seconds", "duration"), ("a fade at 2:30", "duration"), ("**bold**", "markdown"),
                          ("- a bullet", "markdown"), ("a <genre> track", "placeholder"), ("Let me know if you want changes", "talks to the user")] {
            XCTAssertTrue(broken(Self.minimax + "\n" + t).contains(rule), t)
        }
        XCTAssertTrue(broken("Sure! Here is your description:\n" + Self.minimax).contains("talks to the user"))
        XCTAssertTrue(broken(Self.minimax.replacingOccurrences(of: "Vocal Details\n", with: "")).contains("Vocal Details"))
        XCTAssertEqual(EnhanceRules.check(Self.minimax.replacingOccurrences(of: "Arrangement\n", with: "Arrangement:\n"), Self.idea, ctx()), [], "a colon is fine")
        let ace = ctx("acestep")
        XCTAssertTrue(broken("A synthwave track with no drums, juno pads, linndrum, saxophone solo", Self.idea, ace).contains("lacks"))
        XCTAssertTrue(broken("juno pads and linndrum, without vocals, saxophone solo", Self.idea, ace).contains("lacks"))
        XCTAssertTrue(broken("synthwave with soaring vocals, juno pads, linndrum, saxophone solo", Self.idea, ace).contains("vocals"))
        XCTAssertFalse(broken("synthwave with soaring vocals, juno pads, linndrum, saxophone solo", Self.idea, ctx("acestep", instrumental: false)).contains("vocals"))
        XCTAssertTrue(broken(Self.minimax + "\n" + String(repeating: "x ", count: 2400)).contains("over the 4600 limit"))
        XCTAssertTrue(broken(Self.minimax + "\nA mandolin joins at 10 seconds.").contains("'10 seconds'"), "a refusal quotes what was wrong")
        XCTAssertTrue(broken(Self.minimax + "\nIt runs at 100 BPM.").contains("'100 BPM'"))
    }

    func testItMustStillBeTheUsersIdeaAndInstrumentalSaysNone() {
        var other = Self.minimax.replacingOccurrences(of: "Melancholic instrumental synthwave, a mid-1980s night drive", with: "Orchestral film score")
        other = other.replacingOccurrences(of: "A portamento sawtooth lead over Juno pads; a DX7 piano opens; a saxophone solo at the peak.", with: "Strings and horns carry the theme.")
        other = other.replacingOccurrences(of: "LinnDrum enters after the intro with a gated snare;", with: "Timpani enter after the intro;")
        XCTAssertTrue(broken(other).contains("dropped"))
        XCTAssertEqual(EnhanceRules.check(other, "chanson", ctx()), [], "too short an idea to compare")
        XCTAssertEqual(EnhanceRules.check(Self.minimax, "musique douce pour dormir", ctx()), [], "another language is translated, not compared")
        XCTAssertTrue(broken(Self.minimax.replacingOccurrences(of: "Vocal Gender & Timbre: None.", with: "Vocal Gender & Timbre: Female, breathy.")).contains("None"))
        XCTAssertEqual(EnhanceRules.check("upbeat acoustic folk pop, sunny, fingerpicked guitar, summer, porch", "upbeat acoustic folk pop about summer, female voice", ctx("stableaudio3")), [])
        let emptied = String(Self.minimax.split(separator: "Groove & Foundation Progression:")[0]) + "Groove & Foundation Progression:"
        XCTAssertTrue(broken(emptied).contains("Groove"))
    }

    func testTagsMustBeAPlainList() {
        let heart = ctx("heartmula", tempo: false, key: false)
        XCTAssertEqual(EnhanceRules.check("melancholic synthwave, night drive, juno pads, linndrum, saxophone solo", Self.idea, heart), [])
        XCTAssertTrue(broken("A melancholic synthwave night drive. With juno pads, linndrum and a saxophone solo.", Self.idea, heart).contains("tags"))
        XCTAssertTrue(broken("melancholic synthwave, night drive\njuno pads, linndrum, saxophone solo", Self.idea, heart).contains("tags"))
    }

    func testARepairPutsTheRightContentBackInTheRightLayout() {
        let p = EnhanceRules.profiles["minimax3"]!
        let stacked = "Global Metadata\nmelancholic synthwave night drive\nGlobal Emotional Progression\nopens hazy, ends quiet\n"
            + "Sonics & Production Profile:\nwide stereo\nVocal Details\nNone\nArrangement\na saxophone solo leads\nGroove & Foundation Progression\ndrums enter later"
        let fixed = EnhanceRules.repair(stacked, p)
        XCTAssertEqual(fixed.components(separatedBy: "\n"), [
            "Global Metadata", "Basic Attributes: melancholic synthwave night drive", "Global Emotional Progression: opens hazy, ends quiet",
            "Sonics & Production Profile: wide stereo", "Vocal Details", "Vocal Gender & Timbre: None", "Arrangement",
            "Instrument Lifecycle: a saxophone solo leads", "Groove & Foundation Progression: drums enter later"])
        XCTAssertEqual(EnhanceRules.repair("Global Metadata: synthwave\nVocal Details: None\nArrangement: lead first", p).components(separatedBy: "\n"), [
            "Global Metadata", "Basic Attributes: synthwave", "Vocal Details", "Vocal Gender & Timbre: None", "Arrangement", "Instrument Lifecycle: lead first"])
        XCTAssertEqual(EnhanceRules.repair(fixed, p), fixed)
        XCTAssertEqual(EnhanceRules.repair(Self.minimax, p), Self.minimax)
        XCTAssertEqual(EnhanceRules.repair("a, b, c", EnhanceRules.profiles["heartmula"]!), "a, b, c")
    }

    func testCleanAndTrim() throws {
        XCTAssertEqual(try EnhanceRules.clean("Description: \"Warm synthwave\""), "Warm synthwave")
        XCTAssertEqual(try EnhanceRules.clean("```\nWarm synthwave\n```"), "Warm synthwave")
        // a reasoning tag, closed or not, and a fence that does not surround the whole reply refuse it (the shared `OutputSanitiser` rules)
        for leaky in ["<think>hmm</think>\nDescription: \"Warm synthwave\"", "<think>never closed. Warm synthwave", "```\nWarm synthwave", "Warm ```synthwave``` here"] {
            XCTAssertThrowsError(try EnhanceRules.clean(leaky), leaky) { XCTAssertTrue($0 is EnhanceRejected) }
        }
        let text = "First line.\n" + String(repeating: "Second sentence here. ", count: 60)
        let cut = EnhanceRules.trim(text, 200)
        XCTAssertTrue(cut.enhLength <= 200 && cut.hasSuffix(".") && cut.hasPrefix("First line."))
        XCTAssertEqual(EnhanceRules.trim("short", 200), "short")
    }

    // MARK: the loop

    /// `run` that answers from a script (the last reply repeats) and records what it was asked.
    final class Script: @unchecked Sendable {
        var replies: [String]; var seen: [[EnhanceMessage]] = []
        init(_ r: [String]) { replies = r }
        func run(_ m: [EnhanceMessage]) async throws -> String { seen.append(m); return replies[min(seen.count, replies.count) - 1] }
    }

    func testAValidReplyIsReturned() async throws {
        let s = Script([Self.minimax])
        let r = try await EnhanceLoop.enhance(Self.idea, ctx(), run: s.run)
        XCTAssertEqual(r, EnhanceResult(prompt: Self.minimax, changed: true, note: "", attempts: 1))
        XCTAssertEqual(s.seen.count, 1)
        XCTAssertEqual(s.seen[0][1].content, Self.idea)
    }

    func testARefusedReplyIsRetriedWithTheRulesItBroke() async throws {
        let s = Script([Self.minimax + "\nAt 100 BPM in D minor.", Self.minimax])
        let r = try await EnhanceLoop.enhance(Self.idea, ctx(), run: s.run)
        XCTAssertEqual(r.prompt, Self.minimax)
        XCTAssertEqual(s.seen.count, 2)
        let last = s.seen[1].last!.content
        XCTAssertTrue(last.contains("tempo") && last.contains("key"))
        XCTAssertEqual(s.seen[1].map(\.role), ["system", "user", "assistant", "user"])
    }

    func testThreeRefusalsLeaveTheTextAloneAndSayWhy() async {
        let s = Script(["**nope**"])
        do { _ = try await EnhanceLoop.enhance(Self.idea, ctx(), run: s.run); XCTFail("should have thrown") } catch let e as EnhanceFailed {
            XCTAssertTrue(e.message.contains("markdown"), e.message)
            XCTAssertTrue(e.message.hasPrefix("The enhancer could not write a valid description this time: "))
            XCTAssertEqual(e.reply, "**nope**")
        } catch { XCTFail("\(error)") }
        XCTAssertEqual(s.seen.count, EnhanceRules.attempts)
    }

    func testAReasoningTagIsRetriedWithAnEmptyAssistantTurn() async throws {
        let s = Script(["<think>never closed", Self.minimax])
        let r = try await EnhanceLoop.enhance(Self.idea, ctx(), run: s.run)
        XCTAssertEqual(r.prompt, Self.minimax)
        XCTAssertEqual(s.seen[1].map(\.content).suffix(2).first, "", "0.3 sends the empty reply back")
        XCTAssertTrue(s.seen[1].last!.content.contains("output contains <think> reasoning tags"))
    }

    func testAReplyOverTheLimitIsCutOnlyWhenWhatIsLeftIsWhole() async throws {
        let over = Self.minimax + "\nEmbellishments: " + String(repeating: "reverb tails. ", count: 400)
        let cut = try await EnhanceLoop.enhance(Self.idea, ctx(), run: Script([over]).run).prompt
        XCTAssertTrue(cut.enhLength <= PromptLimits.limit("minimax3") && cut.hasPrefix("Global Metadata") && cut.hasSuffix("."))
        let filler = "Embellishments: " + String(repeating: "reverb tails. ", count: 340) + "\n"
        let cutShort = Self.minimax.replacingOccurrences(of: "Groove & Foundation Progression:", with: filler + "Groove & Foundation Progression:")
        do { _ = try await EnhanceLoop.enhance(Self.idea, ctx(), run: Script([cutShort]).run); XCTFail("refused, not cut") } catch is EnhanceFailed {}
    }

    func testADescriptionAtTheLimitIsNotSentToTheModel() async throws {
        let s = Script([Self.minimax])
        let full = String(repeating: "synthwave ", count: 400)  // 4000 characters: at or above 85 % of the minimax3 limit
        let r = try await EnhanceLoop.enhance(full, ctx(), run: s.run)
        XCTAssertEqual(r.prompt, full.enhStrip)
        XCTAssertFalse(r.changed)
        XCTAssertTrue(r.note.contains("limit"))
        XCTAssertTrue(s.seen.isEmpty)
    }

    // MARK: residency

    func testTheRewriterStaysBesideAMusicModelOnlyWhereBothFitTheBudget() {
        let gb: UInt64 = 1 << 30
        // largest music peak 15.82 + rewriter + 8 GB kept free = 33.02 GB
        let need = RewriterResidency.largestMusicPeakGB + RewriterResidency.rewriterPeakGB + RewriterResidency.headroomGB
        XCTAssertTrue(RewriterResidency.coResident(ramBytes: 96 * gb))
        XCTAssertEqual(RewriterResidency.largestMusicPeakGB, 15.82, "the longest MiniMax song measured (tools/bench/footprints-minimax.json)")
        XCTAssertTrue(RewriterResidency.coResident(ramBytes: 64 * gb))
        XCTAssertTrue(RewriterResidency.coResident(ramBytes: 48 * gb))
        XCTAssertFalse(RewriterResidency.coResident(ramBytes: 32 * gb), "32 GB < \(need)")
        XCTAssertFalse(RewriterResidency.coResident(ramBytes: 24 * gb), "24 GB < \(need)")
        XCTAssertFalse(RewriterResidency.coResident(ramBytes: 16 * gb))
        XCTAssertTrue(RewriterResidency.coResident(ramBytes: UInt64((need + 0.01) * Double(gb))))
        XCTAssertFalse(RewriterResidency.coResident(ramBytes: UInt64((need - 0.01) * Double(gb))))
    }
}

import Foundation
import QuantumRewriting
import XCTest

@testable import QMCEngine

/// Pins the exact request text the QMC rewriter builds (generic system prompts, Stylus messages, retry turns, budgets, output cleaning
/// and checks, accepted ids, format detection, the whole loop on scripted replies) against `Fixtures/rewrite-requests.json`.
/// `REWRITE_FIXTURE_WRITE=1` rewrites the fixture instead of comparing.
final class RewriteRequestFixtureTests: XCTestCase {
    static let fixtureURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("Fixtures/rewrite-requests.json")

    static let ideas = [
        "melancholic synthwave night drive, juno pads, linndrum, saxophone solo",
        "  lo-fi study beat with rain sounds\n",
        "une chanson douce pour avec une guitare",
        "a",
    ]

    static let rawOutputs: [String] = [
        "Synthwave, melancholic night drive mood, juno pads, linndrum and a saxophone solo, glossy reverb.",
        "```\nSynthwave with juno pads and a saxophone solo, a melancholic night drive.\n```",
        "Here is the description: synthwave with juno pads",
        "<think>plan</think>Synthwave with juno pads, linndrum and a saxophone solo on a melancholic night drive.",
        "<think>unterminated",
        "\"Synthwave with juno pads and a saxophone solo.\"",
        "- **Synthwave** with juno pads",
        "Global Metadata\nBasic Attributes: synthwave.\nGlobal Emotional Progression: calm to tense.\nSonics & Production Profile: wide reverb.\nVocal Details\nVocal Gender & Timbre: None.\nArrangement\nInstrument Lifecycle: pads then sax.\nGroove & Foundation Progression: linndrum steady.",
        "heartmula tags: synth, night, sax",
        "synthwave, night drive, juno pads, saxophone, melancholic, linndrum",
        "",
    ]

    private func msgs(_ m: [EnhanceMessage]) -> [[String]] { m.map { [$0.role, $0.content] } }

    func snapshot() async throws -> [String: Any] {
        var out: [String: Any] = [:]
        let marker = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-fixture-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: marker, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: marker) }

        out["stylusSystemPrompt"] = StylusFormat.systemPrompt
        out["stylusTargets"] = StylusPrompts.targets
        out["maxNewTokens"] = PromptRewriter.maxNewTokens
        out["temperature"] = Double(PromptRewriter.temperature)
        out["topP"] = Double(PromptRewriter.topP)
        out["prefillStepSize"] = PromptRewriter.prefillStepSize
        out["acceptedModelIds"] = PromptRewriter.acceptedModelIds
        out["modelId"] = PromptRewriter.modelId
        out["customModelId"] = RewriterModelIds.custom

        for family in EnhanceRules.families {
            for instrumental in [false, true] {
                let ctx = EnhanceContext.forFamily(family, instrumental: instrumental, hasLyrics: true, language: "english")!
                var c: [String: Any] = [:]
                c["context"] = ["\(ctx.family)", ctx.instrumental, ctx.tempoField, ctx.keyField, ctx.language] as [Any]
                c["stylusMaxTokens"] = StylusPrompts.maxTokens(for: ctx)
                c["failedRetryGeneric"] = msgs(EnhanceRules.buildMessages(ctx, "an idea", failed: "bad reply", broken: ["rule one", "rule two"]))
                c["failedRetryStylus"] = msgs(StylusPrompts.buildMessages(ctx, "an idea", failed: "bad reply", broken: ["rule one", "rule two"]))
                var perIdea: [String: Any] = [:]
                for (i, idea) in Self.ideas.enumerated() {
                    var e: [String: Any] = [:]
                    e["generic"] = msgs(EnhanceRules.buildMessages(ctx, idea))
                    e["stylus"] = msgs(StylusPrompts.buildMessages(ctx, idea))
                    var checks: [String: [String]] = [:]
                    for (j, raw) in Self.rawOutputs.enumerated() {
                        var cleaned: String
                        do { cleaned = "ok:" + (try EnhanceRules.clean(raw)) } catch let r as EnhanceRejected { cleaned = "rejected:" + r.message }
                        checks["clean\(j)"] = [cleaned]
                        if cleaned.hasPrefix("ok:") {
                            let text = String(cleaned.dropFirst(3))
                            checks["checkGeneric\(j)"] = EnhanceRules.check(EnhanceRules.repair(text, ctx.profile), idea.enhStrip, ctx, format: .generic)
                            checks["checkStylus\(j)"] = EnhanceRules.check(text, idea.enhStrip, ctx, format: .stylus)
                        }
                    }
                    e["checks"] = checks
                    for format in [PromptFormat.generic, .stylus] {
                        for script in [[0, 7, 9], [1, 2, 3], [4, 4, 4]] {
                            var seen: [[[String]]] = []
                            var n = 0
                            let replies = script.map { Self.rawOutputs[$0] }
                            var verdict: String
                            do {
                                let r = try await EnhanceLoop.enhance(idea, ctx, format: format) { m in
                                    seen.append(self.msgs(m)); defer { n += 1 }
                                    return replies[min(n, replies.count - 1)]
                                }
                                verdict = "result:\(r.prompt)|\(r.changed)|\(r.note)|\(r.attempts)"
                            } catch let f as EnhanceFailed { verdict = "failed:" + f.message } catch { verdict = "error:\(error)" }
                            e["loop/\(format)/\(script.map(String.init).joined(separator: "-"))"] = ["verdict": verdict, "requests": seen] as [String: Any]
                        }
                    }
                    perIdea["\(i)"] = e
                }
                c["ideas"] = perIdea
                out["ctx/\(family)/\(instrumental ? "instrumental" : "sung")"] = c
            }
        }

        func detect(_ json: String?) -> String {
            let url = marker.appendingPathComponent("stylus.json")
            try? FileManager.default.removeItem(at: url)
            if let json { try? Data(json.utf8).write(to: url) }
            do { return "\(try PromptFormat.detect(markerURL: url))" } catch { return "error:" + error.localizedDescription }
        }
        out["format"] = [
            "noFile": detect(nil),
            "stylus": detect("{\"model\":\"stylus-4b\",\"version\":\"1\",\"promptFormat\":1}"),
            "unknownFormat": detect("{\"model\":\"stylus-4b\",\"promptFormat\":2}"),
            "broken": detect("{\"model\":\"\"}"),
            "noURL": "\(try PromptFormat.detect(markerURL: nil))",
        ]
        return out
    }

    func testRequestTextsMatchTheBeforeFixture() async throws {
        let data = try JSONSerialization.data(withJSONObject: try await snapshot(), options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes])
        if ProcessInfo.processInfo.environment["REWRITE_FIXTURE_WRITE"] == "1" {
            try FileManager.default.createDirectory(at: Self.fixtureURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: Self.fixtureURL)
            return
        }
        let expected = try Data(contentsOf: Self.fixtureURL)
        XCTAssertEqual(String(decoding: data, as: UTF8.self), String(decoding: expected, as: UTF8.self))
    }
}

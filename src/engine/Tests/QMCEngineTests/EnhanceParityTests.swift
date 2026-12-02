import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Gemma 4 E4B parity: mlx-lm (`build/agents/p11/parity_py.py`, venv `build/enhance-gemma-venv`) run greedily over every message list of
/// the corpus (the 32 cases of `build/enhance_eval.py` and their attempts), against this engine's path (mlx-swift-lm) on the same revision, also
/// greedy. Compared: the prompt token ids (chat template + tokenizer), the generated token ids, the replies.
///
/// What holds, and is asserted: (1) every prompt id identical; (2) the reference's own generated path, teacher-forced through this engine's model
/// in one forward pass, gives the same per-position logit margins as the reference model does (the model is the same function). Free-running
/// token identity is reported with the first divergence of each attempt (`QMC_ENHANCE_PARITY_REPORT`): greedy decoding on bf16 logits is decided
/// by near-ties, which the one-token cached decode step of either stack flips (PROTOCOL.md "Enhance parity").
final class EnhanceParityTests: XCTestCase {
    static var golden: URL {
        URL(fileURLWithPath: TestSupport.env["QMC_ENHANCE_GOLDEN"] ?? "$QUANTUM_DEV_DATA/QMC/goldens/enhance-gemma/parity-py.json")
    }

    struct Divergence: Codable { var caseIndex: Int; var attempt: Int; var what: String; var token: Int?; var swift: Int?; var python: Int?; var gap: Float? }

    func testGreedyTokenIdsAndMarginsMatchMlxLm() async throws {
        TestSupport.configureMetal()
        let fm = FileManager.default
        guard fm.fileExists(atPath: Self.golden.path) else { throw XCTSkip("parity golden missing: \(Self.golden.path) (build/agents/p11/parity_py.py)") }
        let dir = EnhanceServeTests.rewriterDir
        guard fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) else { throw XCTSkip("rewriter weights not at \(dir.path)") }
        let doc = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: Self.golden)) as? [String: Any])
        let attempts = try XCTUnwrap(doc["attempts"] as? [[String: Any]])
        XCTAssertEqual(attempts.count, 38)
        let rewriter = try await PromptRewriter.load(from: dir)

        var divergences: [Divergence] = []
        var identical = 0, tokensCompared = 0, identicalPrefix = 0, marginsChecked = 0
        var worstMargin: Float = 0, worstTie: Float = 0, marginsDiffering = 0
        var allMargins: [[Float]] = []
        for a in attempts {
            let ci = a["case"] as! Int, ai = a["attempt"] as! Int
            let messages = (a["messages"] as! [[String: Any]]).map { EnhanceMessage($0["role"] as! String, $0["content"] as! String) }
            let wantPrompt = a["promptIds"] as! [Int], wantIds = a["ids"] as! [Int]
            let g = try await rewriter.generate(messages, greedy: true, seed: 0)
            if g.promptTokenIds != wantPrompt {
                let i = zip(g.promptTokenIds, wantPrompt).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? min(g.promptTokenIds.count, wantPrompt.count)
                divergences.append(Divergence(caseIndex: ci, attempt: ai, what: "prompt tokens", token: i, swift: g.promptTokenIds[safe: i], python: wantPrompt[safe: i], gap: nil))
            }
            tokensCompared += min(g.tokenIds.count, wantIds.count)
            if g.tokenIds == wantIds, g.text == a["reply"] as? String { identical += 1 } else {
                let i = zip(g.tokenIds, wantIds).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? min(g.tokenIds.count, wantIds.count)
                identicalPrefix += i
                // the logit gap between the two candidates at the divergence (same prefix, one full forward pass): a tie when it is within bf16 units
                var gap: Float?
                if let sw = g.tokenIds[safe: i], let py = wantIds[safe: i] { gap = abs(try await rewriter.logitGap(promptIds: wantPrompt, ids: wantIds, at: i, sw, py)); worstTie = max(worstTie, gap!) }
                divergences.append(Divergence(caseIndex: ci, attempt: ai, what: "generated tokens", token: i, swift: g.tokenIds[safe: i], python: wantIds[safe: i], gap: gap))
            }
            let m = try await rewriter.margins(promptIds: wantPrompt, ids: wantIds)
            let want = (a["margins"] as! [Double]).map { Float($0) }
            XCTAssertEqual(m.count, want.count)
            allMargins.append(m)
            marginsChecked += m.count
            worstMargin = max(worstMargin, zip(m, want).map { abs($0 - $1) }.max() ?? 0)
            marginsDiffering += zip(m, want).filter { $0 != $1 }.count
        }
        let promptMismatches = divergences.filter { $0.what == "prompt tokens" }.count
        let report: [String: Any] = [
            "attempts": attempts.count, "identicalAttempts": identical, "tokensCompared": tokensCompared, "teacherForcedPositions": marginsChecked,
            "worstMarginDeltaVsReference": worstMargin, "positionsWithADifferentMargin": marginsDiffering, "worstLogitGapAtADivergence": worstTie, "promptMismatches": promptMismatches,
            "divergences": divergences.map { ["case": $0.caseIndex, "attempt": $0.attempt, "what": $0.what, "token": $0.token as Any, "swift": $0.swift as Any, "python": $0.python as Any, "logitGapBetweenTheTwoTokens": $0.gap as Any] },
            "model": doc["model"] as Any, "mlx": doc["mlx"] as Any,
        ]
        if let out = TestSupport.env["QMC_ENHANCE_PARITY_REPORT"] {
            try JSONSerialization.data(withJSONObject: allMargins.map { $0.map { Double($0) } }).write(to: URL(fileURLWithPath: out + ".margins.json"))
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: out))
        }
        print("ENHANCE PARITY attempts=\(attempts.count) identical=\(identical) tokens=\(tokensCompared) divergences=\(divergences.count) positions=\(marginsChecked) worstMarginDelta=\(worstMargin) differing=\(marginsDiffering) worstTieGap=\(worstTie)")
        XCTAssertEqual(promptMismatches, 0, "prompt token ids differ")
        XCTAssertGreaterThan(marginsChecked, 2000)
        // A margin is the difference of two bf16 logits (unit 0.125 between 16 and 32; Gemma's soft cap keeps them below 30), each of which may sit one
        // unit away in the other stack: at most 2 units. Measured: 1 % of the positions differ by one unit, one by two.
        XCTAssertLessThanOrEqual(worstMargin, 0.25, "teacher-forced logit margins differ from the reference by more than two bf16 units")
        XCTAssertLessThan(Double(marginsDiffering) / Double(marginsChecked), 0.03)
        XCTAssertLessThanOrEqual(worstTie, 0.25, "a free-running divergence that was not a near-tie")
    }
}

private extension Array {
    subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil }
}

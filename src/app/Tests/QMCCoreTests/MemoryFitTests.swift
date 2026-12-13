import QuantumStore
import XCTest
@testable import QMCCore

/// MiniMax-Music3 on a Mac that cannot run it: no "recommended" marker, and Generate is refused before the engine starts.
/// Peaks: q8 15.82 GB (longest song measured, 161.76 s), q6 11.68, q4 9.93 (120 s runs); headroom 8 GB.
/// A 360 s song was never measured: the highest measured peak stands in for it (see `ModelFootprints.minimax`).
final class MemoryFitTests: XCTestCase {
    private let gb: UInt64 = 1 << 30

    func testRecommendationTableByPhysicalMemory() {
        // (RAM GB, recommendation)  q8 needs 23.82, q6 19.68, q4 17.93
        let table: [(UInt64, ModelFootprints.Recommendation)] = [
            (16, .doesNotFit(peakGB: 9.93)),
            (24, .bits(8)),
            (32, .bits(8)),
            (64, .bits(8)),
            (96, .bits(8)),
        ]
        for (ram, expected) in table {
            XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: ram * gb), expected, "\(ram) GB")
        }
        // between the rows
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 20 * gb), .bits(6))
        XCTAssertEqual(ModelFootprints.recommendation(variant: "music-3", ramBytes: 18 * gb), .bits(4))
    }

    func testARecommendedVariantAlwaysFitsItsPeakPlusTheHeadroom() throws {
        let peaks: [QuantumStore.Variant: Double] = [.q8: 15.82, .q6: 11.68, .q4: 9.93]
        for ram in [8, 12, 16, 18, 20, 24, 32, 36, 48, 64, 96, 128] as [UInt64] {
            let rec = ModelSource.recommendedVariant(minimaxEntry(), ramBytes: ram * gb)
            if let rec {
                XCTAssertLessThanOrEqual(try XCTUnwrap(peaks[rec]) + ModelFootprints.headroomGB, Double(ram), "\(ram) GB: \(rec)")
            } else {
                XCTAssertGreaterThan(9.93 + ModelFootprints.headroomGB, Double(ram), "\(ram) GB: nothing recommended only where q4 does not fit")
            }
        }
    }

    func testNoVariantIsRecommendedWhereNoneFits() {
        XCTAssertNil(ModelSource.recommendedVariant(minimaxEntry(), ramBytes: 16 * gb))
        XCTAssertNil(ModelSource.recommendedVariant(minimaxEntry(), ramBytes: 8 * gb))
        XCTAssertEqual(ModelSource.recommendedVariant(minimaxEntry(), ramBytes: 24 * gb), .q8)
        XCTAssertEqual(ModelSource.recommendedVariant(minimaxEntry(), ramBytes: 20 * gb), .q6)
    }

    func testTheRefusalSentenceAndWhichFamiliesAreChecked() {
        XCTAssertEqual(MemoryFit.message(ramBytes: 16 * gb), "Needs more memory than this Mac has (16 GB).")
        XCTAssertTrue(MemoryFit.doesNotFit(family: .minimax3, ramBytes: 16 * gb))
        XCTAssertFalse(MemoryFit.doesNotFit(family: .minimax3, ramBytes: 24 * gb))
        for f in Catalogue.families.map(\.family) where f != .minimax3 {
            XCTAssertFalse(MemoryFit.doesNotFit(family: f, ramBytes: 8 * gb), "\(f): unchanged")
        }
    }

    // MARK: the pre-flight in the enqueue path

    private func draft(_ family: Family, _ variant: String) -> DraftRequest {
        DraftRequest(family: family, variant: variant, prompt: "synthwave", lyrics: "[Verse]\nla", duration: 30)
    }

    func testGenerateIsRefusedBeforeTheEngineStartsOnAMacThatCannotRunMiniMax() async throws {
        for (ram, refused) in [(16, true), (24, false), (32, false), (64, false), (96, false)] as [(UInt64, Bool)] {
            let (store, root) = try Support.makeStore(); defer { try? FileManager.default.removeItem(at: root) }
            let cap = MiniMaxTests.CapturingRunner()
            let q = try Queue(store: store, runner: cap, physicalMemory: ram * gb)
            let p = try store.createProject(title: "P", id: "p")
            if refused {
                XCTAssertThrowsError(try q.enqueue(projectID: p.id, draft: draft(.minimax3, "music-3"), seeds: [1]), "\(ram) GB") { error in
                    XCTAssertEqual(error.localizedDescription, "Needs more memory than this Mac has (\(ram) GB).")
                }
                _ = await q.waitUntilIdle()
                XCTAssertTrue(cap.cmds.isEmpty, "the engine never started")
                XCTAssertEqual(try store.counts().requests, 0, "nothing was queued")
            } else {
                _ = try q.enqueue(projectID: p.id, draft: draft(.minimax3, "music-3"), seeds: [1])
                _ = await q.waitUntilIdle()
                XCTAssertEqual(cap.cmds.count, 1, "\(ram) GB")
            }
        }
    }

    func testOtherFamiliesAreNotRefusedOnASmallMac() async throws {
        let (store, root) = try Support.makeStore(); defer { try? FileManager.default.removeItem(at: root) }
        let cap = MiniMaxTests.CapturingRunner()
        let q = try Queue(store: store, runner: cap, physicalMemory: 8 * gb)
        let p = try store.createProject(title: "P", id: "p")
        XCTAssertNil(q.memoryProblem(family: .acestep))
        _ = try q.enqueue(projectID: p.id, draft: draft(.stableaudio3, "medium"), seeds: [1])
        _ = await q.waitUntilIdle()
        XCTAssertEqual(cap.cmds.count, 1)
    }

    // The catalogue entry of the store's MiniMax-Music3 model: only `modelId` is read by the rule.
    private func minimaxEntry() -> CatalogueEntry {
        CatalogueEntry(modelId: "minimax-music3", displayName: "MiniMax-Music3", origin: .published,
                                    license: CatalogueLicense(id: "x", name: "x", acceptance: .none),
                                    release: 1, variants: [:])
    }
}

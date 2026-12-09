import XCTest
@testable import QMCCore

final class StoreTests: XCTestCase {
    private func seed(_ store: Store, project: String, prompt: String = "p", family: Family = .acestep,
                      instrumental: Bool = false, lyrics: String = "[Verse]\nla", takes n: Int = 2, created: Double, audio: Bool = true) throws -> (ComposeRequest, [Take]) {
        let r = ComposeRequest(projectID: project, family: family, variant: "sft", prompt: prompt, lyrics: lyrics, instrumental: instrumental,
                               params: ["steps": .int(32)], createdAt: created, status: .done)
        var takes: [Take] = []
        for i in 0..<n {
            var t = Take(requestID: r.id, index: i, seed: UInt64(1000 + i), status: .done, createdAt: created + Double(i))
            if audio {
                t.audioFile = "\(t.id).wav"
                try Data("RIFF".utf8).write(to: store.paths.audioURL(fileName: t.audioFile!))
                try Data("{}".utf8).write(to: store.paths.peaksURL(takeID: t.id))
            }
            takes.append(t)
        }
        try store.insert(request: r, takes: takes)
        return (r, takes)
    }

    func testLayoutAndWAL() throws {
        let (store, root) = try Support.makeStore()
        for d in ["audio", "peaks", "logs"] {
            var isDir: ObjCBool = false
            XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent(d).path, isDirectory: &isDir) && isDir.boolValue, d)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("library.sqlite").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("models").path), "models live in the shared store, not in the data root")
        XCTAssertEqual(try store.db.query("PRAGMA journal_mode").first?.text("journal_mode"), "wal")
        XCTAssertEqual(try store.db.scalarInt("PRAGMA foreign_keys"), 1)
    }

    func testRoundTripOfEveryField() throws {
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "  Deep   Focus ")
        XCTAssertEqual(p.title, "Deep Focus")
        var r = ComposeRequest(projectID: p.id, family: .heartmula, variant: nil, prompt: "calm", lyrics: "[Verse]\nüñí",
                               instrumental: true, bpm: 96, key: "D minor", timeSignature: 4, duration: 123.5, language: "fr",
                               params: ["steps": .int(8), "planner": .bool(true), "plannerTemperature": .double(0.85),
                                        "nested": .object(["a": .array([.int(1), .null])])],
                               format: .flac, createdAt: 42, status: .failed, error: "boom")
        r.id = "req-1"
        var t = Take(id: "t-1", requestID: "req-1", index: 0, seed: UInt64.max - 5, status: .done, audioFile: "t-1.wav",
                     duration: 12.25, sampleRate: 48000, meta: ["lyrics": .string("la"), "bpm": .int(90)], favourite: true,
                     error: nil, timings: ["generate": .double(3.5)], createdAt: 43)
        t.error = nil
        try store.insert(request: r, takes: [t])
        XCTAssertEqual(try store.request(id: "req-1"), r)
        XCTAssertEqual(try store.take(id: "t-1"), t)
        XCTAssertEqual(try store.takes(requestID: "req-1"), [t])
        XCTAssertEqual(try store.take(id: "t-1")?.seed, UInt64.max - 5, "seeds above Int64.max survive")
        XCTAssertNil(try store.request(id: "nope"))
        XCTAssertThrowsError(try store.createProject(title: "   "))
        try store.renameProject(id: p.id, title: "Renamed")
        XCTAssertEqual(try store.project(id: p.id)?.title, "Renamed")
        XCTAssertThrowsError(try store.renameProject(id: "zzz", title: "x"))
    }

    func testFavouritesAndFilters() throws {
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "P")
        let (a, ta) = try seed(store, project: p.id, prompt: "ace vocal", family: .acestep, created: 100)
        let (b, _) = try seed(store, project: p.id, prompt: "sa3 beat", family: .stableaudio3, instrumental: true, created: 200)
        let (c, _) = try seed(store, project: p.id, prompt: "heart tags", family: .heartmula, created: 300)

        let all = try store.entries(projectID: p.id)
        XCTAssertEqual(all.map(\.id), [c.id, b.id, a.id], "newest request first")
        XCTAssertEqual(all.last?.takes.map(\.index), [0, 1])

        XCTAssertEqual(try store.entries(projectID: p.id, filter: FeedFilter(families: [.stableaudio3])).map(\.id), [b.id])
        XCTAssertEqual(try store.entries(projectID: p.id, filter: FeedFilter(vocal: .instrumental)).map(\.id), [b.id])
        XCTAssertEqual(try store.entries(projectID: p.id, filter: FeedFilter(vocal: .vocals)).map(\.id), [c.id, a.id])
        XCTAssertEqual(try store.entries(projectID: p.id, filter: FeedFilter(favouritesOnly: true)).count, 0)

        try store.setFavourite(takeID: ta[1].id, true)
        let fav = try store.entries(projectID: p.id, filter: FeedFilter(favouritesOnly: true))
        XCTAssertEqual(fav.map(\.id), [a.id])
        XCTAssertEqual(fav[0].takes.map(\.id), [ta[1].id], "only the favourite take is listed")
        XCTAssertEqual(try store.takeCounts(projectID: p.id, filter: FeedFilter(favouritesOnly: true)).shown, 1)
        XCTAssertEqual(try store.takeCounts(projectID: p.id, filter: FeedFilter(favouritesOnly: true)).total, 6)
        try store.setFavourite(takeID: ta[1].id, false)
        XCTAssertEqual(try store.entries(projectID: p.id, filter: FeedFilter(favouritesOnly: true)).count, 0)
        XCTAssertThrowsError(try store.setFavourite(takeID: "nope", true))
    }

    func testSearchOverTitlesAndPrompts() throws {
        let (store, _) = try Support.makeStore()
        let synth = try store.createProject(title: "Synthwave")
        let deep = try store.createProject(title: "Deep Focus")
        _ = try seed(store, project: synth.id, prompt: "dark SYNTHwave with arpeggios", created: 1, audio: false)
        _ = try seed(store, project: deep.id, prompt: "Café ambient, synthwave pads", created: 2, audio: false)
        _ = try seed(store, project: deep.id, prompt: "pads only", created: 3, audio: false)
        let hits = try store.search("synthwave")
        XCTAssertEqual(hits.count, 2)
        let s = try XCTUnwrap(hits.first { $0.project.id == synth.id })
        XCTAssertTrue(s.titleMatches); XCTAssertEqual(s.promptMatches, 1)
        let d = try XCTUnwrap(hits.first { $0.project.id == deep.id })
        XCTAssertFalse(d.titleMatches); XCTAssertEqual(d.promptMatches, 1)
        XCTAssertEqual(try store.search("cafe").first?.project.id, deep.id, "accents ignored")
        XCTAssertEqual(try store.search("pads").first?.promptMatches, 2)
        XCTAssertEqual(try store.search("zzzz"), [])
        XCTAssertEqual(try store.search("  "), [])
    }

    func testCascadeDeleteRemovesFiles() throws {
        let (store, root) = try Support.makeStore()
        let keep = try store.createProject(title: "Keep")
        let gone = try store.createProject(title: "Gone")
        let (_, keepTakes) = try seed(store, project: keep.id, created: 1)
        let (_, goneTakes) = try seed(store, project: gone.id, takes: 3, created: 2)
        let fm = FileManager.default
        for t in goneTakes { XCTAssertTrue(fm.fileExists(atPath: store.paths.audioURL(fileName: t.audioFile!).path)) }

        XCTAssertEqual(try store.deleteProject(id: gone.id), 3)
        for t in goneTakes {
            XCTAssertFalse(fm.fileExists(atPath: store.paths.audioURL(fileName: t.audioFile!).path))
            XCTAssertFalse(fm.fileExists(atPath: store.paths.peaksURL(takeID: t.id).path))
            XCTAssertNil(try store.take(id: t.id))
        }
        XCTAssertEqual(try store.counts().requests, 1)
        XCTAssertEqual(try store.counts().takes, 2)
        for t in keepTakes { XCTAssertTrue(fm.fileExists(atPath: store.paths.audioURL(fileName: t.audioFile!).path)) }
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: root.appendingPathComponent("audio").path).count, 2)
        XCTAssertThrowsError(try store.deleteProject(id: gone.id))
    }

    func testDeleteTakeAndRequest() throws {
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "P")
        let (r, ts) = try seed(store, project: p.id, created: 1)
        try store.deleteTake(id: ts[0].id)
        XCTAssertNotNil(try store.request(id: r.id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.paths.audioURL(fileName: ts[0].audioFile!).path))
        try store.deleteTake(id: ts[1].id)
        XCTAssertNil(try store.request(id: r.id), "the request goes with its last take")
        let (r2, ts2) = try seed(store, project: p.id, created: 2)
        try store.deleteRequest(id: r2.id)
        XCTAssertNil(try store.take(id: ts2[0].id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.paths.peaksURL(takeID: ts2[0].id).path))
    }

    func testProjectSummaries() throws {
        let (store, _) = try Support.makeStore()
        let empty = try store.createProject(title: "Empty", createdAt: 50)
        let used = try store.createProject(title: "Used", createdAt: 10)
        _ = try seed(store, project: used.id, created: 100)
        let s = try store.projectSummaries()
        XCTAssertEqual(s.map(\.id), [used.id, empty.id], "newest activity first")
        XCTAssertEqual(s[0].takeCount, 2); XCTAssertEqual(s[0].requestCount, 1)
        XCTAssertEqual(s[0].coverSeed, 1001, "cover = seed of the latest take")
        XCTAssertNil(s[1].coverSeed)
        XCTAssertFalse(s[0].isGenerating)
    }

    func testRecoverInterruptedMarksRunningTakesFailed() throws {
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "P")
        let r = ComposeRequest(projectID: p.id, family: .acestep, variant: "turbo", prompt: "x", status: .running)
        let t0 = Take(requestID: r.id, index: 0, seed: 1, status: .done)
        let t1 = Take(requestID: r.id, index: 1, seed: 2, status: .running)
        let t2 = Take(requestID: r.id, index: 2, seed: 3, status: .queued)
        try store.insert(request: r, takes: [t0, t1, t2], queueSeq: 1)
        let waiting = ComposeRequest(projectID: p.id, family: .acestep, variant: "turbo", prompt: "later", status: .queued)
        try store.insert(request: waiting, takes: [Take(requestID: waiting.id, index: 0, seed: 9)], queueSeq: 2)

        XCTAssertEqual(try store.recoverInterrupted(), 1)
        XCTAssertEqual(try store.take(id: t0.id)?.status, .done)
        XCTAssertEqual(try store.take(id: t1.id)?.status, .failed)
        XCTAssertEqual(try store.take(id: t1.id)?.error, "interrupted when the app quit")
        XCTAssertEqual(try store.take(id: t2.id)?.status, .cancelled)
        XCTAssertEqual(try store.request(id: r.id)?.status, .failed)
        XCTAssertEqual(try store.queuedRequestIDs(), [waiting.id], "the waiting request stays queued")
        XCTAssertEqual(try store.recoverInterrupted(), 0)
    }

    func testReopenKeepsData() throws {
        let (store, root) = try Support.makeStore()
        let p = try store.createProject(title: "P")
        _ = try seed(store, project: p.id, created: 1, audio: false)
        let again = try Store(paths: Paths(root: root))
        XCTAssertEqual(try again.counts().takes, 2)
        try again.setMeta("k", "v")
        XCTAssertEqual(try store.metaValue("k"), "v")
    }

    // MARK: The instrumental rule (0.3 `isInstrumental`) lives in `Store.entries`

    func testInstrumentalRuleIsToggleOrEmptyLyricsOrFamilyWithoutLyrics() throws {
        let (store, _) = try Support.makeStore()
        let p = try store.createProject(title: "P")
        func add(_ prompt: String, family: Family, lyrics: String, instrumental: Bool, status: JobStatus = .done) throws {
            let r = ComposeRequest(projectID: p.id, family: family, variant: nil, prompt: prompt, lyrics: lyrics,
                                   instrumental: instrumental, createdAt: Double(prompt.count), status: status)
            try store.insert(request: r, takes: [Take(requestID: r.id, index: 0, seed: 1, status: status == .done ? .done : .queued)])
        }
        try add("toggle", family: .acestep, lyrics: "[Verse]\nla", instrumental: true)
        try add("empty lyrics", family: .acestep, lyrics: "  \n ", instrumental: false)
        try add("no singer", family: .stableaudio3, lyrics: "[Verse]\nkept but unused", instrumental: false)
        try add("sung", family: .acestep, lyrics: "[Verse]\nla", instrumental: false)
        try add("sung heart", family: .heartmula, lyrics: "words", instrumental: false)
        try add("queued, filtered away?", family: .acestep, lyrics: "words", instrumental: false, status: .queued)

        func prompts(_ f: FeedFilter) throws -> Set<String> { Set(try store.entries(projectID: p.id, filter: f).map(\.request.prompt)) }
        XCTAssertEqual(try prompts(FeedFilter(vocal: .instrumental)),
                       ["toggle", "empty lyrics", "no singer", "queued, filtered away?"],
                       "toggle OR empty lyrics OR a family without lyrics; a queued request is never filtered out")
        XCTAssertEqual(try prompts(FeedFilter(vocal: .vocals)), ["sung", "sung heart", "queued, filtered away?"])
        XCTAssertEqual(try prompts(FeedFilter()).count, 6)
        XCTAssertEqual(try store.takeCounts(projectID: p.id, filter: FeedFilter(vocal: .instrumental)).shown, 4)
        XCTAssertEqual(try store.takeCounts(projectID: p.id, filter: FeedFilter(vocal: .instrumental)).total, 6)
        // the family filter and the favourites filter still apply to finished requests
        XCTAssertEqual(try prompts(FeedFilter(families: [.heartmula])), ["sung heart", "queued, filtered away?"])
        XCTAssertEqual(try prompts(FeedFilter(favouritesOnly: true)), ["queued, filtered away?"])
    }
}

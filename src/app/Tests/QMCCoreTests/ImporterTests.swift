import XCTest
@testable import QMCCore

final class ImporterTests: XCTestCase {
    // MARK: Synthetic 0.3 library

    struct Spec {
        var id: String
        var project: String
        var engine: String
        var model: String?
        var created: Double
        var seed: Int
        var prompt = "a calm piano piece"
        var lyrics = ""
        var status = "done"
        var favourite: Bool? = nil
        var audio: String? = "song.wav"
        var extra: [String: Any] = [:]
        var bpm: Int? = 90
    }

    private func write(_ specs: [Spec], projects: [(String, String)], to root: URL) throws {
        let tracks = root.appendingPathComponent("tracks", isDirectory: true)
        try FileManager.default.createDirectory(at: tracks, withIntermediateDirectories: true)
        let pj = projects.enumerated().map { ["id": $1.0, "title": $1.1, "created_at": 1000.0 + Double($0)] as [String: Any] }
        try JSONSerialization.data(withJSONObject: pj).write(to: tracks.appendingPathComponent("projects.json"))
        for s in specs {
            let dir = tracks.appendingPathComponent(s.id, isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            var params: [String: Any] = ["steps": 8, "thinking": true, "lm_temperature": 0.85, "format": "wav"]
            if let m = s.model { params["model"] = m }
            for (k, v) in s.extra { params[k] = v }
            var req: [String: Any] = ["prompt": s.prompt, "lyrics": s.lyrics, "instrumental": false, "key": "D minor",
                                      "time_signature": "4", "duration": 30.0, "language": "en", "seed": s.seed, "params": params]
            req["bpm"] = s.bpm ?? NSNull()
            var t: [String: Any] = ["id": s.id, "engine": s.engine, "status": s.status, "progress": "Done",
                                    "created_at": s.created, "request": req, "audio": s.audio ?? NSNull(),
                                    "meta": ["bpm": 91, "keyscale": "D minor", "duration": 30.0, "caption": "c", "lyrics": "[Verse]\nla"],
                                    "error": s.status == "done" ? NSNull() : "x", "project_id": s.project]
            if let f = s.favourite { t["favorite"] = f }
            try JSONSerialization.data(withJSONObject: t).write(to: dir.appendingPathComponent("track.json"))
            if let a = s.audio {
                try Support.writeWAV(to: dir.appendingPathComponent(a), frames: 4000 + s.seed % 100) { i, _ in sin(Double(i) * 0.05 * Double(1 + s.seed % 5)) }
                if s.seed % 2 == 0 {  // some have peaks.json, some do not
                    try Data(#"{"peaks":[0.1,0.5,1.0],"duration":0.5}"#.utf8).write(to: dir.appendingPathComponent("peaks.json"))
                }
            }
        }
    }

    private func fixtureSpecs() -> [Spec] {
        var n = 0.0
        func s(_ id: String, _ p: String, _ e: String, _ m: String?, seed: Int, _ edit: (inout Spec) -> Void = { _ in }) -> Spec {
            n += 10
            var x = Spec(id: id, project: p, engine: e, model: m, created: 2000 + n, seed: seed)
            edit(&x)
            return x
        }
        return [
            // project A: three sft takes of one request, the same request untagged (= sft) is the 4th take
            s("a1", "A", "acestep-1.5", "sft", seed: 2) { $0.favourite = true },
            s("a2", "A", "acestep-1.5", "sft", seed: 4),
            s("a3", "A", "acestep-1.5", "sft", seed: 6),
            s("a4", "A", "acestep-1.5", nil, seed: 8),
            // a different prompt: new request; then back to the first prompt: a third request (not consecutive)
            s("a5", "A", "acestep-1.5", "sft", seed: 10) { $0.prompt = "other" },
            s("a6", "A", "acestep-1.5", "sft", seed: 12),
            // dropped models are kept with their 0.3 label
            s("a7", "A", "acestep-1.5", "base", seed: 14) { $0.prompt = "base prompt"; $0.audio = "x.flac" },
            s("a8", "A", "stable-audio-3", "small-music", seed: 15) { $0.prompt = "sa small" },
            s("a9", "A", "stable-audio-3", "small-music-base", seed: 17) { $0.prompt = "sa base" },
            // project B: same request as a1..a3 but another project; cancelled take without audio
            s("b1", "B", "acestep-1.5", "sft", seed: 19),
            s("b2", "B", "acestep-1.5", "sft", seed: 20) { $0.status = "cancelled"; $0.audio = nil },
            s("b3", "B", "heartmula-3b", "3B-RL", seed: 22) { $0.prompt = "hm"; $0.bpm = nil },
            s("b4", "B", "heartmula-3b", nil, seed: 24) { $0.prompt = "hm2"; $0.bpm = nil },
            s("b5", "B", "minimax-music-3", nil, seed: 26) { $0.prompt = "mm" },
            s("b6", "B", "stable-audio-3", nil, seed: 28) { $0.prompt = "sa default" },
            s("b7", "B", "stable-audio-3", "medium", seed: 30) { $0.prompt = "sa default" },
            // consecutive, identical except for the lyrics: two requests
            s("b8", "B", "minimax-music-3", "music-3", seed: 32) { $0.prompt = "lyr"; $0.lyrics = "one" },
            s("b9", "B", "minimax-music-3", "music-3", seed: 34) { $0.prompt = "lyr"; $0.lyrics = "two" },
        ]
    }

    private func snapshot(_ root: URL) throws -> [String: String] {
        var out: [String: String] = [:]
        let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey])!
        for case let url as URL in e {
            let v = try url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
            out[url.path] = "\(v.fileSize ?? -1)@\(v.contentModificationDate?.timeIntervalSince1970 ?? 0)"
        }
        return out
    }

    func testGroupingMappingAndIdempotency() throws {
        let src = try Support.tempDir("qmc-src")
        try write(fixtureSpecs(), projects: [("A", "Alpha"), ("B", "Beta")], to: src)
        let before = try snapshot(src)
        let (store, _) = try Support.makeStore()

        let scan = try LegacyImporter.scan(source: src)
        XCTAssertEqual(scan.projects, 2); XCTAssertEqual(scan.tracks, 18)

        let report = try LegacyImporter.run(source: src, into: store)
        XCTAssertEqual(report.projects, 2)
        XCTAssertEqual(report.takes, 18)
        XCTAssertEqual(scan.requests, report.requests)
        // A: [a1 a2 a3 a4] [a5] [a6] [a7] [a8] [a9] = 6; B: [b1 b2] [b3] [b4] [b5] [b6 b7] [b8] [b9] = 7
        XCTAssertEqual(report.requests, 13)
        XCTAssertEqual(try store.counts().requests, 13)

        let first = try XCTUnwrap(try store.request(id: "req-a1"))
        XCTAssertEqual(first.family, .acestep); XCTAssertEqual(first.variant, "sft")
        XCTAssertEqual(first.params["planner"], .bool(true), "thinking → planner")
        XCTAssertEqual(first.params["plannerTemperature"], .double(0.85))
        XCTAssertNil(first.params["model"]); XCTAssertNil(first.params["format"])
        XCTAssertEqual(first.timeSignature, 4); XCTAssertEqual(first.bpm, 90); XCTAssertEqual(first.key, "D minor")
        XCTAssertFalse(first.modelDefaulted, "its first take is tagged")
        let takes = try store.takes(requestID: "req-a1")
        XCTAssertEqual(takes.map(\.id), ["a1", "a2", "a3", "a4"])
        XCTAssertEqual(takes.map(\.seed), [2, 4, 6, 8])
        XCTAssertEqual(takes.map(\.favourite), [true, false, false, false])
        XCTAssertEqual(takes[0].meta["key"], .string("D minor"), "keyscale → key")
        XCTAssertEqual(takes[0].meta["lyrics"], .string("[Verse]\nla"))
        XCTAssertEqual(takes[0].sampleRate, 8000)

        // dropped models keep their 0.3 label, as takes
        XCTAssertEqual(try store.request(id: "req-a7")?.legacyModel, "acestep-1.5|base")
        XCTAssertNil(try store.request(id: "req-a7")?.variant)
        XCTAssertEqual(try store.request(id: "req-a7")?.format, .flac, "format follows the kept file")
        XCTAssertEqual(try store.take(id: "a7")?.audioFile, "a7.flac")
        XCTAssertEqual(try store.request(id: "req-a8")?.legacyModel, "stable-audio-3|small-music")
        XCTAssertEqual(try store.request(id: "req-a9")?.legacyModel, "stable-audio-3|small-music-base")
        XCTAssertEqual(try store.request(id: "req-b3")?.legacyModel, "heartmula-3b|3B-RL")
        XCTAssertEqual(try store.request(id: "req-b3")?.family, .heartmula)
        // untagged → the engine's 0.3 default, recorded
        let hm = try XCTUnwrap(try store.request(id: "req-b4"))
        XCTAssertEqual(hm.legacyModel, "heartmula-3b|3B"); XCTAssertTrue(hm.modelDefaulted)
        let mm = try XCTUnwrap(try store.request(id: "req-b5"))
        XCTAssertEqual(mm.family, .minimax3); XCTAssertEqual(mm.variant, "music-3"); XCTAssertTrue(mm.modelDefaulted)
        XCTAssertNil(mm.legacyModel)
        let sa = try XCTUnwrap(try store.request(id: "req-b6"))
        XCTAssertEqual(sa.variant, "medium"); XCTAssertTrue(sa.modelDefaulted)
        XCTAssertEqual(try store.takes(requestID: "req-b6").count, 2, "untagged medium groups with tagged medium")
        XCTAssertEqual(try store.request(id: "req-b8")?.lyrics, "one")
        XCTAssertEqual(try store.request(id: "req-b9")?.lyrics, "two", "a different lyrics text is a different request")
        XCTAssertEqual(try store.takes(requestID: "req-b8").count, 1)

        // status kept as it was
        XCTAssertEqual(try store.take(id: "b2")?.status, .cancelled)
        XCTAssertNil(try store.take(id: "b2")?.audioFile)
        XCTAssertEqual(try store.request(id: "req-b1")?.status, .done, "one done + one cancelled: what was made stays")

        // audio copied byte for byte, peaks for every take with audio
        for s in fixtureSpecs() where s.audio != nil {
            let t = try XCTUnwrap(try store.take(id: s.id))
            let copy = store.paths.audioURL(fileName: t.audioFile!)
            let orig = src.appendingPathComponent("tracks/\(s.id)/\(s.audio!)")
            XCTAssertEqual(try Data(contentsOf: copy), try Data(contentsOf: orig), s.id)
            XCTAssertTrue(FileManager.default.fileExists(atPath: store.paths.peaksURL(takeID: s.id).path), s.id)
        }
        XCTAssertEqual(report.peaksImported + report.peaksComputed, 17)
        XCTAssertGreaterThan(report.peaksImported, 0); XCTAssertGreaterThan(report.peaksComputed, 0)

        // second run imports nothing
        let again = try LegacyImporter.run(source: src, into: store)
        XCTAssertEqual(again.takes, 0); XCTAssertEqual(again.requests, 0); XCTAssertEqual(again.projects, 0)
        XCTAssertEqual(again.skippedExisting, 18)
        XCTAssertEqual(try store.counts().takes, 18)
        // the source was only read
        XCTAssertEqual(try snapshot(src), before)
    }

    func testOrphanTracksGoToOneProjectAndUnknownEnginesAreReported() throws {
        let src = try Support.tempDir("qmc-src")
        var specs = fixtureSpecs().prefix(2).map { $0 }
        specs.append(Spec(id: "x1", project: "NOPE", engine: "acestep-1.5", model: "turbo", created: 3000, seed: 2))
        specs.append(Spec(id: "x2", project: "A", engine: "mystery-engine", model: nil, created: 3010, seed: 4))
        try write(specs, projects: [("A", "Alpha")], to: src)
        let (store, _) = try Support.makeStore()
        let r = try LegacyImporter.run(source: src, into: store)
        XCTAssertEqual(r.unmapped, ["x2"])
        XCTAssertEqual(try store.request(id: "req-x1")?.projectID, "legacy-earlier-tracks")
        XCTAssertEqual(try store.project(id: "legacy-earlier-tracks")?.title, "Earlier tracks")
        XCTAssertNil(try store.take(id: "x2"))
    }

    func testTrackThatWasStillRunningImportsAsFailed() throws {
        let src = try Support.tempDir("qmc-src")
        try write([Spec(id: "r1", project: "A", engine: "acestep-1.5", model: "turbo", created: 1, seed: 2, status: "running", audio: nil)],
                  projects: [("A", "Alpha")], to: src)
        let (store, _) = try Support.makeStore()
        _ = try LegacyImporter.run(source: src, into: store)
        XCTAssertEqual(try store.take(id: "r1")?.status, .failed)
        XCTAssertEqual(try store.request(id: "req-r1")?.status, .failed)
    }

    // MARK: The real library (scratch copy of the backup)

    static let backup = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QMC/backup/com.exalandru.qmc-0.3-2026-11-30")

    func testRealLibraryOnScratchCopy() throws {
        let tracks = Self.backup.appendingPathComponent("tracks")
        guard FileManager.default.fileExists(atPath: tracks.path) else {
            throw XCTSkip("0.3 backup not present at \(Self.backup.path)")
        }
        // Scratch copy of tracks/ only, into $TMPDIR. The backup itself is only ever read by `cp`.
        let scratch = try Support.tempDir("qmc-scratch")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let cp = Process()
        cp.executableURL = URL(fileURLWithPath: "/bin/cp")
        cp.arguments = ["-Rp", tracks.path, scratch.path]
        try cp.run(); cp.waitUntilExit()
        XCTAssertEqual(cp.terminationStatus, 0)
        let copy = scratch.appendingPathComponent("tracks")
        let before = try snapshot(scratch)

        // The independent count (Python, no shared code).
        let ref = try JSONSerialization.jsonObject(with: Support.python("count_requests.py", [scratch.path])) as! [String: Any]
        let refRequests = ref["requests"] as! Int
        print("PYTHON reference:", ref["projects"]!, "projects,", ref["tracks"]!, "tracks,", refRequests, "requests, sizes",
              (ref["group_sizes"] as! [Int]).prefix(12), "…")

        let (store, root) = try Support.makeStore()
        defer { try? FileManager.default.removeItem(at: root) }
        let scan = try LegacyImporter.scan(source: scratch)
        let started = Date()
        let report = try LegacyImporter.run(source: scratch, into: store)
        print("IMPORT: \(report.projects) projects, \(report.requests) requests, \(report.takes) takes, "
              + "\(report.audioCopied) audio files copied (\(report.bytesCopied) bytes), peaks imported \(report.peaksImported) / computed \(report.peaksComputed), "
              + "missing audio \(report.missingAudio.count), unmapped \(report.unmapped.count), "
              + String(format: "%.1f s", Date().timeIntervalSince(started)))

        XCTAssertEqual(report.projects, 3)
        XCTAssertEqual(report.takes, 105)
        XCTAssertEqual(report.requests, refRequests, "request count vs the independent Python count")
        XCTAssertEqual(scan.requests, refRequests)
        XCTAssertEqual(scan.projects, 3); XCTAssertEqual(scan.tracks, 105)
        XCTAssertEqual(Int64(ref["audio_bytes"] as! Int), scan.bytes)
        XCTAssertEqual(try store.counts().requests, refRequests)
        XCTAssertEqual(try store.counts().takes, 105)
        XCTAssertTrue(report.missingAudio.isEmpty); XCTAssertTrue(report.unmapped.isEmpty)
        XCTAssertEqual(Set(try store.projectSummaries().map(\.project.title)), ["Tests", "Synthwave", "Deep Focus"])
        let sizes = try store.projectSummaries().map(\.takeCount).sorted()
        XCTAssertEqual(sizes, [24, 25, 56])

        // every audio file present, same size
        var checked = 0
        for name in try FileManager.default.contentsOfDirectory(atPath: copy.path).sorted() {
            let tj = copy.appendingPathComponent("\(name)/track.json")
            guard let d = try? Data(contentsOf: tj), let o = try JSONSerialization.jsonObject(with: d) as? [String: Any],
                  let id = o["id"] as? String else { continue }
            let take = try XCTUnwrap(try store.take(id: id), id)
            if let a = o["audio"] as? String {
                let src = copy.appendingPathComponent("\(name)/\(a)")
                let dst = store.paths.audioURL(fileName: try XCTUnwrap(take.audioFile))
                let s1 = try FileManager.default.attributesOfItem(atPath: src.path)[.size] as! Int64
                let s2 = try FileManager.default.attributesOfItem(atPath: dst.path)[.size] as! Int64
                XCTAssertEqual(s1, s2, id)
                XCTAssertTrue(FileManager.default.fileExists(atPath: store.paths.peaksURL(takeID: id).path), "peaks \(id)")
                checked += 1
            } else {
                XCTAssertNil(take.audioFile)
            }
            XCTAssertEqual(take.status, JobStatus(rawValue: o["status"] as! String), id)
            XCTAssertEqual(take.favourite, (o["favorite"] as? Bool) ?? false, id)
        }
        XCTAssertEqual(checked, ref["with_audio"] as! Int)
        XCTAssertEqual(checked, 103)
        let favourites = try store.projectSummaries().reduce(0) { n, p in
            n + (try store.entries(projectID: p.id, filter: FeedFilter(favouritesOnly: true)).reduce(0) { $0 + $1.takes.count })
        }
        XCTAssertEqual(favourites, ref["favourites"] as! Int)

        // legacy takes of dropped models are kept with their label (counts from the 0.3 usage table)
        func legacy(_ label: String) throws -> Int {
            Int(try store.db.scalarInt("SELECT COUNT(*) FROM takes t JOIN requests r ON r.id=t.request_id WHERE r.legacy_model=?", [.text(label)]))
        }
        XCTAssertEqual(try legacy("acestep-1.5|base"), 6)
        XCTAssertEqual(try legacy("stable-audio-3|small-music"), 3)
        XCTAssertEqual(try legacy("stable-audio-3|small-music-base"), 1)
        XCTAssertEqual(try legacy("heartmula-3b|3B-RL"), 2)
        XCTAssertEqual(try legacy("heartmula-3b|3B"), 1)

        // second run imports 0, source list + mtimes unchanged
        let again = try LegacyImporter.run(source: scratch, into: store)
        print("SECOND RUN:", again.projects, "projects,", again.requests, "requests,", again.takes, "takes, skipped", again.skippedExisting)
        XCTAssertEqual(again.projects, 0); XCTAssertEqual(again.requests, 0); XCTAssertEqual(again.takes, 0)
        XCTAssertEqual(try store.counts().takes, 105)
        let after = try snapshot(scratch)
        XCTAssertEqual(after, before, "source file list, sizes and mtimes unchanged")
        print("SOURCE: \(before.count) entries, identical before/after")
    }

    /// The 13 real Stable Audio 3 requests of the 0.3 library all carry `instrumental = 0` (the model cannot sing):
    /// the Instrumental filter must still list them and "With vocals" must not.
    func testInstrumentalFilterOnTheRealStableAudioRequests() throws {
        let tracks = Self.backup.appendingPathComponent("tracks")
        guard FileManager.default.fileExists(atPath: tracks.path) else {
            throw XCTSkip("0.3 backup not present at \(Self.backup.path)")
        }
        let scratch = try Support.tempDir("qmc-scratch-sa3")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let cp = Process()
        cp.executableURL = URL(fileURLWithPath: "/bin/cp")
        cp.arguments = ["-Rp", tracks.path, scratch.path]
        try cp.run(); cp.waitUntilExit()
        XCTAssertEqual(cp.terminationStatus, 0)
        let (store, root) = try Support.makeStore()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try LegacyImporter.run(source: scratch, into: store)

        var sa3: Set<String> = [], instrumentalListed: Set<String> = [], vocalsListed: Set<String> = []
        var withToggle = 0
        for proj in try store.projectSummaries() {
            let all = try store.entries(projectID: proj.id)
            for e in all where e.request.family == .stableaudio3 { sa3.insert(e.id); if e.request.instrumental { withToggle += 1 } }
            instrumentalListed.formUnion(try store.entries(projectID: proj.id, filter: FeedFilter(vocal: .instrumental)).map(\.id))
            vocalsListed.formUnion(try store.entries(projectID: proj.id, filter: FeedFilter(vocal: .vocals)).map(\.id))
        }
        XCTAssertEqual(sa3.count, 13, "the backup has 13 Stable Audio 3 requests")
        XCTAssertEqual(withToggle, 0, "none of them has the Instrumental toggle: the family decides")
        XCTAssertTrue(sa3.isSubset(of: instrumentalListed), "every Stable Audio 3 request is listed as instrumental")
        XCTAssertTrue(sa3.isDisjoint(with: vocalsListed), "and none as with vocals")
    }

    /// Imported 0.3 Stable Audio 3 takes: Medium ones (17 tagged + 4 untagged, the engine's default) belong to the catalogue entry
    /// the installer now builds; Small-Music ones keep their legacy label and no variant.
    func testRealBackupMediumTakesMapToTheCatalogueEntry() throws {
        let tracks = Self.backup.appendingPathComponent("tracks")
        guard FileManager.default.fileExists(atPath: tracks.path) else { throw XCTSkip("0.3 backup not present at \(Self.backup.path)") }
        let scratch = try Support.tempDir("qmc-scratch-sa3-map")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let cp = Process()
        cp.executableURL = URL(fileURLWithPath: "/bin/cp")
        cp.arguments = ["-Rp", tracks.path, scratch.path]
        try cp.run(); cp.waitUntilExit()
        let (store, root) = try Support.makeStore()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try LegacyImporter.run(source: scratch, into: store)
        var medium = 0, untagged = 0, legacy = 0
        for proj in try store.projectSummaries() {
            for e in try store.entries(projectID: proj.id) where e.request.family == .stableaudio3 {
                let n = e.takes.count
                if e.request.variant == "medium" {
                    medium += n
                    if e.request.modelDefaulted { untagged += n }
                    XCTAssertNotNil(Catalogue.variant(.stableaudio3, e.request.variant), "it maps to a catalogue entry")
                    XCTAssertEqual("Stable Audio 3 " + (Catalogue.variant(.stableaudio3, e.request.variant)?.label ?? ""), "Stable Audio 3 Medium")
                } else {
                    legacy += n
                    XCTAssertNil(e.request.variant); XCTAssertTrue(e.request.legacyModel?.hasPrefix("stable-audio-3|small") == true, e.request.legacyModel ?? "-")
                }
            }
        }
        // 17 tagged + 4 untagged takes. (Untagged takes group with a tagged request of the same prompt, so the per-request
        // `modelDefaulted` flag only marks some of them: the total is the invariant.)
        XCTAssertEqual(medium, 21, "17 Medium + 4 untagged takes map to the catalogue entry")
        XCTAssertGreaterThan(untagged, 0, "untagged requests are recorded as defaulted")
        XCTAssertEqual(legacy, 4, "the Small-Music takes keep their legacy label")
        print("sa3 takes: medium=\(medium) (untagged \(untagged)), legacy small=\(legacy)")
    }
}

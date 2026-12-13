import Foundation

public enum StoreError: Error, LocalizedError, Equatable {
    case notFound(String)
    case invalid(String)
    /// `library.sqlite` carries a schema version above what this build knows: it is not opened.
    case libraryFromNewerVersion(found: Int, known: Int)
    public var errorDescription: String? {
        switch self {
        case .libraryFromNewerVersion: return "This library was last opened by a newer version of Quantum Music Composer. Update the app to open it."
        case .notFound(let s): return "Not found: \(s)"
        case .invalid(let s): return s
        }
    }
}

/// The library: projects → requests → takes, in `library.sqlite` (WAL). Files live beside it
/// (`audio/<take-id>.<ext>`, `peaks/<take-id>.json`); deleting rows deletes their files.
public final class Store: @unchecked Sendable {
    public let paths: Paths
    let db: SQLiteDB

    public init(paths: Paths) throws {
        self.paths = paths
        try paths.ensureDirectories()
        db = try SQLiteDB(path: paths.databaseURL.path)
        try migrate()
    }

    /// The schema this build reads and writes (`PRAGMA user_version`).
    public static let schemaVersion = 1

    private func migrate() throws {
        let v = try db.scalarInt("PRAGMA user_version")
        if v > Self.schemaVersion { throw StoreError.libraryFromNewerVersion(found: Int(v), known: Self.schemaVersion) }
        if v >= 1 { return }
        try db.transaction {
            try db.exec("""
            CREATE TABLE projects (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created REAL NOT NULL
            );
            CREATE TABLE requests (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                family TEXT NOT NULL,
                variant TEXT,
                prompt TEXT NOT NULL,
                lyrics TEXT NOT NULL DEFAULT '',
                instrumental INTEGER NOT NULL DEFAULT 0,
                bpm INTEGER,
                key TEXT NOT NULL DEFAULT '',
                time_signature INTEGER,
                duration REAL,
                language TEXT NOT NULL DEFAULT '',
                params TEXT NOT NULL DEFAULT '{}',
                format TEXT NOT NULL DEFAULT 'wav',
                created REAL NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                queue_seq INTEGER
            );
            CREATE INDEX requests_project ON requests(project_id, created);
            CREATE INDEX requests_queue ON requests(queue_seq) WHERE queue_seq IS NOT NULL;
            CREATE TABLE takes (
                id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL REFERENCES requests(id) ON DELETE CASCADE,
                idx INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                audio_file TEXT,
                duration REAL,
                sample_rate INTEGER,
                meta TEXT NOT NULL DEFAULT '{}',
                favourite INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                timings TEXT NOT NULL DEFAULT '{}',
                created REAL NOT NULL
            );
            CREATE INDEX takes_request ON takes(request_id, idx);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            PRAGMA user_version = 1;
            """)
        }
    }

    // MARK: JSON columns

    private static func encode(_ o: JSONObject) -> String { JSONValue.object(o).canonical() }
    private static func decode(_ s: String?) -> JSONObject {
        guard let s, let d = s.data(using: .utf8),
              let v = try? JSONDecoder().decode(JSONValue.self, from: d), case .object(let o) = v else { return [:] }
        return o
    }
    private static func seedValue(_ s: UInt64) -> SQLValue { .int(Int64(bitPattern: s)) }

    // MARK: Projects

    @discardableResult
    public func createProject(title: String, id: String = UUID().uuidString.lowercased(),
                              createdAt: Double = Date().timeIntervalSince1970) throws -> Project {
        let t = title.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !t.isEmpty else { throw StoreError.invalid("A project needs a name") }
        try db.run("INSERT INTO projects(id, title, created) VALUES(?,?,?)", [.text(id), .text(t), .double(createdAt)])
        return Project(id: id, title: t, createdAt: createdAt)
    }

    public func project(id: String) throws -> Project? {
        try db.query("SELECT * FROM projects WHERE id=?", [.text(id)]).first.map(Self.project)
    }

    private static func project(_ r: SQLRow) -> Project {
        Project(id: r.text("id")!, title: r.text("title")!, createdAt: r.double("created")!)
    }

    public func renameProject(id: String, title: String) throws {
        let t = title.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !t.isEmpty else { throw StoreError.invalid("A project needs a name") }
        guard try db.run("UPDATE projects SET title=? WHERE id=?", [.text(t), .text(id)]) == 1 else {
            throw StoreError.notFound("project \(id)")
        }
    }

    /// Newest activity first, with what the rail draws.
    public func projectSummaries() throws -> [ProjectSummary] {
        let rows = try db.query("""
            SELECT p.*,
              (SELECT COUNT(*) FROM requests r WHERE r.project_id = p.id) AS n_requests,
              (SELECT COUNT(*) FROM takes t JOIN requests r ON r.id = t.request_id WHERE r.project_id = p.id) AS n_takes,
              (SELECT t.seed FROM takes t JOIN requests r ON r.id = t.request_id WHERE r.project_id = p.id
                 ORDER BY t.created DESC, t.idx DESC LIMIT 1) AS cover,
              (SELECT MAX(t.created) FROM takes t JOIN requests r ON r.id = t.request_id WHERE r.project_id = p.id) AS last,
              (SELECT COUNT(*) FROM requests r WHERE r.project_id = p.id AND r.status IN ('queued','running')) AS active
            FROM projects p
            """)
        return rows.map { r in
            let p = Self.project(r)
            return ProjectSummary(project: p, requestCount: Int(r.int("n_requests") ?? 0),
                                  takeCount: Int(r.int("n_takes") ?? 0),
                                  coverSeed: r.int("cover").map { UInt64(bitPattern: $0) },
                                  isGenerating: (r.int("active") ?? 0) > 0,
                                  updatedAt: r.double("last") ?? p.createdAt)
        }.sorted { $0.updatedAt > $1.updatedAt }
    }

    /// Deletes the project with its requests, takes and their files. Returns the number of takes removed.
    @discardableResult
    public func deleteProject(id: String) throws -> Int {
        guard try project(id: id) != nil else { throw StoreError.notFound("project \(id)") }
        let rows = try db.query("""
            SELECT t.id, t.audio_file FROM takes t JOIN requests r ON r.id = t.request_id WHERE r.project_id = ?
            """, [.text(id)])
        try db.run("DELETE FROM projects WHERE id=?", [.text(id)])  // cascades
        for r in rows { removeFiles(takeID: r.text("id")!, audioFile: r.text("audio_file")) }
        return rows.count
    }

    private func removeFiles(takeID: String, audioFile: String?) {
        let fm = FileManager.default
        if let a = audioFile { try? fm.removeItem(at: paths.audioURL(fileName: a)) }
        try? fm.removeItem(at: paths.audioURL(fileName: takeID + ".wav.part"))
        try? fm.removeItem(at: paths.peaksURL(takeID: takeID))
    }

    // MARK: Requests and takes

    public func insert(request r: ComposeRequest, takes: [Take], queueSeq: Int? = nil) throws {
        try db.transaction {
            try db.run("""
                INSERT INTO requests(id, project_id, family, variant, prompt, lyrics, instrumental, bpm, key,
                  time_signature, duration, language, params, format, created, status, error,
                  queue_seq) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, [.text(r.id), .text(r.projectID), .text(r.family.rawValue), .opt(r.variant), .text(r.prompt),
                      .text(r.lyrics), .bool(r.instrumental), .opt(r.bpm), .text(r.key), .opt(r.timeSignature),
                      .opt(r.duration), .text(r.language), .text(Self.encode(r.params)), .text(r.format.rawValue),
                      .double(r.createdAt), .text(r.status.rawValue), .opt(r.error), .opt(queueSeq)])
            for t in takes { try insertTake(t) }
        }
    }

    private func insertTake(_ t: Take) throws {
        try db.run("""
            INSERT INTO takes(id, request_id, idx, seed, status, audio_file, duration, sample_rate, meta, favourite,
              error, timings, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, [.text(t.id), .text(t.requestID), .int(Int64(t.index)), Self.seedValue(t.seed),
                  .text(t.status.rawValue), .opt(t.audioFile), .opt(t.duration), .opt(t.sampleRate),
                  .text(Self.encode(t.meta)), .bool(t.favourite), .opt(t.error), .text(Self.encode(t.timings)),
                  .double(t.createdAt)])
    }

    private static func request(_ r: SQLRow) -> ComposeRequest {
        ComposeRequest(
            id: r.text("id")!, projectID: r.text("project_id")!, family: Family(rawValue: r.text("family")!) ?? .acestep,
            variant: r.text("variant"), prompt: r.text("prompt")!, lyrics: r.text("lyrics") ?? "",
            instrumental: r.bool("instrumental"), bpm: r.int("bpm").map(Int.init), key: r.text("key") ?? "",
            timeSignature: r.int("time_signature").map(Int.init), duration: r.double("duration"),
            language: r.text("language") ?? "", params: decode(r.text("params")),
            format: AudioFormat(rawValue: r.text("format") ?? "") ?? .wav, createdAt: r.double("created")!,
            status: JobStatus(rawValue: r.text("status")!) ?? .failed, error: r.text("error"))
    }

    private static func take(_ r: SQLRow) -> Take {
        Take(id: r.text("id")!, requestID: r.text("request_id")!, index: Int(r.int("idx")!),
             seed: UInt64(bitPattern: r.int("seed")!), status: JobStatus(rawValue: r.text("status")!) ?? .failed,
             audioFile: r.text("audio_file"), duration: r.double("duration"), sampleRate: r.int("sample_rate").map(Int.init),
             meta: decode(r.text("meta")), favourite: r.bool("favourite"), error: r.text("error"),
             timings: decode(r.text("timings")), createdAt: r.double("created")!)
    }

    public func request(id: String) throws -> ComposeRequest? {
        try db.query("SELECT * FROM requests WHERE id=?", [.text(id)]).first.map(Self.request)
    }

    public func takes(requestID: String) throws -> [Take] {
        try db.query("SELECT * FROM takes WHERE request_id=? ORDER BY idx", [.text(requestID)]).map(Self.take)
    }

    public func take(id: String) throws -> Take? {
        try db.query("SELECT * FROM takes WHERE id=?", [.text(id)]).first.map(Self.take)
    }

    public func entry(requestID: String) throws -> RequestEntry? {
        guard let r = try request(id: requestID) else { return nil }
        return RequestEntry(request: r, takes: try takes(requestID: requestID))
    }

    /// The feed of a project, newest request first, through `filter`. A queued or running request is never filtered out
    /// (0.3 `passes()`); the instrumental / vocals split uses `ComposeRequest.isInstrumental`. With `favouritesOnly` an
    /// entry lists only its favourite takes and an entry without one is dropped.
    public func entries(projectID: String, filter: FeedFilter = FeedFilter()) throws -> [RequestEntry] {
        var out: [RequestEntry] = []
        let reqs = try db.query("SELECT * FROM requests WHERE project_id=? ORDER BY created DESC, rowid DESC",
                                [.text(projectID)]).map(Self.request)
        for r in reqs {
            let takes = try self.takes(requestID: r.id)
            if r.status.isActive { out.append(RequestEntry(request: r, takes: takes)); continue }
            if !filter.families.isEmpty && !filter.families.contains(r.family) { continue }
            switch filter.vocal {
            case .all: break
            case .instrumental: if !r.isInstrumental { continue }
            case .vocals: if r.isInstrumental { continue }
            }
            if filter.favouritesOnly {
                let fav = takes.filter(\.favourite)
                if fav.isEmpty { continue }
                out.append(RequestEntry(request: r, takes: fav))
            } else {
                out.append(RequestEntry(request: r, takes: takes))
            }
        }
        return out
    }

    /// Counts for the feed's "n of N tracks": (matching the filter, all).
    public func takeCounts(projectID: String, filter: FeedFilter) throws -> (shown: Int, total: Int) {
        let shown = try entries(projectID: projectID, filter: filter).reduce(0) { $0 + $1.takes.count }
        let total = try db.scalarInt("""
            SELECT COUNT(*) FROM takes t JOIN requests r ON r.id=t.request_id WHERE r.project_id=?
            """, [.text(projectID)])
        return (shown, Int(total))
    }

    public func updateTake(_ t: Take) throws {
        let n = try db.run("""
            UPDATE takes SET status=?, audio_file=?, duration=?, sample_rate=?, meta=?, favourite=?, error=?, timings=?
            WHERE id=?
            """, [.text(t.status.rawValue), .opt(t.audioFile), .opt(t.duration), .opt(t.sampleRate),
                  .text(Self.encode(t.meta)), .bool(t.favourite), .opt(t.error), .text(Self.encode(t.timings)),
                  .text(t.id)])
        if n != 1 { throw StoreError.notFound("take \(t.id)") }
    }

    public func setFavourite(takeID: String, _ value: Bool) throws {
        if try db.run("UPDATE takes SET favourite=? WHERE id=?", [.bool(value), .text(takeID)]) != 1 {
            throw StoreError.notFound("take \(takeID)")
        }
    }

    public func setRequestStatus(id: String, _ status: JobStatus, error: String? = nil) throws {
        let clearsQueue = !status.isActive
        try db.run("UPDATE requests SET status=?, error=?, queue_seq = CASE WHEN ? THEN NULL ELSE queue_seq END WHERE id=?",
                   [.text(status.rawValue), .opt(error), .bool(clearsQueue), .text(id)])
    }

    /// Deletes one take and its files; the request goes with its last take.
    public func deleteTake(id: String) throws {
        guard let t = try take(id: id) else { throw StoreError.notFound("take \(id)") }
        try db.transaction {
            try db.run("DELETE FROM takes WHERE id=?", [.text(id)])
            if try db.scalarInt("SELECT COUNT(*) FROM takes WHERE request_id=?", [.text(t.requestID)]) == 0 {
                try db.run("DELETE FROM requests WHERE id=?", [.text(t.requestID)])
            }
        }
        removeFiles(takeID: t.id, audioFile: t.audioFile)
    }

    public func deleteRequest(id: String) throws {
        let ts = try takes(requestID: id)
        guard try request(id: id) != nil else { throw StoreError.notFound("request \(id)") }
        try db.run("DELETE FROM requests WHERE id=?", [.text(id)])  // cascades to takes
        for t in ts { removeFiles(takeID: t.id, audioFile: t.audioFile) }
    }

    // MARK: Search

    private static func contains(_ haystack: String, _ needle: String) -> Bool {
        haystack.range(of: needle, options: [.caseInsensitive, .diacriticInsensitive]) != nil
    }

    /// Projects whose title or any request prompt contains `query` (case and accents ignored).
    public func search(_ query: String) throws -> [SearchHit] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return [] }
        var counts: [String: Int] = [:]
        for r in try db.query("SELECT project_id, prompt FROM requests") where Self.contains(r.text("prompt")!, q) {
            counts[r.text("project_id")!, default: 0] += 1
        }
        var hits: [SearchHit] = []
        for s in try projectSummaries() {
            let titleHit = Self.contains(s.project.title, q)
            let n = counts[s.id] ?? 0
            if titleHit || n > 0 { hits.append(SearchHit(project: s.project, titleMatches: titleHit, promptMatches: n)) }
        }
        return hits
    }

    // MARK: Library numbers

    public func counts() throws -> (projects: Int, requests: Int, takes: Int) {
        (Int(try db.scalarInt("SELECT COUNT(*) FROM projects")), Int(try db.scalarInt("SELECT COUNT(*) FROM requests")),
         Int(try db.scalarInt("SELECT COUNT(*) FROM takes")))
    }

    // MARK: Queue persistence

    public func metaValue(_ key: String) throws -> String? {
        try db.query("SELECT value FROM meta WHERE key=?", [.text(key)]).first?.text("value")
    }

    public func setMeta(_ key: String, _ value: String?) throws {
        if let value {
            try db.run("INSERT INTO meta(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       [.text(key), .text(value)])
        } else {
            try db.run("DELETE FROM meta WHERE key=?", [.text(key)])
        }
    }

    /// Queued or running requests in queue order (running ones first only by their sequence number).
    public func queuedRequestIDs() throws -> [String] {
        try db.query("SELECT id FROM requests WHERE queue_seq IS NOT NULL ORDER BY queue_seq").map { $0.text("id")! }
    }

    public func nextQueueSeq() throws -> Int {
        Int(try db.scalarInt("SELECT COALESCE(MAX(queue_seq), 0) + 1 FROM requests"))
    }

    public func queueSeq(requestID: String) throws -> Int? {
        try db.query("SELECT queue_seq FROM requests WHERE id=?", [.text(requestID)]).first?.int("queue_seq").map(Int.init)
    }

    public func swapQueueSeq(_ a: String, _ b: String) throws {
        guard let sa = try queueSeq(requestID: a), let sb = try queueSeq(requestID: b) else { return }
        try db.transaction {
            try db.run("UPDATE requests SET queue_seq=? WHERE id=?", [.int(Int64(sb)), .text(a)])
            try db.run("UPDATE requests SET queue_seq=? WHERE id=?", [.int(Int64(sa)), .text(b)])
        }
    }

    /// At launch: a take left `running` can never finish. It becomes `failed`; the rest of its request is cancelled.
    /// Returns the number of takes marked failed.
    @discardableResult
    public func recoverInterrupted(reason: String = "interrupted when the app quit") throws -> Int {
        try db.transaction {
            let running = try db.run("UPDATE takes SET status='failed', error=? WHERE status='running'", [.text(reason)])
            let interrupted = try db.query("SELECT id FROM requests WHERE status='running'").map { $0.text("id")! }
            for id in interrupted {
                try db.run("UPDATE takes SET status='cancelled', error=? WHERE request_id=? AND status='queued'",
                           [.text("not started: " + reason), .text(id)])
                try db.run("UPDATE requests SET status='failed', error=?, queue_seq=NULL WHERE id=?",
                           [.text(reason), .text(id)])
            }
            return running
        }
    }

    /// The request status its takes imply once none is active.
    public static func settledStatus(of takes: [Take]) -> JobStatus {
        if takes.contains(where: { $0.status.isActive }) { return .running }
        if takes.allSatisfy({ $0.status == .done }) { return .done }
        if takes.contains(where: { $0.status == .failed }) { return .failed }
        if takes.contains(where: { $0.status == .cancelled }) && !takes.contains(where: { $0.status == .done }) { return .cancelled }
        return .done  // some done, the others cancelled: what was made stays
    }

    // MARK: Cross-package helpers

    /// Total bytes of `audio/` (the library size the status bar shows).
    public func audioBytes() -> Int64 {
        let fm = FileManager.default
        let files = (try? fm.contentsOfDirectory(at: paths.audioDir, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        return files.reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
    }
}

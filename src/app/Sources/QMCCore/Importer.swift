import AVFoundation
import Foundation

/// One QMC 0.3 track, as read from `tracks/<id>/track.json`.
public struct LegacyTrack: Sendable {
    public var id: String
    public var folder: URL
    public var projectID: String?
    public var engine: String
    public var model: String?
    public var status: String
    public var createdAt: Double
    public var audio: String?
    public var favourite: Bool
    public var error: String?
    public var request: JSONObject
    public var meta: JSONObject
}

/// The result of mapping a 0.3 engine/model to the new catalogue.
public struct LegacyMapping: Equatable, Sendable {
    public var family: Family
    public var variant: String?
    public var legacyModel: String?
    public var modelDefaulted: Bool
    /// The resolved model id (the 0.3 default for an untagged track): part of the grouping key.
    public var model: String
}

public struct ImportScan: Equatable, Sendable {
    public var projects: Int
    public var tracks: Int
    public var requests: Int
    public var bytes: Int64
}

public struct ImportReport: Equatable, Sendable {
    public var projects = 0
    public var requests = 0
    public var takes = 0
    /// Tracks already in the library (a repeat run) or not importable.
    public var skippedExisting = 0
    public var audioCopied = 0
    public var bytesCopied: Int64 = 0
    public var peaksImported = 0
    public var peaksComputed = 0
    public var missingAudio: [String] = []
    public var unmapped: [String] = []

    public func record(source: URL, date: Date = Date()) -> Settings.ImportRecord {
        Settings.ImportRecord(source: source.path, date: date.timeIntervalSince1970,
                              projects: projects, requests: requests, takes: takes)
    }
}

/// Imports a QMC 0.3 library (`tracks/projects.json`, `tracks/<id>/{track.json, audio, peaks.json}`) into the Store.
/// The source is only ever read. Idempotent: a take already present (same id) is skipped.
public enum LegacyImporter {
    public static let orphanProject = "Earlier tracks"

    /// 0.3 defaults for a track without a model tag (`DEFAULT_MODEL` / first `model` param default of each engine).
    static let defaultModel: [String: String] = [
        "acestep-1.5": "sft", "stable-audio-3": "medium", "heartmula-3b": "3B", "minimax-music-3": "music-3",
    ]

    // MARK: Mapping

    public static func map(engine: String, model: String?) -> LegacyMapping? {
        guard let def = defaultModel[engine] else { return nil }
        let resolved = model ?? def
        let defaulted = model == nil
        let label = "\(engine)|\(resolved)"
        switch (engine, resolved) {
        case ("acestep-1.5", "turbo"), ("acestep-1.5", "sft"):
            return LegacyMapping(family: .acestep, variant: resolved, legacyModel: nil, modelDefaulted: defaulted, model: resolved)
        case ("acestep-1.5", _):
            return LegacyMapping(family: .acestep, variant: nil, legacyModel: label, modelDefaulted: defaulted, model: resolved)
        case ("stable-audio-3", "medium"):
            return LegacyMapping(family: .stableaudio3, variant: "medium", legacyModel: nil, modelDefaulted: defaulted, model: resolved)
        case ("stable-audio-3", _):
            return LegacyMapping(family: .stableaudio3, variant: nil, legacyModel: label, modelDefaulted: defaulted, model: resolved)
        case ("heartmula-3b", _):
            return LegacyMapping(family: .heartmula, variant: nil, legacyModel: label, modelDefaulted: defaulted, model: resolved)
        case ("minimax-music-3", _):
            return LegacyMapping(family: .minimax3, variant: "music-3", legacyModel: nil, modelDefaulted: defaulted, model: resolved)
        default:
            return nil
        }
    }

    /// 0.3 param keys → the protocol's names. Unknown keys are kept as they are; `model` and `format` are not params.
    static func mapParams(_ params: JSONObject, family: Family? = nil) -> JSONObject {
        let rename = ["thinking": "planner", "lm_temperature": "plannerTemperature", "cfg_scale": "guidance",
                      "apg_scale": "apgScale", "topk": "topK", "lm_top_k": "topK", "lm_cfg": "lmCfg",
                      "dit_cfg": "ditCfg"]
        var out: JSONObject = [:]
        // HeartMuLa's engine calls the guidance `cfgScale` (the other families take `guidance`).
        for (k, v) in params where k != "model" && k != "format" { out[(family == .heartmula && k == "cfg_scale") ? "cfgScale" : (rename[k] ?? k)] = v }
        return out
    }

    // MARK: Reading

    private static func tracksDir(_ source: URL) -> URL {
        let t = source.appendingPathComponent("tracks", isDirectory: true)
        return FileManager.default.fileExists(atPath: t.path) ? t : source
    }

    static func readProjects(_ source: URL) -> [Project] {
        let url = tracksDir(source).appendingPathComponent("projects.json")
        guard let d = try? Data(contentsOf: url),
              let arr = (try? JSONSerialization.jsonObject(with: d)) as? [[String: Any]] else { return [] }
        return arr.compactMap { p in
            guard let id = p["id"] as? String, let title = p["title"] as? String else { return nil }
            return Project(id: id, title: title, createdAt: (p["created_at"] as? Double) ?? 0)
        }
    }

    static func readTracks(_ source: URL) throws -> [LegacyTrack] {
        let dir = tracksDir(source)
        let names = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        var out: [LegacyTrack] = []
        for name in names.sorted() {
            let folder = dir.appendingPathComponent(name, isDirectory: true)
            guard let d = try? Data(contentsOf: folder.appendingPathComponent("track.json")),
                  let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any],
                  let id = o["id"] as? String, let engine = o["engine"] as? String else { continue }
            let req = (o["request"] as? [String: Any]) ?? [:]
            let request = req.mapValues(JSONValue.from(any:))
            var model: String?
            if case .object(let p)? = request["params"], let m = p["model"]?.stringValue { model = m }
            out.append(LegacyTrack(
                id: id, folder: folder, projectID: o["project_id"] as? String, engine: engine, model: model,
                status: (o["status"] as? String) ?? "failed", createdAt: (o["created_at"] as? Double) ?? 0,
                audio: o["audio"] as? String, favourite: (o["favorite"] as? Bool) ?? false,
                error: o["error"] as? String, request: request,
                meta: ((o["meta"] as? [String: Any]) ?? [:]).mapValues(JSONValue.from(any:))))
        }
        return out
    }

    // MARK: Grouping

    /// Two tracks belong to one request when they share this key: project, engine, resolved model and every request
    /// field except `seed`.
    public static func groupKey(_ t: LegacyTrack) -> String {
        var req = t.request
        req["seed"] = nil
        var params: JSONObject = [:]
        if case .object(let p)? = req["params"] { params = p }
        params["model"] = nil
        req["params"] = .object(params)
        let model = map(engine: t.engine, model: t.model)?.model ?? t.model ?? ""
        let key: JSONValue = .object(["project": .string(t.projectID ?? ""), "engine": .string(t.engine),
                                      "model": .string(model), "request": .object(req)])
        return key.canonical()
    }

    /// Consecutive tracks (creation order) of one project with equal keys.
    static func groups(_ tracks: [LegacyTrack]) -> [[LegacyTrack]] {
        var byProject: [String: [LegacyTrack]] = [:]
        for t in tracks { byProject[t.projectID ?? "", default: []].append(t) }
        var out: [[LegacyTrack]] = []
        for pid in byProject.keys.sorted() {
            let sorted = byProject[pid]!.sorted { ($0.createdAt, $0.id) < ($1.createdAt, $1.id) }
            var current: [LegacyTrack] = []
            var currentKey = ""
            for t in sorted {
                let k = groupKey(t)
                if !current.isEmpty && k == currentKey { current.append(t) }
                else {
                    if !current.isEmpty { out.append(current) }
                    current = [t]; currentKey = k
                }
            }
            if !current.isEmpty { out.append(current) }
        }
        return out.sorted { ($0[0].createdAt, $0[0].id) < ($1[0].createdAt, $1[0].id) }
    }

    /// Counts for the import sheet: nothing is written anywhere.
    public static func scan(source: URL) throws -> ImportScan {
        let tracks = try readTracks(source)
        var bytes: Int64 = 0
        for t in tracks {
            if let a = t.audio,
               let s = try? FileManager.default.attributesOfItem(atPath: t.folder.appendingPathComponent(a).path)[.size] as? Int64 {
                bytes += s
            }
        }
        var pids = Set(readProjects(source).map(\.id))
        if tracks.contains(where: { $0.projectID == nil || !pids.contains($0.projectID!) }) { pids.insert("") }
        return ImportScan(projects: pids.count, tracks: tracks.count, requests: groups(tracks).count, bytes: bytes)
    }

    // MARK: Import

    public static func run(source: URL, into store: Store, progress: ((Int, Int) -> Void)? = nil) throws -> ImportReport {
        let fm = FileManager.default
        let tracks = try readTracks(source)
        var report = ImportReport()
        var projects = readProjects(source)
        let known = Set(projects.map(\.id))
        let orphans = tracks.filter { $0.projectID == nil || !known.contains($0.projectID!) }
        let orphanID = "legacy-earlier-tracks"
        if !orphans.isEmpty {
            projects.append(Project(id: orphanID, title: orphanProject, createdAt: orphans.map(\.createdAt).min() ?? 0))
        }
        let allGroups = groups(tracks.map { t in
            var t = t
            if t.projectID == nil || !known.contains(t.projectID!) { t.projectID = orphanID }
            return t
        })
        var done = 0
        try store.db.transaction {
            for p in projects where try store.project(id: p.id) == nil {
                try store.createProject(title: p.title, id: p.id, createdAt: p.createdAt)
                report.projects += 1
            }
            for group in allGroups {
                done += group.count
                progress?(done, tracks.count)
                var fresh: [LegacyTrack] = []
                for t in group {
                    if try store.take(id: t.id) != nil { report.skippedExisting += 1 } else { fresh.append(t) }
                }
                guard let first = group.first else { continue }
                guard let m = map(engine: first.engine, model: first.model) else {
                    report.unmapped.append(contentsOf: fresh.map(\.id))
                    continue
                }
                if fresh.isEmpty { continue }
                let requestID = "req-" + first.id
                let existing = try store.request(id: requestID)
                let startIndex = try store.takes(requestID: requestID).count

                var takes: [Take] = []
                var audioExt = "wav"
                for (i, t) in fresh.enumerated() {
                    takes.append(try importTake(t, index: startIndex + i, requestID: requestID, store: store,
                                                fm: fm, report: &report, ext: &audioExt))
                }
                if existing == nil {
                    let r = first.request
                    var params: JSONObject = [:]
                    if case .object(let p)? = r["params"] { params = mapParams(p, family: m.family) }
                    let allTakes = takes
                    let status = Store.settledStatus(of: allTakes)
                    let request = ComposeRequest(
                        id: requestID, projectID: first.projectID!, family: m.family, variant: m.variant,
                        prompt: r["prompt"]?.stringValue ?? "", lyrics: r["lyrics"]?.stringValue ?? "",
                        instrumental: r["instrumental"]?.boolValue ?? false, bpm: r["bpm"]?.intValue,
                        key: r["key"]?.stringValue ?? "", timeSignature: Int(r["time_signature"]?.stringValue ?? ""),
                        duration: r["duration"]?.doubleValue, language: r["language"]?.stringValue ?? "",
                        params: params, format: AudioFormat(rawValue: audioExt) ?? .wav, createdAt: first.createdAt,
                        status: status, error: allTakes.compactMap(\.error).first,
                        legacyModel: m.legacyModel, modelDefaulted: m.modelDefaulted)
                    try store.insert(request: request, takes: allTakes)
                    report.requests += 1
                } else {
                    for t in takes { try store.insertImported(take: t) }
                    let all = try store.takes(requestID: requestID)
                    try store.setRequestStatus(id: requestID, Store.settledStatus(of: all))
                }
                report.takes += takes.count
            }
        }
        return report
    }

    private static func importTake(_ t: LegacyTrack, index: Int, requestID: String, store: Store, fm: FileManager,
                                   report: inout ImportReport, ext: inout String) throws -> Take {
        var status: JobStatus = JobStatus(rawValue: t.status) ?? .failed
        var error = t.error
        if status.isActive { status = .failed; error = "interrupted in QMC 0.3" }
        var audioFile: String?
        var duration: Double? = t.meta["duration"]?.doubleValue
        var sampleRate: Int?

        if let a = t.audio {
            let src = t.folder.appendingPathComponent(a)
            if fm.fileExists(atPath: src.path) {
                let e = src.pathExtension.lowercased().isEmpty ? "wav" : src.pathExtension.lowercased()
                ext = e
                let name = "\(t.id).\(e)"
                let dst = store.paths.audioURL(fileName: name)
                let size = (try fm.attributesOfItem(atPath: src.path)[.size] as? Int64) ?? 0
                let existingSize = (try? fm.attributesOfItem(atPath: dst.path)[.size] as? Int64) ?? nil
                if existingSize != size {
                    try? fm.removeItem(at: dst)
                    try fm.copyItem(at: src, to: dst)  // reads the source, never writes it
                    report.audioCopied += 1
                    report.bytesCopied += size
                }
                audioFile = name
                if let f = try? AVAudioFile(forReading: dst) {
                    sampleRate = Int(f.processingFormat.sampleRate)
                    if duration == nil { duration = Double(f.length) / f.processingFormat.sampleRate }
                }
                let peaksDst = store.paths.peaksURL(takeID: t.id)
                let peaksSrc = t.folder.appendingPathComponent("peaks.json")
                if let p = Peaks.read(from: peaksSrc) {
                    try Peaks.write(p, to: peaksDst)
                    report.peaksImported += 1
                } else if let p = try? Peaks.compute(url: dst) {
                    try Peaks.write(p, to: peaksDst)
                    report.peaksComputed += 1
                }
            } else {
                report.missingAudio.append(t.id)
                if status == .done { status = .failed; error = "the audio file is missing from the 0.3 library" }
            }
        }

        var meta: JSONObject = [:]
        let renames = ["keyscale": "key", "timesignature": "timeSignature"]
        for (k, v) in t.meta { meta[renames[k] ?? k] = v }
        return Take(id: t.id, requestID: requestID, index: index,
                    seed: UInt64(truncatingIfNeeded: t.request["seed"]?.intValue ?? 0), status: status,
                    audioFile: audioFile, duration: duration, sampleRate: sampleRate, meta: meta,
                    favourite: t.favourite, error: status == .done ? nil : error, timings: [:], createdAt: t.createdAt)
    }
}

extension Store {
    /// Importer helper: inserts one take into an existing request.
    func insertImported(take t: Take) throws {
        let r = try request(id: t.requestID)
        guard r != nil else { throw StoreError.notFound("request \(t.requestID)") }
        try insert(takeOnly: t)
    }
}

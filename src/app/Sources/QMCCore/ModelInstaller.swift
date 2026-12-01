import CryptoKit
import Foundation

public enum InstallError: Error, LocalizedError, Equatable {
    case notEnoughDisk(needed: Int64, free: Int64, volume: String)
    case http(status: Int, file: String)
    case network(String)
    case sizeMismatch(file: String, expected: Int64, got: Int64)
    case checksumMismatch(file: String)
    case convertFailed(String)
    case engineBusy
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .notEnoughDisk(let needed, let free, let volume):
            func gb(_ n: Int64) -> String { String(format: "%.1f GB", Double(n) / 1e9) }
            return "Not enough space on \(volume): \(gb(needed)) needed, \(gb(free)) free."
        case .http(let status, let file):
            switch status {
            case 401: return "Hugging Face did not accept the access token (401) for \(file). Check it in Settings, under Hugging Face."
            case 403: return "Hugging Face refused access to \(file) (403). Accept the licence on the model page with your account, then try again."
            default: return "Hugging Face answered \(status) for \(file)."
            }
        case .network(let m): return "The download failed: \(m)"
        case .sizeMismatch(let file, let e, let g): return "\(file) has \(g) bytes, \(e) expected. It was discarded."
        case .checksumMismatch(let file): return "\(file) does not match its published checksum. It was discarded."
        case .convertFailed(let m): return "Converting the weights failed: \(m)"
        case .engineBusy: return "The engine is busy with a song. Try again when it has finished."
        case .cancelled: return "The installation was cancelled."
        }
    }
}

/// What the installer needs from the engine: `EngineHost` in the app, a double in tests.
public protocol ModelConverter: Sendable {
    func convert(_ cmd: ConvertCommand, onEvent: @escaping @Sendable (EngineEvent) -> Void) async -> GenerateOutcome
    func cancel(id: String)
}

extension EngineHost: ModelConverter {}

public struct InstallProgress: Equatable, Sendable {
    public enum Phase: String, Sendable { case preparing, downloading, converting, finishing, done }
    public var phase: Phase = .preparing
    /// Bytes of the files to fetch that are on disk now (resumed bytes included), and the total to fetch.
    public var downloadedBytes: Int64 = 0
    public var downloadTotal: Int64 = 0
    public var currentFile = ""
    /// `convert_progress` of the running conversion, summed over its parts.
    public var component = ""
    public var tensor = 0
    public var tensors = 0
    public var convertedBytes: Int64 = 0
    /// Originals deleted at the end.
    public var freedBytes: Int64 = 0
    public init() {}
}

/// What one installation will do, computed before anything is written.
public struct InstallPlan: Equatable, Sendable {
    public var variant: String
    public var bits: Int
    public var needShared: Bool
    public var needDit: Bool
    public var repos: [SourceRepo]
    /// Files that must come over the network (not local, not already complete in the staging folder).
    public var fetch: [(repo: SourceRepo, file: SourceFile)]
    public var localFiles: Int
    /// Bytes of the files the local source holds (used in place, never downloaded).
    public var localBytes: Int64
    public var fetchBytes: Int64
    public var convertedBytes: Int64
    /// Files of `repo` this installation uses: Stable Audio 3's DiT part reads only the top-level files, its shared part also the
    /// T5Gemma folder; every other repository is used whole.
    public func files(of repo: SourceRepo) -> [SourceFile] { repo.role == "snapshot" && !needShared ? repo.topLevelFiles : repo.files }
    public var neededBytes: Int64 { fetchBytes + convertedBytes }

    public static func == (a: InstallPlan, b: InstallPlan) -> Bool {
        a.variant == b.variant && a.bits == b.bits && a.needShared == b.needShared && a.needDit == b.needDit
            && a.fetchBytes == b.fetchBytes && a.convertedBytes == b.convertedBytes && a.localFiles == b.localFiles && a.localBytes == b.localBytes
    }
}

/// Downloads the official weights at their pinned revisions (or reads them from a local Hugging Face cache), converts them
/// through the engine into `<models>/acestep/{shared,turbo,sft}-<bits>bit/`, and deletes the originals it downloaded.
/// Cancelling (or a failed conversion) removes every converted directory this installation wrote and the staging folder.
public final class ModelInstaller: @unchecked Sendable {
    public struct Config: Sendable {
        public var models: URL
        /// `https://huggingface.co` (tests: a stub). Files are `<base>/<repo>/resolve/<revision>/<path>`.
        public var baseURL: URL
        /// A Hugging Face hub cache directory (or its parent holding `hub/`): read only, never deleted from.
        public var localHFCache: URL?
        public var sources: ModelSourceSet
        public var sessionConfiguration: @Sendable () -> URLSessionConfiguration
        /// The Hugging Face token, read at every request (never stored by the installer, never logged). Sent only to
        /// `huggingface.co` hosts and dropped on a redirect to any other host.
        public var token: @Sendable () -> String? = { nil }
        public var freeBytes: @Sendable (URL) -> Int64
        public var volumeName: @Sendable (URL) -> String
        public init(models: URL, baseURL: URL = URL(string: "https://huggingface.co")!, localHFCache: URL? = nil,
                    sources: ModelSourceSet = .pinned,
                    sessionConfiguration: @escaping @Sendable () -> URLSessionConfiguration = { .ephemeral },
                    freeBytes: @escaping @Sendable (URL) -> Int64 = { Disk.freeBytes(at: $0) },
                    volumeName: @escaping @Sendable (URL) -> String = { Disk.volumeName(of: $0) }) {
            self.models = models; self.baseURL = baseURL; self.localHFCache = localHFCache
            self.sources = sources
            self.sessionConfiguration = sessionConfiguration; self.freeBytes = freeBytes; self.volumeName = volumeName
        }
    }

    public let config: Config
    private let converter: ModelConverter
    private let lock = NSLock()
    private var cancelled = false
    private var currentDownload: URLSessionTask?
    private var currentConvertID: String?
    private var _bytesDownloaded: Int64 = 0
    private var _bytesFromLocal: Int64 = 0

    /// Bytes received over the network by this installer (a resumed file counts only what came over the wire).
    public var bytesDownloaded: Int64 { lock.withLock { _bytesDownloaded } }
    /// Bytes of files used in place from the local source.
    public var bytesFromLocal: Int64 { lock.withLock { _bytesFromLocal } }

    public init(config: Config, converter: ModelConverter) { self.config = config; self.converter = converter }

    // MARK: Plan

    private var staging: URL { ModelLayout.stagingDir(config.models) }
    /// `<staging>/<hub dir>` for the ACE-Step repositories; `<staging>/<hub dir>/snapshots/<revision>` for Stable Audio 3, so the
    /// engine's `convert` (which reads the commit from the snapshot folder name) records the real revision.
    private func stageRoot(_ repo: SourceRepo) -> URL {
        let base = staging.appendingPathComponent(repo.hubDirectoryName, isDirectory: true)
        return repo.usesSnapshotLayout ? base.appendingPathComponent("snapshots/\(repo.revision)", isDirectory: true) : base
    }
    private func stagePath(_ repo: SourceRepo, _ file: SourceFile) -> URL {
        stageRoot(repo).appendingPathComponent(file.path)
    }

    /// The hub-cache copy of a file, when the local source holds the pinned revision's file at the right size.
    func localCopy(_ repo: SourceRepo, _ file: SourceFile) -> URL? {
        guard let root = config.localHFCache else { return nil }
        let fm = FileManager.default
        for base in [root, root.appendingPathComponent("hub", isDirectory: true)] {
            let u = base.appendingPathComponent(repo.hubDirectoryName, isDirectory: true)
                .appendingPathComponent("snapshots/\(repo.revision)/\(file.path)")
            guard Self.size(of: u) == file.bytes else { continue }
            // A hub-cache blob is named after its sha256 (LFS files): a cheap integrity check without reading 50 GB.
            if let sha = file.sha256, u.resolvingSymlinksInPath().lastPathComponent != sha { continue }
            return u
        }
        return nil
    }

    public func plan(variant: String, bits requestedBits: Int, models: InstalledModels? = nil) -> InstallPlan {
        let have = models ?? InstalledModels.scan(models: config.models)
        let family = ModelLayout.family(ofVariant: variant)
        // MiniMax is published at one precision: whatever the caller says, the plan is for those files.
        let bits = family == .minimax3 ? ModelLayout.miniMaxBits : requestedBits
        let needShared = !have.shared(family).contains(bits)
        let needDit = !(have.dits[variant]?.contains(bits) ?? false)
        var repos: [SourceRepo] = []
        if family == .heartmula {
            // The song model part reads the LM repository and the tokenizer repository; the codec part reads the codec repository.
            if needDit { repos += [config.sources.heartLM, config.sources.heartGen] }
            if needShared { repos.append(config.sources.heartCodec) }
        } else if family == .stableaudio3 {
            if needShared || needDit { repos.append(config.sources.sa3) }
        } else if family == .minimax3 {
            if needDit { repos.append(config.sources.miniMax) }
        } else {
            if needShared || needDit { repos.append(config.sources.dit(variant)) }
            if needShared { repos += [config.sources.root, config.sources.planner] }
        }
        var fetch: [(repo: SourceRepo, file: SourceFile)] = []
        var local = 0
        var localBytes: Int64 = 0
        var bytes: Int64 = 0
        var files: [SourceFile] = []
        for r in repos {
            files = r.role == "snapshot" && !needShared ? r.topLevelFiles : r.files
            for f in files {
                if localCopy(r, f) != nil { local += 1; localBytes += f.bytes; continue }
                let dest = stagePath(r, f)
                let have = Self.size(of: dest)
                if have == f.bytes { continue }
                let partial = Self.size(of: URL(fileURLWithPath: dest.path + ".incomplete")) ?? 0
                fetch.append((r, f))
                bytes += f.bytes - min(partial, f.bytes)
            }
        }
        let converted = Self.convertedBytes(variant: variant, bits: bits, shared: needShared, dit: needDit)
        return InstallPlan(variant: variant, bits: bits, needShared: needShared, needDit: needDit, repos: repos, fetch: fetch,
                           localFiles: local, localBytes: localBytes, fetchBytes: bytes, convertedBytes: converted)
    }

    static func convertedBytes(variant: String, bits: Int, shared: Bool, dit: Bool) -> Int64 {
        let f = ModelFootprints.footprint(variant: variant, bits: bits) ?? ModelFootprints.footprint(variant: variant, bits: 8)
        guard let f else { return 0 }
        let scale = ModelFootprints.footprint(variant: variant, bits: bits) == nil ? Double(bits) / 8 : 1
        return Int64(Double((dit ? f.ditBytes : 0) + (shared ? f.sharedBytes : 0)) * scale)
    }

    /// Size in bytes, following symbolic links (hub-cache snapshots and the staged links into them are links).
    static func size(of url: URL) -> Int64? {
        var st = stat()
        return stat(url.path, &st) == 0 ? Int64(st.st_size) : nil
    }

    // MARK: Install

    public func cancel() {
        lock.lock(); cancelled = true; let t = currentDownload; let c = currentConvertID; lock.unlock()
        t?.cancel()
        if let c { converter.cancel(id: c) }
    }

    private var isCancelled: Bool { lock.withLock { cancelled } }
    fileprivate func resetCancel() { lock.withLock { cancelled = false } }
    fileprivate func downloadForRewriter(_ plan: InstallPlan, _ p: inout InstallProgress, _ progress: @escaping @Sendable (InstallProgress) -> Void) async throws {
        try await download(plan, &p, progress)
    }

    /// The rewriter's files (downloaded, or the local cache's) go to `<out>.partial/`, the manifest is written, and the directory is renamed to `out`.
    /// A local-cache file is cloned (APFS, same volume: no extra space) or copied; the cache itself is never touched.
    fileprivate func placeRewriter(into out: URL, base: InstallProgress, progress: @escaping @Sendable (InstallProgress) -> Void) throws {
        let fm = FileManager.default
        let repo = config.sources.rewriter
        let partial = URL(fileURLWithPath: out.path + ".partial")
        try? fm.removeItem(at: out); try? fm.removeItem(at: partial)
        do {
            try fm.createDirectory(at: partial, withIntermediateDirectories: true)
            var written: Int64 = 0
            for (i, f) in repo.files.enumerated() {
                if isCancelled { throw InstallError.cancelled }
                let src = stagePathForRewriter(f)
                let dst = partial.appendingPathComponent(f.path)
                var isLink = false
                if let v = try? src.resourceValues(forKeys: [.isSymbolicLinkKey]) { isLink = v.isSymbolicLink == true }
                if isLink { try copyFile(from: src.resolvingSymlinksInPath(), to: dst) } else { try fm.moveItem(at: src, to: dst) }
                let size = Self.size(of: dst) ?? 0
                if size != f.bytes { throw InstallError.sizeMismatch(file: f.path, expected: f.bytes, got: size) }
                written += f.bytes
                var q = base
                q.component = f.path; q.tensor = i + 1; q.tensors = repo.files.count; q.convertedBytes = written
                progress(q)
            }
            let manifest: [String: Any] = [
                "format": 1, "family": ModelLayout.rewriterFamily, "part": "model", "bits": ModelLayout.rewriterBits,
                "files": repo.files.map { ["name": $0.path, "bytes": $0.bytes] as [String: Any] },
                "sourceRevision": [repo.id: repo.revision], "createdBy": "QMC installer (the Enhance rewriter as published, not converted)",
            ]
            try fm.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys]).write(to: partial.appendingPathComponent(ModelLayout.manifestName))
            try fm.moveItem(at: partial, to: out)
        } catch let e as InstallError {
            try? fm.removeItem(at: partial)
            throw e
        } catch {
            try? fm.removeItem(at: partial)
            throw InstallError.convertFailed(error.localizedDescription)
        }
        if ConvertedManifest.read(dir: out, part: "model", variant: nil, bits: ModelLayout.rewriterBits, familyName: ModelLayout.rewriterFamily) == nil {
            throw InstallError.convertFailed("\(out.lastPathComponent) has no valid qmc-model.json")
        }
    }

    /// Installs one ACE-Step variant at `bits`. Throws `InstallError`; on `cancelled` and on a conversion failure everything
    /// this installation wrote is removed (a network failure keeps the partial downloads, they resume next time).
    @discardableResult
    public func install(variant: String, bits requestedBits: Int, progress: @escaping @Sendable (InstallProgress) -> Void) async throws -> InstallPlan {
        lock.withLock { cancelled = false }
        let bits = ModelLayout.family(ofVariant: variant) == .minimax3 ? ModelLayout.miniMaxBits : requestedBits
        let fm = FileManager.default
        let plan = plan(variant: variant, bits: bits)
        var p = InstallProgress()
        progress(p)
        guard plan.needShared || plan.needDit else { p.phase = .done; progress(p); return plan }

        // Disk check before anything is written.
        let free = config.freeBytes(config.models)
        if plan.neededBytes > free {
            throw InstallError.notEnoughDisk(needed: plan.neededBytes, free: free, volume: config.volumeName(config.models))
        }

        var createdOutputs: [URL] = []
        func cleanAll() {
            for u in createdOutputs { try? fm.removeItem(at: u); try? fm.removeItem(atPath: u.path + ".partial") }
            try? fm.removeItem(at: staging)
        }
        do {
            try fm.createDirectory(at: staging, withIntermediateDirectories: true)
            try await download(plan, &p, progress)

            // MiniMax Music 3 (interim runtime): nothing to convert, the files are placed as published.
            if ModelLayout.family(ofVariant: variant) == .minimax3 {
                p.phase = .converting
                p.currentFile = ""
                progress(p)
                let out = ModelLayout.ditDir(config.models, variant: variant, bits: bits)
                createdOutputs.append(out)
                try placeMiniMax(into: out, base: p, progress: progress)
                p.phase = .finishing
                progress(p)
                p.freedBytes = Self.downloadedBytes(in: staging)
                try? fm.removeItem(at: staging)
                p.phase = .done
                progress(p)
                return plan
            }

            // Convert: shared once per precision, then the variant's DiT.
            p.phase = .converting
            p.currentFile = ""
            progress(p)
            let revision = revisions(variant: variant)
            var converted: Int64 = 0
            var jobs: [(String, URL)] = []
            let family = ModelLayout.family(ofVariant: variant)
            let sharedPart = ModelLayout.sharedPart(family), ditPart = ModelLayout.ditPart(family)
            if plan.needShared { jobs.append((sharedPart, ModelLayout.sharedDir(config.models, bits: bits, family: family))) }
            if plan.needDit { jobs.append((ditPart, ModelLayout.ditDir(config.models, variant: variant, bits: bits))) }
            try fm.createDirectory(at: ModelLayout.familyDir(config.models, family), withIntermediateDirectories: true)
            for (part, out) in jobs {
                if isCancelled { throw InstallError.cancelled }
                // A leftover without a valid manifest (an interrupted copy) is not an install: the engine refuses to
                // write over an existing directory.
                try? fm.removeItem(at: out); try? fm.removeItem(atPath: out.path + ".partial")
                let id = "install-\(part)-" + UUID().uuidString.prefix(8)
                lock.withLock { currentConvertID = id }
                createdOutputs.append(out)
                let cmd = ConvertCommand(id: id, variant: variant, weights: weights(variant: variant, part: part), bits: bits, out: out.path, part: part,
                                         revision: revision, family: family)
                let before = converted
                let outcome = await converter.convert(cmd) { ev in
                    if case .convertProgress(_, let comp, let t, let ts, let written) = ev {
                        var q = p
                        q.component = comp; q.tensor = t; q.tensors = ts; q.convertedBytes = before + written
                        progress(q)
                    }
                }
                lock.withLock { currentConvertID = nil }
                switch outcome {
                case .converted(_, let bytes, _, _): converted += bytes
                case .cancelled: throw InstallError.cancelled
                case .failed(let code, let message, _):
                    if code == "busy" { throw InstallError.engineBusy }
                    throw InstallError.convertFailed(message.isEmpty ? code : message)
                case .died(let reason, _, _): throw InstallError.convertFailed(reason)
                case .done: throw InstallError.convertFailed("unexpected answer")
                }
                let ok = part == sharedPart
                    ? ConvertedManifest.read(dir: out, part: part, variant: nil, bits: ModelLayout.manifestBits(family, bits: bits), family: family) != nil
                    : ConvertedManifest.read(dir: out, part: part, variant: family == .acestep ? variant : nil, bits: bits, family: family) != nil
                if !ok { throw InstallError.convertFailed("\(out.lastPathComponent) has no valid qmc-model.json") }
            }

            // The converted directories are in place: delete the originals this installation downloaded (symlinks into the
            // local source are removed as links; the files they point to are never touched).
            p.phase = .finishing
            progress(p)
            p.freedBytes = Self.downloadedBytes(in: staging)
            try? fm.removeItem(at: staging)
            p.phase = .done
            progress(p)
            return plan
        } catch let e as InstallError {
            if e == .cancelled || { if case .convertFailed = e { return true }; return false }() { cleanAll() }
            throw e
        } catch {
            throw InstallError.network(error.localizedDescription)
        }
    }

    /// Fetches (or links from the local source) every file of the plan into the staging folder; `p` ends at `.downloading` with the bytes done.
    private func download(_ plan: InstallPlan, _ p: inout InstallProgress, _ progress: @escaping @Sendable (InstallProgress) -> Void) async throws {
        let fm = FileManager.default
        p.phase = .downloading
        p.downloadTotal = plan.fetchBytes
        progress(p)
        var done: Int64 = 0
        var usedLocal: Int64 = 0
        // Staging layout `<staging>/<repo dir>/<file>`: real files for downloads, symlinks into the local source.
        for r in plan.repos {
            for f in plan.files(of: r) {
                if isCancelled { throw InstallError.cancelled }
                let dest = stagePath(r, f)
                if Self.size(of: dest) == f.bytes { continue }
                try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
                if let src = localCopy(r, f) {
                    try? fm.removeItem(at: dest)
                    try fm.createSymbolicLink(at: dest, withDestinationURL: src)
                    usedLocal += f.bytes
                    continue
                }
                p.currentFile = f.path
                let base = done
                let baseP = p
                let got = try await fetch(repo: r, file: f, to: dest) { fileBytes in
                    var q = baseP
                    q.downloadedBytes = base + fileBytes
                    progress(q)
                }
                _ = got
                done += f.bytes
                p.downloadedBytes = done
                progress(p)
            }
        }
        lock.withLock { _bytesFromLocal += usedLocal }
        if isCancelled { throw InstallError.cancelled }
    }

    /// MiniMax Music 3: the five GGUF files (downloaded, or the local cache's) go to `<out>.partial/`, the installer's manifest is written, and
    /// the directory is renamed to `out`. A local-cache file is cloned (APFS, same volume: no extra space) or copied; the cache itself is
    /// never touched. `convertProgress` reuses `tensor`/`tensors` as file i of n.
    private func placeMiniMax(into out: URL, base: InstallProgress, progress: @escaping @Sendable (InstallProgress) -> Void) throws {
        let fm = FileManager.default
        let repo = config.sources.miniMax
        let partial = URL(fileURLWithPath: out.path + ".partial")
        try? fm.removeItem(at: out); try? fm.removeItem(at: partial)
        do {
            try fm.createDirectory(at: partial, withIntermediateDirectories: true)
            var written: Int64 = 0
            for (i, f) in repo.files.enumerated() {
                if isCancelled { throw InstallError.cancelled }
                let src = stagePath(repo, f)
                let dst = partial.appendingPathComponent(f.path)
                var isLink = false
                if let v = try? src.resourceValues(forKeys: [.isSymbolicLinkKey]) { isLink = v.isSymbolicLink == true }
                if isLink { try copyFile(from: src.resolvingSymlinksInPath(), to: dst) } else { try fm.moveItem(at: src, to: dst) }
                let size = Self.size(of: dst) ?? 0
                if size != f.bytes { throw InstallError.sizeMismatch(file: f.path, expected: f.bytes, got: size) }
                written += f.bytes
                var q = base
                q.component = f.path; q.tensor = i + 1; q.tensors = repo.files.count; q.convertedBytes = written
                progress(q)
            }
            let manifest: [String: Any] = [
                "format": 1, "family": ModelLayout.manifestFamily(.minimax3), "part": ModelLayout.ditPart(.minimax3), "bits": ModelLayout.miniMaxBits,
                "files": repo.files.map { ["name": $0.path, "bytes": $0.bytes] as [String: Any] },
                "sourceRevision": [repo.id: repo.revision], "createdBy": "QMC installer (the GGUF files as published, not converted)",
            ]
            try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
                .write(to: partial.appendingPathComponent(ModelLayout.manifestName))
            try fm.moveItem(at: partial, to: out)
        } catch let e as InstallError {
            try? fm.removeItem(at: partial)
            throw e
        } catch {
            try? fm.removeItem(at: partial)
            throw InstallError.convertFailed(error.localizedDescription)
        }
        if ConvertedManifest.read(dir: out, part: ModelLayout.ditPart(.minimax3), variant: nil, bits: ModelLayout.miniMaxBits, family: .minimax3) == nil {
            throw InstallError.convertFailed("\(out.lastPathComponent) has no valid qmc-model.json")
        }
    }

    /// `clonefile` (instant, no extra space) when the volume allows it, else a chunked copy that notices a cancel between chunks.
    private func copyFile(from src: URL, to dst: URL) throws {
        if clonefile(src.path, dst.path, 0) == 0 { return }
        let fm = FileManager.default
        guard fm.createFile(atPath: dst.path, contents: nil) else { throw InstallError.network("cannot create \(dst.path)") }
        let r = try FileHandle(forReadingFrom: src), w = try FileHandle(forWritingTo: dst)
        defer { try? r.close(); try? w.close() }
        while true {
            if isCancelled { throw InstallError.cancelled }
            guard let chunk = try r.read(upToCount: 8 << 20), !chunk.isEmpty else { break }
            try w.write(contentsOf: chunk)
        }
    }

    /// The snapshot directories one `convert` part reads: `dit` needs only the variant's repository; `shared` also needs the
    /// Ace-Step1.5 bundle and the planner.
    func weights(variant: String, part: String) -> [String: String] {
        func dir(_ r: SourceRepo) -> String { stageRoot(r).path }
        if ModelLayout.family(ofVariant: variant) == .heartmula {
            // `convert` reads the three snapshots (the part it makes decides which it opens).
            return ["mula": dir(config.sources.heartLM), "codec": dir(config.sources.heartCodec), "gen": dir(config.sources.heartGen)]
        }
        if ModelLayout.family(ofVariant: variant) == .stableaudio3 { return ["snapshot": dir(config.sources.sa3)] }
        var w = ["dit": dir(config.sources.dit(variant))]
        if part == "shared" { w["root"] = dir(config.sources.root); w["planner"] = dir(config.sources.planner) }
        return w
    }

    func revisions(variant: String) -> [String: String] {
        if ModelLayout.family(ofVariant: variant) == .heartmula {
            return [config.sources.heartLM, config.sources.heartCodec, config.sources.heartGen].reduce(into: [:]) { $0[$1.id] = $1.revision }
        }
        if ModelLayout.family(ofVariant: variant) == .stableaudio3 { return [config.sources.sa3.id: config.sources.sa3.revision] }
        return ["root": config.sources.root.revision, "planner": config.sources.planner.revision, "dit": config.sources.dit(variant).revision]
    }

    /// Bytes of real (non-symlink) files under `dir`.
    static func downloadedBytes(in dir: URL) -> Int64 {
        guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey]) else { return 0 }
        var n: Int64 = 0
        for case let u as URL in e {
            let v = try? u.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
            if v?.isSymbolicLink != true, v?.isRegularFile == true { n += Int64(v?.fileSize ?? 0) }
        }
        return n
    }

    // MARK: Download one file (resumable)

    func url(repo: SourceRepo, file: SourceFile) -> URL {
        var u = config.baseURL
        for c in repo.id.split(separator: "/") { u.appendPathComponent(String(c)) }
        u.appendPathComponent("resolve")
        u.appendPathComponent(repo.revision)
        for c in file.path.split(separator: "/") { u.appendPathComponent(String(c)) }
        return u
    }

    /// Downloads `file` into `dest` through `dest.incomplete` (HTTP Range resume), checks its size and sha256, renames it.
    /// `onBytes` receives the file's size on disk as it grows.
    @discardableResult
    func fetch(repo: SourceRepo, file: SourceFile, to dest: URL, onBytes: @escaping @Sendable (Int64) -> Void) async throws -> Int64 {
        let fm = FileManager.default
        let part = URL(fileURLWithPath: dest.path + ".incomplete")
        var attempts = 0
        while true {
            attempts += 1
            var have = Self.size(of: part) ?? 0
            if have > file.bytes { try? fm.removeItem(at: part); have = 0 }
            if have < file.bytes {
                try await transfer(from: url(repo: repo, file: file), to: part, have: have, name: file.path, expected: file.bytes, onBytes: onBytes)
            }
            let size = Self.size(of: part) ?? 0
            if size != file.bytes {
                try? fm.removeItem(at: part)
                if attempts < 2 && size < file.bytes { continue }
                throw InstallError.sizeMismatch(file: file.path, expected: file.bytes, got: size)
            }
            if let sha = file.sha256, try Self.sha256(of: part) != sha {
                try? fm.removeItem(at: part)
                throw InstallError.checksumMismatch(file: file.path)
            }
            try? fm.removeItem(at: dest)
            try fm.moveItem(at: part, to: dest)
            return size
        }
    }

    /// Downloads one file of a pinned repository (used to prove the HTTP path on its own).
    public func fetchFile(repo: SourceRepo, file: SourceFile, to dest: URL) async throws {
        try await fetch(repo: repo, file: file, to: dest) { _ in }
    }

    private func transfer(from url: URL, to part: URL, have: Int64, name: String, expected: Int64,
                          onBytes: @escaping @Sendable (Int64) -> Void) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: part.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !fm.fileExists(atPath: part.path) { fm.createFile(atPath: part.path, contents: nil) }
        var req = URLRequest(url: url)
        req.timeoutInterval = 60
        // The token goes to Hugging Face's own hosts only; a redirect to another host (the CDN) drops it (`TransferJob`).
        if let auth = HFHosts.authorization(token: config.token(), for: url) { req.setValue(auth, forHTTPHeaderField: "Authorization") }
        if have > 0 { req.setValue("bytes=\(have)-", forHTTPHeaderField: "Range") }
        let job = TransferJob(part: part, resumeAt: have, name: name, onNetworkBytes: { [weak self] n in
            self?.lock.withLock { self?._bytesDownloaded += n }
        }, onBytes: onBytes)
        let session = URLSession(configuration: config.sessionConfiguration(), delegate: job, delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        let task = session.dataTask(with: req)
        lock.withLock { currentDownload = task }
        if isCancelled { task.cancel() }
        defer { lock.withLock { currentDownload = nil } }
        try await job.run(task)
    }

    static func sha256(of url: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        var hasher = SHA256()
        while true {
            let chunk = try h.read(upToCount: 4 << 20) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// One URLSession data task writing to `<file>.incomplete`: appends on 206, restarts on 200, refuses other statuses.
private final class TransferJob: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let part: URL
    let name: String
    let onNetworkBytes: @Sendable (Int64) -> Void
    let onBytes: @Sendable (Int64) -> Void
    private var handle: FileHandle?
    private var position: Int64
    private var failure: Error?
    private var cont: CheckedContinuation<Void, Error>?
    private var lastReport = Date.distantPast
    private let lock = NSLock()

    init(part: URL, resumeAt: Int64, name: String, onNetworkBytes: @escaping @Sendable (Int64) -> Void, onBytes: @escaping @Sendable (Int64) -> Void) {
        self.part = part; self.position = resumeAt; self.name = name
        self.onNetworkBytes = onNetworkBytes; self.onBytes = onBytes
    }

    func run(_ task: URLSessionDataTask) async throws {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            lock.withLock { cont = c }
            task.resume()
        }
    }

    private func finish(_ error: Error?) {
        lock.lock(); let c = cont; cont = nil; lock.unlock()
        try? handle?.close(); handle = nil
        if let c { if let error { c.resume(throwing: error) } else { c.resume() } }
    }

    /// A redirect to a host that may not get the token continues without the `Authorization` header (the signed CDN URL is fetched bare).
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(HFHosts.redirected(request))
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        guard let http = response as? HTTPURLResponse else { failure = InstallError.network("no HTTP response"); completionHandler(.cancel); return }
        do {
            switch http.statusCode {
            case 206:
                // The server must resume exactly where the file ends.
                let range = http.value(forHTTPHeaderField: "Content-Range") ?? ""
                if let start = range.split(separator: " ").last?.split(separator: "-").first.flatMap({ Int64($0) }), start != position {
                    failure = InstallError.network("the server resumed at \(start), not at \(position)"); completionHandler(.cancel); return
                }
                handle = try FileHandle(forWritingTo: part)
                try handle?.seek(toOffset: UInt64(position))
            case 200:
                // No Range support (or a fresh start): the whole file again.
                position = 0
                handle = try FileHandle(forWritingTo: part)
                try handle?.truncate(atOffset: 0)
            case 416:
                try? FileManager.default.removeItem(at: part)
                failure = InstallError.http(status: 416, file: name); completionHandler(.cancel); return
            default:
                failure = InstallError.http(status: http.statusCode, file: name); completionHandler(.cancel); return
            }
            completionHandler(.allow)
        } catch {
            failure = InstallError.network(error.localizedDescription); completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do {
            try handle?.write(contentsOf: data)
            position += Int64(data.count)
            onNetworkBytes(Int64(data.count))
            let now = Date()
            if now.timeIntervalSince(lastReport) > 0.1 { lastReport = now; onBytes(position) }
        } catch {
            failure = InstallError.network(error.localizedDescription)
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let failure { finish(failure); return }
        if let e = error as? URLError, e.code == .cancelled { finish(InstallError.cancelled); return }
        if let error { finish(InstallError.network(error.localizedDescription)); return }
        onBytes(position)
        finish(nil)
    }
}

// MARK: - The Enhance rewriter

/// The Enhance rewriter (Qwen3-4B-Instruct-2507, 4 bits) goes through the same machinery as the music models (pinned revision, resume,
/// local hub cache, size and checksum checks, staging, cancel that deletes what it wrote); it is not converted, so its "convert" step is
/// placing the files as published, like MiniMax's. Settings → Prompt enhancer is where it is installed and removed.
extension ModelInstaller {
    public static let rewriterVariant = "qwen3-4b"

    /// What installing the rewriter would do now, or `nil` when it is installed.
    public func rewriterPlan(models: InstalledModels? = nil) -> InstallPlan? {
        let have = models ?? InstalledModels.scan(models: config.models)
        if have.rewriterBytes != nil { return nil }
        let repo = config.sources.rewriter
        var fetch: [(repo: SourceRepo, file: SourceFile)] = []
        var local = 0
        var localBytes: Int64 = 0
        var bytes: Int64 = 0
        for f in repo.files {
            if localCopy(repo, f) != nil { local += 1; localBytes += f.bytes; continue }
            let dest = stagePathForRewriter(f)
            if Self.size(of: dest) == f.bytes { continue }
            let partial = Self.size(of: URL(fileURLWithPath: dest.path + ".incomplete")) ?? 0
            fetch.append((repo, f))
            bytes += f.bytes - min(partial, f.bytes)
        }
        return InstallPlan(variant: Self.rewriterVariant, bits: ModelLayout.rewriterBits, needShared: false, needDit: true, repos: [repo], fetch: fetch,
                           localFiles: local, localBytes: localBytes, fetchBytes: bytes, convertedBytes: localBytes)
    }

    fileprivate func stagePathForRewriter(_ f: SourceFile) -> URL {
        ModelLayout.stagingDir(config.models).appendingPathComponent(config.sources.rewriter.hubDirectoryName, isDirectory: true).appendingPathComponent(f.path)
    }

    /// Installs the rewriter into `<models>/rewriter/qwen3-4b/`. Throws `InstallError`; on `cancelled` and on a placement failure everything
    /// this installation wrote is removed (a network failure keeps the partial downloads, they resume next time).
    @discardableResult
    public func installRewriter(progress: @escaping @Sendable (InstallProgress) -> Void) async throws -> InstallPlan? {
        resetCancel()
        let fm = FileManager.default
        guard let plan = rewriterPlan() else { var p = InstallProgress(); p.phase = .done; progress(p); return nil }
        var p = InstallProgress()
        progress(p)
        let free = config.freeBytes(config.models)
        if plan.neededBytes > free {
            throw InstallError.notEnoughDisk(needed: plan.neededBytes, free: free, volume: config.volumeName(config.models))
        }
        let staging = ModelLayout.stagingDir(config.models)
        let out = ModelLayout.rewriterDir(config.models)
        do {
            try fm.createDirectory(at: staging, withIntermediateDirectories: true)
            try await downloadForRewriter(plan, &p, progress)
            p.phase = .converting
            p.currentFile = ""
            progress(p)
            try placeRewriter(into: out, base: p, progress: progress)
            p.phase = .finishing
            progress(p)
            p.freedBytes = Self.downloadedBytes(in: staging)
            try? fm.removeItem(at: staging)
            p.phase = .done
            progress(p)
            return plan
        } catch let e as InstallError {
            if e == .cancelled || { if case .convertFailed = e { return true }; return false }() {
                try? fm.removeItem(at: out); try? fm.removeItem(atPath: out.path + ".partial"); try? fm.removeItem(at: staging)
            }
            throw e
        } catch {
            throw InstallError.network(error.localizedDescription)
        }
    }

    /// Removes the rewriter. Returns the bytes freed.
    @discardableResult
    public static func removeRewriter(models: URL) -> Int64 {
        let dir = ModelLayout.rewriterDir(models)
        let n = FileManager.default.fileExists(atPath: dir.path) ? Disk.directorySize(dir) : 0
        try? FileManager.default.removeItem(at: dir)
        // the family folder goes with its last occupant
        let family = dir.deletingLastPathComponent()
        if (try? FileManager.default.contentsOfDirectory(atPath: family.path))?.isEmpty == true { try? FileManager.default.removeItem(at: family) }
        return n
    }
}

import Foundation

// MARK: - ModelFiles

/// The files of one model as the job names them: manifest LOGICAL path -> absolute path of the file that holds it.
///
/// The engine never learns how the store lays its bytes out. A blob may have no extension, and a sidecar next to it is not
/// to be assumed: code asks for `"dit/config.json"` and gets the path the job gave for exactly that logical path
/// (invariant I3). Listing is by logical prefix and suffix (`files(under: "dit/", suffix: ".safetensors")`), sorted by logical
/// path, never by directory.
public struct ModelFiles: Equatable, Sendable {
    public let map: [String: URL]

    public init(_ map: [String: URL]) { self.map = map }

    /// The raw / offline forms: every file below `directory`, keyed `prefix + relative path`. Only the parity tests and the
    /// raw `{root, dit, planner}`-style job forms use it; a store job never does.
    public init(directory: URL, prefix: String = "", recursive: Bool = true) throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: directory.path) else { throw QMCError.weights("weights directory missing: \(directory.path)") }
        var out: [String: URL] = [:]
        func walk(_ dir: URL, _ rel: String) throws {
            for name in try fm.contentsOfDirectory(atPath: dir.path) where !name.hasPrefix(".") {
                let u = dir.appendingPathComponent(name)
                var isDir: ObjCBool = false
                fm.fileExists(atPath: u.path, isDirectory: &isDir)
                if isDir.boolValue { if recursive { try walk(u, rel + name + "/") } } else { out[prefix + rel + name] = u }
            }
        }
        try walk(directory, "")
        map = out
    }

    public var isEmpty: Bool { map.isEmpty }
    public var logicalPaths: [String] { map.keys.sorted() }

    public func has(_ logical: String) -> Bool { map[logical] != nil }

    /// The file for `logical`. A path the job did not give, or one that is not on disk, is a `weights` error naming the LOGICAL path.
    public func url(_ logical: String) throws -> URL {
        guard let u = map[logical] else { throw QMCError.weights("weights file missing from the job: \(logical)") }
        guard FileManager.default.fileExists(atPath: u.path) else { throw QMCError.weights("weights file not on disk: \(logical) -> \(u.path)") }
        return u
    }

    /// `(logical path, file)` of every entry whose logical path starts with `prefix` and ends with `suffix`, sorted by logical path.
    public func files(under prefix: String, suffix: String = "") -> [(logical: String, url: URL)] {
        map.filter { $0.key.hasPrefix(prefix) && $0.key.hasSuffix(suffix) }.sorted { $0.key < $1.key }.map { (logical: $0.key, url: $0.value) }
    }

    /// The files under `prefix` (sorted by logical path); at least one, or a `weights` error naming the prefix.
    public func requiredURLs(under prefix: String, suffix: String = "") throws -> [URL] {
        let l = files(under: prefix, suffix: suffix)
        guard !l.isEmpty else { throw QMCError.weights("weights files missing from the job: nothing under \(prefix)*\(suffix)") }
        return try l.map { try url($0.logical) }
    }

    /// The same files with `prefix` stripped from the keys (only the entries under it).
    public func sub(_ prefix: String) -> ModelFiles {
        var out: [String: URL] = [:]
        for (k, v) in map where k.hasPrefix(prefix) { out[String(k.dropFirst(prefix.count))] = v }
        return ModelFiles(out)
    }

    /// `prefix + key` for every entry.
    public func prefixed(_ prefix: String) -> ModelFiles {
        ModelFiles(Dictionary(uniqueKeysWithValues: map.map { (prefix + $0.key, $0.value) }))
    }

    public func merging(_ other: ModelFiles) -> ModelFiles { ModelFiles(map.merging(other.map) { $1 }) }

    /// Header-checks every safetensors file under `prefix` (raw forms; a store job's files were verified by the store).
    @discardableResult
    public func validateSafetensors(under prefix: String) throws -> [URL] {
        let urls = try requiredURLs(under: prefix, suffix: ".safetensors")
        for u in urls { _ = try SafetensorsHeader.read(u) }
        return urls
    }

    /// A stable text for "is this the same set of files" comparisons (resident pipeline keys).
    public var signature: String { map.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value.path)" }.joined(separator: ",") }
}

// MARK: - The job's `weights`

/// One store model of a job: `{modelId, variant, bits, groupSize, files}` (PROTOCOL.md § weights).
public struct JobModel: Equatable, Sendable {
    public let modelId: String
    public let variant: String
    /// The store manifest's `quantization.bits` (0 = not quantized).
    public let bits: Int
    public let groupSize: Int
    public let files: ModelFiles
}

public struct JobWeights: Equatable, Sendable {
    public let models: [JobModel]

    /// The entry for `modelId`, or a `weights` error naming it.
    public func model(_ modelId: String) throws -> JobModel {
        guard let m = models.first(where: { $0.modelId == modelId }) else {
            throw QMCError.weights("weights.models has no entry for \(modelId) (it has: \(models.map(\.modelId).joined(separator: ", ")))")
        }
        return m
    }
}

/// What `weights` of a job holds: the store form (`{models: [...]}`) or one of the raw parity forms (directories).
public enum WeightsSpec: Equatable, Sendable {
    case models(JobWeights)
    case raw([String: String])

    public static let validBits: Set<Int> = [0, 2, 3, 4, 5, 6, 8]
    public static let validGroupSizes: Set<Int> = [32, 64, 128]

    /// Parses the JSON object. The pre-store `{converted, shared}` form is refused with `invalid` (there is no legacy path).
    public static func parse(_ w: [String: Any]) throws -> WeightsSpec {
        func bad(_ m: String) -> QMCError { .invalid(m) }
        if let raw = w["models"] {
            guard w.count == 1 else { throw bad("weights.models cannot be combined with other weights keys") }
            guard let list = raw as? [[String: Any]], !list.isEmpty else { throw bad("weights.models must be a non-empty array of objects") }
            var models: [JobModel] = []
            for (i, e) in list.enumerated() {
                let at = "weights.models[\(i)]"
                guard let id = e["modelId"] as? String, !id.isEmpty else { throw bad("\(at).modelId must be a non-empty string") }
                guard !models.contains(where: { $0.modelId == id }) else { throw bad("\(at): modelId \(id) is listed twice") }
                guard let variant = e["variant"] as? String, !variant.isEmpty else { throw bad("\(at).variant must be a non-empty string") }
                func int(_ k: String) throws -> Int {
                    guard let n = e[k] as? NSNumber, !isJSONBool(n), n.doubleValue == n.doubleValue.rounded() else { throw bad("\(at).\(k) must be an integer") }
                    return n.intValue
                }
                let bits = try int("bits"), group = try int("groupSize")
                guard validBits.contains(bits) else { throw bad("\(at).bits must be one of \(validBits.sorted())") }
                if bits == 0 {
                    guard group == 0 || validGroupSizes.contains(group) else { throw bad("\(at).groupSize must be 0 or one of \(validGroupSizes.sorted())") }
                } else {
                    guard validGroupSizes.contains(group) else { throw bad("\(at).groupSize must be one of \(validGroupSizes.sorted())") }
                }
                guard let files = e["files"] as? [String: Any], !files.isEmpty else { throw bad("\(at).files must be a non-empty object") }
                var map: [String: URL] = [:]
                for (k, v) in files {
                    guard !k.isEmpty, !k.hasPrefix("/"), !k.split(separator: "/").contains(where: { $0 == ".." || $0 == "." }) else {
                        throw bad("\(at).files key \(k) is not a logical path")
                    }
                    guard let p = v as? String, p.hasPrefix("/") else { throw bad("\(at).files[\(k)] must be an absolute path") }
                    map[k] = URL(fileURLWithPath: p)
                }
                models.append(JobModel(modelId: id, variant: variant, bits: bits, groupSize: group, files: ModelFiles(map)))
            }
            return .models(JobWeights(models: models))
        }
        if w["converted"] != nil || w["shared"] != nil {
            throw bad("weights {converted, shared} is no longer accepted: send weights {models: [{modelId, variant, bits, groupSize, files}]} (src/engine/PROTOCOL.md)")
        }
        var raw: [String: String] = [:]
        for (k, v) in w {
            guard let s = v as? String, s.hasPrefix("/") else { throw bad("weights.\(k) must be an absolute path") }
            raw[k] = s
        }
        return .raw(raw)
    }
}

func isJSONBool(_ n: NSNumber) -> Bool { CFGetTypeID(n) == CFBooleanGetTypeID() }

// MARK: - Quantization facts

extension Weights {
    /// Refuses a job whose `bits` / `groupSize` do not describe the tensors that were loaded: one quantized Linear is enough,
    /// since every Linear of a part is quantized with the same facts. `packed` is `[out, in * bits / 32]`, `scales` `[out, in / groupSize]`.
    public func verifyQuantization(bits: Int, groupSize: Int, model: String) throws {
        guard bits > 0 else { return }
        guard let scalesKey = tensors.keys.filter({ $0.hasSuffix(".scales") && tensors[String($0.dropLast(7)) + ".weight"] != nil }).sorted().first else {
            throw QMCError.weights("\(model): the job says \(bits)-bit, group \(groupSize), but the weights hold no quantized Linear")
        }
        let base = String(scalesKey.dropLast(7))
        let packed = tensors[base + ".weight"]!, scales = tensors[scalesKey]!
        let inFromScales = scales.dim(-1) * groupSize
        let inFromPacked = packed.dim(-1) * 32 / bits
        guard (packed.dim(-1) * 32) % bits == 0, inFromScales == inFromPacked else {
            throw QMCError.weights(
                "\(model): the job says \(bits)-bit, group \(groupSize), but \(base) has packed \(packed.shape) and scales \(scales.shape)")
        }
    }
}

// MARK: - View directories (folder-only third-party APIs, D9)

/// A directory of symlinks named by logical path, for the one API that only takes a folder (mlx-swift-lm's `loadContainer(from:)`).
/// It lives under the engine's temp directory, is created before the load and removed by `remove()` (unload / engine exit).
/// QMC's own weight loading never goes through it.
public final class ViewDirectory: @unchecked Sendable {
    public let url: URL
    private var removed = false
    private let lock = NSLock()

    /// `<root>/views/<key>/`, with one symlink per `links` entry (key = path relative to the view, value = the file it points to).
    /// `root` defaults to `<temp>/qmc-engine-<pid>`.
    public init(key: String, links: [String: URL], root: URL = ViewDirectory.defaultRoot) throws {
        let safe = key.map { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == "." ? String($0) : "_" }.joined()
        url = root.appendingPathComponent("views", isDirectory: true).appendingPathComponent(safe, isDirectory: true)
        let fm = FileManager.default
        try? fm.removeItem(at: url)
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        for (name, target) in links.sorted(by: { $0.key < $1.key }) {
            guard !name.isEmpty, !name.hasPrefix("/"), !name.split(separator: "/").contains("..") else { throw QMCError.weights("bad view entry \(name)") }
            let link = url.appendingPathComponent(name)
            try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(at: link, withDestinationURL: target)
        }
    }

    public static var defaultRoot: URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("qmc-engine-\(getpid())", isDirectory: true)
    }

    public func remove() {
        lock.lock(); defer { lock.unlock() }
        guard !removed else { return }
        removed = true
        try? FileManager.default.removeItem(at: url)
    }

    deinit { remove() }

    /// Removes every view directory this process created (engine exit).
    public static func removeAll(root: URL = ViewDirectory.defaultRoot) { try? FileManager.default.removeItem(at: root) }
}

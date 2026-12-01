import Foundation

/// Where converted models live: `<models folder>/acestep/{shared,turbo,sft}-<bits>bit/`. What is installed is decided by
/// the `qmc-model.json` the engine's `convert` writes into each directory (not by the directory existing).
public enum ModelLayout {
    public static let manifestName = "qmc-model.json"
    /// Where the installer parks downloaded originals until they are converted (hidden, inside the models folder so the
    /// download and the converted copy share one volume).
    public static let stagingName = ".install"

    public static func familyDir(_ models: URL) -> URL { models.appendingPathComponent("acestep", isDirectory: true) }
    public static func sharedDir(_ models: URL, bits: Int) -> URL {
        familyDir(models).appendingPathComponent("shared-\(bits)bit", isDirectory: true)
    }
    public static func ditDir(_ models: URL, variant: String, bits: Int) -> URL {
        familyDir(models).appendingPathComponent("\(variant)-\(bits)bit", isDirectory: true)
    }
    public static func stagingDir(_ models: URL) -> URL { models.appendingPathComponent(stagingName, isDirectory: true) }
}

/// The part of `qmc-model.json` the app reads.
public struct ConvertedManifest: Decodable, Equatable, Sendable {
    public struct File: Decodable, Equatable, Sendable { public var name: String; public var bytes: Int64 }
    public var family: String
    public var variant: String?
    public var part: String
    public var bits: Int
    public var files: [File]
    public var sourceRevision: [String: String]?

    public var totalBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }

    /// The manifest of a converted directory, or `nil` when it is missing, unreadable, of another family/part/bits, or when
    /// a file it lists is missing or has another size (an interrupted copy or a damaged disk).
    public static func read(dir: URL, part: String, variant: String?, bits: Int) -> ConvertedManifest? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent(ModelLayout.manifestName)),
              let m = try? JSONDecoder().decode(ConvertedManifest.self, from: data),
              m.family == "acestep", m.part == part, m.bits == bits, variant == nil || m.variant == variant else { return nil }
        let fm = FileManager.default
        for f in m.files {
            let size = (try? fm.attributesOfItem(atPath: dir.appendingPathComponent(f.name).path)[.size] as? NSNumber)?.int64Value
            if size != f.bytes { return nil }
        }
        return m
    }
}

/// What the models folder holds, read from the manifests.
public struct InstalledModels: Equatable, Sendable {
    public static let bitsOptions = [8, 6, 4]
    /// Precisions with a valid converted shared directory.
    public var shared: Set<Int> = []
    /// variant -> precisions with a valid converted DiT directory.
    public var dits: [String: Set<Int>] = [:]
    public var sharedBytes: [Int: Int64] = [:]
    public var ditBytes: [String: [Int: Int64]] = [:]

    public init() {}

    public static func scan(models: URL) -> InstalledModels {
        var r = InstalledModels()
        for b in bitsOptions {
            if let m = ConvertedManifest.read(dir: ModelLayout.sharedDir(models, bits: b), part: "shared", variant: nil, bits: b) {
                r.shared.insert(b); r.sharedBytes[b] = m.totalBytes
            }
            for v in ["turbo", "sft"] {
                if let m = ConvertedManifest.read(dir: ModelLayout.ditDir(models, variant: v, bits: b), part: "dit", variant: v, bits: b) {
                    r.dits[v, default: []].insert(b); r.ditBytes[v, default: [:]][b] = m.totalBytes
                }
            }
        }
        return r
    }

    /// Precisions at which the variant can run: its DiT and the shared parts exist at the same bits (the engine requires it).
    public func usableBits(variant: String) -> [Int] {
        (dits[variant] ?? []).intersection(shared).sorted(by: >)
    }

    public func bestBits(variant: String) -> Int? { usableBits(variant: variant).first }

    /// Catalogue component ids that count as installed (a variant is installed when its pair is usable).
    public var componentIDs: Set<String> {
        var ids = Set<String>()
        for v in ["turbo", "sft"] where !usableBits(variant: v).isEmpty { ids.insert("acestep-\(v)"); ids.insert("acestep-shared") }
        return ids
    }

    /// The weights of a `generate` request: `{converted, shared}`.
    public func weights(models: URL, variant: String) -> [String: String]? {
        guard let b = bestBits(variant: variant) else { return nil }
        return ["converted": ModelLayout.ditDir(models, variant: variant, bits: b).path,
                "shared": ModelLayout.sharedDir(models, bits: b).path]
    }

    /// Bytes on disk of what is installed for the variant at `bits` (its DiT plus the shared parts).
    public func keptBytes(variant: String, bits: Int) -> Int64 {
        (ditBytes[variant]?[bits] ?? 0) + (sharedBytes[bits] ?? 0)
    }

    /// Removes a variant's converted directories (every precision); the shared directory of a precision only when no other
    /// variant still has a DiT at that precision. Returns the bytes freed.
    @discardableResult
    public static func remove(variant: String, models: URL) -> Int64 {
        let fm = FileManager.default
        var freed: Int64 = 0
        let before = scan(models: models)
        for b in bitsOptions {
            let dir = ModelLayout.ditDir(models, variant: variant, bits: b)
            if fm.fileExists(atPath: dir.path) { freed += Disk.directorySize(dir); try? fm.removeItem(at: dir) }
        }
        let after = scan(models: models)
        for b in bitsOptions {
            let othersUse = after.dits.contains { $0.key != variant && $0.value.contains(b) }
            let dir = ModelLayout.sharedDir(models, bits: b)
            if !othersUse && fm.fileExists(atPath: dir.path) && (before.shared.contains(b) || after.shared.contains(b)) {
                freed += Disk.directorySize(dir); try? fm.removeItem(at: dir)
            }
        }
        return freed
    }
}

extension InstalledModels {
    /// After a precision change: removes the variant's DiT at every precision but `keeping`, and a shared directory of another
    /// precision when no variant has a DiT at that precision any more. Returns the bytes freed.
    @discardableResult
    public static func removeOtherPrecisions(variant: String, keeping bits: Int, models: URL) -> Int64 {
        let fm = FileManager.default
        var freed: Int64 = 0
        for b in bitsOptions where b != bits {
            let dir = ModelLayout.ditDir(models, variant: variant, bits: b)
            if fm.fileExists(atPath: dir.path) { freed += Disk.directorySize(dir); try? fm.removeItem(at: dir) }
        }
        let after = scan(models: models)
        for b in bitsOptions where b != bits {
            let used = after.dits.contains { $0.value.contains(b) }
            let dir = ModelLayout.sharedDir(models, bits: b)
            if !used && fm.fileExists(atPath: dir.path) { freed += Disk.directorySize(dir); try? fm.removeItem(at: dir) }
        }
        return freed
    }
}

public enum Disk {
    public static func freeBytes(at url: URL) -> Int64 {
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path), probe.path != "/" { probe.deleteLastPathComponent() }
        let v = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    public static func directorySize(_ url: URL) -> Int64 {
        guard let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.totalFileAllocatedSizeKey, .isRegularFileKey]) else { return 0 }
        var n: Int64 = 0
        for case let u as URL in e {
            let v = try? u.resourceValues(forKeys: [.totalFileAllocatedSizeKey, .isRegularFileKey])
            if v?.isRegularFile == true { n += Int64(v?.totalFileAllocatedSize ?? 0) }
        }
        return n
    }

    public static func volumeName(of url: URL) -> String {
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path), probe.path != "/" { probe.deleteLastPathComponent() }
        return (try? probe.resourceValues(forKeys: [.volumeNameKey]))?.volumeName ?? "Disk"
    }
}

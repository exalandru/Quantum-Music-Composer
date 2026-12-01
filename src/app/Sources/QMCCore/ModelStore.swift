import Foundation

/// Where converted models live: `<models folder>/acestep/{shared,turbo,sft}-<bits>bit/` and
/// `<models folder>/stableaudio3/{shared,medium}-<bits>bit/` and `<models folder>/heartmula/{codec,lm-<bits>bit}/` and, MiniMax Music 3 (interim
/// runtime, not converted), `<models folder>/minimax3/gguf/` (the Q8 GGUF files as published, the installer writes the manifest). What is
/// installed is decided by the `qmc-model.json` the engine's `convert` (or the installer, for MiniMax) writes into each directory (not by the
/// directory existing).
public enum ModelLayout {
    public static let manifestName = "qmc-model.json"
    /// Where the installer parks downloaded originals until they are converted (hidden, inside the models folder so the
    /// download and the converted copy share one volume).
    public static let stagingName = ".install"

    /// Families whose weights the app converts through the engine, and their variants.
    public static let convertedFamilies: [Family] = [.acestep, .stableaudio3, .heartmula, .minimax3]
    /// MiniMax's weights are stored at the one precision they are published at; the sheet has no choice.
    public static let miniMaxBits = 8
    public static func variants(of family: Family) -> [String] {
        switch family {
        case .stableaudio3: return ["medium"]
        case .heartmula: return ["happy-new-year"]
        case .minimax3: return ["music-3"]
        default: return ["turbo", "sft"]
        }
    }
    public static func family(ofVariant variant: String) -> Family {
        convertedFamilies.first { variants(of: $0).contains(variant) } ?? .acestep
    }

    public static func familyDir(_ models: URL, _ family: Family = .acestep) -> URL {
        models.appendingPathComponent(family.rawValue, isDirectory: true)
    }
    /// HeartMuLa's codec is ONE directory (`heartmula/codec`, kept at full precision): the same path whatever `bits` says, shared by the LM
    /// of every precision. Its manifest records `bits: 0` (it is not quantized; see `manifestBits`), so it is not tied to an LM precision.
    public static func sharedDir(_ models: URL, bits: Int, family: Family = .acestep) -> URL {
        familyDir(models, family).appendingPathComponent(family == .heartmula ? "codec" : "shared-\(bits)bit", isDirectory: true)
    }
    public static func ditDir(_ models: URL, variant: String, bits: Int) -> URL {
        let f = family(ofVariant: variant)
        // MiniMax: one directory whatever `bits` says (the files are used as published).
        if f == .minimax3 { return familyDir(models, f).appendingPathComponent("gguf", isDirectory: true) }
        return familyDir(models, f).appendingPathComponent(f == .heartmula ? "lm-\(bits)bit" : "\(variant)-\(bits)bit", isDirectory: true)
    }
    /// The `bits` a shared directory's manifest carries: the precision it was converted at, except HeartMuLa's codec (0.6.1+: unquantized, 0).
    public static func manifestBits(_ family: Family, bits: Int) -> Int { family == .heartmula ? 0 : bits }
    /// The `family` field of the manifest the engine's `convert` writes.
    public static func manifestFamily(_ family: Family) -> String { family.rawValue }
    /// The `part` of the manifest (and of the `convert` command) for the shared and the model directory of a family.
    public static func sharedPart(_ family: Family) -> String { family == .heartmula ? "codec" : "shared" }
    public static func ditPart(_ family: Family) -> String { family == .heartmula ? "lm" : family == .minimax3 ? "gguf" : "dit" }
    /// The Enhance rewriter (not a music family: no precision choice, no conversion): `<models>/rewriter/qwen3-4b/`, the files as published and the
    /// installer's manifest (`family: "rewriter"`, `part: "model"`, `bits: 4`).
    public static let rewriterFamily = "rewriter"
    public static let rewriterBits = 4
    public static func rewriterDir(_ models: URL) -> URL {
        models.appendingPathComponent(rewriterFamily, isDirectory: true).appendingPathComponent("qwen3-4b", isDirectory: true)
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
    public static func read(dir: URL, part: String, variant: String?, bits: Int, family: Family = .acestep) -> ConvertedManifest? {
        read(dir: dir, part: part, variant: variant, bits: bits, familyName: ModelLayout.manifestFamily(family))
    }

    /// As above for a manifest whose `family` is not a music family (the Enhance rewriter's).
    public static func read(dir: URL, part: String, variant: String?, bits: Int, familyName: String) -> ConvertedManifest? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent(ModelLayout.manifestName)),
              let m = try? JSONDecoder().decode(ConvertedManifest.self, from: data),
              m.family == familyName, m.part == part, m.bits == bits, variant == nil || m.variant == variant else { return nil }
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
    /// Precisions with a valid converted ACE-Step shared directory (Stable Audio 3: `sharedSA3`).
    public var shared: Set<Int> = []
    public var sharedSA3: Set<Int> = []
    /// HeartMuLa's codec serves every LM precision: all of `bitsOptions` when its directory is valid, empty when it is missing, damaged
    /// or of the 0.6.0 format (stamped with an LM's bits, which the engine refuses).
    public var sharedHeart: Set<Int> = []
    /// variant -> precisions with a valid converted DiT directory.
    public var dits: [String: Set<Int>] = [:]
    public var sharedBytes: [Int: Int64] = [:]
    public var sharedSA3Bytes: [Int: Int64] = [:]
    public var sharedHeartBytes: [Int: Int64] = [:]
    public var ditBytes: [String: [Int: Int64]] = [:]

    /// Bytes of the Enhance rewriter when its directory is complete (every file of the manifest there at its size), else `nil`.
    public var rewriterBytes: Int64?

    public init() {}

    /// Precisions with a valid shared directory of `family`.
    public func shared(_ family: Family) -> Set<Int> {
        // MiniMax has no shared part: nothing to be missing (its one directory is the "dit" of the variant).
        switch family { case .stableaudio3: return sharedSA3; case .heartmula: return sharedHeart; case .minimax3: return [ModelLayout.miniMaxBits]; default: return shared }
    }
    public func sharedBytes(_ family: Family, bits: Int) -> Int64 {
        if family == .minimax3 { return 0 }
        return (family == .stableaudio3 ? sharedSA3Bytes : family == .heartmula ? sharedHeartBytes : sharedBytes)[bits] ?? 0
    }

    public static func scan(models: URL) -> InstalledModels {
        var r = InstalledModels()
        r.rewriterBytes = ConvertedManifest.read(dir: ModelLayout.rewriterDir(models), part: "model", variant: nil, bits: ModelLayout.rewriterBits,
                                                 familyName: ModelLayout.rewriterFamily)?.totalBytes
        for b in bitsOptions {
            if let m = ConvertedManifest.read(dir: ModelLayout.sharedDir(models, bits: b), part: "shared", variant: nil, bits: b) {
                r.shared.insert(b); r.sharedBytes[b] = m.totalBytes
            }
            if let m = ConvertedManifest.read(dir: ModelLayout.sharedDir(models, bits: b, family: .stableaudio3), part: "shared", variant: nil,
                                              bits: b, family: .stableaudio3) {
                r.sharedSA3.insert(b); r.sharedSA3Bytes[b] = m.totalBytes
            }
            if let m = ConvertedManifest.read(dir: ModelLayout.sharedDir(models, bits: b, family: .heartmula), part: "codec", variant: nil,
                                              bits: ModelLayout.manifestBits(.heartmula, bits: b), family: .heartmula) {
                r.sharedHeart.insert(b); r.sharedHeartBytes[b] = m.totalBytes
            }
            for f in ModelLayout.convertedFamilies {
                for v in ModelLayout.variants(of: f) {
                    // The Stable Audio 3 and HeartMuLa manifests carry no variant (one model per family).
                    if let m = ConvertedManifest.read(dir: ModelLayout.ditDir(models, variant: v, bits: b), part: ModelLayout.ditPart(f),
                                                      variant: f == .acestep ? v : nil, bits: b, family: f) {
                        r.dits[v, default: []].insert(b); r.ditBytes[v, default: [:]][b] = m.totalBytes
                    }
                }
            }
        }
        return r
    }

    /// Precisions at which the variant can run: its DiT and the shared parts exist at the same bits (the engine requires it).
    public func usableBits(variant: String) -> [Int] {
        (dits[variant] ?? []).intersection(shared(ModelLayout.family(ofVariant: variant))).sorted(by: >)
    }

    public func bestBits(variant: String) -> Int? { usableBits(variant: variant).first }

    /// Catalogue component ids that count as installed (a variant is installed when its pair is usable).
    public var componentIDs: Set<String> {
        var ids = Set<String>()
        for v in ModelLayout.variants(of: .acestep) where !usableBits(variant: v).isEmpty { ids.insert("acestep-\(v)"); ids.insert("acestep-shared") }
        if !usableBits(variant: "medium").isEmpty { ids.insert("stableaudio3-medium"); ids.insert("stableaudio3-shared") }
        if !usableBits(variant: "happy-new-year").isEmpty { ids.insert("heartmula-3b-happy-new-year"); ids.insert("heartmula-codec") }
        if !usableBits(variant: "music-3").isEmpty { ids.formUnion(Catalogue.components(ofVariant: .minimax3, "music-3")) }
        return ids
    }

    /// The weights of a `generate` request: `{converted, shared}`.
    public func weights(models: URL, variant: String) -> [String: String]? {
        guard let b = bestBits(variant: variant) else { return nil }
        if ModelLayout.family(ofVariant: variant) == .minimax3 { return ["gguf": ModelLayout.ditDir(models, variant: variant, bits: b).path] }
        return ["converted": ModelLayout.ditDir(models, variant: variant, bits: b).path,
                "shared": ModelLayout.sharedDir(models, bits: b, family: ModelLayout.family(ofVariant: variant)).path]
    }

    /// Bytes on disk of what is installed for the variant at `bits` (its DiT plus the shared parts).
    public func keptBytes(variant: String, bits: Int) -> Int64 {
        (ditBytes[variant]?[bits] ?? 0) + sharedBytes(ModelLayout.family(ofVariant: variant), bits: bits)
    }

    /// Removes a variant's converted directories (every precision); the shared directory of a precision only when no other
    /// variant of the family still has a DiT at that precision. Returns the bytes freed.
    @discardableResult
    public static func remove(variant: String, models: URL) -> Int64 {
        let fm = FileManager.default
        let family = ModelLayout.family(ofVariant: variant)
        var freed: Int64 = 0
        let before = scan(models: models)
        for b in bitsOptions {
            let dir = ModelLayout.ditDir(models, variant: variant, bits: b)
            if fm.fileExists(atPath: dir.path) { freed += Disk.directorySize(dir); try? fm.removeItem(at: dir) }
        }
        if family == .minimax3 { return freed }  // no shared part
        let after = scan(models: models)
        if family == .heartmula {
            // One codec directory for every precision: it goes only when no LM precision is left.
            freed += removeCodecIfNoLM(models: models, after: after)
            return freed
        }
        for b in bitsOptions {
            let othersUse = ModelLayout.variants(of: family).contains { $0 != variant && (after.dits[$0]?.contains(b) ?? false) }
            let dir = ModelLayout.sharedDir(models, bits: b, family: family)
            if !othersUse && fm.fileExists(atPath: dir.path) && (before.shared(family).contains(b) || after.shared(family).contains(b)) {
                freed += Disk.directorySize(dir); try? fm.removeItem(at: dir)
            }
        }
        return freed
    }
}

extension InstalledModels {
    /// HeartMuLa: deletes the codec directory when no LM directory (valid or not, at any precision) remains. Returns the bytes freed.
    @discardableResult
    static func removeCodecIfNoLM(models: URL, after: InstalledModels) -> Int64 {
        let fm = FileManager.default
        let anyLM = bitsOptions.contains { fm.fileExists(atPath: ModelLayout.ditDir(models, variant: "happy-new-year", bits: $0).path) }
        let dir = ModelLayout.sharedDir(models, bits: 8, family: .heartmula)
        guard !anyLM, fm.fileExists(atPath: dir.path) else { return 0 }
        let n = Disk.directorySize(dir)
        try? fm.removeItem(at: dir)
        return n
    }

    /// After a precision change: removes the variant's DiT at every precision but `keeping`, and a shared directory of another
    /// precision when no variant of the family has a DiT at that precision any more. Returns the bytes freed.
    @discardableResult
    public static func removeOtherPrecisions(variant: String, keeping bits: Int, models: URL) -> Int64 {
        let fm = FileManager.default
        let family = ModelLayout.family(ofVariant: variant)
        var freed: Int64 = 0
        if family == .minimax3 { return 0 }  // one precision only: nothing to change
        for b in bitsOptions where b != bits {
            let dir = ModelLayout.ditDir(models, variant: variant, bits: b)
            if fm.fileExists(atPath: dir.path) { freed += Disk.directorySize(dir); try? fm.removeItem(at: dir) }
        }
        let after = scan(models: models)
        if family == .heartmula {
            // The kept precision's LM needs the codec; with no LM left (or none at `bits`) the codec has no use.
            freed += removeCodecIfNoLM(models: models, after: after)
            return freed
        }
        for b in bitsOptions where b != bits {
            let used = ModelLayout.variants(of: family).contains { after.dits[$0]?.contains(b) ?? false }
            let dir = ModelLayout.sharedDir(models, bits: b, family: family)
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

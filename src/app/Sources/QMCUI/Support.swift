import Foundation
import QMCCore
import Security

// MARK: - Names and copy

/// What the UI calls a model, and the one line under the picker (copy from the accepted mockup).
public enum ModelNames {
    public static func name(family: Family, variant: String?) -> String {
        let info = Catalogue.info(family)
        let v = Catalogue.variant(family, variant ?? info.defaultVariant.id) ?? info.defaultVariant
        switch family {
        case .acestep: return "ACE-Step \(v.label)"
        case .stableaudio3: return "Stable Audio 3 \(v.label)"
        case .heartmula: return "HeartMuLa \(v.label)"
        case .minimax3: return "MiniMax Music 3"
        case .yue2: return "YuE2 \(v.label)"
        }
    }

    /// A take of a dropped 0.3 model keeps its 0.3 label (`acestep-1.5|base` → "ACE-Step 1.5 · base").
    public static func name(of r: ComposeRequest) -> String {
        if r.variant == nil, let l = r.legacyModel, !l.isEmpty {
            let parts = l.split(separator: "|").map(String.init)
            return parts.count == 2 ? "\(Catalogue.info(r.family).label) · \(parts[1])" : l
        }
        return name(family: r.family, variant: r.variant)
    }

    public static func familyHeading(_ f: Family) -> String { Catalogue.info(f).label }

    public static func oneLine(family: Family, variant: String?) -> String {
        let info = Catalogue.info(family)
        let v = Catalogue.variant(family, variant ?? info.defaultVariant.id) ?? info.defaultVariant
        switch family {
        case .acestep: return "Songs with vocals from lyrics · \(v.summary)"
        case .stableaudio3: return "Instrumentals up to \(Catalogue.clock(v.maxDuration)) · catalogue-style prose"
        case .heartmula: return "Songs from tags and lyrics · no tempo, key or language control"
        case .minimax3: return "Complete songs up to \(Int(v.maxDuration / 60)) min · structured description"
            + (v.speedNote.map { " · " + $0 } ?? "")
        case .yue2: return "Full songs from lyrics and a style · not built yet"
        }
    }

    /// Short label of the status bar and filter list ("XL Turbo", "SA3 Medium", …).
    public static func shortName(family: Family, variant: String?) -> String {
        let info = Catalogue.info(family)
        let v = Catalogue.variant(family, variant ?? info.defaultVariant.id) ?? info.defaultVariant
        switch family {
        case .acestep: return v.label
        case .stableaudio3: return "SA3 \(v.label)"
        case .heartmula: return "HeartMuLa \(v.label)"
        case .minimax3: return "MiniMax 3"
        case .yue2: return "YuE2 \(v.label)"
        }
    }

    public static let languages: [(code: String, label: String)] = [
        ("", "Auto"), ("en", "English"), ("fr", "French"), ("es", "Spanish"), ("de", "German"), ("it", "Italian"),
        ("pt", "Portuguese"), ("ja", "Japanese"), ("ko", "Korean"), ("zh", "Chinese"),
    ]
    public static func languageLabel(_ code: String) -> String { languages.first { $0.code == code }?.label ?? code }

    /// "~8 GB": whole gigabytes, as the picker draws them ("Not downloaded · ~8 GB").
    public static func approxGB(_ bytes: Int64) -> String { String(format: "~%.0f GB", Double(bytes) / 1e9) }
}

public enum Fmt {
    public static func bytes(_ n: Int64) -> String {
        n >= 1_000_000_000 ? gb(n) : String(format: "%.0f MB", Double(n) / 1e6)
    }
    public static func gb(_ n: Int64) -> String {
        let g = Double(n) / 1e9
        return g >= 100 ? String(format: "%.0f GB", g) : String(format: "%.1f GB", g)
    }
    /// `m:ss`.
    public static func clock(_ s: Double) -> String { Catalogue.clock(max(0, s)) }

    /// "today", "5 min ago", "3 h ago", "44 d ago".
    public static func age(since t: Double, now: Date = Date()) -> String {
        let d = max(0, now.timeIntervalSince1970 - t)
        if d < 3600 { return d < 60 ? "just now" : "\(Int(d / 60)) min ago" }
        if d < 86400 { return Calendar.current.isDate(Date(timeIntervalSince1970: t), inSameDayAs: now) ? "today" : "\(Int(d / 3600)) h ago" }
        return "\(Int(d / 86400)) d ago"
    }

    /// "3:00", "180", "3m" → seconds. `nil` for an empty or unreadable text.
    public static func parseLength(_ text: String) -> Double? {
        let t = text.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return nil }
        if t.contains(":") {
            let p = t.split(separator: ":", omittingEmptySubsequences: false).map { Double($0) }
            if p.count == 2, let m = p[0], let s = p[1] { return m * 60 + s }
            return nil
        }
        return Double(t)
    }
}

// MARK: - Composer draft

/// Everything the composer holds. Fields a model cannot use keep their value: switching models only changes
/// `family`/`variant`.
public struct ComposerDraft: Codable, Equatable {
    public var family: Family = .acestep
    public var variant: String = "sft"
    public var prompt = ""
    public var lyrics = ""
    public var instrumental = false
    public var bpmText = ""
    public var key = ""
    public var lengthText = ""
    public var language = ""
    /// Generation settings by `family/variant` (only the keys the user changed).
    public var params: [String: JSONObject] = [:]
    public var randomSeed = true
    public var seedText = ""
    public var format: AudioFormat = .wav
    public var takes = 2
    /// The description before the last Enhance (Undo).
    public var undoPrompt: String?

    public init() {}

    public var paramsKey: String { "\(family.rawValue)/\(variant)" }
    public var currentParams: JSONObject {
        get { params[paramsKey] ?? [:] }
        set { params[paramsKey] = newValue }
    }
}

/// Window preferences kept beside the library (`ui.json`), so a scratch `QMC_DATA_ROOT` keeps its own.
public struct UIPrefs: Codable, Equatable {
    public var railWidth: Double = Double(Theme.railW)
    public var railCollapsed = false
    public var loop = false
    public var volume = 0.8
    public var projectID: String?
    public var filterFamilies: [String] = []
    public var filterVocal = "all"
    public var filterFavourites = false
    public var draft = ComposerDraft()

    public init() {}

    public static func load(from url: URL) -> UIPrefs {
        guard let d = try? Data(contentsOf: url), let p = try? JSONDecoder().decode(UIPrefs.self, from: d) else { return UIPrefs() }
        return p
    }
    public func save(to url: URL) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let d = try? enc.encode(self) { try? d.write(to: url, options: .atomic) }
    }
}

// MARK: - Hugging Face token

public protocol TokenStore: AnyObject {
    func read() -> String?
    func write(_ token: String) -> Bool
    func clear()
}

/// The login Keychain, generic password `com.exalandru.qmc.hf` / `huggingface-token`. Tests pass their own service name.
public final class KeychainTokenStore: TokenStore {
    public static let defaultService = Paths.bundleIdentifier + ".hf"
    private let service: String
    private let account = "huggingface-token"
    public init(service: String = KeychainTokenStore.defaultService) { self.service = service }

    private var base: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service, kSecAttrAccount as String: account]
    }
    public func read() -> String? {
        var q = base
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }
    public func write(_ token: String) -> Bool {
        clear()
        var q = base
        q[kSecValueData as String] = Data(token.utf8)
        return SecItemAdd(q as CFDictionary, nil) == errSecSuccess
    }
    public func clear() { SecItemDelete(base as CFDictionary) }
}

public final class MemoryTokenStore: TokenStore {
    public var token: String?
    public init(token: String? = nil) { self.token = token }
    public func read() -> String? { token }
    public func write(_ t: String) -> Bool { token = t; return true }
    public func clear() { token = nil }
}

// MARK: - Misc

public final class LockedBox<T>: @unchecked Sendable {
    private var value: T
    private let lock = NSLock()
    public init(_ v: T) { value = v }
    public var get: T { lock.lock(); defer { lock.unlock() }; return value }
    public func set(_ v: T) { lock.lock(); value = v; lock.unlock() }
}

/// Where the model's weights are: a folder named after each catalogue component inside the models folder.
/// (The installer is a later brief; this is the layout it will write.)
public enum ModelFiles {
    public static func installed(in models: URL) -> Set<String> {
        let fm = FileManager.default
        return Set(Catalogue.components.map(\.id).filter { id in
            var isDir: ObjCBool = false
            return fm.fileExists(atPath: models.appendingPathComponent(id).path, isDirectory: &isDir) && isDir.boolValue
        })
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
    public static func freeBytes(at url: URL) -> Int64 {
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path), probe.path != "/" { probe.deleteLastPathComponent() }
        let v = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage ?? 0
    }
}

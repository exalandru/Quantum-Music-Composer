import Foundation

public enum AudioFormat: String, Codable, Sendable, CaseIterable { case wav, flac }

/// Typed `settings.json`. Unknown keys are ignored, missing keys take their defaults. Each key is decoded on its own: one that
/// cannot be read (a wrong type, written by another version) falls back to its default WITHOUT discarding the other keys, and its
/// value in the file is kept as it was when the settings are saved, until the user changes that setting.
public struct Settings: Codable, Equatable, Sendable {
    public var defaultFormat: AudioFormat { didSet { unreadable["defaultFormat"] = nil } }
    /// Seconds without work before the host sends `unload` (0 = never).
    public var idleUnloadSeconds: Int { didSet { unreadable["idleUnloadSeconds"] = nil } }
    /// Enhance rewrites with the custom rewriter folder (Settings → "Use custom rewriter") instead of the store's Stylus 4B.
    public var customRewriterEnabled: Bool { didSet { unreadable["customRewriterEnabled"] = nil } }
    /// The custom rewriter folder: any local MLX model folder. Kept while the toggle is off.
    public var customRewriterFolder: String? { didSet { unreadable["customRewriterFolder"] = nil } }
    /// Keys of the file that could not be read, with their JSON as it was. Not part of the settings' value.
    public private(set) var unreadable: [String: JSONValue] = [:]

    public init(defaultFormat: AudioFormat = .wav, idleUnloadSeconds: Int = 600, customRewriterEnabled: Bool = false, customRewriterFolder: String? = nil) {
        self.defaultFormat = defaultFormat
        self.idleUnloadSeconds = idleUnloadSeconds
        self.customRewriterEnabled = customRewriterEnabled
        self.customRewriterFolder = customRewriterFolder
    }

    private enum CodingKeys: String, CodingKey { case defaultFormat, idleUnloadSeconds, customRewriterEnabled, customRewriterFolder }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Settings()
        var bad: [String: JSONValue] = [:]
        func read<T: Decodable>(_ type: T.Type, _ key: CodingKeys) -> T? {
            do { return try c.decodeIfPresent(type, forKey: key) }
            catch {
                if let raw = try? c.decode(JSONValue.self, forKey: key) { bad[key.rawValue] = raw }
                return nil
            }
        }
        defaultFormat = read(AudioFormat.self, .defaultFormat) ?? d.defaultFormat
        idleUnloadSeconds = max(0, read(Int.self, .idleUnloadSeconds) ?? d.idleUnloadSeconds)
        customRewriterEnabled = read(Bool.self, .customRewriterEnabled) ?? d.customRewriterEnabled
        customRewriterFolder = read(String.self, .customRewriterFolder) ?? nil
        unreadable = bad
    }

    public static func == (a: Settings, b: Settings) -> Bool {
        a.defaultFormat == b.defaultFormat && a.idleUnloadSeconds == b.idleUnloadSeconds
            && a.customRewriterEnabled == b.customRewriterEnabled && a.customRewriterFolder == b.customRewriterFolder
    }

    /// A missing file gives the defaults; so does one that is not a JSON object (it is left in place until the next `save`).
    public static func load(from url: URL) -> Settings {
        guard let data = try? Data(contentsOf: url),
              let s = try? JSONDecoder().decode(Settings.self, from: data) else { return Settings() }
        return s
    }

    public func save(to url: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var data = try enc.encode(self)
        if !unreadable.isEmpty,
           var object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
            // a key this version could not read stays as it was written, until the user changes that setting
            for (key, raw) in unreadable {
                if let rawData = try? JSONEncoder().encode(raw), let value = try? JSONSerialization.jsonObject(with: rawData, options: .fragmentsAllowed) {
                    object[key] = value
                }
            }
            data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        }
        try data.write(to: url, options: .atomic)
    }
}

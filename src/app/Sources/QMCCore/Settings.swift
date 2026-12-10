import Foundation

public enum AudioFormat: String, Codable, Sendable, CaseIterable { case wav, flac }

/// Typed `settings.json`. Unknown keys are ignored, missing keys take their defaults.
public struct Settings: Codable, Equatable, Sendable {
    public var defaultFormat: AudioFormat
    /// Seconds without work before the host sends `unload` (0 = never).
    public var idleUnloadSeconds: Int
    /// Enhance rewrites with the custom rewriter folder (Settings → "Use custom rewriter") instead of the store's Gemma 4 E4B.
    public var customRewriterEnabled: Bool
    /// The custom rewriter folder: any local MLX model folder. Kept while the toggle is off.
    public var customRewriterFolder: String?
    public init(defaultFormat: AudioFormat = .wav, idleUnloadSeconds: Int = 600, customRewriterEnabled: Bool = false, customRewriterFolder: String? = nil) {
        self.defaultFormat = defaultFormat
        self.idleUnloadSeconds = idleUnloadSeconds
        self.customRewriterEnabled = customRewriterEnabled
        self.customRewriterFolder = customRewriterFolder
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Settings()
        defaultFormat = (try? c.decodeIfPresent(AudioFormat.self, forKey: .defaultFormat)) ?? d.defaultFormat
        idleUnloadSeconds = max(0, try c.decodeIfPresent(Int.self, forKey: .idleUnloadSeconds) ?? d.idleUnloadSeconds)
        customRewriterEnabled = (try? c.decodeIfPresent(Bool.self, forKey: .customRewriterEnabled)) ?? d.customRewriterEnabled
        customRewriterFolder = (try? c.decodeIfPresent(String.self, forKey: .customRewriterFolder)) ?? nil
    }

    /// A missing or damaged file gives the defaults (a damaged one is left in place until the next `save`).
    public static func load(from url: URL) -> Settings {
        guard let data = try? Data(contentsOf: url),
              let s = try? JSONDecoder().decode(Settings.self, from: data) else { return Settings() }
        return s
    }

    public func save(to url: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try enc.encode(self).write(to: url, options: .atomic)
    }
}

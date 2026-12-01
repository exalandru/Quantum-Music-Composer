import Foundation

public enum AudioFormat: String, Codable, Sendable, CaseIterable { case wav, flac }

/// Typed `settings.json`. Unknown keys are ignored, missing keys take their defaults.
public struct Settings: Codable, Equatable, Sendable {
    /// `nil` = `<root>/models`.
    public var modelsFolder: String?
    public var defaultFormat: AudioFormat
    /// Seconds without work before the host sends `unload` (0 = never).
    public var idleUnloadSeconds: Int
    public var rewriterInstalled: Bool
    /// Hidden development key (no UI, `nil` by default): a Hugging Face hub cache directory. When it holds a pinned
    /// revision's files they are used in place of a download; the installer only reads it and never deletes from it.
    public var localHFCache: String?
    public var lastImport: ImportRecord?

    public struct ImportRecord: Codable, Equatable, Sendable {
        public var source: String
        public var date: Double
        public var projects: Int
        public var requests: Int
        public var takes: Int
        public init(source: String, date: Double, projects: Int, requests: Int, takes: Int) {
            self.source = source; self.date = date
            self.projects = projects; self.requests = requests; self.takes = takes
        }
    }

    public init(modelsFolder: String? = nil, defaultFormat: AudioFormat = .wav, idleUnloadSeconds: Int = 600,
                rewriterInstalled: Bool = false, localHFCache: String? = nil, lastImport: ImportRecord? = nil) {
        self.modelsFolder = modelsFolder
        self.defaultFormat = defaultFormat
        self.idleUnloadSeconds = idleUnloadSeconds
        self.rewriterInstalled = rewriterInstalled
        self.localHFCache = localHFCache
        self.lastImport = lastImport
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Settings()
        modelsFolder = try c.decodeIfPresent(String.self, forKey: .modelsFolder)
        defaultFormat = (try? c.decodeIfPresent(AudioFormat.self, forKey: .defaultFormat)) ?? d.defaultFormat
        idleUnloadSeconds = max(0, try c.decodeIfPresent(Int.self, forKey: .idleUnloadSeconds) ?? d.idleUnloadSeconds)
        rewriterInstalled = try c.decodeIfPresent(Bool.self, forKey: .rewriterInstalled) ?? d.rewriterInstalled
        localHFCache = try? c.decodeIfPresent(String.self, forKey: .localHFCache)
        lastImport = try? c.decodeIfPresent(ImportRecord.self, forKey: .lastImport)
    }

    public func modelsURL(in paths: Paths) -> URL {
        if let f = modelsFolder, !f.isEmpty { return URL(fileURLWithPath: f, isDirectory: true) }
        return paths.modelsDir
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

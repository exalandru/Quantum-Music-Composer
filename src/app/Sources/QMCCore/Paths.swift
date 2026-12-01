import Foundation

/// Filesystem locations of Quantum Music Composer (`com.exalandru.qmc`).
/// Every location derives from `root`; tests ALWAYS pass a temporary root (or set `QMC_DATA_ROOT`).
public struct Paths: Sendable, Equatable {
    public var root: URL

    public init(root: URL) { self.root = root }

    public static let bundleIdentifier = "com.exalandru.qmc"

    /// `QMC_DATA_ROOT` when set and non-empty, else `~/Library/Application Support/com.exalandru.qmc`.
    public static func standard(
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Paths {
        if let override = environment["QMC_DATA_ROOT"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty {
            return Paths(root: URL(fileURLWithPath: override, isDirectory: true))
        }
        return Paths(root: homeDirectory
            .appendingPathComponent("Library/Application Support/\(bundleIdentifier)", isDirectory: true))
    }

    public var databaseURL: URL { root.appendingPathComponent("library.sqlite") }
    public var audioDir: URL { root.appendingPathComponent("audio", isDirectory: true) }
    public var peaksDir: URL { root.appendingPathComponent("peaks", isDirectory: true) }
    public var modelsDir: URL { root.appendingPathComponent("models", isDirectory: true) }
    public var logsDir: URL { root.appendingPathComponent("logs", isDirectory: true) }
    public var settingsURL: URL { root.appendingPathComponent("settings.json") }
    public var engineLogURL: URL { logsDir.appendingPathComponent("engine.log") }

    /// `audio/<take-id>.<ext>` (`wav` for new takes; imported 0.3 takes keep their own extension, e.g. `flac`).
    public func audioURL(takeID: String, ext: String = "wav") -> URL {
        audioDir.appendingPathComponent("\(takeID).\(ext)")
    }

    public func audioURL(fileName: String) -> URL { audioDir.appendingPathComponent(fileName) }
    public func peaksURL(takeID: String) -> URL { peaksDir.appendingPathComponent("\(takeID).json") }

    public func ensureDirectories() throws {
        let fm = FileManager.default
        for dir in [root, audioDir, peaksDir, modelsDir, logsDir] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
    }
}

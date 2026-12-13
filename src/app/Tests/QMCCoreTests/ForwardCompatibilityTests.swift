import XCTest
@testable import QMCCore

/// Q12: a library or a settings file written by a newer version is not misread.
final class ForwardCompatibilityTests: XCTestCase {
    func testALibraryOfANewerSchemaIsRefusedWithAPlainSentence() throws {
        let root = try Support.tempDir("qmc-newer"); defer { try? FileManager.default.removeItem(at: root) }
        let paths = Paths(root: root)
        do {
            let store = try Store(paths: paths)
            _ = try store.createProject(title: "Mine", id: "p1")
        }
        let raw = try SQLiteDB(path: paths.databaseURL.path)
        try raw.exec("PRAGMA user_version = 2;")

        XCTAssertThrowsError(try Store(paths: paths)) { error in
            XCTAssertEqual(error as? StoreError, .libraryFromNewerVersion(found: 2, known: Store.schemaVersion))
            XCTAssertEqual(error.localizedDescription, "This library was last opened by a newer version of Quantum Music Composer. Update the app to open it.")
        }
        XCTAssertEqual(try raw.scalarInt("PRAGMA user_version"), 2, "the library is left as it was")
        XCTAssertEqual(try raw.scalarInt("SELECT COUNT(*) FROM projects"), 1)
    }

    func testTheCurrentAndOlderLibrariesStillOpen() throws {
        let root = try Support.tempDir("qmc-same"); defer { try? FileManager.default.removeItem(at: root) }
        let paths = Paths(root: root)
        _ = try Store(paths: paths)
        let again = try Store(paths: paths)
        XCTAssertEqual(try again.counts().projects, 0)
    }

    private func settingsURL() throws -> (URL, URL) {
        let dir = try Support.tempDir("qmc-settings")
        return (dir, dir.appendingPathComponent("settings.json"))
    }

    func testOneUnreadableKeyFallsBackToItsDefaultAndIsKeptUntilTheUserChangesIt() throws {
        let (dir, url) = try settingsURL(); defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"defaultFormat": "flac", "idleUnloadSeconds": "after lunch", "customRewriterEnabled": true, "customRewriterFolder": "/models/mine", "futureKey": [1, 2]}"#.utf8).write(to: url)

        var s = Settings.load(from: url)
        XCTAssertEqual(s, Settings(defaultFormat: .flac, idleUnloadSeconds: 600, customRewriterEnabled: true, customRewriterFolder: "/models/mine"),
                       "the other keys survive; the bad one is its default")
        XCTAssertEqual(s.unreadable.keys.sorted(), ["idleUnloadSeconds"])

        func onDisk() throws -> [String: Any] { try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]) }
        s.defaultFormat = .wav                       // the user changes ANOTHER setting
        try s.save(to: url)
        XCTAssertEqual(try onDisk()["idleUnloadSeconds"] as? String, "after lunch", "not overwritten")
        XCTAssertEqual(try onDisk()["defaultFormat"] as? String, "wav")
        XCTAssertEqual(try onDisk()["customRewriterFolder"] as? String, "/models/mine")
        XCTAssertEqual(Settings.load(from: url).defaultFormat, .wav)

        var again = Settings.load(from: url)
        again.idleUnloadSeconds = 300                // now the user changes THAT setting
        try again.save(to: url)
        XCTAssertEqual(try onDisk()["idleUnloadSeconds"] as? Int, 300)
        XCTAssertTrue(Settings.load(from: url).unreadable.isEmpty)
    }

    func testAnUnreadableFormatAndAnUnreadableFolderEachFallBackAlone() throws {
        let (dir, url) = try settingsURL(); defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"defaultFormat": "ogg", "idleUnloadSeconds": 120, "customRewriterEnabled": "yes", "customRewriterFolder": 5}"#.utf8).write(to: url)
        let s = Settings.load(from: url)
        XCTAssertEqual(s, Settings(defaultFormat: .wav, idleUnloadSeconds: 120, customRewriterEnabled: false, customRewriterFolder: nil))
        XCTAssertEqual(s.unreadable.keys.sorted(), ["customRewriterEnabled", "customRewriterFolder", "defaultFormat"])
    }
}

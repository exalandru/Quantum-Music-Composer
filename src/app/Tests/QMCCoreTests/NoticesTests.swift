import XCTest

/// The MiniMax-Music3 licence asks for its text in all copies: it is in THIRD-PARTY-NOTICES.md, and the build copies that file into the app.
final class NoticesTests: XCTestCase {
    private var root: URL {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        return url
    }

    func testTheNoticesCarryTheFullMiniMaxLicenceText() throws {
        let text = try String(contentsOf: root.appendingPathComponent("THIRD-PARTY-NOTICES.md"), encoding: .utf8)
        for needle in ["MiniMax-Music3 COMMUNITY LICENSE", "Copyright (c) 2026 MiniMax", "Exhibit A — Acceptable Use Policy",
                       "The above copyright notice and this permission notice shall be included in all copies"] {
            XCTAssertTrue(text.contains(needle), needle)
        }
    }

    func testTheBuildCopiesTheNoticesIntoTheApp() throws {
        let script = try String(contentsOf: root.appendingPathComponent("scripts/build-app.sh"), encoding: .utf8)
        XCTAssertTrue(script.contains(#"cp "$ROOT/THIRD-PARTY-NOTICES.md" "$APP/Contents/Resources/THIRD-PARTY-NOTICES.md""#))
    }
}

import AppKit
import SwiftUI
import XCTest
@testable import QMCCore
@testable import QMCUI

/// Rules that hold for every view, checked on the sources and on a rendered window.
@MainActor
final class RulesTests: XCTestCase {
    private var uiSources: [(String, String)] {
        let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/QMCUI")
        let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "swift" }.compactMap { u in (try? String(contentsOf: u, encoding: .utf8)).map { (u.lastPathComponent, $0) } }
    }

    func testNoBareButtonStylesAndNoGlyphIcons() {
        XCTAssertGreaterThan(uiSources.count, 5)
        // Unicode glyphs that stand in for icons (arrows, check marks, stars, play symbols, dingbats). Key labels
        // like ⌘ ↩ and the middle dot are not icons.
        let glyphs = CharacterSet(charactersIn: "▸▾▶◀▲▼✓✔✕✗✖★☆♥●○◉⏸⏵⏪⏩⌄⌃✎✏⚙☰≡↻↺→←↑↓")
        for (name, text) in uiSources {
            XCTAssertFalse(text.contains(".buttonStyle(.plain)"), "\(name) uses .plain: use .qmcPlain (pointing hand)")
            XCTAssertFalse(text.contains(".buttonStyle(.borderless)"), "\(name) uses .borderless")
            for (i, line) in text.components(separatedBy: "\n").enumerated() {
                let t = line.trimmingCharacters(in: .whitespaces)
                if t.hasPrefix("//") || t.hasPrefix("///") { continue }
                if line.unicodeScalars.contains(where: { glyphs.contains($0) }) {
                    XCTFail("\(name):\(i + 1) has a Unicode glyph that should be an SF Symbol: \(t)")
                }
            }
        }
    }

    /// One slider component for the whole app (filled track, small thumb): no native `Slider(` anywhere else.
    func testOnlyTheCustomSliderIsUsed() {
        for (name, text) in uiSources {
            for (i, line) in text.components(separatedBy: "\n").enumerated() where line.contains("Slider(") && !line.contains("QMCSlider") {
                XCTFail("\(name):\(i + 1) uses a native Slider: use QMCSlider")
            }
        }
    }

    func testEveryTapTargetHasThePointingHand() {
        for (name, text) in uiSources {
            let lines = text.components(separatedBy: "\n")
            for (i, line) in lines.enumerated() where (line.contains(".onTapGesture") || line.contains("SpatialTapGesture")) && !line.contains("// backdrop") {
                let window = lines[max(0, i - 12)...min(lines.count - 1, i + 3)].joined(separator: "\n")
                XCTAssertTrue(window.contains(".pointerCursor") || window.contains("horizontalResizeCursor"),
                              "\(name):\(i + 1) has a tap target without the pointing hand")
            }
            // Every Button is styled (its style carries the cursor).
            var idx = 0
            for (i, line) in lines.enumerated() where line.contains("Button {") || line.contains("Button(action") {
                idx += 1
                let window = lines[i...min(lines.count - 1, i + 30)].joined(separator: "\n")
                XCTAssertTrue(window.contains(".buttonStyle("), "\(name):\(i + 1) Button without a button style")
            }
        }
    }

    /// Renders the real window and measures every control: 32 or 28 pt, pointer on.
    func testRenderedControlsAreThirtyTwoOrTwentyEightPoints() async throws {
        _ = NSApplication.shared
        let root = try UISupport.tempRoot()
        let m = UISupport.model(root: root)
        m.ensureProject()
        try UISupport.addTrack(m, project: m.selectedProjectID!)
        m.hoveredTakeID = m.entries[0].takes[0].id
        m.hoveredEntryID = m.entries[0].id
        let win = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1440, height: 900), styleMask: [.titled], backing: .buffered, defer: false)
        win.contentView = NSHostingView(rootView: MainView(app: m))
        win.setFrame(NSRect(x: 0, y: 0, width: 1440, height: 900), display: true)
        win.orderFront(nil)
        try await Task.sleep(nanoseconds: 1_200_000_000)
        let recs = ControlFrameRegistry.shared.records.values.filter { ControlFrameRegistry.measuredKinds.contains($0.kind) }
        XCTAssertGreaterThan(recs.count, 15)
        for r in recs {
            XCTAssertTrue(ControlFrameRegistry.allowedHeights.contains(r.frame.height.rounded()), "\(r.kind) '\(r.label)' is \(r.frame.height) pt")
            if r.kind != "field" { XCTAssertTrue(r.pointer, "\(r.kind) '\(r.label)' has no pointing hand") }  // fields keep the I-beam
        }
        XCTAssertTrue(recs.contains { $0.label.hasPrefix("take.finder") }, "hover shows the take actions")
        win.contentView = NSView()
        win.orderOut(nil)
    }
}

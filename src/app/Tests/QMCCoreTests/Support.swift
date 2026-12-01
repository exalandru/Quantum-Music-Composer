import Foundation
import XCTest
@testable import QMCCore

/// Shared helpers. Tests NEVER touch the real data directory: every Store lives in a temporary root.
enum Support {
    static func tempDir(_ prefix: String = "qmc-test") throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func makeStore() throws -> (Store, URL) {
        let root = try tempDir("qmc-root")
        precondition(!root.path.contains("com.exalandru.qmc"), "tests must never use the real data root")
        return (try Store(paths: Paths(root: root)), root)
    }

    static func stubURL(for testCase: XCTestCase) throws -> URL {
        let products = Bundle(for: type(of: testCase)).bundleURL.deletingLastPathComponent()
        let url = products.appendingPathComponent("StubQMCEngine")
        guard FileManager.default.isExecutableFile(atPath: url.path) else {
            struct Missing: Error, CustomStringConvertible { var description: String }
            throw Missing(description: "StubQMCEngine not found at \(url.path)")
        }
        return url
    }

    static func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("fixtures/\(name)")
    }

    /// Runs `python3 script args…` and returns stdout.
    static func python(_ script: String, _ args: [String]) throws -> Data {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        p.arguments = [fixture(script).path] + args
        let out = Pipe()
        p.standardOutput = out
        try p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else { throw NSError(domain: "python", code: Int(p.terminationStatus)) }
        return data
    }

    /// A 16-bit mono PCM WAV: `values(i, n)` in -1…1.
    static func writeWAV(to url: URL, frames: Int, rate: Int = 8000, _ values: (Int, Int) -> Double) throws {
        var pcm = Data()
        for i in 0..<frames {
            let v = Int16(max(-1, min(1, values(i, frames))) * 32000)
            pcm.append(UInt8(truncatingIfNeeded: v)); pcm.append(UInt8(truncatingIfNeeded: v >> 8))
        }
        func le32(_ x: UInt32) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 4) }
        func le16(_ x: UInt16) -> Data { var v = x.littleEndian; return Data(bytes: &v, count: 2) }
        var h = Data("RIFF".utf8)
        h += le32(UInt32(36 + pcm.count)); h += Data("WAVEfmt ".utf8); h += le32(16); h += le16(1); h += le16(1)
        h += le32(UInt32(rate)); h += le32(UInt32(rate * 2)); h += le16(2); h += le16(16)
        h += Data("data".utf8); h += le32(UInt32(pcm.count))
        try (h + pcm).write(to: url)
    }

    static func draft(_ family: Family = .acestep, variant: String? = "turbo", prompt: String = "warm synth pad",
                      takes: Int = 1, lyrics: String = "") -> DraftRequest {
        DraftRequest(family: family, variant: variant, prompt: prompt, lyrics: lyrics, takes: takes)
    }

    /// Polls `condition` for up to `timeout` seconds.
    static func eventually(_ timeout: TimeInterval = 10, _ condition: () -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return condition()
    }
}

/// Thread-safe collector for event callbacks.
final class Box<T>: @unchecked Sendable {
    private var items: [T] = []
    private let lock = NSLock()
    func append(_ x: T) { lock.lock(); items.append(x); lock.unlock() }
    var all: [T] { lock.lock(); defer { lock.unlock() }; return items }
}

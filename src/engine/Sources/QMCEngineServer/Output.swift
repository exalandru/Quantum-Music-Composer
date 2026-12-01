import Darwin
import Foundation

/// stdout carries protocol lines only; everything else goes to stderr.
enum Out {
    private static let lock = NSLock()

    static func emit(_ o: [String: Any]) {
        guard let d = try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys, .withoutEscapingSlashes]) else { return }
        var line = d
        line.append(0x0A)
        lock.lock()
        defer { lock.unlock() }
        line.withUnsafeBytes { raw in
            var off = 0
            while off < raw.count {
                let n = Darwin.write(STDOUT_FILENO, raw.baseAddress! + off, raw.count - off)
                if n < 0 { if errno == EINTR { continue }; return }
                off += n
            }
        }
    }

    static func log(_ s: String) {
        FileHandle.standardError.write(Data((s + "\n").utf8))
    }
}

struct ProtoError: Error {
    let code: String  // busy | invalid | weights | runtime | internal
    let message: String
    init(_ code: String, _ message: String) {
        self.code = code
        self.message = message
    }
}

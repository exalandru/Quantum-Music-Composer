import Darwin
import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// Builds store-shaped job `weights` (file maps) from the converted DIRECTORIES the offline converter writes: test-only code (the engine
/// itself never lists a directory). Every file below a directory becomes `prefix + relative path`; `qmc-model.json` of the shared part and
/// the silence latent are mapped to the logical paths the store manifests use.
enum JobFixtures {
    static func files(_ dir: URL, prefix: String, rename: [String: String] = [:]) throws -> [String: String] {
        let m = try ModelFiles(directory: dir, prefix: "")
        var out: [String: String] = [:]
        for (rel, url) in m.map { out[rename[rel] ?? (prefix + rel)] = url.path }
        return out
    }

    static func entry(_ modelId: String, bits: Int, groupSize: Int = 64, variant: String? = nil, files: [String: String]) -> [String: Any] {
        ["modelId": modelId, "variant": variant ?? (bits == 0 ? "native" : "q\(bits)"), "bits": bits, "groupSize": bits == 0 ? 0 : groupSize, "files": files]
    }

    static func models(_ entries: [[String: Any]]) -> [String: Any] { ["models": entries] }

    /// acestep: a converted `dit` directory + the `shared` one (`qmc-model.json`, `condition/`, `text_encoder/`, `vae/`, `planner/`, `silence_latent.safetensors`).
    static func ace(variant: String, dit: URL, shared: URL, bits: Int = 8) throws -> [String: Any] {
        var f = try files(dit, prefix: "dit/")
        f.merge(try files(shared, prefix: "", rename: ["qmc-model.json": "shared/qmc-model.json", "silence_latent.safetensors": "silence_latent/silence_latent.safetensors"])) { $1 }
        return models([entry("acestep-15-xl-\(variant)", bits: bits, files: f)])
    }

    static func sa3(dit: URL, shared: URL, bits: Int = 8) throws -> [String: Any] {
        var f = try files(dit, prefix: "dit/")
        f.merge(try files(shared, prefix: "", rename: ["qmc-model.json": "shared/qmc-model.json"])) { $1 }
        return models([entry("sa3-medium", bits: bits, files: f)])
    }

    /// heartmula: `lm` (with its `tokenizer.json`, which becomes the `heartmula-tokenizer` model) + `codec`.
    static func heart(lm: URL, codec: URL, bits: Int = 8) throws -> [String: Any] {
        var f = try files(lm, prefix: "lm/")
        let tok = f.removeValue(forKey: "lm/tokenizer.json")
        f.removeValue(forKey: "lm/gen_config.json")
        f.merge(try files(codec, prefix: "codec/")) { $1 }
        return models([entry("heartmula-3b", bits: bits, files: f), entry("heartmula-tokenizer", bits: 0, variant: "native", files: tok.map { ["tokenizer/tokenizer.json": $0] } ?? [:])])
    }

    /// the rewriter: a flat snapshot directory (`config.json`, `*.safetensors`, `model.safetensors.index.json`, `tokenizer*.json`, …).
    static func stylus(flat dir: URL, bits: Int = 8) throws -> [String: Any] {
        var f: [String: String] = [:]
        for (rel, url) in try ModelFiles(directory: dir, recursive: false).map {
            if rel == "config.json" || rel.hasSuffix(".safetensors") || rel == "model.safetensors.index.json" { f["model/" + rel] = url.path }
            else if rel.hasPrefix("tokenizer") || rel == "chat_template.jinja" || rel == "generation_config.json" || rel == "processor_config.json" { f["tokenizer/" + rel] = url.path }
        }
        return models([entry("stylus-4b", bits: bits, files: f)])
    }

    /// A well-formed `weights` naming files that do not exist: passes parsing, fails on the first file the family needs.
    static func placeholder(_ ids: String...) -> [String: Any] {
        models(ids.map { entry($0, bits: 8, files: ["dit/config.json": "/nonexistent/\($0)/config.json", "lm/qmc-model.json": "/nonexistent/\($0)/qmc.json", "tokenizer.json": "/nonexistent/tok.json"]) })
    }

    static func jobWeights(_ weights: [String: Any]) throws -> JobWeights {
        guard case .models(let jw) = try WeightsSpec.parse(weights) else { throw QMCError.invalid("not a models form") }
        return jw
    }
}

extension TestSupport {
    /// Where converted fixtures live (scratch; the owner deletes it later). `QMC_CONVERTED_ROOT` overrides.
    static var convertedRoot: URL {
        URL(fileURLWithPath: env["QMC_CONVERTED_ROOT"] ?? "$QUANTUM_DEV_DATA/QMC/converted/fixtures", isDirectory: true)
    }

    static func sources(_ variant: String) throws -> ConvertSources {
        guard let planner = snapshot("ACE-Step/acestep-5Hz-lm-4B") else { throw XCTSkip("acestep-5Hz-lm-4B not downloaded under \(hub.path)") }
        return ConvertSources(root: try bundle(), dit: try self.variant(variant), planner: planner)
    }

    /// `<root>/<variant><bits>/{dit,shared}`: converted once and reused by every test (and by the next run).
    static func converted(_ variant: String, bits: Int, part: ConvertPart) throws -> URL {
        let dir = convertedRoot.appendingPathComponent("\(variant)\(bits)").appendingPathComponent(part.rawValue)
        if FileManager.default.fileExists(atPath: dir.appendingPathComponent(QMCModelManifest.fileName).path) { return dir }
        let free = (try? FileManager.default.attributesOfFileSystem(forPath: convertedRoot.deletingLastPathComponent().path)[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
        if free < 60_000_000_000 { throw XCTSkip("less than 60 GB free on the converted volume") }
        try FileManager.default.createDirectory(at: dir.deletingLastPathComponent(), withIntermediateDirectories: true)
        let r = try QMCConverter.convert(
            ConvertRequest(variant: ACEVariant(rawValue: variant)!, sources: try sources(variant), bits: bits, out: dir, part: part))
        print("CONVERT \(variant) \(bits) bit \(part.rawValue): \(r.bytes) bytes in \(String(format: "%.1f", r.seconds)) s, MLX peak \(String(format: "%.2f", r.peakMemoryGB)) GB")
        return dir
    }

    /// `qmc-engine`, built next to the test bundle (`make test-engine` builds the product first).
    static func engineBinary() throws -> URL {
        if let p = env["QMC_ENGINE_BIN"] { return URL(fileURLWithPath: p) }
        let bundleDir = Bundle(for: EngineProcess.self).bundleURL.deletingLastPathComponent()
        let url = bundleDir.appendingPathComponent("qmc-engine")
        guard FileManager.default.isExecutableFile(atPath: url.path) else {
            throw XCTSkip("qmc-engine not built at \(url.path) (swift build --product qmc-engine)")
        }
        return url
    }
}

/// The real `qmc-engine --serve` over pipes. stdout lines are collected as they arrive; stderr goes to a log file.
final class EngineProcess {
    private let process = Process()
    private let stdinPipe = Pipe()
    private let stdoutPipe = Pipe()
    private let cond = NSCondition()
    private(set) var events: [[String: Any]] = []
    private(set) var badLines: [String] = []
    private var buffer = Data()
    private var finished = false
    let logURL: URL

    var pid: Int32 { process.processIdentifier }
    var isRunning: Bool { process.isRunning }

    init(arguments: [String] = ["--serve"], env extra: [String: String] = [:]) throws {
        let bin = try TestSupport.engineBinary()
        process.executableURL = bin
        process.arguments = arguments
        var env = ProcessInfo.processInfo.environment
        env["QMC_MLX_METALLIB"] = TestSupport.env["QMC_MLX_METALLIB"]
            ?? TestSupport.repoRoot.appendingPathComponent("build/goldens-venv/lib/python3.12/site-packages/mlx/lib/mlx.metallib").path
        for (k, v) in extra { env[k] = v }
        process.environment = env
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        logURL = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-engine-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        process.standardError = try FileHandle(forWritingTo: logURL)
        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            self?.ingest(d)
        }
        try process.run()
    }

    private func ingest(_ d: Data) {
        cond.lock()
        defer { cond.unlock() }
        if d.isEmpty { finished = true; cond.broadcast(); return }
        buffer.append(d)
        while let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer[buffer.startIndex ..< nl]
            buffer.removeSubrange(buffer.startIndex ... nl)
            if let o = (try? JSONSerialization.jsonObject(with: Data(line))) as? [String: Any], o["event"] is String {
                events.append(o)
            } else {
                badLines.append(String(decoding: line, as: UTF8.self))
            }
        }
        cond.broadcast()
    }

    func send(_ o: [String: Any]) {
        let d = try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys])
        send(raw: String(decoding: d, as: UTF8.self))
    }

    func send(raw: String) {
        var line = Data(raw.utf8)
        line.append(0x0A)
        try? stdinPipe.fileHandleForWriting.write(contentsOf: line)
    }

    func closeStdin() { try? stdinPipe.fileHandleForWriting.close() }

    /// Waits until `pred` holds for an event at index >= `from`; returns its index.
    @discardableResult
    func wait(from: Int = 0, timeout: TimeInterval = 120, _ pred: ([String: Any]) -> Bool) -> Int? {
        let deadline = Date().addingTimeInterval(timeout)
        cond.lock()
        defer { cond.unlock() }
        var i = from
        while true {
            while i < events.count {
                if pred(events[i]) { return i }
                i += 1
            }
            if finished || !cond.wait(until: deadline) { return nil }
        }
    }

    func snapshot() -> [[String: Any]] { cond.lock(); defer { cond.unlock() }; return events }

    func waitExit(timeout: TimeInterval) -> Int32? {
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline { usleep(20_000) }
        return process.isRunning ? nil : process.terminationStatus
    }

    func kill() { if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) } }
    deinit { kill() }

    var stderrLog: String { (try? String(contentsOf: logURL, encoding: .utf8)) ?? "" }
}

func eventName(_ e: [String: Any]) -> String { e["event"] as? String ?? "" }
let terminalEvents: Set<String> = ["done", "cancelled", "error", "converted"]

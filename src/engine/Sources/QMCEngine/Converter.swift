import Darwin
import Foundation
import MLX

// MARK: - Request / result

public enum ConvertPart: String { case dit, shared, all }

/// Where the official snapshots are. `dit` is the variant snapshot (`acestep-v15-xl-turbo|sft`): its `decoder.*` becomes the
/// `dit` part, its condition side (identical in both variants) and `silence_latent.pt` go to `shared`. `root` is the
/// `Ace-Step1.5` bundle (`vae/`, `Qwen3-Embedding-0.6B/`), `planner` the `acestep-5Hz-lm-4B` snapshot.
public struct ConvertSources {
    public var root: URL?
    public var dit: URL?
    public var planner: URL?
    /// Repository -> revision; derived from the `snapshots/<revision>` directory names when absent.
    public var revisions: [String: String] = [:]
    public init(root: URL? = nil, dit: URL? = nil, planner: URL? = nil, revisions: [String: String] = [:]) {
        self.root = root
        self.dit = dit
        self.planner = planner
        self.revisions = revisions
    }
}

public struct ConvertRequest {
    public var variant: ACEVariant
    public var sources: ConvertSources
    public var bits: Int
    public var out: URL
    public var part: ConvertPart
    public init(variant: ACEVariant, sources: ConvertSources, bits: Int, out: URL, part: ConvertPart) {
        self.variant = variant
        self.sources = sources
        self.bits = bits
        self.out = out
        self.part = part
    }
}

public struct ConvertProgress {
    public let component: String
    public let tensor: Int
    public let tensors: Int
    public let bytesWritten: Int
}

public struct ConvertResult {
    public let out: URL
    public let bytes: Int
    public let seconds: Double
    public let peakMemoryGB: Double
    /// Kernel lifetime peak of `phys_footprint` of the process.
    public let peakFootprintGB: Double
}

// MARK: - Converter

/// Official snapshot -> MLX affine prequantized directory, tensor by tensor: each tensor is read lazily, cast, quantized,
/// evaluated and parked in a ~1 GB output buffer that is written as one shard. Peak RAM is a few GB whatever the checkpoint size.
public enum QMCConverter {
    static let shardBytes = 1_000_000_000
    static let auxNames: Set<String> = [
        "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json",
        "special_tokens_map.json", "chat_template.jinja", "generation_config.json",
    ]

    enum DTypePolicy { case keep, bf16ExceptTimeEmbed }

    struct Component {
        let name: String
        let subdir: String  // relative to the part directory ("" = the part directory itself)
        let files: [URL]
        let outputPrefix: String  // output shard name prefix
        let select: (String) -> Bool
        let quantize: (String, [Int]) -> Bool
        let dtype: DTypePolicy
        let aux: [URL]
    }

    public static func revision(of snapshot: URL) -> String {
        let r = snapshot.resolvingSymlinksInPath()
        return r.deletingLastPathComponent().lastPathComponent == "snapshots" ? r.lastPathComponent : "unknown"
    }

    static func dtypeName(_ d: DType) -> String {
        switch d {
        case .bfloat16: return "BF16"
        case .float32: return "F32"
        case .float16: return "F16"
        case .uint32: return "U32"
        default: return "\(d)"
        }
    }

    static func auxFiles(_ dir: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).filter { auxNames.contains($0) }.sorted().map { dir.appendingPathComponent($0) }
    }

    /// One tensor straight from the file (the checkpoint is never loaded as a whole).
    static func readTensor(_ h: FileHandle, _ header: SafetensorsHeader, _ e: SafetensorsHeader.Entry, file: URL) throws -> MLXArray {
        let dt: DType
        switch e.dtype {
        case "F32": dt = .float32
        case "BF16": dt = .bfloat16
        case "F16": dt = .float16
        case "I32": dt = .int32
        case "U32": dt = .uint32
        default: throw QMCError.weights("tensor \(e.name) has unsupported dtype \(e.dtype): \(file.path)")
        }
        // `pread` into our own buffer: FileHandle.read hands back autoreleased NSData that piles up in a long loop.
        var bytes = [UInt8](repeating: 0, count: e.byteCount)
        let off = off_t(header.dataStart + e.begin)
        var got = 0
        while got < e.byteCount {
            let n = bytes.withUnsafeMutableBytes { pread(h.fileDescriptor, $0.baseAddress! + got, e.byteCount - got, off + off_t(got)) }
            if n < 0 && errno == EINTR { continue }
            if n <= 0 { throw QMCError.weights("weights file truncated while reading \(e.name): \(file.path)") }
            got += n
        }
        return bytes.withUnsafeBytes { MLXArray(Data(bytes: $0.baseAddress!, count: $0.count), e.shape, dtype: dt) }
    }

    /// Validates the sources (throws `.weights` naming the file) and returns the components of one part.
    static func components(for part: ConvertPart, _ r: ConvertRequest) throws -> [Component] {
        let s = r.sources
        switch part {
        case .dit:
            guard let dit = s.dit else { throw QMCError.invalid("convert dit needs weights.dit (the variant snapshot)") }
            let files = try validateSafetensors(in: dit)
            return [Component(
                name: "dit", subdir: "", files: files, outputPrefix: "model", select: { $0.hasPrefix("decoder.") },
                quantize: QuantRules.dit, dtype: .bf16ExceptTimeEmbed, aux: auxFiles(dit).filter { $0.lastPathComponent == "config.json" })]
        case .shared:
            guard let root = s.root, let dit = s.dit, let planner = s.planner else {
                throw QMCError.invalid("convert shared needs weights.root (Ace-Step1.5 bundle), weights.dit (a variant snapshot) and weights.planner")
            }
            let te = root.appendingPathComponent("Qwen3-Embedding-0.6B")
            let vae = root.appendingPathComponent("vae")
            let teFiles = try validateSafetensors(in: te)
            let vaeFiles = try validateSafetensors(in: vae)
            let condFiles = try validateSafetensors(in: dit)
            let plannerFiles = try validateSafetensors(in: planner)
            guard FileManager.default.fileExists(atPath: dit.appendingPathComponent("silence_latent.pt").path) else {
                throw QMCError.weights("silence latent missing: \(dit.appendingPathComponent("silence_latent.pt").path)")
            }
            return [
                Component(name: "text_encoder", subdir: "text_encoder", files: teFiles, outputPrefix: "model", select: { _ in true },
                          quantize: { _, _ in false }, dtype: .keep, aux: auxFiles(te)),
                Component(name: "condition", subdir: "condition", files: condFiles, outputPrefix: "model",
                          select: { $0.hasPrefix("encoder.") || $0.hasPrefix("detokenizer.") || $0.hasPrefix("tokenizer.quantizer.") || $0 == "null_condition_emb" },
                          quantize: QuantRules.condition, dtype: .keep, aux: auxFiles(dit).filter { $0.lastPathComponent == "config.json" }),
                Component(name: "vae", subdir: "vae", files: vaeFiles, outputPrefix: "diffusion_pytorch_model", select: { !$0.hasPrefix("encoder.") },
                          quantize: { _, _ in false }, dtype: .keep, aux: auxFiles(vae)),
                Component(name: "planner", subdir: "planner", files: plannerFiles, outputPrefix: "model", select: { _ in true },
                          quantize: QuantRules.qwen, dtype: .keep, aux: auxFiles(planner)),
            ]
        case .all:
            return []
        }
    }

    public static func convert(
        _ r: ConvertRequest, progress: @escaping (ConvertProgress) -> Void = { _ in }, isCancelled: @escaping () -> Bool = { false }
    ) throws -> ConvertResult {
        guard [8, 6, 4].contains(r.bits) else { throw QMCError.invalid("bits must be 8, 6 or 4") }
        let fm = FileManager.default
        if fm.fileExists(atPath: r.out.path) { throw QMCError.invalid("output already exists: \(r.out.path)") }
        let t0 = Date()
        Memory.peakMemory = 0
        // freed Metal buffers are cached up to the limit: without a small one the cache holds as much as the checkpoint
        let previousCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 256 << 20
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }
        // validate everything before anything is created
        let parts: [ConvertPart] = r.part == .all ? [.dit, .shared] : [r.part]
        var plans: [(ConvertPart, [Component])] = []
        for p in parts { plans.append((p, try components(for: p, r))) }
        let partial = URL(fileURLWithPath: r.out.path + ".partial")
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        var ok = false
        defer { if !ok { try? fm.removeItem(at: partial) } }

        // total tensor count for progress
        var total = 0
        for (_, comps) in plans {
            for c in comps {
                for f in c.files { total += try SafetensorsHeader.read(f).entries.filter { c.select($0.name) }.count }
                if c.name == "condition" { total += 1 }
            }
        }
        var done = 0
        var bytes = 0
        var revisions: [String: String] = [:]
        if let d = r.sources.dit { revisions[r.variant == .turbo ? "acestep-v15-xl-turbo" : "acestep-v15-xl-sft"] = r.sources.revisions["dit"] ?? revision(of: d) }
        if let d = r.sources.root { revisions["Ace-Step1.5"] = r.sources.revisions["root"] ?? revision(of: d) }
        if let d = r.sources.planner { revisions["acestep-5Hz-lm-4B"] = r.sources.revisions["planner"] ?? revision(of: d) }
        func cancelCheck() throws { if isCancelled() { throw QMCError.cancelled } }

        for (part, comps) in plans {
            let partDir = r.part == .all ? partial.appendingPathComponent(part.rawValue) : partial
            try fm.createDirectory(at: partDir, withIntermediateDirectories: true)
            var manifest = QMCModelManifest(
                family: "acestep", variant: part == .dit ? r.variant.rawValue : nil, part: part.rawValue, bits: r.bits,
                group: QuantRules.groupSize, sourceRevision: revisions, files: [], tensors: [], createdBy: "qmc-engine convert")
            for c in comps {
                let dir = c.subdir.isEmpty ? partDir : partDir.appendingPathComponent(c.subdir)
                try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                for a in c.aux {
                    let dst = dir.appendingPathComponent(a.lastPathComponent)
                    try Data(contentsOf: a.resolvingSymlinksInPath()).write(to: dst)
                }
                var pending: [String: MLXArray] = [:]
                var pendingBytes = 0
                var shardIndex = 0
                var pendingEntries: [QMCModelManifest.TensorEntry] = []
                let rel = { (n: String) in c.subdir.isEmpty ? n : c.subdir + "/" + n }
                func flush() throws {
                    guard !pending.isEmpty else { return }
                    shardIndex += 1
                    let name = String(format: "%@-%05d.safetensors", c.outputPrefix, shardIndex)
                    let url = dir.appendingPathComponent(name)
                    try save(arrays: pending, metadata: ["format": "mlx"], url: url)
                    let size = (try fm.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
                    bytes += size
                    manifest.files.append(.init(name: rel(name), bytes: size))
                    for var e in pendingEntries { e.file = rel(name); manifest.tensors.append(e) }
                    pendingEntries.removeAll()
                    pending.removeAll()
                    pendingBytes = 0
                    Memory.clearCache()
                }
                for f in c.files {
                    let header = try SafetensorsHeader.read(f)
                    let handle = try FileHandle(forReadingFrom: f)
                    defer { try? handle.close() }
                    for e in header.entries where c.select(e.name) {
                        try cancelCheck()
                        var a = try readTensor(handle, header, e, file: f)
                        let isFloat = a.dtype == .float32 || a.dtype == .bfloat16 || a.dtype == .float16
                        var didQuantize = false
                        if isFloat {
                            if c.dtype == .bf16ExceptTimeEmbed, !e.name.hasPrefix("decoder.time_embed"), a.dtype != .bfloat16 { a = a.asType(.bfloat16) }
                            if c.quantize(e.name, e.shape) {
                                let (wq, sc, bi) = quantized(a.asType(.bfloat16), groupSize: QuantRules.groupSize, bits: r.bits)
                                let base = String(e.name.dropLast(".weight".count))
                                let sc16 = sc.asType(.bfloat16), bi16 = bi!.asType(.bfloat16)
                                eval(wq, sc16, bi16)
                                for (k, v) in [(e.name, wq), (base + ".scales", sc16), (base + ".biases", bi16)] {
                                    pending[k] = v
                                    pendingBytes += v.nbytes
                                    pendingEntries.append(.init(name: k, file: "", dtype: dtypeName(v.dtype), shape: v.shape, quantized: true))
                                }
                                didQuantize = true
                            }
                        }
                        if !didQuantize {
                            eval(a)
                            pending[e.name] = a
                            pendingBytes += a.nbytes
                            pendingEntries.append(.init(name: e.name, file: "", dtype: dtypeName(a.dtype), shape: a.shape, quantized: false))
                        }
                        done += 1
                        progress(ConvertProgress(component: c.name, tensor: done, tensors: total, bytesWritten: bytes + pendingBytes))
                        if pendingBytes >= shardBytes { try cancelCheck(); try flush() }
                    }
                }
                try flush()
                if c.name == "condition", let dit = r.sources.dit {
                    try cancelCheck()
                    let sil = try TorchSilenceLatent.read(dit.appendingPathComponent("silence_latent.pt"))
                    let url = partDir.appendingPathComponent("silence_latent.safetensors")
                    try save(arrays: ["silence_latent": sil], metadata: ["format": "mlx"], url: url)
                    let size = (try fm.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
                    bytes += size
                    manifest.files.append(.init(name: "silence_latent.safetensors", bytes: size))
                    manifest.tensors.append(.init(name: "silence_latent", file: "silence_latent.safetensors", dtype: "F32", shape: sil.shape, quantized: false))
                    done += 1
                    progress(ConvertProgress(component: "silence_latent", tensor: done, tensors: total, bytesWritten: bytes))
                }
            }
            manifest.tensors.sort { ($0.file, $0.name) < ($1.file, $1.name) }
            try manifest.write(to: partDir)
        }
        if r.part == .all {
            let top = QMCModelManifest(
                family: "acestep", variant: r.variant.rawValue, part: "all", bits: r.bits, group: QuantRules.groupSize,
                sourceRevision: revisions, files: [], tensors: [], createdBy: "qmc-engine convert")
            try top.write(to: partial)
        }
        try cancelCheck()
        try fm.createDirectory(at: r.out.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: partial, to: r.out)
        ok = true
        return ConvertResult(out: r.out, bytes: bytes, seconds: Date().timeIntervalSince(t0), peakMemoryGB: Double(Memory.peakMemory) / 1e9, peakFootprintGB: lifetimePeakFootprintGB())
    }
}

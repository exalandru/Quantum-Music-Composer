import Darwin
import Foundation
import MLX

// The official MiniMax Music 3 snapshot (`MiniMaxAI/MiniMax-Music3`, diffusers layout) -> the published MLX layout, tensor by tensor like
// `HeartConverter` (nothing is loaded as a whole; the 17 GB LM streams through):
//
//   lm/       model-NNNNN.safetensors + config.json + qmc-model.json   layers' Linears quantized; embeddings, norms, q/k-norm and the head bf16;
//                                                                       `lm_head.weight` sliced to the 16 385 rows the sampler can see (exact)
//   depth/    same (shared by every variant, see `depthMinBits`)                                                     the 4 layers' Linears quantized (when the rules say so); the residual-code
//                                                                       table, projection, position table, heads, norms bf16
//   dit/      same                                                      the 36 blocks' Linears quantized; norms, biases, the time path, the 1x1 convs,
//                                                                       proj_in / proj_out fp32
//   cond/     condition encoder, fp32 (25 M parameters)
//   vocoder/  Flow-VAE decoder, fp32, weight norm kept (folded at load, in fp32)
//   tokenizer/ tokenizer.json + tokenizer_config.json
//
// `variant` = lm + dit (one folder set per precision); `shared` = depth + cond + vocoder + tokenizer (identical for every precision: the depth decoder is
// quantized at 8 bits in all of them).
// Rules and their measurements: PORT-NOTES.md "MiniMax Music 3 quantization".

public enum MiniMaxPart: String { case variant, shared, all }

/// Which Linears are affine-quantized (group 64). Everything not named here keeps the storage dtype of its part.
public struct MiniMaxRules {
    public var quantizeLM = true
    public var quantizeDepth = true
    public var quantizeDiT = true
    /// The depth decoder is quantized at no FEWER than this many bits whatever the variant (a 6- or 4-bit variant keeps it at 8) (measured, PORT-NOTES: 8 bits move its hidden states by
    /// 0.49x and its logits by 0.20x the reference's own bf16 rounding, 6 bits by 1.5x / 0.63x, 4 bits by 6.4x / 2.6x; its hidden states condition the
    /// DiT directly and its codes are sampled, for 0.6 GB of saving at most).
    public var depthMinBits = 8
    /// The DiT blocks are quantized at no fewer than this many bits. Measured (velocity rms vs the fp32 goldens, as a multiple of the reference's own
    /// bf16 rounding): 8 bits 0.17-0.29x, 6 bits 0.54-0.80x, 4 bits 2.0-3.3x (for 0.6 GB of saving, which the 4-bit variant does not take).
    public var ditMinBits = 6
    public static var current = MiniMaxRules()
    public init() {}

    func lm(_ name: String, _ shape: [Int]) -> Bool {
        quantizeLM && name.hasPrefix("model.layers.") && QuantRules.isLinearWeight(name, shape)
    }

    func depth(_ name: String, _ shape: [Int]) -> Bool {
        quantizeDepth && name.hasPrefix("layers.") && QuantRules.isLinearWeight(name, shape)
    }

    func dit(_ name: String, _ shape: [Int]) -> Bool {
        quantizeDiT && name.hasPrefix("transformer_blocks.") && QuantRules.isLinearWeight(name, shape)
    }
}

public struct MiniMaxConvertRequest {
    /// `MiniMaxAI/MiniMax-Music3` snapshot (`language_model/`, `rvq_depth_decoder/`, `transformer/`, `condition_encoder/`, `vocoder/`, `tokenizer/`).
    public var snapshot: URL
    /// 8, 6 or 4 for `variant` / `all`; unused by `shared`.
    public var bits: Int
    public var out: URL
    public var part: MiniMaxPart
    public var revisions: [String: String] = [:]
    public var rules = MiniMaxRules.current
    public init(snapshot: URL, bits: Int, out: URL, part: MiniMaxPart) {
        self.snapshot = snapshot
        self.bits = bits
        self.out = out
        self.part = part
    }
}

public enum MiniMaxConverter {
    enum Storage { case bf16, fp32, quantize }

    struct Plan {
        let name: String  // output sub-folder = convert_progress component = QMCModelManifest.part
        let source: String  // snapshot sub-folder
        let bits: Int  // quantization bits of this part's Linears
        let aux: [String]  // files copied as they are (from `source`)
        let copyOnly: Bool  // tokenizer: no tensors
        /// output tensor name, storage for a source tensor (nil = drop)
        let classify: (String, [Int]) -> Storage
    }

    static func plans(_ r: MiniMaxConvertRequest) -> [Plan] {
        let rules = r.rules
        let variant = [
            Plan(name: "lm", source: "language_model", bits: r.bits, aux: ["config.json"], copyOnly: false, classify: { n, s in rules.lm(n, s) ? .quantize : .bf16 }),
            Plan(name: "dit", source: "transformer", bits: max(r.bits, rules.ditMinBits), aux: ["config.json"], copyOnly: false, classify: { n, s in rules.dit(n, s) ? .quantize : .fp32 }),
        ]
        let shared = [
            Plan(name: "depth", source: "rvq_depth_decoder", bits: max(r.bits, rules.depthMinBits), aux: ["config.json"], copyOnly: false, classify: { n, s in rules.depth(n, s) ? .quantize : .bf16 }),
            Plan(name: "cond", source: "condition_encoder", bits: 0, aux: ["config.json"], copyOnly: false, classify: { _, _ in .fp32 }),
            Plan(name: "vocoder", source: "vocoder", bits: 0, aux: ["config.json"], copyOnly: false, classify: { _, _ in .fp32 }),
            Plan(name: "tokenizer", source: "tokenizer", bits: 0, aux: ["tokenizer.json", "tokenizer_config.json"], copyOnly: true, classify: { _, _ in .fp32 }),
        ]
        switch r.part {
        case .variant: return variant
        case .shared: return shared
        case .all: return variant + shared
        }
    }

    /// One tensor straight from the file. F64 (none in the official files today) is read as Double and rounded to fp32 once.
    static func read(_ h: FileHandle, _ header: SafetensorsHeader, _ e: SafetensorsHeader.Entry, file: URL) throws -> MLXArray {
        guard e.dtype == "F64" else { return try QMCConverter.readTensor(h, header, e, file: file) }
        var bytes = [UInt8](repeating: 0, count: e.byteCount)
        let off = off_t(header.dataStart + e.begin)
        var got = 0
        while got < e.byteCount {
            let n = bytes.withUnsafeMutableBytes { pread(h.fileDescriptor, $0.baseAddress! + got, e.byteCount - got, off + off_t(got)) }
            if n < 0 && errno == EINTR { continue }
            if n <= 0 { throw QMCError.weights("weights file truncated while reading \(e.name): \(file.path)") }
            got += n
        }
        let doubles = bytes.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
        return MLXArray(doubles.map { Float($0) }, e.shape)
    }

    /// The tensors of one snapshot folder, in file order: `(file, entry)` per tensor, validated (a truncated shard is found before any work).
    static func sourceFiles(_ dir: URL) throws -> [URL] { try validateSafetensors(in: dir) }

    public static func convert(
        _ r: MiniMaxConvertRequest, progress: @escaping (ConvertProgress) -> Void = { _ in }, isCancelled: @escaping () -> Bool = { false }
    ) throws -> ConvertResult {
        if r.part != .shared { guard [8, 6, 4].contains(r.bits) else { throw QMCError.invalid("bits must be 8, 6 or 4") } }
        let fm = FileManager.default
        if fm.fileExists(atPath: r.out.path) { throw QMCError.invalid("output already exists: \(r.out.path)") }
        let t0 = Date()
        Memory.peakMemory = 0
        let previousCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 256 << 20
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }
        let plans = plans(r)
        // validate everything first
        var sources: [String: [URL]] = [:]
        for p in plans {
            let dir = r.snapshot.appendingPathComponent(p.source, isDirectory: true)
            for a in p.aux where !fm.fileExists(atPath: dir.appendingPathComponent(a).path) { throw QMCError.weights("\(a) missing: \(dir.path)") }
            if !p.copyOnly { sources[p.name] = try sourceFiles(dir) }
        }
        try MiniMaxLMConfig.load(r.snapshot.appendingPathComponent("language_model/config.json"))
        try MiniMaxDepthDecoder.validate(config: r.snapshot.appendingPathComponent("rvq_depth_decoder/config.json"))

        let partial = URL(fileURLWithPath: r.out.path + ".partial")
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        var ok = false
        defer { if !ok { try? fm.removeItem(at: partial) } }

        let revision = QMCConverter.revision(of: r.snapshot)
        let revisions = r.revisions.isEmpty ? ["MiniMaxAI/MiniMax-Music3": revision] : r.revisions

        var total = 0
        for p in plans where !p.copyOnly {
            for f in sources[p.name]! { total += try SafetensorsHeader.read(f).entries.count }
        }
        var done = 0, bytes = 0
        func cancelCheck() throws { if isCancelled() { throw QMCError.cancelled } }

        for p in plans {
            let partDir = partial.appendingPathComponent(p.name, isDirectory: true)
            try fm.createDirectory(at: partDir, withIntermediateDirectories: true)
            for a in p.aux {
                let src = r.snapshot.appendingPathComponent(p.source).appendingPathComponent(a)
                try Data(contentsOf: src.resolvingSymlinksInPath()).write(to: partDir.appendingPathComponent(a))
            }
            if p.copyOnly { continue }
            var anyQuantized = false
            var manifest = QMCModelManifest(
                family: "minimax3", variant: nil, part: p.name, bits: 0, group: QuantRules.groupSize, sourceRevision: revisions, files: [], tensors: [],
                createdBy: "qmc-engine convert")
            var pending: [String: MLXArray] = [:]
            var pendingBytes = 0, shardIndex = 0
            var pendingEntries: [QMCModelManifest.TensorEntry] = []
            func flush() throws {
                guard !pending.isEmpty else { return }
                shardIndex += 1
                let name = String(format: "model-%05d.safetensors", shardIndex)
                let url = partDir.appendingPathComponent(name)
                try save(arrays: pending, metadata: ["format": "mlx"], url: url)
                let size = (try fm.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
                bytes += size
                manifest.files.append(.init(name: name, bytes: size))
                for var e in pendingEntries { e.file = name; manifest.tensors.append(e) }
                pendingEntries.removeAll()
                pending.removeAll()
                pendingBytes = 0
                Memory.clearCache()
            }
            func park(_ name: String, _ a: MLXArray, quantized q: Bool) {
                pending[name] = a
                pendingBytes += a.nbytes
                pendingEntries.append(.init(name: name, file: "", dtype: QMCConverter.dtypeName(a.dtype), shape: a.shape, quantized: q))
            }
            func emit(_ name: String, _ a: MLXArray, _ storage: Storage) throws {
                switch storage {
                case .quantize:
                    let (wq, sc, bi) = quantized(a, groupSize: QuantRules.groupSize, bits: p.bits)
                    let base = String(name.dropLast(".weight".count))
                    let sc16 = sc.asType(.bfloat16), bi16 = bi!.asType(.bfloat16)
                    eval(wq, sc16, bi16)
                    park(name, wq, quantized: true)
                    park(base + ".scales", sc16, quantized: true)
                    park(base + ".biases", bi16, quantized: true)
                    anyQuantized = true
                case .bf16, .fp32:
                    let store: DType = storage == .bf16 ? .bfloat16 : .float32
                    let c = a.dtype == store ? a : a.asType(store)
                    eval(c)
                    park(name, c, quantized: false)
                }
                done += 1
                progress(ConvertProgress(component: p.name, tensor: done, tensors: total, bytesWritten: bytes + pendingBytes))
            }

            for file in sources[p.name]! {
                let header = try SafetensorsHeader.read(file)
                let handle = try FileHandle(forReadingFrom: file)
                defer { try? handle.close() }
                for e in header.entries {
                    try cancelCheck()
                    guard ["F32", "BF16", "F16", "F64"].contains(e.dtype) else { throw QMCError.weights("tensor \(e.name) has dtype \(e.dtype): \(file.path)") }
                    var a = try read(handle, header, e, file: file)
                    var storage = p.classify(e.name, e.shape)
                    if p.name == "lm" && e.name == "lm_head.weight" {
                        // exactly the rows the sampler can see (everything else is masked to -inf): 16 385 x 4096
                        guard e.shape.count == 2, e.shape[0] >= MiniMaxAR.audioCodeOffset + MiniMaxAR.semanticVocab else { throw QMCError.shape("lm_head \(e.shape)") }
                        a = contiguous(take(a, MLXArray(MiniMaxAR.allowedIDs), axis: 0))
                        storage = .bf16
                    }
                    try emit(e.name, a, storage)
                    if pendingBytes >= QMCConverter.shardBytes { try cancelCheck(); try flush() }
                }
            }
            try flush()
            manifest.bits = anyQuantized ? p.bits : 0
            manifest.tensors.sort { ($0.file, $0.name) < ($1.file, $1.name) }
            try manifest.write(to: partDir)
        }
        try cancelCheck()
        try fm.createDirectory(at: r.out.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: partial, to: r.out)
        ok = true
        return ConvertResult(out: r.out, bytes: bytes, seconds: Date().timeIntervalSince(t0), peakMemoryGB: Double(Memory.peakMemory) / 1e9, peakFootprintGB: lifetimePeakFootprintGB())
    }
}

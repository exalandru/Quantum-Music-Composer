import Darwin
import Foundation
import MLX
import MLXNN

// Official HeartMuLa snapshots -> MLX directories (`lm`, `codec`), tensor by tensor like `SA3Converter` / `QMCConverter`. Rules per module in
// PORT-NOTES.md ("P7a"), measured by HeartQuantMeasureTests.

public enum HeartPart: String { case lm, codec, all }

public struct HeartConvertRequest {
    /// `HeartMuLa/HeartMuLa-oss-3B-happy-new-year` snapshot.
    public var mula: URL
    /// `HeartMuLa/HeartCodec-oss-20260123` snapshot.
    public var codec: URL
    /// `HeartMuLa/HeartMuLaGen` snapshot (`tokenizer.json`, `gen_config.json`).
    public var gen: URL
    public var bits: Int
    public var out: URL
    public var part: HeartPart
    public var revisions: [String: String] = [:]
    public var rules = HeartRules.current
    public init(mula: URL, codec: URL, gen: URL, bits: Int, out: URL, part: HeartPart) {
        self.mula = mula
        self.codec = codec
        self.gen = gen
        self.bits = bits
        self.out = out
        self.part = part
    }
}

/// Which tensors are affine-quantized (group 64) and how the rest is stored. One place, stated in PORT-NOTES.md.
public struct HeartRules {
    /// LM: the Linears of the 28 + 3 layers (always quantized at `bits`).
    public var quantizeProjection = false
    public var quantizeHeads = false
    /// Codec: the flow estimator's Linears are quantized at `bits` (else stored as `estimatorStorage`).
    public var quantizeEstimator = false
    /// Unquantized flow-estimator weights: bf16 (compute stays fp32) or fp32.
    public var estimatorBF16 = false
    public static var current = HeartRules()
    public init() {}

    func lm(_ name: String, _ shape: [Int]) -> Bool {
        guard QuantRules.isLinearWeight(name, shape) else { return false }
        if name.hasPrefix("backbone.layers.") || name.hasPrefix("decoder.layers.") { return true }
        if name == "projection.weight" { return quantizeProjection }
        if name == "codebook0_head.weight" || name.hasPrefix("audio_heads.") { return quantizeHeads }
        return false
    }

    func codecLinear(_ name: String, _ shape: [Int]) -> Bool {
        guard quantizeEstimator, QuantRules.isLinearWeight(name, shape), name.hasPrefix("flow_matching.estimator.") else { return false }
        // the Linears of the transformer blocks (attention, MLP) and the adaLN modulation / the ProjectLayer Linears
        return name.contains(".attn.") || name.contains(".mlp.")
    }
}

public enum HeartConverter {
    struct Job {
        let name: String  // convert_progress component
        let subdir: String
        let file: URL
        let select: (String) -> Bool
    }

    static let ctx = 1

    static func jobs(for part: HeartPart, _ r: HeartConvertRequest) throws -> [(HeartPart, [URL], [URL], [URL])] {
        // (part, source shards, aux files copied as they are, extra files)
        var out: [(HeartPart, [URL], [URL], [URL])] = []
        let parts: [HeartPart] = part == .all ? [.lm, .codec] : [part]
        for p in parts {
            switch p {
            case .lm:
                try HeartConfig.validateMula(r.mula.appendingPathComponent("config.json"))
                let files = try validateSafetensors(in: r.mula)
                for f in ["tokenizer.json", "gen_config.json"] where !FileManager.default.fileExists(atPath: r.gen.appendingPathComponent(f).path) {
                    throw QMCError.weights("\(f) missing: \(r.gen.path)")
                }
                out.append((.lm, files, [r.mula.appendingPathComponent("config.json")], ["tokenizer.json", "gen_config.json"].map { r.gen.appendingPathComponent($0) }))
            case .codec:
                try HeartConfig.validateCodec(r.codec.appendingPathComponent("config.json"))
                out.append((.codec, try validateSafetensors(in: r.codec), [r.codec.appendingPathComponent("config.json")], []))
            case .all: break
            }
        }
        return out
    }

    /// The tensors one source file contributes to the output, with their new names: `(name, kind)`.
    enum Kind { case plain, auditHead(Int), weightG, weightNorm, drop }

    static func classify(_ part: HeartPart, _ name: String) -> (String, Kind) {
        switch part {
        case .lm:
            if name == "muq_linear.weight" { return (name, .drop) }  // multiplies the zero vector the pipeline feeds
            if name == "audio_head" { return (name, .auditHead(0)) }
            return (name, .plain)
        case .codec:
            if name.hasPrefix("scalar_model.encoder.") { return (name, .drop) }
            if name == "flow_matching.zero_cond_embedding1" { return (name, .drop) }  // only for frames outside the window (never in 29.76 s windows)
            if name.hasPrefix("flow_matching.vq_embed.project_in") { return (name, .drop) }
            if name.hasPrefix("flow_matching.vq_embed.layers.") {
                if name.hasSuffix("._codebook.embed") {
                    let i = name.dropFirst("flow_matching.vq_embed.layers.".count).prefix(while: { $0 != "." })
                    return ("flow_matching.vq_embed.codebooks.\(i)", .plain)
                }
                return (name, .drop)  // cluster_size, embed_avg, initted: EMA state of training
            }
            if name.hasSuffix(".parametrizations.weight.original0") { return (name, .weightG) }
            if name.hasSuffix(".parametrizations.weight.original1") {
                return (String(name.dropLast(".parametrizations.weight.original1".count)) + ".weight", .weightNorm)
            }
            return (name, .plain)
        case .all: return (name, .drop)
        }
    }

    public static func convert(
        _ r: HeartConvertRequest, progress: @escaping (ConvertProgress) -> Void = { _ in }, isCancelled: @escaping () -> Bool = { false }
    ) throws -> ConvertResult {
        guard [8, 6, 4].contains(r.bits) else { throw QMCError.invalid("bits must be 8, 6 or 4") }
        let fm = FileManager.default
        if fm.fileExists(atPath: r.out.path) { throw QMCError.invalid("output already exists: \(r.out.path)") }
        let t0 = Date()
        Memory.peakMemory = 0
        let previousCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 256 << 20
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }
        let plans = try jobs(for: r.part, r)
        let partial = URL(fileURLWithPath: r.out.path + ".partial")
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        var ok = false
        defer { if !ok { try? fm.removeItem(at: partial) } }

        var revisions = r.revisions
        for (repo, dir) in [("HeartMuLa/HeartMuLa-oss-3B-happy-new-year", r.mula), ("HeartMuLa/HeartCodec-oss-20260123", r.codec), ("HeartMuLa/HeartMuLaGen", r.gen)]
        where revisions[repo] == nil {
            revisions[repo] = QMCConverter.revision(of: dir)
        }

        var total = 0
        for (part, files, _, _) in plans {
            for f in files {
                total += try SafetensorsHeader.read(f).entries.filter { classify(part, $0.name).1.isKept }.count
                    + (part == .lm && (try SafetensorsHeader.read(f).entries.contains { $0.name == "audio_head" }) ? Heart.codebooks - 2 : 0)
            }
        }
        var done = 0, bytes = 0
        func cancelCheck() throws { if isCancelled() { throw QMCError.cancelled } }

        for (part, files, aux, extra) in plans {
            let partDir = r.part == .all ? partial.appendingPathComponent(part.rawValue) : partial
            try fm.createDirectory(at: partDir, withIntermediateDirectories: true)
            var manifest = QMCModelManifest(
                family: "heartmula", variant: nil, part: part.rawValue, bits: part == .codec && !r.rules.quantizeEstimator ? 0 : r.bits,
                group: QuantRules.groupSize, estimatorDType: part == .codec ? (r.rules.estimatorBF16 ? "bf16" : "fp32") : nil,
                sourceRevision: revisions, files: [], tensors: [], createdBy: "qmc-engine convert")
            for a in aux + extra { try Data(contentsOf: a.resolvingSymlinksInPath()).write(to: partDir.appendingPathComponent(a.lastPathComponent)) }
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
            /// One output tensor: quantized at `bits` when `quant`, else cast to `store`.
            func emit(_ name: String, _ a: MLXArray, quant: Bool, store: DType) throws {
                if quant {
                    let (wq, sc, bi) = quantized(a.asType(.bfloat16), groupSize: QuantRules.groupSize, bits: r.bits)
                    let base = String(name.dropLast(".weight".count))
                    let sc16 = sc.asType(.bfloat16), bi16 = bi!.asType(.bfloat16)
                    eval(wq, sc16, bi16)
                    park(name, wq, quantized: true)
                    park(base + ".scales", sc16, quantized: true)
                    park(base + ".biases", bi16, quantized: true)
                } else {
                    let c = a.dtype == store ? a : a.asType(store)
                    eval(c)
                    park(name, c, quantized: false)
                }
                done += 1
                progress(ConvertProgress(component: part.rawValue, tensor: done, tensors: total, bytesWritten: bytes + pendingBytes))
            }

            for file in files {
                let header = try SafetensorsHeader.read(file)
                let handle = try FileHandle(forReadingFrom: file)
                defer { try? handle.close() }
                let byName = Dictionary(uniqueKeysWithValues: header.entries.map { ($0.name, $0) })
                func read(_ n: String) throws -> MLXArray { try QMCConverter.readTensor(handle, header, byName[n]!, file: file) }
                for e in header.entries {
                    try cancelCheck()
                    let (name, kind) = classify(part, e.name)
                    switch kind {
                    case .drop, .weightG: continue
                    case .auditHead:
                        // [7, 3072, 8197] (h @ audio_head[i]) -> seven Linears [8197, 3072]
                        let a = try read(e.name)
                        for i in 0 ..< Heart.codebooks - 1 {
                            let w = contiguous(a[i].T).asType(.bfloat16)
                            try emit("audio_heads.\(i).weight", w, quant: r.rules.quantizeHeads, store: .bfloat16)
                        }
                    case .weightNorm:
                        let g = try read(String(e.name.dropLast("original1".count)) + "original0")
                        let w = sa3FoldWeightNorm(g: g, v: try read(e.name))
                        try emit(name, w, quant: false, store: .float32)
                    case .plain:
                        var a = try read(e.name)
                        if name.hasPrefix("flow_matching.vq_embed.codebooks.") { a = a.reshaped([8192, 32]) }  // stored [1, 8192, 32]
                        guard ["F32", "BF16", "F16"].contains(e.dtype) else { throw QMCError.weights("tensor \(e.name) has dtype \(e.dtype): \(file.path)") }
                        switch part {
                        case .lm:
                            // embeddings, norms and the bias are bf16 (the reference model runs bf16); Linears are quantized per the rules
                            try emit(name, a, quant: r.rules.lm(name, e.shape), store: .bfloat16)
                        case .codec:
                            let isEst = name.hasPrefix("flow_matching.estimator.") || name == "flow_matching.cond_feature_emb.weight"
                            let big = isEst && e.shape.count >= 2 && !name.contains(".scale_shift_table") && r.rules.estimatorBF16
                            try emit(name, a, quant: r.rules.codecLinear(name, e.shape), store: big ? .bfloat16 : .float32)
                        case .all: break
                        }
                    }
                    if pendingBytes >= QMCConverter.shardBytes { try cancelCheck(); try flush() }
                }
            }
            try flush()
            manifest.tensors.sort { ($0.file, $0.name) < ($1.file, $1.name) }
            try manifest.write(to: partDir)
        }
        if r.part == .all {
            let top = QMCModelManifest(
                family: "heartmula", variant: nil, part: "all", bits: r.bits, group: QuantRules.groupSize, sourceRevision: revisions, files: [], tensors: [],
                createdBy: "qmc-engine convert")
            try top.write(to: partial)
        }
        try cancelCheck()
        try fm.createDirectory(at: r.out.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: partial, to: r.out)
        ok = true
        return ConvertResult(out: r.out, bytes: bytes, seconds: Date().timeIntervalSince(t0), peakMemoryGB: Double(Memory.peakMemory) / 1e9, peakFootprintGB: lifetimePeakFootprintGB())
    }
}

extension HeartConverter.Kind {
    var isKept: Bool {
        switch self {
        case .drop, .weightG: return false
        default: return true
        }
    }
}

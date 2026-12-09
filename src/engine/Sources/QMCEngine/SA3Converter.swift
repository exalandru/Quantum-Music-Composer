import Darwin
import Foundation
import MLX
import MLXNN

public struct SA3ConvertRequest {
    /// The `stabilityai/stable-audio-3-medium` snapshot directory (`model.safetensors`, `model_config.json`, `t5gemma-b-b-ul2/`).
    public var snapshot: URL
    public var bits: Int
    public var out: URL
    public var part: ConvertPart
    public var revisions: [String: String] = [:]
    /// Which optional modules are affine-quantized besides the DiT (decided per module in PORT-NOTES from measurements).
    public var quantizeText = SA3QuantRules.textEncoder
    public var quantizeDecoder = SA3QuantRules.decoder
    public init(snapshot: URL, bits: Int, out: URL, part: ConvertPart) {
        self.snapshot = snapshot
        self.bits = bits
        self.out = out
        self.part = part
    }
}

/// Which tensors of the SA3 checkpoint become affine-quantized Linear weights (group 64). One place, stated in PORT-NOTES.md.
public enum SA3QuantRules {
    /// Measured in P6a (see PORT-NOTES): the T5Gemma encoder and the SAME-L decoder.
    public static var textEncoder = false
    public static var decoder = false

    /// DiT: the Linears of the 24 blocks (self / cross attention, feed-forward) and the three conditioning embedders. The first and last
    /// projections (256 <-> 1536), the 1x1 convs, the timestep embedder, norms, tables, biases and memory tokens stay exact (fp32).
    public static func dit(_ name: String, _ shape: [Int]) -> Bool {
        guard QuantRulesBridge.isLinear(name, shape), name.hasPrefix("model.model.") else { return false }
        if name.contains(".to_local_embed.") { return false }  // folded into one constant per layer
        if name.contains(".transformer.layers.") { return true }
        return name.contains(".to_cond_embed.") || name.contains(".to_global_embed.") || name.contains("global_cond_embedder.")
    }

    public static func decoderLinear(_ name: String, _ shape: [Int]) -> Bool {
        QuantRulesBridge.isLinear(name, shape) && name.contains(".transformers.")
    }

    public static func text(_ name: String, _ shape: [Int]) -> Bool {
        QuantRulesBridge.isLinear(name, shape) && name.contains(".layers.") && name.hasPrefix("model.encoder.")
    }
}

enum QuantRulesBridge {
    static func isLinear(_ name: String, _ shape: [Int]) -> Bool { QuantRules.isLinearWeight(name, shape) }
}

/// Official SA3 Medium snapshot -> MLX affine prequantized directories (`dit`, `shared`), tensor by tensor like `QMCConverter`.
public enum SA3Converter {
    struct Component {
        let name: String
        let subdir: String
        let file: URL
        let select: (String) -> Bool
        let quantize: (String, [Int]) -> Bool
        /// Unquantized tensors stored bf16 (the T5Gemma matrices as shipped, the SAME-L block matrices); everything else stays fp32.
        let storeBF16: (String, [Int]) -> Bool
        let aux: [URL]
    }

    static func components(for part: ConvertPart, _ r: SA3ConvertRequest) throws -> [Component] {
        let model = r.snapshot.appendingPathComponent("model.safetensors")
        let t5 = r.snapshot.appendingPathComponent("t5gemma-b-b-ul2")
        let config = r.snapshot.appendingPathComponent("model_config.json")
        try SA3Config.validate(config)
        func aux(_ dir: URL) -> [URL] {
            ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"].map { dir.appendingPathComponent($0) }
                .filter { FileManager.default.fileExists(atPath: $0.path) }
        }
        switch part {
        case .dit:
            _ = try SafetensorsHeader.read(model)
            return [Component(
                name: "dit", subdir: "", file: model, select: { $0.hasPrefix("model.model.") || $0.hasPrefix("conditioner.") },
                quantize: SA3QuantRules.dit, storeBF16: { _, _ in false }, aux: [config])]
        case .shared:
            _ = try SafetensorsHeader.read(model)
            _ = try SafetensorsHeader.read(t5.appendingPathComponent("model.safetensors"))
            guard FileManager.default.fileExists(atPath: t5.appendingPathComponent("tokenizer.json").path) else {
                throw QMCError.weights("tokenizer.json missing: \(t5.path)")
            }
            return [
                Component(
                    name: "text_encoder", subdir: "text_encoder", file: t5.appendingPathComponent("model.safetensors"),
                    select: { $0.hasPrefix(SA3TextEncoder.prefix) }, quantize: { r.quantizeText ? SA3QuantRules.text($0, $1) : false }, storeBF16: { _, sh in sh.count == 2 }, aux: aux(t5)),
                Component(
                    name: "decoder", subdir: "decoder", file: model,
                    select: { $0.hasPrefix(SAMEDecoder.prefix) || $0 == "pretransform.model.bottleneck.running_std" },
                    quantize: { r.quantizeDecoder ? SA3QuantRules.decoderLinear($0, $1) : false }, storeBF16: { n, sh in sh.count == 2 && n.contains(".transformers.") }, aux: []),
            ]
        case .all:
            return []
        }
    }

    public static func convert(
        _ r: SA3ConvertRequest, progress: @escaping (ConvertProgress) -> Void = { _ in }, isCancelled: @escaping () -> Bool = { false }
    ) throws -> ConvertResult {
        guard [8, 6, 4].contains(r.bits) else { throw QMCError.invalid("bits must be 8, 6 or 4") }
        let fm = FileManager.default
        if fm.fileExists(atPath: r.out.path) { throw QMCError.invalid("output already exists: \(r.out.path)") }
        let t0 = Date()
        Memory.peakMemory = 0
        let previousCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 256 << 20
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }
        let parts: [ConvertPart] = r.part == .all ? [.dit, .shared] : [r.part]
        var plans: [(ConvertPart, [Component])] = []
        for p in parts { plans.append((p, try components(for: p, r))) }
        let partial = URL(fileURLWithPath: r.out.path + ".partial")
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        var ok = false
        defer { if !ok { try? fm.removeItem(at: partial) } }

        var total = 0
        for (_, comps) in plans {
            for c in comps {
                let names = try SafetensorsHeader.read(c.file).entries.map(\.name).filter(c.select)
                // a weight-norm pair is one output tensor; a layer's local embedding MLP is one constant
                total += names.filter { !$0.hasSuffix(".weight_g") && !$0.contains(".to_local_embed.") }.count + (c.name == "dit" ? SA3.depth : 0)
            }
        }
        var done = 0, bytes = 0
        var revisions = r.revisions
        if revisions["stabilityai/stable-audio-3-medium"] == nil { revisions["stabilityai/stable-audio-3-medium"] = QMCConverter.revision(of: r.snapshot) }
        func cancelCheck() throws { if isCancelled() { throw QMCError.cancelled } }

        for (part, comps) in plans {
            let partDir = r.part == .all ? partial.appendingPathComponent(part.rawValue) : partial
            try fm.createDirectory(at: partDir, withIntermediateDirectories: true)
            var manifest = QMCModelManifest(
                family: "stableaudio3", variant: nil, part: part.rawValue, bits: r.bits, group: QuantRules.groupSize, sourceRevision: revisions,
                files: [], tensors: [], createdBy: "qmc-engine convert")
            for c in comps {
                let dir = c.subdir.isEmpty ? partDir : partDir.appendingPathComponent(c.subdir)
                try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                for a in c.aux { try Data(contentsOf: a.resolvingSymlinksInPath()).write(to: dir.appendingPathComponent(a.lastPathComponent)) }
                var pending: [String: MLXArray] = [:]
                var pendingBytes = 0, shardIndex = 0
                var pendingEntries: [QMCModelManifest.TensorEntry] = []
                let rel = { (n: String) in c.subdir.isEmpty ? n : c.subdir + "/" + n }
                func flush() throws {
                    guard !pending.isEmpty else { return }
                    shardIndex += 1
                    let name = String(format: "model-%05d.safetensors", shardIndex)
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
                func park(_ name: String, _ a: MLXArray, quantized q: Bool) {
                    pending[name] = a
                    pendingBytes += a.nbytes
                    pendingEntries.append(.init(name: name, file: "", dtype: QMCConverter.dtypeName(a.dtype), shape: a.shape, quantized: q))
                }
                let header = try SafetensorsHeader.read(c.file)
                let handle = try FileHandle(forReadingFrom: c.file)
                defer { try? handle.close() }
                let byName = Dictionary(uniqueKeysWithValues: header.entries.map { ($0.name, $0) })
                func read(_ n: String) throws -> MLXArray { try QMCConverter.readTensor(handle, header, byName[n]!, file: c.file) }
                for e in header.entries where c.select(e.name) {
                    try cancelCheck()
                    let isFloat = ["F32", "BF16", "F16"].contains(e.dtype)
                    if e.name.hasSuffix(".weight_g") { continue }  // folded with its `weight_v`
                    if e.name.contains(".to_local_embed.") {
                        // the constant of layer N is written once, when the layer's last tensor (`.2.weight`) is met
                        guard e.name.hasSuffix(".to_local_embed.2.weight") else { continue }
                        let base = String(e.name.dropLast("to_local_embed.2.weight".count))
                        let b0 = try read(base + "to_local_embed.0.bias").asType(.float32)
                        let w2 = try read(base + "to_local_embed.2.weight").asType(.float32), b2 = try read(base + "to_local_embed.2.bias").asType(.float32)
                        let v = addMM(b2, silu(b0.reshaped([1, -1])), w2.T).reshaped([-1])
                        eval(v)
                        park(base + "local_embed_const", v, quantized: false)
                        done += 1
                        progress(ConvertProgress(component: c.name, tensor: done, tensors: total, bytesWritten: bytes + pendingBytes))
                        continue
                    }
                    var a = try read(e.name)
                    var name = e.name
                    if e.name.hasSuffix(".weight_v") {
                        let g = try read(String(e.name.dropLast("weight_v".count)) + "weight_g")
                        a = sa3FoldWeightNorm(g: g, v: a)
                        a = a.reshaped([a.dim(0), -1])  // Conv1d(k = 1) [out, in, 1] -> [out, in]
                        name = String(e.name.dropLast("weight_v".count)) + "weight"
                    }
                    let shape = a.shape
                    var didQuantize = false
                    if isFloat {
                        if c.quantize(name, shape) {
                            let (wq, sc, bi) = quantized(a.asType(.bfloat16), groupSize: QuantRules.groupSize, bits: r.bits)
                            let base = String(name.dropLast(".weight".count))
                            let sc16 = sc.asType(.bfloat16), bi16 = bi!.asType(.bfloat16)
                            eval(wq, sc16, bi16)
                            park(name, wq, quantized: true)
                            park(base + ".scales", sc16, quantized: true)
                            park(base + ".biases", bi16, quantized: true)
                            didQuantize = true
                        } else {
                            // small tensors, 1-D tensors, norms, tables, biases and the rotary tables stay exact; big matrices are bf16
                            let big = c.storeBF16(name, shape)
                            a = a.asType(big ? .bfloat16 : .float32)
                        }
                    }
                    if !didQuantize {
                        eval(a)
                        park(name, a, quantized: false)
                    }
                    done += 1
                    progress(ConvertProgress(component: c.name, tensor: done, tensors: total, bytesWritten: bytes + pendingBytes))
                    if pendingBytes >= QMCConverter.shardBytes { try cancelCheck(); try flush() }
                }
                try flush()
            }
            manifest.tensors.sort { ($0.file, $0.name) < ($1.file, $1.name) }
            try manifest.write(to: partDir)
        }
        if r.part == .all {
            let top = QMCModelManifest(
                family: "stableaudio3", variant: nil, part: "all", bits: r.bits, group: QuantRules.groupSize, sourceRevision: revisions, files: [], tensors: [],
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

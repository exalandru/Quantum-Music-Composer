import Foundation
import MLX

// MARK: - safetensors headers (validation without loading)

/// The JSON header of a `.safetensors` file. Reading it is how a truncated or missing shard is found before any
/// tensor is touched (a header that promises more bytes than the file holds).
public struct SafetensorsHeader {
    public struct Entry {
        public let name: String
        public let dtype: String
        public let shape: [Int]
        public let begin: Int
        public let end: Int
        public var byteCount: Int { end - begin }
    }

    public let entries: [Entry]
    public let dataStart: Int

    public static func read(_ url: URL) throws -> SafetensorsHeader {
        guard FileManager.default.fileExists(atPath: url.path) else { throw QMCError.weights("weights file missing: \(url.path)") }
        guard let fh = try? FileHandle(forReadingFrom: url) else { throw QMCError.weights("weights file unreadable: \(url.path)") }
        defer { try? fh.close() }
        let size = Int((try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.intValue ?? 0)
        guard size >= 8, let lenData = try? fh.read(upToCount: 8), lenData.count == 8 else {
            throw QMCError.weights("weights file truncated (no header): \(url.path)")
        }
        let headerLen = Int(lenData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian)
        guard headerLen > 0, headerLen <= 100_000_000, 8 + headerLen <= size else {
            throw QMCError.weights("weights file truncated (header says \(headerLen) bytes, file has \(size)): \(url.path)")
        }
        guard let headerData = try? fh.read(upToCount: headerLen), headerData.count == headerLen,
              let obj = (try? JSONSerialization.jsonObject(with: headerData)) as? [String: Any]
        else { throw QMCError.weights("weights file header unreadable: \(url.path)") }
        let start = 8 + headerLen
        var out: [Entry] = []
        for (k, v) in obj where k != "__metadata__" {
            guard let d = v as? [String: Any], let dt = d["dtype"] as? String, let sh = d["shape"] as? [Int],
                  let off = d["data_offsets"] as? [Int], off.count == 2, off[0] >= 0, off[1] >= off[0]
            else { throw QMCError.weights("weights file header malformed at \(k): \(url.path)") }
            if start + off[1] > size {
                throw QMCError.weights("weights file truncated (\(k) ends at \(start + off[1]), file has \(size) bytes): \(url.path)")
            }
            out.append(Entry(name: k, dtype: dt, shape: sh, begin: off[0], end: off[1]))
        }
        return SafetensorsHeader(entries: out.sorted { $0.begin < $1.begin }, dataStart: start)
    }
}

/// Checks that every safetensors file of a snapshot directory is present and complete: all shards the
/// `model.safetensors.index.json` names (an index without its shards is the typical broken HF snapshot), else every
/// `*.safetensors` found, and at least one. Returns the files in order.
@discardableResult
public func validateSafetensors(in dir: URL) throws -> [URL] {
    let fm = FileManager.default
    guard fm.fileExists(atPath: dir.path) else { throw QMCError.weights("weights directory missing: \(dir.path)") }
    var files: [URL] = []
    let index = dir.appendingPathComponent("model.safetensors.index.json")
    if fm.fileExists(atPath: index.path) {
        guard let obj = (try? JSONSerialization.jsonObject(with: Data(contentsOf: index))) as? [String: Any],
              let map = obj["weight_map"] as? [String: String]
        else { throw QMCError.weights("weights index unreadable: \(index.path)") }
        files = Set(map.values).sorted().map { dir.appendingPathComponent($0) }
    } else {
        files = (try? fm.contentsOfDirectory(atPath: dir.path))?.filter { $0.hasSuffix(".safetensors") }.sorted().map { dir.appendingPathComponent($0) } ?? []
    }
    guard !files.isEmpty else { throw QMCError.weights("no .safetensors files in \(dir.path)") }
    for f in files { _ = try SafetensorsHeader.read(f) }
    return files
}

// MARK: - torch `silence_latent.pt`

/// `silence_latent.pt` is a torch zip archive holding one float32 storage (`[1, N, 64]`). Read without torch: find the
/// `data/0` entry in the central directory (stored, not deflated) and take the bytes.
public enum TorchSilenceLatent {
    public static func read(_ url: URL) throws -> MLXArray {
        let d = try Data(contentsOf: url, options: .alwaysMapped)
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        guard d.count > 22 else { throw QMCError.weights("silence latent too short: \(url.path)") }
        var eocd = -1
        var i = d.count - 22
        while i >= max(0, d.count - 70000) {
            if u32(i) == 0x06054b50 { eocd = i; break }
            i -= 1
        }
        guard eocd >= 0 else { throw QMCError.weights("silence latent is not a zip archive: \(url.path)") }
        let count = u16(eocd + 10)
        var p = u32(eocd + 16)
        var pickle: Data?
        var storage: Data?
        for _ in 0 ..< count {
            guard p + 46 <= d.count, u32(p) == 0x02014b50 else { throw QMCError.weights("silence latent: bad central directory: \(url.path)") }
            let method = u16(p + 10), csize = u32(p + 20), nameLen = u16(p + 28), extraLen = u16(p + 30), commentLen = u16(p + 32)
            let local = u32(p + 42)
            let name = String(decoding: d[(p + 46) ..< (p + 46 + nameLen)], as: UTF8.self)
            if name.hasSuffix("/data/0") || name.hasSuffix("/data.pkl") {
                guard method == 0 else { throw QMCError.weights("silence latent entry \(name) is compressed: \(url.path)") }
                let lname = u16(local + 26), lextra = u16(local + 28)
                let start = local + 30 + lname + lextra
                guard start + csize <= d.count else { throw QMCError.weights("silence latent truncated: \(url.path)") }
                let bytes = Data(d[start ..< (start + csize)])
                if name.hasSuffix("/data/0") { storage = bytes } else { pickle = bytes }
            }
            p += 46 + nameLen + extraLen + commentLen
        }
        guard let storage, let pickle else { throw QMCError.weights("silence latent: storage entry not found: \(url.path)") }
        guard String(decoding: pickle, as: UTF8.self).contains("FloatStorage") else {
            throw QMCError.weights("silence latent is not a float32 storage: \(url.path)")
        }
        // the pickle holds `_rebuild_tensor_v2(storage, offset, size, stride, ...)`: ints are K (1 byte), M (2 bytes), J (4 bytes)
        // up to the tuple opcode 0x87. The file stores [1, 64, N] contiguous; the model transposes it to [1, N, 64].
        let pk = [UInt8](pickle)
        guard let mark = pk.indices.dropLast(2).first(where: { pk[$0] == 0x71 && pk[$0 + 1] == 0x05 && pk[$0 + 2] == 0x51 }) else {
            throw QMCError.weights("silence latent: unexpected pickle layout: \(url.path)")
        }
        var o = mark + 3
        var tuples: [[Int]] = []
        var cur: [Int] = []
        while o < pk.count, tuples.count < 2 {
            switch pk[o] {
            case 0x4B: cur.append(Int(pk[o + 1])); o += 2
            case 0x4D: cur.append(Int(pk[o + 1]) | Int(pk[o + 2]) << 8); o += 3
            case 0x4A: cur.append(Int(pk[o + 1]) | Int(pk[o + 2]) << 8 | Int(pk[o + 3]) << 16 | Int(pk[o + 4]) << 24); o += 5
            case 0x87: tuples.append(cur); cur = []; o += 1
            default: o += 1
            }
        }
        guard tuples.count == 2, tuples[0].count == 4, tuples[0][0] == 0, tuples[1].count == 3 else {
            throw QMCError.weights("silence latent: cannot read its shape: \(url.path)")
        }
        let shape = Array(tuples[0].dropFirst()), stride = tuples[1]
        guard shape.count == 3, shape.reduce(1, *) * 4 == storage.count, stride == [shape[1] * shape[2], shape[2], 1] else {
            throw QMCError.weights("silence latent: unexpected shape \(shape) / stride \(stride): \(url.path)")
        }
        let floats = storage.withUnsafeBytes { raw in Array(raw.bindMemory(to: Float.self)) }
        var arr = MLXArray(floats, shape)
        if shape[1] == 64 && shape[2] != 64 { arr = arr.transposed(0, 2, 1) }  // [1, 64, N] -> [1, N, 64]
        arr = contiguous(arr)
        eval(arr)
        return arr
    }
}

// MARK: - manifest

/// `qmc-model.json`: what a converted directory is and where every tensor lives.
public struct QMCModelManifest: Codable, Equatable {
    public struct FileEntry: Codable, Equatable {
        public var name: String
        public var bytes: Int
    }

    public struct TensorEntry: Codable, Equatable {
        public var name: String
        public var file: String
        public var dtype: String
        public var shape: [Int]
        public var quantized: Bool
    }

    public static let fileName = "qmc-model.json"
    public static let currentFormat = 1

    public var format: Int = QMCModelManifest.currentFormat
    public var family: String
    public var variant: String?
    /// `dit`, `shared` or `all` (a directory holding `dit/` and `shared/`).
    public var part: String
    public var bits: Int
    public var group: Int
    /// heartmula `codec` only: the dtype the flow estimator's unquantized weights are stored in (`fp32` | `bf16`). The loader takes the
    /// codec's weight dtype from here, never from an LM's `bits`. Absent in every other manifest.
    public var estimatorDType: String?
    /// Source repository name -> revision (snapshot commit) the weights were converted from.
    public var sourceRevision: [String: String]
    public var files: [FileEntry]
    public var tensors: [TensorEntry]
    public var createdBy: String

    public func write(to dir: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(self).write(to: dir.appendingPathComponent(Self.fileName))
    }

    public static func read(from dir: URL) throws -> QMCModelManifest { try read(file: dir.appendingPathComponent(fileName)) }

    /// Reads one `qmc-model.json` at exactly `url` (the job's path for it; no sidecar is assumed next to it).
    public static func read(file url: URL) throws -> QMCModelManifest {
        guard FileManager.default.fileExists(atPath: url.path) else { throw QMCError.weights("\(fileName) missing: \(url.path)") }
        guard let m = try? JSONDecoder().decode(QMCModelManifest.self, from: Data(contentsOf: url)) else {
            throw QMCError.weights("\(fileName) unreadable: \(url.path)")
        }
        guard m.format == currentFormat else { throw QMCError.weights("\(fileName) has format \(m.format), expected \(currentFormat): \(url.path)") }
        return m
    }
}

// MARK: - quantization rules

/// Which tensors become affine-quantized Linear weights. One place, stated in PORT-NOTES.md.
public enum QuantRules {
    /// The group size `qmc-engine convert` quantizes with (the published manifests carry it as `quantization.groupSize`; loading uses the job's).
    public static let groupSize = 64

    /// DiT (`decoder.*`): every 2-D `.weight` whose input dimension is a multiple of the group size, except the timestep
    /// embedders (`decoder.time_embed*`, the one path the reference keeps in fp32). Conv kernels (3-D), norms, tables stay.
    public static func dit(_ name: String, _ shape: [Int]) -> Bool {
        isLinearWeight(name, shape) && !name.hasPrefix("decoder.time_embed")
    }

    /// Condition side (`encoder.*`, `detokenizer.*`, `tokenizer.quantizer.*`): the same, so `tokenizer.quantizer.project_out`
    /// (6 inputs) stays exact.
    public static func condition(_ name: String, _ shape: [Int]) -> Bool { isLinearWeight(name, shape) }

    /// Planner (Qwen3 4B): the layers' projections; the embedding table (also the tied output head) stays exact.
    /// The Qwen3-Embedding-0.6B text encoder is not quantized at all: measured, 8 bits move its `last_hidden_state` by 6.2 % relL2
    /// (6 bits 14 %), the conditioning every take depends on, to save 0.4 GB.
    public static func qwen(_ name: String, _ shape: [Int]) -> Bool {
        isLinearWeight(name, shape) && !name.hasSuffix("embed_tokens.weight") && !name.hasPrefix("lm_head")
    }

    public static func isLinearWeight(_ name: String, _ shape: [Int]) -> Bool {
        name.hasSuffix(".weight") && shape.count == 2 && shape[1] % QuantRules.groupSize == 0
    }
}

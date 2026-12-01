import Foundation
import MLX
import XCTest

@testable import QMCEngine

final class HeartConvertTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        TestSupport.configureMetal()
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-heart-convert-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    func onDisk(_ dir: URL, _ man: QMCModelManifest) throws -> [String: [String]] {
        var out: [String: [String]] = [:]
        for f in man.files {
            for e in try SafetensorsHeader.read(dir.appendingPathComponent(f.name)).entries {
                out[e.name] = [f.name, e.dtype, e.shape.map(String.init).joined(separator: "x")]
            }
            XCTAssertEqual((try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(f.name).path)[.size] as? NSNumber)?.intValue, f.bytes)
        }
        return out
    }

    func testManifestMatchesFilesAndRules() throws {
        for bits in [8, 6] {
            let (lm, codec) = try HeartSupport.fixture(bits: bits)
            // LM
            var man = try QMCModelManifest.read(from: lm)
            XCTAssertEqual([man.family, man.part], ["heartmula", "lm"])
            XCTAssertNil(man.variant)
            XCTAssertEqual(man.bits, bits)
            XCTAssertEqual(man.group, 64)
            XCTAssertEqual(man.sourceRevision["HeartMuLa/HeartMuLa-oss-3B-happy-new-year"], "41d4faafc5bde6990bf8505daa70840fb3c4a3e7")
            XCTAssertEqual(man.sourceRevision["HeartMuLa/HeartCodec-oss-20260123"], "58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f")
            XCTAssertEqual(man.sourceRevision["HeartMuLa/HeartMuLaGen"], "6f76e891c10ef8ae50fa6f2fb48fab783f3ce1d7")
            var disk = try onDisk(lm, man)
            XCTAssertEqual(Set(disk.keys), Set(man.tensors.map(\.name)))
            for t in man.tensors { XCTAssertEqual(disk[t.name] ?? [], [t.file, t.dtype, t.shape.map(String.init).joined(separator: "x")], t.name) }
            var names = Set(man.tensors.map(\.name))
            var by = Dictionary(uniqueKeysWithValues: man.tensors.map { ($0.name, $0) })
            let q = man.tensors.filter { $0.quantized && $0.name.hasSuffix(".weight") }
            XCTAssertEqual(q.count, 28 * 7 + 3 * 7, "the Linears of the 28 + 3 layers")
            for t in q {
                let base = String(t.name.dropLast(".weight".count))
                XCTAssertTrue(names.contains(base + ".scales") && names.contains(base + ".biases"), t.name)
                XCTAssertEqual(t.dtype, "U32")
                XCTAssertTrue(t.name.hasPrefix("backbone.layers.") || t.name.hasPrefix("decoder.layers."), t.name)
            }
            XCTAssertEqual(by["backbone.layers.0.attn.q_proj.weight"]?.shape, [3072, 3072 * bits / 32])
            XCTAssertEqual(by["backbone.layers.27.mlp.w1.weight"]?.shape, [8192, 3072 * bits / 32])
            // exact (bf16): embeddings, the two heads, the projection, norms, the unconditional row and the MuQ bias
            for exact in ["text_embeddings.weight", "audio_embeddings.weight", "codebook0_head.weight", "projection.weight", "unconditional_text_embedding.weight",
                          "muq_linear.bias", "backbone.norm.scale", "backbone.layers.3.sa_norm.scale", "decoder.layers.2.mlp_norm.scale"] {
                XCTAssertEqual(by[exact]?.quantized, false, exact)
                XCTAssertEqual(by[exact]?.dtype, "BF16", exact)
            }
            XCTAssertEqual(by["text_embeddings.weight"]?.shape, [128_256, 3072])
            XCTAssertEqual(by["audio_embeddings.weight"]?.shape, [65_576, 3072])
            // the stacked `audio_head` [7, 3072, 8197] is split into seven Linears [8197, 3072]
            XCTAssertNil(by["audio_head"])
            for i in 0 ..< 7 {
                XCTAssertEqual(by["audio_heads.\(i).weight"]?.shape, [8197, 3072])
                XCTAssertEqual(by["audio_heads.\(i).weight"]?.dtype, "BF16")
            }
            XCTAssertNil(by["muq_linear.weight"], "it only multiplies the zero vector the pipeline feeds")
            for f in ["config.json", "tokenizer.json", "gen_config.json"] { XCTAssertTrue(FileManager.default.fileExists(atPath: lm.appendingPathComponent(f).path), f) }

            // codec
            man = try QMCModelManifest.read(from: codec)
            XCTAssertEqual([man.family, man.part], ["heartmula", "codec"])
            // the codec is not tied to an LM precision: unquantized (bits 0), and it records the dtype it is stored in
            XCTAssertEqual(man.bits, 0, "the codec manifest must not carry the LM's \(bits) bits")
            XCTAssertEqual(man.estimatorDType, "fp32")
            disk = try onDisk(codec, man)
            names = Set(man.tensors.map(\.name))
            by = Dictionary(uniqueKeysWithValues: man.tensors.map { ($0.name, $0) })
            XCTAssertEqual(Set(disk.keys), names)
            XCTAssertFalse(man.tensors.contains { $0.quantized }, "the codec stays unquantized (measured, PORT-NOTES)")
            XCTAssertFalse(names.contains { $0.hasPrefix("scalar_model.encoder.") }, "the codec encoder is not needed for generation")
            XCTAssertFalse(names.contains { $0.contains("parametrizations") }, "weight norm folded")
            XCTAssertFalse(names.contains { $0.contains("cluster_size") || $0.contains("embed_avg") || $0.contains("initted") || $0.contains("project_in") }, "EMA state / encoder-side projection dropped")
            XCTAssertNil(by["flow_matching.zero_cond_embedding1"])
            for q in 0 ..< 8 {
                XCTAssertEqual(by["flow_matching.vq_embed.codebooks.\(q)"]?.shape, [8192, 32])
                XCTAssertEqual(by["flow_matching.vq_embed.codebooks.\(q)"]?.dtype, "F32")
            }
            XCTAssertEqual(by["scalar_model.decoder.1.up_conv.layer.weight"]?.shape, [2048, 1024, 10])
            XCTAssertEqual(by["scalar_model.decoder.1.up_conv.layer.weight"]?.dtype, "F32")
            XCTAssertEqual(by["flow_matching.estimator.transformer_blocks.0.attn.q_proj.weight"]?.dtype, "F32")
            XCTAssertTrue(FileManager.default.fileExists(atPath: codec.appendingPathComponent("config.json").path))
        }
    }

    /// The converted 8-bit layer Linear equals quantizing the raw checkpoint's weight at load: scales, biases and packed words, bit for bit.
    func testConvertedLinearEqualsQuantizingTheRawWeight() throws {
        let (lm, _) = try HeartSupport.fixture(bits: 8)
        let man = try QMCModelManifest.read(from: lm)
        let name = "backbone.layers.5.mlp.w2"
        let file = lm.appendingPathComponent(try XCTUnwrap(man.tensors.first { $0.name == name + ".weight" }).file)
        let conv = try Weights(files: [file], drop: { !$0.hasPrefix(name + ".") })
        let raw = try Weights(files: try validateSafetensors(in: try HeartSupport.mulaSnapshot()), drop: { $0 != name + ".weight" })
        let (wq, sc, bi) = quantized(try raw.take(name + ".weight").asType(.bfloat16), groupSize: 64, bits: 8)
        XCTAssertEqual(TestSupport.rel(try conv.take(name + ".weight").asType(.float32), wq.asType(.float32)).maxAbs, 0)
        XCTAssertEqual(TestSupport.rel(try conv.take(name + ".scales"), sc.asType(.bfloat16)).maxAbs, 0)
        XCTAssertEqual(TestSupport.rel(try conv.take(name + ".biases"), bi!.asType(.bfloat16)).maxAbs, 0)
    }

    /// The folded weight-norm conv the converter wrote equals `g * v / ||v||` of the raw checkpoint; the audio head split is a transpose.
    func testWeightNormFoldAndHeadSplitAreExact() throws {
        let (lm, codec) = try HeartSupport.fixture(bits: 8)
        let base = "scalar_model.decoder.2.convs.1.conv1"
        let cman = try QMCModelManifest.read(from: codec)
        let cfile = codec.appendingPathComponent(try XCTUnwrap(cman.tensors.first { $0.name == base + ".weight" }).file)
        let conv = try Weights(files: [cfile], drop: { $0 != base + ".weight" })
        let raw = try Weights(files: try validateSafetensors(in: try HeartSupport.codecSnapshot()), drop: { !$0.hasPrefix(base + ".parametrizations.") })
        let g = try raw.take(base + ".parametrizations.weight.original0"), v = try raw.take(base + ".parametrizations.weight.original1")
        let folded = sa3FoldWeightNorm(g: g, v: v)
        XCTAssertEqual(TestSupport.rel(try conv.take(base + ".weight"), folded).maxAbs, 0)
        // by hand, host Double, a few output rows
        let vh = hostFloats(v), gh = hostFloats(g), fh = hostFloats(folded)
        let per = v.dim(1) * v.dim(2)
        var worst = 0.0
        for o in [0, 100, 511] {
            var n = 0.0
            for i in 0 ..< per { n += Double(vh[o * per + i]) * Double(vh[o * per + i]) }
            n = n.squareRoot()
            for i in 0 ..< per { worst = max(worst, abs(Double(gh[o]) * Double(vh[o * per + i]) / n - Double(fh[o * per + i]))) }
        }
        XCTAssertLessThan(worst, 1e-5)

        let lman = try QMCModelManifest.read(from: lm)
        let lfile = lm.appendingPathComponent(try XCTUnwrap(lman.tensors.first { $0.name == "audio_heads.3.weight" }).file)
        let stored = try Weights(files: [lfile], drop: { $0 != "audio_heads.3.weight" })
        let rawHead = try Weights(files: try validateSafetensors(in: try HeartSupport.mulaSnapshot()), drop: { $0 != "audio_head" })
        let head = try rawHead.take("audio_head")  // [7, 3072, 8197]
        XCTAssertEqual(TestSupport.rel(try stored.take("audio_heads.3.weight").asType(.float32), head[3].T.asType(.bfloat16).asType(.float32)).maxAbs, 0)
    }

    /// A checkpoint that is cut short, missing, or a different model is refused before anything is written, naming the file.
    func testTruncatedMissingAndForeignCheckpointsAreRefusedNamingTheFile() throws {
        let mula = try HeartSupport.mulaSnapshot(), codec = try HeartSupport.codecSnapshot(), gen = try HeartSupport.genSnapshot()
        let fake = scratch.appendingPathComponent("mula", isDirectory: true)
        try FileManager.default.createDirectory(at: fake, withIntermediateDirectories: true)
        for f in ["config.json", "model.safetensors.index.json", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"] {
            try FileManager.default.createSymbolicLink(at: fake.appendingPathComponent(f), withDestinationURL: mula.appendingPathComponent(f))
        }
        let fh = try FileHandle(forReadingFrom: mula.appendingPathComponent("model-00001-of-00004.safetensors"))
        try fh.read(upToCount: 1_000_000)!.write(to: fake.appendingPathComponent("model-00001-of-00004.safetensors"))
        try fh.close()
        let out = scratch.appendingPathComponent("out-trunc")
        var req = HeartConvertRequest(mula: fake, codec: codec, gen: gen, bits: 8, out: out, part: .lm)
        XCTAssertThrowsError(try HeartConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("model-00001-of-00004.safetensors") && m.contains("truncated"), m)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        try FileManager.default.removeItem(at: fake.appendingPathComponent("model-00001-of-00004.safetensors"))
        req.out = scratch.appendingPathComponent("out-missing")
        XCTAssertThrowsError(try HeartConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("model-00001-of-00004.safetensors") && m.contains("missing"), m)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: req.out.path + ".partial"))
        // a config that is not the 3B / not HeartCodec-20260123
        let other = scratch.appendingPathComponent("other", isDirectory: true)
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        try Data("{\"backbone_flavor\": \"llama-7B\", \"decoder_flavor\": \"llama-400M\"}".utf8).write(to: other.appendingPathComponent("config.json"))
        req.mula = other
        req.out = scratch.appendingPathComponent("out-other")
        XCTAssertThrowsError(try HeartConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("not HeartMuLa 3B"), m)
        }
        req = HeartConvertRequest(mula: mula, codec: other, gen: gen, bits: 8, out: scratch.appendingPathComponent("out-codec"), part: .codec)
        XCTAssertThrowsError(try HeartConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("not HeartCodec"), m)
        }
        // the tokenizer repo without its files
        req = HeartConvertRequest(mula: mula, codec: codec, gen: scratch, bits: 8, out: scratch.appendingPathComponent("out-gen"), part: .lm)
        XCTAssertThrowsError(try HeartConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("tokenizer.json"), m)
        }
    }

    func testCancelInProcessExistingOutAndBadBits() throws {
        let mula = try HeartSupport.mulaSnapshot(), codec = try HeartSupport.codecSnapshot(), gen = try HeartSupport.genSnapshot()
        let out = scratch.appendingPathComponent("o")
        var seen = 0
        XCTAssertThrowsError(try HeartConverter.convert(
            HeartConvertRequest(mula: mula, codec: codec, gen: gen, bits: 8, out: out, part: .codec), progress: { _ in seen += 1 }, isCancelled: { seen >= 5 })
        ) { XCTAssertTrue("\($0)" == "cancelled", "\($0)") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        let existing = try HeartSupport.fixture(bits: 8).lm
        XCTAssertThrowsError(try HeartConverter.convert(HeartConvertRequest(mula: mula, codec: codec, gen: gen, bits: 8, out: existing, part: .lm))) { e in
            guard case QMCError.invalid(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("already exists"), m)
        }
        XCTAssertThrowsError(try HeartConverter.convert(HeartConvertRequest(mula: mula, codec: codec, gen: gen, bits: 5, out: out, part: .lm)))
    }

    /// Through the real executable: convert, progress, converted; refusals as `error`; cancel removes the partial directory.
    func testServeConvertProgressCancelAndRefusals() throws {
        let mula = try HeartSupport.mulaSnapshot(), codec = try HeartSupport.codecSnapshot(), gen = try HeartSupport.genSnapshot()
        let w = ["mula": mula.path, "codec": codec.path, "gen": gen.path]
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" })
        e.send(["cmd": "convert", "id": "bad", "family": "heartmula", "weights": w, "bits": 5, "out": scratch.appendingPathComponent("x").path, "part": "lm"])
        XCTAssertNotNil(e.wait(timeout: 30) { $0["id"] as? String == "bad" && $0["code"] as? String == "invalid" })
        e.send(["cmd": "convert", "id": "nopart", "family": "heartmula", "weights": w, "bits": 8, "out": scratch.appendingPathComponent("x").path, "part": "dit"])
        XCTAssertNotNil(e.wait(timeout: 30) { $0["id"] as? String == "nopart" && $0["code"] as? String == "invalid" })
        e.send(["cmd": "convert", "id": "nosnap", "family": "heartmula", "weights": ["mula": mula.path], "bits": 8, "out": scratch.appendingPathComponent("x").path, "part": "lm"])
        XCTAssertNotNil(e.wait(timeout: 30) { $0["id"] as? String == "nosnap" && $0["code"] as? String == "invalid" })
        let out = scratch.appendingPathComponent("served").path
        e.send(["cmd": "convert", "id": "cv", "family": "heartmula", "weights": w, "bits": 6, "out": out, "part": "codec"])
        let i = e.wait(timeout: 300) { $0["id"] as? String == "cv" && terminalEvents.contains(eventName($0)) }
        let ev = i.map { e.snapshot()[$0] } ?? [:]
        XCTAssertEqual(ev["event"] as? String, "converted", "\(ev)\n\(e.stderrLog)")
        XCTAssertGreaterThan(ev["bytes"] as? Int ?? 0, 4_000_000_000)
        XCTAssertNotNil(ev["peakFootprintGB"] as? Double)
        let prog = e.snapshot().filter { $0["id"] as? String == "cv" && eventName($0) == "convert_progress" }
        XCTAssertFalse(prog.isEmpty)
        XCTAssertTrue(prog.allSatisfy { $0["component"] as? String == "codec" })
        XCTAssertEqual(prog.last?["tensor"] as? Int, prog.last?["tensors"] as? Int, "the last progress event completes the count")
        XCTAssertTrue(FileManager.default.fileExists(atPath: out + "/qmc-model.json"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".partial"))
        e.send(["cmd": "convert", "id": "ex", "family": "heartmula", "weights": w, "bits": 6, "out": out, "part": "codec"])
        XCTAssertNotNil(e.wait(timeout: 60) { $0["id"] as? String == "ex" && $0["code"] as? String == "invalid" })
        // cancel an `all` conversion after some progress
        let out2 = scratch.appendingPathComponent("cancelme").path
        e.send(["cmd": "convert", "id": "cc", "family": "heartmula", "weights": w, "bits": 8, "out": out2, "part": "all"])
        guard let at = e.wait(timeout: 120, { $0["id"] as? String == "cc" && eventName($0) == "convert_progress" && ($0["tensor"] as? Int ?? 0) >= 20 }) else {
            return XCTFail("no convert_progress\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "cc"])
        let j = e.wait(from: at, timeout: 120) { $0["id"] as? String == "cc" && terminalEvents.contains(eventName($0)) }
        XCTAssertNotNil(j)
        XCTAssertEqual(j.map { eventName(e.snapshot()[$0]) }, "cancelled", "a 20 GB conversion does not finish in the time the cancel needs")
        XCTAssertEqual(e.snapshot().filter { $0["id"] as? String == "cc" && terminalEvents.contains(eventName($0)) }.count, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out2 + ".partial"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out2))
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
    }
}

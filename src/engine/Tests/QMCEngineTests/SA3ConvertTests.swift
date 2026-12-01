import Foundation
import MLX
import XCTest

@testable import QMCEngine

final class SA3ConvertTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        TestSupport.configureMetal()
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-sa3-convert-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    func testManifestMatchesFilesAndRules() throws {
        for bits in [8, 6] {
            let (d, s) = try SA3QuantParityTests.fixture(bits: bits)
            for (dir, part) in [(d, "dit"), (s, "shared")] {
                let man = try QMCModelManifest.read(from: dir)
                XCTAssertEqual(man.family, "stableaudio3")
                XCTAssertEqual(man.part, part)
                XCTAssertNil(man.variant)
                XCTAssertEqual(man.bits, bits)
                XCTAssertEqual(man.group, 64)
                XCTAssertEqual(man.sourceRevision["stabilityai/stable-audio-3-medium"], "d4d3579395a8ac0df4ab13b5b1d7138ce7290f81")
                var onDisk: [String: [String]] = [:]
                for f in man.files {
                    for e in try SafetensorsHeader.read(dir.appendingPathComponent(f.name)).entries {
                        onDisk[e.name] = [f.name, e.dtype, e.shape.map(String.init).joined(separator: "x")]
                    }
                    XCTAssertEqual((try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(f.name).path)[.size] as? NSNumber)?.intValue, f.bytes)
                }
                XCTAssertEqual(Set(onDisk.keys), Set(man.tensors.map(\.name)))
                for t in man.tensors { XCTAssertEqual(onDisk[t.name] ?? [], [t.file, t.dtype, t.shape.map(String.init).joined(separator: "x")], t.name) }
                let names = Set(man.tensors.map(\.name))
                let by = Dictionary(uniqueKeysWithValues: man.tensors.map { ($0.name, $0) })
                if part == "dit" {
                    XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("model_config.json").path))
                    let q = man.tensors.filter { $0.quantized && $0.name.hasSuffix(".weight") }
                    // 24 blocks x (qkv, out, q, kv, out, ff0, ff2) + 2 + 2 + 2 embedders
                    XCTAssertEqual(q.count, 24 * 7 + 6)
                    for t in q {
                        let base = String(t.name.dropLast(".weight".count))
                        XCTAssertTrue(names.contains(base + ".scales") && names.contains(base + ".biases"), t.name)
                        XCTAssertEqual(t.dtype, "U32")
                    }
                    XCTAssertEqual(by["model.model.transformer.layers.0.self_attn.to_qkv.weight"]?.quantized, true)
                    XCTAssertEqual(by["model.model.transformer.layers.0.self_attn.to_qkv.weight"]?.shape, [7680, 1536 * bits / 32])
                    for exact in ["model.model.transformer.project_in.weight", "model.model.transformer.project_out.weight", "model.model.preprocess_conv.weight",
                                  "model.model.to_timestep_embed.0.weight", "model.model.transformer.memory_tokens", "model.model.transformer.rotary_pos_emb.inv_freq",
                                  "model.model.transformer.layers.0.pre_norm.gamma", "model.model.transformer.layers.0.to_scale_shift_gate",
                                  "conditioner.conditioners.prompt.padding_embedding"] {
                        XCTAssertEqual(by[exact]?.quantized, false, exact)
                        XCTAssertEqual(by[exact]?.dtype, "F32", exact)
                    }
                    XCTAssertFalse(names.contains { $0.contains(".to_local_embed.") }, "the local-embedding MLP is folded into one constant per layer")
                    XCTAssertEqual((0 ..< 24).filter { names.contains("model.model.transformer.layers.\($0).local_embed_const") }.count, 24)
                    XCTAssertFalse(names.contains { $0.hasPrefix("pretransform.") || $0.hasPrefix("model.encoder") }, "no decoder / encoder weights in the dit part")
                } else {
                    XCTAssertFalse(man.tensors.contains { $0.quantized }, "the T5Gemma encoder and the SAME-L decoder stay unquantized (measured, PORT-NOTES)")
                    XCTAssertEqual(by["model.encoder.embed_tokens.weight"]?.dtype, "BF16")
                    XCTAssertEqual(by["model.encoder.norm.weight"]?.dtype, "F32")
                    XCTAssertEqual(by["pretransform.model.decoder.layers.3.transformers.0.self_attn.to_qkv.weight"]?.dtype, "BF16")
                    XCTAssertEqual(by["pretransform.model.decoder.layers.3.mapping.weight"]?.shape, [512, 1536], "weight norm folded, conv kernel squeezed")
                    XCTAssertEqual(by["pretransform.model.decoder.layers.3.mapping.weight"]?.dtype, "F32")
                    XCTAssertFalse(names.contains { $0.hasSuffix(".weight_g") || $0.hasSuffix(".weight_v") })
                    XCTAssertNotNil(by["pretransform.model.bottleneck.running_std"])
                    XCTAssertFalse(names.contains { $0.hasPrefix("model.decoder.") || $0.contains("encoder.layers") && $0.hasPrefix("pretransform.model.encoder") }, "the T5 decoder and the SAME encoder are not needed")
                    for f in ["tokenizer.json", "tokenizer_config.json"] {
                        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("text_encoder/\(f)").path), f)
                    }
                }
            }
        }
    }

    /// The folded mapping weight the converter wrote equals `g * v / ||v||` of the raw checkpoint, and the raw loader folds the same.
    func testWeightNormFoldIsExact() throws {
        let (_, s) = try SA3QuantParityTests.fixture(bits: 8)
        let layout = try SA3WeightLayout.converted(dit: try SA3QuantParityTests.fixture(bits: 8).dit, shared: s)
        let conv = try Weights(files: layout.decoderFiles, drop: { $0 != "pretransform.model.decoder.layers.3.mapping.weight" })
        let raw = try Weights(files: try SA3Support.rawLayout().decoderFiles, drop: { !$0.hasPrefix("pretransform.model.decoder.layers.3.mapping.") })
        let g = try raw.take("pretransform.model.decoder.layers.3.mapping.weight_g"), v = try raw.take("pretransform.model.decoder.layers.3.mapping.weight_v")
        let folded = sa3FoldWeightNorm(g: g, v: v).reshaped([512, 1536])
        // by hand, host Double: the norm of each output row
        let vh = hostFloats(v), gh = hostFloats(g)
        var worst = 0.0
        let fh = hostFloats(folded)
        for o in [0, 7, 255, 511] {
            var n = 0.0
            for i in 0 ..< 1536 { n += Double(vh[o * 1536 + i]) * Double(vh[o * 1536 + i]) }
            n = n.squareRoot()
            for i in 0 ..< 1536 { worst = max(worst, abs(Double(gh[o]) * Double(vh[o * 1536 + i]) / n - Double(fh[o * 1536 + i]))) }
        }
        XCTAssertLessThan(worst, 1e-6)
        let r = TestSupport.rel(try conv.take("pretransform.model.decoder.layers.3.mapping.weight"), folded)
        XCTAssertEqual(r.maxAbs, 0, "the converted file holds the folded fp32 weight")
    }

    /// A snapshot whose model.safetensors is cut short or absent is refused before anything is written, naming the file.
    func testTruncatedAndMissingCheckpointIsRefusedNamingTheFile() throws {
        let src = try SA3Support.snapshot()
        let fake = scratch.appendingPathComponent("snap", isDirectory: true)
        try FileManager.default.createDirectory(at: fake, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: fake.appendingPathComponent("model_config.json"), withDestinationURL: src.appendingPathComponent("model_config.json"))
        try FileManager.default.createSymbolicLink(at: fake.appendingPathComponent("t5gemma-b-b-ul2"), withDestinationURL: src.appendingPathComponent("t5gemma-b-b-ul2"))
        let fh = try FileHandle(forReadingFrom: src.appendingPathComponent("model.safetensors"))
        try fh.read(upToCount: 1_000_000)!.write(to: fake.appendingPathComponent("model.safetensors"))
        try fh.close()
        let out = scratch.appendingPathComponent("out-trunc")
        var req = SA3ConvertRequest(snapshot: fake, bits: 8, out: out, part: .dit)
        XCTAssertThrowsError(try SA3Converter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("model.safetensors") && m.contains("truncated"), m)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        try FileManager.default.removeItem(at: fake.appendingPathComponent("model.safetensors"))
        req.out = scratch.appendingPathComponent("out-missing")
        XCTAssertThrowsError(try SA3Converter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("model.safetensors") && m.contains("missing"), m)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: req.out.path + ".partial"))
        // a config that is not Medium
        let other = scratch.appendingPathComponent("other", isDirectory: true)
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        try Data("{\"sample_rate\": 44100, \"model\": {\"diffusion\": {\"diffusion_objective\": \"rf_denoiser\", \"config\": {\"embed_dim\": 768, \"depth\": 12}}}}".utf8)
            .write(to: other.appendingPathComponent("model_config.json"))
        req.snapshot = other
        req.out = scratch.appendingPathComponent("out-other")
        XCTAssertThrowsError(try SA3Converter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("not Stable Audio 3 Medium"), m)
        }
    }

    func testCancelInProcessAndExistingOutIsRefused() throws {
        let snap = try SA3Support.snapshot()
        let out = scratch.appendingPathComponent("o")
        var seen = 0
        XCTAssertThrowsError(try SA3Converter.convert(
            SA3ConvertRequest(snapshot: snap, bits: 8, out: out, part: .dit), progress: { _ in seen += 1 }, isCancelled: { seen >= 5 })
        ) { XCTAssertTrue("\($0)" == "cancelled", "\($0)") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        let existing = try SA3QuantParityTests.fixture(bits: 8).dit
        XCTAssertThrowsError(try SA3Converter.convert(SA3ConvertRequest(snapshot: snap, bits: 8, out: existing, part: .dit))) { e in
            guard case QMCError.invalid(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("already exists"), m)
        }
        XCTAssertThrowsError(try SA3Converter.convert(SA3ConvertRequest(snapshot: snap, bits: 5, out: out, part: .dit)))
    }

    /// Through the real executable: convert, progress, converted; refusals as `error`; cancel removes the partial directory.
    func testServeConvertProgressCancelAndRefusals() throws {
        let snap = try SA3Support.snapshot()
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" })
        // wrong parameters
        e.send(["cmd": "convert", "id": "bad", "family": "stableaudio3", "weights": ["snapshot": snap.path], "bits": 5, "out": scratch.appendingPathComponent("x").path, "part": "dit"])
        XCTAssertNotNil(e.wait(timeout: 30) { $0["id"] as? String == "bad" && $0["code"] as? String == "invalid" })
        e.send(["cmd": "convert", "id": "nosnap", "family": "stableaudio3", "weights": [:] as [String: String], "bits": 8, "out": scratch.appendingPathComponent("x").path, "part": "dit"])
        XCTAssertNotNil(e.wait(timeout: 30) { $0["id"] as? String == "nosnap" && $0["code"] as? String == "invalid" })
        // a real conversion of the dit part: progress events, then converted
        let out = scratch.appendingPathComponent("served").path
        e.send(["cmd": "convert", "id": "cv", "family": "stableaudio3", "weights": ["snapshot": snap.path], "bits": 6, "out": out, "part": "dit"])
        guard let at = e.wait(timeout: 120, { $0["id"] as? String == "cv" && eventName($0) == "convert_progress" && ($0["tensor"] as? Int ?? 0) >= 30 }) else {
            return XCTFail("no convert_progress\n\(e.stderrLog)")
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: out + ".partial") || e.snapshot().contains { eventName($0) == "converted" })
        let i = e.wait(from: at, timeout: 180) { $0["id"] as? String == "cv" && terminalEvents.contains(eventName($0)) }
        let ev = i.map { e.snapshot()[$0] } ?? [:]
        XCTAssertEqual(ev["event"] as? String, "converted", "\(ev)\n\(e.stderrLog)")
        XCTAssertGreaterThan(ev["bytes"] as? Int ?? 0, 1_000_000_000)
        XCTAssertNotNil(ev["peakFootprintGB"] as? Double)
        XCTAssertTrue(FileManager.default.fileExists(atPath: out + "/qmc-model.json"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".partial"))
        // existing out: invalid, untouched
        e.send(["cmd": "convert", "id": "ex", "family": "stableaudio3", "weights": ["snapshot": snap.path], "bits": 6, "out": out, "part": "dit"])
        XCTAssertNotNil(e.wait(timeout: 60) { $0["id"] as? String == "ex" && $0["code"] as? String == "invalid" })
        // cancel
        let out2 = scratch.appendingPathComponent("cancelme").path
        e.send(["cmd": "convert", "id": "cc", "family": "stableaudio3", "weights": ["snapshot": snap.path], "bits": 8, "out": out2, "part": "all"])
        guard let at2 = e.wait(timeout: 120, { $0["id"] as? String == "cc" && eventName($0) == "convert_progress" && ($0["tensor"] as? Int ?? 0) >= 20 }) else {
            return XCTFail("no convert_progress\n\(e.stderrLog)")
        }
        e.send(["cmd": "cancel", "id": "cc"])
        let j = e.wait(from: at2, timeout: 120) { $0["id"] as? String == "cc" && terminalEvents.contains(eventName($0)) }
        // the conversion is fast: it may have finished first; either way exactly one terminal event and no partial directory
        XCTAssertNotNil(j)
        XCTAssertEqual(e.snapshot().filter { $0["id"] as? String == "cc" && terminalEvents.contains(eventName($0)) }.count, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out2 + ".partial"))
        if j.map({ eventName(e.snapshot()[$0]) }) == "cancelled" { XCTAssertFalse(FileManager.default.fileExists(atPath: out2)) }
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
    }
}

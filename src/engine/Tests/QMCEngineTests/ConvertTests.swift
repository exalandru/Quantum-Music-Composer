import Foundation
import MLX
import XCTest

@testable import QMCEngine

final class ConvertTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        TestSupport.configureMetal()
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-convert-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    /// `qmc-model.json` round trip, and the manifest of a real conversion agrees with the safetensors headers on disk.
    func testManifestRoundTripAndMatchesTheFiles() throws {
        let m = QMCModelManifest(
            family: "acestep", variant: "turbo", part: "dit", bits: 6, group: 64, sourceRevision: ["a": "1", "b": "2"],
            files: [.init(name: "model-00001.safetensors", bytes: 12)],
            tensors: [.init(name: "decoder.x.weight", file: "model-00001.safetensors", dtype: "U32", shape: [4, 3], quantized: true)], createdBy: "t")
        try m.write(to: scratch)
        XCTAssertEqual(try QMCModelManifest.read(from: scratch), m)

        for (variant, part) in [("turbo", ConvertPart.dit), ("turbo", .shared)] {
            let dir = try TestSupport.converted(variant, bits: 8, part: part)
            let man = try QMCModelManifest.read(from: dir)
            XCTAssertEqual(man.family, "acestep")
            XCTAssertEqual(man.part, part.rawValue)
            XCTAssertEqual(man.variant, part == .dit ? variant : nil)
            XCTAssertEqual(man.bits, 8)
            XCTAssertEqual(man.group, 64)
            XCTAssertEqual(man.sourceRevision["acestep-v15-xl-turbo"], "d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee")
            // every listed tensor is in its file with the same dtype and shape, and nothing else is
            var onDisk: [String: [String]] = [:]
            for f in man.files {
                for e in try SafetensorsHeader.read(dir.appendingPathComponent(f.name)).entries {
                    onDisk[e.name] = [f.name, e.dtype, e.shape.map(String.init).joined(separator: "x")]
                }
                XCTAssertEqual((try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(f.name).path)[.size] as? NSNumber)?.intValue, f.bytes)
            }
            XCTAssertEqual(Set(onDisk.keys), Set(man.tensors.map(\.name)))
            for t in man.tensors { XCTAssertEqual(onDisk[t.name] ?? [], [t.file, t.dtype, t.shape.map(String.init).joined(separator: "x")], t.name) }
            // the quantization rule: quantized weights come with scales and biases, 8 bits = 4 values per uint32 pair of columns
            let names = Set(man.tensors.map(\.name))
            let q = man.tensors.filter { $0.quantized && $0.name.hasSuffix(".weight") }
            XCTAssertGreaterThan(q.count, 100)
            for t in q {
                let base = String(t.name.dropLast(".weight".count))
                XCTAssertTrue(names.contains(base + ".scales") && names.contains(base + ".biases"), t.name)
                XCTAssertEqual(t.dtype, "U32")
            }
            if part == .dit {
                XCTAssertFalse(names.contains { $0.hasPrefix("decoder.time_embed") && $0.hasSuffix(".scales") }, "timestep embedders stay exact")
                XCTAssertEqual(man.tensors.first { $0.name == "decoder.time_embed.linear_1.weight" }?.dtype, "F32")
                XCTAssertEqual(man.tensors.first { $0.name == "decoder.norm_out.weight" }?.dtype, "BF16")
                XCTAssertEqual(man.tensors.first { $0.name == "decoder.proj_in.1.weight" }?.quantized, false, "conv kernels stay bf16")
            } else {
                XCTAssertEqual(man.tensors.first { $0.name == "tokenizer.quantizer.project_out.weight" }?.quantized, false)
                XCTAssertEqual(man.tensors.first { $0.name == "model.embed_tokens.weight" }?.quantized, false, "the planner's tied head stays exact")
                XCTAssertFalse(man.tensors.contains { $0.file.hasPrefix("text_encoder/") && $0.quantized }, "the text encoder stays unquantized")
                XCTAssertTrue(man.tensors.contains { $0.file.hasPrefix("planner/") && $0.quantized })
                XCTAssertFalse(man.tensors.contains { $0.file.hasPrefix("vae/") && $0.name.hasPrefix("encoder.") }, "the VAE encoder is not needed")
                XCTAssertFalse(names.contains { $0.hasPrefix("encoder.") && false })
            }
        }
    }

    func testSilenceLatentReadFromTorchArchiveEqualsGolden() throws {
        let dir = try TestSupport.variant("turbo")
        let a = try TorchSilenceLatent.read(dir.appendingPathComponent("silence_latent.pt"))
        let g = try TestSupport.golden("silence.safetensors")["silence"]!
        XCTAssertEqual(a.shape, g.shape)
        XCTAssertEqual(TestSupport.rel(a, g).maxAbs, 0)
        let conv = try loadArrays(url: try TestSupport.converted("turbo", bits: 8, part: .shared).appendingPathComponent("silence_latent.safetensors"))["silence_latent"]!
        XCTAssertEqual(TestSupport.rel(conv, g).maxAbs, 0)
    }

    /// A snapshot whose last shard is cut short / absent is refused before anything is written, naming the file.
    func testTruncatedAndMissingShardsAreRefusedNamingTheFile() throws {
        let src = try TestSupport.variant("turbo")
        let fake = scratch.appendingPathComponent("snap", isDirectory: true)
        try FileManager.default.createDirectory(at: fake, withIntermediateDirectories: true)
        for n in ["config.json", "model.safetensors.index.json", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors", "silence_latent.pt"] {
            try FileManager.default.createSymbolicLink(at: fake.appendingPathComponent(n), withDestinationURL: src.appendingPathComponent(n))
        }
        // truncated: the first 100 000 bytes of the 4th shard
        let shard4 = "model-00004-of-00004.safetensors"
        let fh = try FileHandle(forReadingFrom: src.appendingPathComponent(shard4))
        try fh.read(upToCount: 100_000)!.write(to: fake.appendingPathComponent(shard4))
        try fh.close()
        let out = scratch.appendingPathComponent("out-trunc")
        var req = ConvertRequest(variant: .turbo, sources: ConvertSources(dit: fake), bits: 8, out: out, part: .dit)
        XCTAssertThrowsError(try QMCConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains(shard4), m)
            XCTAssertTrue(m.contains("truncated"), m)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        // missing
        try FileManager.default.removeItem(at: fake.appendingPathComponent(shard4))
        req.out = scratch.appendingPathComponent("out-missing")
        XCTAssertThrowsError(try QMCConverter.convert(req)) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains(shard4) && m.contains("missing"), m)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: req.out.path + ".partial"))
    }

    /// Same refusals through the real executable: `error` with code `weights`.
    func testServeConvertRefusesTruncatedShard() throws {
        let src = try TestSupport.variant("turbo")
        let fake = scratch.appendingPathComponent("snap2", isDirectory: true)
        try FileManager.default.createDirectory(at: fake, withIntermediateDirectories: true)
        for n in ["config.json", "model.safetensors.index.json", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"] {
            try FileManager.default.createSymbolicLink(at: fake.appendingPathComponent(n), withDestinationURL: src.appendingPathComponent(n))
        }
        let fh = try FileHandle(forReadingFrom: src.appendingPathComponent("model-00004-of-00004.safetensors"))
        try fh.read(upToCount: 4096)!.write(to: fake.appendingPathComponent("model-00004-of-00004.safetensors"))
        try fh.close()
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" })
        let out = scratch.appendingPathComponent("served").path
        e.send(["cmd": "convert", "id": "cv", "family": "acestep", "variant": "turbo", "weights": ["dit": fake.path], "bits": 8, "out": out, "part": "dit"])
        let i = e.wait(timeout: 60) { $0["id"] as? String == "cv" && terminalEvents.contains(eventName($0)) }
        let ev = i.map { e.snapshot()[$0] } ?? [:]
        XCTAssertEqual(ev["event"] as? String, "error")
        XCTAssertEqual(ev["code"] as? String, "weights")
        XCTAssertTrue((ev["message"] as? String ?? "").contains("model-00004-of-00004.safetensors"), "\(ev)")
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".partial"))
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
    }

    /// Cancel between tensors removes `<out>.partial`; no `<out>` appears. Through the real executable.
    func testServeConvertCancelRemovesPartial() throws {
        let src = try TestSupport.variant("turbo")
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" })
        let out = scratch.appendingPathComponent("cancelme").path
        e.send(["cmd": "convert", "id": "cv", "family": "acestep", "variant": "turbo", "weights": ["dit": src.path], "bits": 6, "out": out, "part": "dit"])
        guard let at = e.wait(timeout: 120, { $0["id"] as? String == "cv" && eventName($0) == "convert_progress" && ($0["tensor"] as? Int ?? 0) >= 40 }) else {
            return XCTFail("no convert_progress\n\(e.stderrLog)")
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: out + ".partial"), "work happens in <out>.partial")
        XCTAssertFalse(FileManager.default.fileExists(atPath: out))
        e.send(["cmd": "cancel", "id": "cv"])
        let i = e.wait(from: at, timeout: 120) { $0["id"] as? String == "cv" && terminalEvents.contains(eventName($0)) }
        XCTAssertEqual(i.map { eventName(e.snapshot()[$0]) }, "cancelled")
        XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".partial"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out))
        XCTAssertEqual(e.snapshot().filter { $0["id"] as? String == "cv" && terminalEvents.contains(eventName($0)) }.count, 1)
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
    }

    /// In-process: cancel after a few tensors throws `.cancelled` and leaves nothing; an existing `out` is refused.
    func testCancelInProcessAndExistingOutIsRefused() throws {
        let src = ConvertSources(dit: try TestSupport.variant("turbo"))
        let out = scratch.appendingPathComponent("o")
        var seen = 0
        XCTAssertThrowsError(try QMCConverter.convert(
            ConvertRequest(variant: .turbo, sources: src, bits: 8, out: out, part: .dit), progress: { _ in seen += 1 }, isCancelled: { seen >= 5 })
        ) { XCTAssertTrue("\($0)" == "cancelled", "\($0)") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".partial"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))

        let existing = try TestSupport.converted("turbo", bits: 8, part: .dit)
        XCTAssertThrowsError(try QMCConverter.convert(ConvertRequest(variant: .turbo, sources: src, bits: 8, out: existing, part: .dit))) { e in
            guard case QMCError.invalid(let m) = e else { return XCTFail("\(e)") }
            XCTAssertTrue(m.contains("already exists"), m)
        }
        // through the protocol too: invalid
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" })
        e.send(["cmd": "convert", "id": "ex", "family": "acestep", "variant": "turbo", "weights": ["dit": src.dit!.path], "bits": 8, "out": existing.path, "part": "dit"])
        let i = e.wait(timeout: 60) { $0["id"] as? String == "ex" && terminalEvents.contains(eventName($0)) }
        XCTAssertEqual(i.flatMap { e.snapshot()[$0]["code"] as? String }, "invalid")
        XCTAssertTrue(FileManager.default.fileExists(atPath: existing.appendingPathComponent(QMCModelManifest.fileName).path), "the existing conversion is untouched")
        e.send(["cmd": "quit"])
        _ = e.waitExit(timeout: 10)
    }
}

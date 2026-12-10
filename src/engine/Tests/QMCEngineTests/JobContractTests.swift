import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// CPU-only tests of the store job contract (PROTOCOL.md § weights): file maps, the extension-less loader, quantization facts, view
/// directories. No real weights, no GPU work: tensors are described by their shapes or written by hand as tiny safetensors files.
final class JobContractTests: XCTestCase {
    var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-job-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: scratch) }

    // MARK: helpers

    /// A safetensors file written by hand (zero-filled data): `(name, dtype, shape)`.
    @discardableResult
    func writeSafetensors(_ name: String, _ tensors: [(String, String, [Int])], extraHeader: [String: Any] = [:]) throws -> URL {
        let size = ["F32": 4, "F16": 2, "BF16": 2, "U32": 4]
        var header: [String: Any] = extraHeader
        var offset = 0
        for (n, dt, shape) in tensors {
            let bytes = shape.reduce(1, *) * size[dt]!
            header[n] = ["dtype": dt, "shape": shape, "data_offsets": [offset, offset + bytes]] as [String: Any]
            offset += bytes
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var data = Data()
        var len = UInt64(json.count).littleEndian
        withUnsafeBytes(of: &len) { data.append(contentsOf: $0) }
        data.append(json)
        data.append(Data(count: offset))
        let url = scratch.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    func fixtureJSON(_ name: String) throws -> [String: Any] {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures").appendingPathComponent(name)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    }

    var sourcesRoot: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Sources")
    }

    func expectWeights(_ body: @autoclosure () throws -> Any, contains: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try body(), file: file, line: line) { e in
            guard case QMCError.weights(let m) = e else { return XCTFail("not a weights error: \(e)", file: file, line: line) }
            XCTAssertTrue(m.contains(contains), "'\(m)' does not contain '\(contains)'", file: file, line: line)
        }
    }

    func expectInvalid(_ body: @autoclosure () throws -> Any, contains: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try body(), file: file, line: line) { e in
            guard case QMCError.invalid(let m) = e else { return XCTFail("not an invalid error: \(e)", file: file, line: line) }
            XCTAssertTrue(m.contains(contains), "'\(m)' does not contain '\(contains)'", file: file, line: line)
        }
    }

    // MARK: ModelFiles

    func testModelFilesLookupMissingAndListing() throws {
        let a = scratch.appendingPathComponent("blob-a"), b = scratch.appendingPathComponent("blob-b"), c = scratch.appendingPathComponent("blob-c")
        for u in [a, b, c] { try Data("x".utf8).write(to: u) }
        let f = ModelFiles([
            "dit/model-00002.safetensors": b, "dit/model-00001.safetensors": a, "dit/config.json": c,
            "vae/config.json": c, "dit/ghost.safetensors": scratch.appendingPathComponent("not-on-disk"),
        ])
        XCTAssertEqual(try f.url("dit/config.json"), c)
        XCTAssertTrue(f.has("vae/config.json"))
        // a path the job did not give: the error names the LOGICAL path
        expectWeights(try f.url("shared/qmc-model.json"), contains: "shared/qmc-model.json")
        // a path the job gave but that is not on disk: logical and physical path
        expectWeights(try f.url("dit/ghost.safetensors"), contains: "dit/ghost.safetensors")
        // prefix + suffix listing, sorted by logical path, not by directory or by physical name
        XCTAssertEqual(f.files(under: "dit/", suffix: ".safetensors").map(\.logical), ["dit/ghost.safetensors", "dit/model-00001.safetensors", "dit/model-00002.safetensors"])
        XCTAssertEqual(try f.sub("dit/").requiredURLs(under: "model-", suffix: ".safetensors"), [a, b])
        XCTAssertEqual(f.sub("dit/").logicalPaths, ["config.json", "ghost.safetensors", "model-00001.safetensors", "model-00002.safetensors"])
        expectWeights(try f.requiredURLs(under: "planner/", suffix: ".safetensors"), contains: "planner/")
        // the physical names carry no information
        XCTAssertEqual(a.pathExtension, "")
    }

    func testModelFilesFromDirectory() throws {
        let d = scratch.appendingPathComponent("snap", isDirectory: true)
        try FileManager.default.createDirectory(at: d.appendingPathComponent("sub"), withIntermediateDirectories: true)
        try Data("1".utf8).write(to: d.appendingPathComponent("config.json"))
        try Data("2".utf8).write(to: d.appendingPathComponent("sub/inner.bin"))
        let f = try ModelFiles(directory: d, prefix: "p/")
        XCTAssertEqual(f.logicalPaths, ["p/config.json", "p/sub/inner.bin"])
        XCTAssertEqual(try ModelFiles(directory: d, recursive: false).logicalPaths, ["config.json"])
        expectWeights(try ModelFiles(directory: scratch.appendingPathComponent("nope")), contains: "missing")
    }

    // MARK: the extension-less loader (I4)

    func testLoaderReadsAFileWhateverItIsCalled() throws {
        let src = try writeSafetensors("t.safetensors", [("w", "F32", [2, 3]), ("b", "F16", [4])])
        let plain = scratch.appendingPathComponent("0f3a9c")  // a store blob: no extension
        let bin = scratch.appendingPathComponent("model.bin")  // a misleading extension
        let odd = scratch.appendingPathComponent("weights.gguf")
        for u in [plain, bin, odd] { try FileManager.default.copyItem(at: src, to: u) }
        for u in [src, plain, bin, odd] {
            let t = try loadSafetensors(u)
            XCTAssertEqual(Set(t.keys), ["w", "b"], u.lastPathComponent)
            XCTAssertEqual(t["w"]!.shape, [2, 3])
            XCTAssertEqual(t["b"]!.dtype, .float16)
            XCTAssertEqual(t["w"]!.asArray(Float.self), [Float](repeating: 0, count: 6))
        }
        // the premise: MLX's own loader dispatches on the extension and refuses these names
        XCTAssertThrowsError(try loadArrays(url: plain))
        XCTAssertThrowsError(try loadArrays(url: bin))
        // `Weights(files:)` (every engine call site) goes through the same loader
        let w = try Weights(files: [plain, bin])
        XCTAssertEqual(Set(w.tensors.keys), ["w", "b"])
    }

    func testLoaderRefusesWithAWeightsErrorNamingTheFile() throws {
        expectWeights(try loadSafetensors(scratch.appendingPathComponent("absent")), contains: "absent")
        let junk = scratch.appendingPathComponent("junk")
        try Data("this is not safetensors".utf8).write(to: junk)
        expectWeights(try loadSafetensors(junk), contains: "junk")
    }

    /// I4: the MLX loaders (which pick the format from the extension) are named in one source file only.
    func testNoExtensionBasedLoaderOutsideTheLoaderFile() throws {
        var hits: [String] = []
        let en = try XCTUnwrap(FileManager.default.enumerator(at: sourcesRoot, includingPropertiesForKeys: nil))
        for case let u as URL in en where u.pathExtension == "swift" {
            let text = try String(contentsOf: u, encoding: .utf8)
            for token in ["loadArrays(", "loadArraysAndMetadata("] where text.contains(token) { hits.append("\(u.lastPathComponent): \(token)") }
        }
        XCTAssertEqual(hits, ["Loader.swift: loadArrays("], "only the loader file may mention them (in its comment)")
        // D12: no dev environment reads of the silence latent / goldens in product code; no convert op in the server
        for f in ["QMCEngine/Pipeline.swift", "QMCEngine/Core.swift"] {
            let text = try String(contentsOf: sourcesRoot.appendingPathComponent(f), encoding: .utf8)
            XCTAssertFalse(text.contains("QMC_SILENCE_LATENT") || text.contains("QMC_GOLDENS"), f)
        }
        let server = try String(contentsOf: sourcesRoot.appendingPathComponent("QMCEngineServer/Server.swift"), encoding: .utf8)
        XCTAssertFalse(server.contains("\"convert\""), "the convert op is not served")
        let request = try String(contentsOf: sourcesRoot.appendingPathComponent("QMCEngineServer/Request.swift"), encoding: .utf8)
        XCTAssertFalse(request.contains("ConvertCommand"))
    }

    // MARK: quantization facts

    func testBitsAndGroupSizeAreCheckedAgainstTheLoadedShapes() throws {
        // one quantized Linear, in = 64: packed [out, in * bits / 32], scales [out, in / group]
        func weights(bits: Int, group: Int, inDim: Int = 64, groupSize: Int? = nil) -> Weights {
            Weights([
                "layers.0.q.weight": MLXArray.zeros([8, inDim * bits / 32], dtype: .uint32),
                "layers.0.q.scales": MLXArray.zeros([8, inDim / group], dtype: .float16),
                "layers.0.q.biases": MLXArray.zeros([8, inDim / group], dtype: .float16),
                "norm.weight": MLXArray.zeros([64]),
            ], groupSize: groupSize ?? group)
        }
        try weights(bits: 8, group: 64).verifyQuantization(bits: 8, groupSize: 64, model: "t")
        try weights(bits: 4, group: 32).verifyQuantization(bits: 4, groupSize: 32, model: "t")
        try weights(bits: 6, group: 128, inDim: 128).verifyQuantization(bits: 6, groupSize: 128, model: "t")
        try weights(bits: 8, group: 64).verifyQuantization(bits: 0, groupSize: 0, model: "t")  // not quantized: nothing to check
        expectWeights(try weights(bits: 8, group: 64).verifyQuantization(bits: 4, groupSize: 64, model: "dit"), contains: "dit")  // wrong bits
        expectWeights(try weights(bits: 8, group: 64).verifyQuantization(bits: 8, groupSize: 32, model: "dit"), contains: "group 32")  // wrong group
        expectWeights(try weights(bits: 4, group: 32).verifyQuantization(bits: 4, groupSize: 64, model: "lm"), contains: "layers.0.q")
        let none = Weights(["norm.weight": MLXArray.zeros([64])])
        expectWeights(try none.verifyQuantization(bits: 8, groupSize: 64, model: "lm"), contains: "no quantized Linear")
    }

    func testLinUsesTheJobsGroupSizeNotAConstant() throws {
        // scales [8, 2] and packed [8, 16]: group 32 means in = 64 and 8 bits; the old constant 64 would read in = 128 and 4 bits
        let t: [String: MLXArray] = [
            "p.weight": MLXArray.zeros([8, 16], dtype: .uint32), "p.scales": MLXArray.zeros([8, 2], dtype: .float16),
            "p.biases": MLXArray.zeros([8, 2], dtype: .float16),
        ]
        let l32 = try Lin(Weights(t, groupSize: 32), "p", bias: false, dtype: .float32)
        XCTAssertEqual(l32.bits, 8)
        XCTAssertEqual(l32.groupSize, 32)
        let l64 = try Lin(Weights(t, groupSize: 64), "p", bias: false, dtype: .float32)
        XCTAssertEqual(l64.bits, 4, "the same shapes read with group 64 are a different layer: the group size is a fact of the job")
        XCTAssertEqual(l64.groupSize, 64)
    }

    func testWeightsInitChecksTheJobsFactsOnLoadedFiles() throws {
        let f = try writeSafetensors("q", [("a.weight", "U32", [8, 16]), ("a.scales", "F16", [8, 1]), ("a.biases", "F16", [8, 1]), ("n.weight", "F32", [64])])
        let w = try Weights(files: [f], groupSize: 64, expectBits: 8, model: "dit")
        XCTAssertEqual(w.groupSize, 64)
        expectWeights(try Weights(files: [f], groupSize: 64, expectBits: 4, model: "dit"), contains: "dit")
        expectWeights(try Weights(files: [f], groupSize: 32, expectBits: 8, model: "dit"), contains: "group 32")
    }

    // MARK: job JSON

    func testJobWeightsDecodeTheStoreShape() throws {
        let json: [String: Any] = ["models": [[
            "modelId": "sa3-medium", "variant": "q8", "bits": 8, "groupSize": 64,
            "files": ["dit/model-00001.safetensors": "/blobs/aa/bb", "dit/config.json": "/blobs/cc/dd"],
        ] as [String: Any]]]
        guard case .models(let jw) = try WeightsSpec.parse(json) else { return XCTFail("not the store form") }
        let m = try jw.model("sa3-medium")
        XCTAssertEqual([m.variant, "\(m.bits)", "\(m.groupSize)"], ["q8", "8", "64"])
        XCTAssertEqual(m.files.map["dit/model-00001.safetensors"]?.path, "/blobs/aa/bb")
        expectWeights(try jw.model("heartmula-3b"), contains: "heartmula-3b")
        // raw parity forms stay
        guard case .raw(let r) = try WeightsSpec.parse(["snapshot": "/x"]) else { return XCTFail() }
        XCTAssertEqual(r, ["snapshot": "/x"])
        guard case .raw = try WeightsSpec.parse(["mula": "/a", "codec": "/b", "gen": "/c"]) else { return XCTFail() }
        // an unquantized model
        _ = try WeightsSpec.parse(["models": [["modelId": "heartmula-tokenizer", "variant": "native", "bits": 0, "groupSize": 0, "files": ["tokenizer/tokenizer.json": "/t"]]]])
    }

    func testTheOldConvertedSharedFormIsRefusedAsInvalid() throws {
        expectInvalid(try WeightsSpec.parse(["converted": "/a", "shared": "/b"]), contains: "no longer accepted")
        expectInvalid(try WeightsSpec.parse(["converted": "/a"]), contains: "no longer accepted")
        expectInvalid(try WeightsSpec.parse(["shared": "/b"]), contains: "no longer accepted")
    }

    func testMalformedJobWeightsAreInvalid() throws {
        func models(_ e: [String: Any]) -> [String: Any] { ["models": [e]] }
        let ok: [String: Any] = ["modelId": "m", "variant": "q8", "bits": 8, "groupSize": 64, "files": ["a/b.json": "/x"]]
        func with(_ k: String, _ v: Any?) -> [String: Any] { var d = ok; d[k] = v; return models(d) }
        _ = try WeightsSpec.parse(models(ok))
        expectInvalid(try WeightsSpec.parse(["models": []]), contains: "non-empty array")
        expectInvalid(try WeightsSpec.parse(["models": "x"]), contains: "array")
        expectInvalid(try WeightsSpec.parse(["models": [ok], "snapshot": "/x"]), contains: "cannot be combined")
        expectInvalid(try WeightsSpec.parse(["models": [ok, ok]]), contains: "twice")
        expectInvalid(try WeightsSpec.parse(with("modelId", "")), contains: "modelId")
        expectInvalid(try WeightsSpec.parse(with("variant", nil)), contains: "variant")
        expectInvalid(try WeightsSpec.parse(with("bits", 7)), contains: "bits")
        expectInvalid(try WeightsSpec.parse(with("bits", "8")), contains: "bits")
        expectInvalid(try WeightsSpec.parse(with("groupSize", 48)), contains: "groupSize")
        expectInvalid(try WeightsSpec.parse(with("groupSize", 0)), contains: "groupSize")  // bits 8 needs a real group size
        expectInvalid(try WeightsSpec.parse(with("files", [String: String]())), contains: "files")
        expectInvalid(try WeightsSpec.parse(with("files", ["a": "relative/path"])), contains: "absolute")
        expectInvalid(try WeightsSpec.parse(with("files", ["/abs": "/x"])), contains: "logical")
        expectInvalid(try WeightsSpec.parse(with("files", ["a/../b": "/x"])), contains: "logical")
        expectInvalid(try WeightsSpec.parse(["snapshot": "relative"]), contains: "absolute")
    }

    // MARK: golden requests, one per family (Fixtures/generate-*.json, enhance-gemma.json)

    /// Every fixture's weights are decoded, then given real (tiny) files under the same logical paths and handed to the family's
    /// layout constructor: the key set of the fixture is what the engine needs, and nothing else is read.
    func materialize(_ weights: [String: Any], family: String, variant: String?) throws -> [String: Any] {
        var out = weights
        var models: [[String: Any]] = []
        for var m in weights["models"] as! [[String: Any]] {
            var files = m["files"] as! [String: String]
            let id = m["modelId"] as! String
            for logical in files.keys.sorted() {
                let u = scratch.appendingPathComponent("blobs/\(id)/" + logical.replacingOccurrences(of: "/", with: "__"))  // no extension kept
                try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
                if logical.hasSuffix("qmc-model.json") {
                    let part = logical.components(separatedBy: "/").first!
                    let man = QMCModelManifest(
                        family: family, variant: part == "dit" ? variant : nil, part: part == "dit" || part == "lm" || part == "codec" ? part : "shared",
                        bits: part == "codec" ? 0 : (m["bits"] as! Int), group: 64, estimatorDType: part == "codec" ? "fp32" : nil, sourceRevision: [:], files: [], tensors: [],
                        createdBy: "test")
                    let enc = JSONEncoder()
                    try enc.encode(man).write(to: u)
                } else {
                    try Data("{}".utf8).write(to: u)
                }
                files[logical] = u.path
            }
            m["files"] = files
            models.append(m)
        }
        out["models"] = models
        return out
    }

    func testGoldenRequestAcestepDecodesAndBuildsTheLayout() throws {
        let r = try fixtureJSON("generate-acestep.json")
        XCTAssertEqual(r["family"] as? String, "acestep")
        guard case .models(let jw) = try WeightsSpec.parse(try XCTUnwrap(r["weights"] as? [String: Any])) else { return XCTFail() }
        XCTAssertEqual(jw.models.map(\.modelId), ["acestep-15-xl-sft"])
        let m = jw.models[0]
        XCTAssertEqual([m.bits, m.groupSize], [8, 64])
        for logical in ["dit/config.json", "dit/model-00005.safetensors", "condition/model-00001.safetensors", "planner/tokenizer.json", "shared/qmc-model.json",
                        "silence_latent/silence_latent.safetensors", "text_encoder/tokenizer_config.json", "vae/diffusion_pytorch_model-00001.safetensors"] {
            XCTAssertTrue(m.files.has(logical), logical)
        }
        XCTAssertEqual(m.files.map["dit/qmc-model.json"]?.pathExtension, "", "blob paths carry no extension")
        // a layout from the fixture's key set (tiny stand-in files)
        let real = try materialize(try XCTUnwrap(r["weights"] as? [String: Any]), family: "acestep", variant: "sft")
        guard case .models(let live) = try WeightsSpec.parse(real) else { return XCTFail() }
        let layout = try ACEWeightLayout.job(live, variant: .sft)
        XCTAssertEqual([layout.bits, layout.groupSize], [8, 64])
        XCTAssertTrue(layout.hasPlanner)
        XCTAssertNoThrow(try layout.requirePlanner())
        XCTAssertEqual(layout.files.files(under: "dit/", suffix: ".safetensors").count, 5)
        // the variant is a fact of dit/qmc-model.json read through the map
        expectWeights(try ACEWeightLayout.job(live, variant: .turbo), contains: "not turbo")
    }

    func testGoldenRequestStableAudioDecodesAndBuildsTheLayout() throws {
        let r = try fixtureJSON("generate-stableaudio3.json")
        let real = try materialize(try XCTUnwrap(r["weights"] as? [String: Any]), family: "stableaudio3", variant: nil)
        guard case .models(let live) = try WeightsSpec.parse(real) else { return XCTFail() }
        let layout = try SA3WeightLayout.job(live)
        XCTAssertEqual([layout.bits, layout.groupSize], [8, 64])
        XCTAssertEqual(layout.ditFiles.count, 2)
        XCTAssertEqual(layout.decoderFiles.count, 1)
        XCTAssertEqual(layout.textFiles.count, 1)
        XCTAssertEqual(layout.tokenizer.logicalPaths, ["tokenizer.json", "tokenizer_config.json"])
        XCTAssertEqual(layout.weightDType, .bfloat16)
    }

    func testGoldenRequestHeartmulaDecodesAndBuildsTheLayout() throws {
        let r = try fixtureJSON("generate-heartmula.json")
        guard case .models(let jw) = try WeightsSpec.parse(try XCTUnwrap(r["weights"] as? [String: Any])) else { return XCTFail() }
        XCTAssertEqual(jw.models.map(\.modelId), ["heartmula-3b", "heartmula-tokenizer"])
        XCTAssertEqual(try jw.model("heartmula-tokenizer").files.logicalPaths, ["tokenizer/tokenizer.json"])
        XCTAssertEqual([try jw.model("heartmula-tokenizer").bits, try jw.model("heartmula-tokenizer").groupSize], [0, 0])
        let real = try materialize(try XCTUnwrap(r["weights"] as? [String: Any]), family: "heartmula", variant: nil)
        guard case .models(let live) = try WeightsSpec.parse(real) else { return XCTFail() }
        let layout = try HeartWeightLayout.job(live)
        XCTAssertEqual([layout.bits, layout.groupSize, layout.lmFiles.count, layout.codecFiles.count], [8, 64, 5, 7])
        XCTAssertEqual(layout.codecWeightDType, .float32, "the codec keeps its own dtype fact, whatever the LM's bits")
        XCTAssertEqual(layout.lmWeightDType, .bfloat16)
        // the tokenizer model is required
        let only = JobWeights(models: live.models.filter { $0.modelId == "heartmula-3b" })
        expectWeights(try HeartWeightLayout.job(only), contains: "heartmula-tokenizer")
    }

    func testGoldenRequestEnhanceDecodesAndFlattensTheView() throws {
        let r = try fixtureJSON("enhance-gemma.json")
        guard case .models(let jw) = try WeightsSpec.parse(try XCTUnwrap(r["weights"] as? [String: Any])) else { return XCTFail() }
        let m = try jw.model(PromptRewriter.modelId)
        XCTAssertEqual(m.files.files(under: "model/", suffix: ".safetensors").count, 2)
        // flattened view: model/* and tokenizer/* side by side, named by logical path below their prefix
        let links = try PromptRewriter.viewLinks(m.files)
        XCTAssertEqual(
            Set(links.keys),
            ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "chat_template.jinja",
             "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"])
        XCTAssertEqual(links["tokenizer.json"], m.files.map["tokenizer/tokenizer.json"])
        // a name in both prefixes cannot be flattened
        let clash = ModelFiles(["model/config.json": URL(fileURLWithPath: "/a"), "tokenizer/config.json": URL(fileURLWithPath: "/b")])
        expectWeights(try PromptRewriter.viewLinks(clash), contains: "collides")
    }

    /// A header-only safetensors file holding one 1-element F32 tensor per name.
    private func shard(_ dir: URL, _ name: String, tensors: [String]) throws -> URL {
        var header: [String: Any] = [:]
        for (i, t) in tensors.enumerated() { header[t] = ["dtype": "F32", "shape": [1], "data_offsets": [i * 4, i * 4 + 4]] }
        let json = try JSONSerialization.data(withJSONObject: header)
        var data = Data(withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) })
        data.append(json)
        data.append(Data(count: tensors.count * 4))
        let u = dir.appendingPathComponent(name)
        try data.write(to: u)
        return u
    }

    func testRewriterDropsTheMTPDraftHeadShardAndItsIndex() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-mtp-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let b = URL(fileURLWithPath: "/unused")
        let body = try shard(dir, "body.safetensors", tensors: ["language_model.model.layers.0.mlp.up_proj.weight"])
        let head = try shard(dir, "head.safetensors", tensors: ["language_model.mtp.pre_projection.weight", "language_model.mtp.model.norm.weight"])
        let links: [String: URL] = [
            "config.json": b, "model-00001-of-00001.safetensors": body, "model-mtp.safetensors": head,
            "model.safetensors.index.json": b, "tokenizer.json": b,
        ]
        XCTAssertEqual(try PromptRewriter.withoutDraftHead(links).keys.sorted(), ["config.json", "model-00001-of-00001.safetensors", "tokenizer.json"])
        // no draft head: the index stays
        let plain = links.filter { $0.key != "model-mtp.safetensors" }
        XCTAssertEqual(try PromptRewriter.withoutDraftHead(plain).keys.sorted(), plain.keys.sorted())
        // a shard mixing head and backbone tensors is refused, not half-loaded
        let mixed = try shard(dir, "mixed.safetensors", tensors: ["language_model.mtp.model.norm.weight", "language_model.model.norm.weight"])
        expectWeights(try PromptRewriter.withoutDraftHead(["model-mtp.safetensors": mixed]), contains: "mixes")
    }

    // MARK: view directory

    func testViewDirectoryIsCreatedWithLinksAndRemoved() throws {
        let a = scratch.appendingPathComponent("blob-a"), b = scratch.appendingPathComponent("blob-b")
        try Data("A".utf8).write(to: a)
        try Data("B".utf8).write(to: b)
        let root = scratch.appendingPathComponent("engine-tmp", isDirectory: true)
        let view = try ViewDirectory(key: "gemma-4-e4b-it", links: ["config.json": a, "model-00001-of-00002.safetensors": b, "sub/x.json": a], root: root)
        XCTAssertTrue(view.url.path.hasPrefix(root.appendingPathComponent("views").path))
        for (name, want) in [("config.json", "A"), ("model-00001-of-00002.safetensors", "B"), ("sub/x.json", "A")] {
            let p = view.url.appendingPathComponent(name)
            XCTAssertNotNil(try? FileManager.default.destinationOfSymbolicLink(atPath: p.path), name)
            XCTAssertEqual(try String(contentsOf: p, encoding: .utf8), want, "the link resolves to the blob")
        }
        // a symlink named *.safetensors is what a folder-only loader enumerates, though the blob has no extension
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: view.url.path).filter { $0.hasSuffix(".safetensors") }, ["model-00001-of-00002.safetensors"])
        view.remove()
        XCTAssertFalse(FileManager.default.fileExists(atPath: view.url.path), "removed on unload")
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.path), "the blobs stay")
        view.remove()  // idempotent
        // removed when the owner goes away, and by the engine-exit sweep
        var again: ViewDirectory? = try ViewDirectory(key: "k", links: ["c": a], root: root)
        let path = again!.url.path
        again = nil
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        _ = try ViewDirectory(key: "k2", links: ["c": a], root: root)
        ViewDirectory.removeAll(root: root)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
        XCTAssertThrowsError(try ViewDirectory(key: "bad", links: ["../escape": a], root: root))
    }

    // MARK: tokenizers from the file map

    func testTokenizerIsBuiltFromTheFileMapWithoutAFolder() throws {
        let dir = scratch.appendingPathComponent("tok", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        // extension-less names, kept apart: the store's layout, not a model folder
        let tj = dir.appendingPathComponent("1a2b"), tc = dir.appendingPathComponent("3c4d")
        let data: [String: Any] = [
            "version": "1.0", "added_tokens": [] as [Any],
            "model": ["type": "BPE", "vocab": ["a": 0, "b": 1, "ab": 2], "merges": ["a b"]] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: data).write(to: tj)
        try JSONSerialization.data(withJSONObject: ["tokenizer_class": "PreTrainedTokenizer"]).write(to: tc)
        let files = ModelFiles(["planner/tokenizer.json": tj, "planner/tokenizer_config.json": tc])
        let tok = try TokenizerLoading.tokenizer(files, prefix: "planner/")
        XCTAssertEqual(tok.encode(text: "ab", addSpecialTokens: false), [2])
        XCTAssertEqual(tok.encode(text: "ba", addSpecialTokens: false), [1, 0])
        expectWeights(try TokenizerLoading.tokenizer(files, prefix: "text_encoder/"), contains: "text_encoder/tokenizer_config.json")
        // without tokenizer_class the config is refused with the logical path named
        try JSONSerialization.data(withJSONObject: ["x": 1]).write(to: tc)
        expectWeights(try TokenizerLoading.tokenizer(files, prefix: "planner/"), contains: "tokenizer_class")
    }

    // MARK: the server over the real executable (no weights: refusals only)

    func testServeRefusesConvertAndReadsTheStoreShape() throws {
        let e = try EngineProcess()
        XCTAssertNotNil(e.wait(timeout: 30) { eventName($0) == "ready" }, "no ready line\n\(e.stderrLog)")
        e.send(["cmd": "convert", "id": "cv", "family": "acestep", "variant": "turbo", "weights": ["dit": "/x"], "bits": 8, "out": "/tmp/qmc-no", "part": "dit"])
        let i = e.wait(timeout: 20) { $0["id"] as? String == "cv" && eventName($0) == "error" }
        let ev = i.map { e.snapshot()[$0] } ?? [:]
        XCTAssertEqual(ev["code"] as? String, "invalid")
        XCTAssertTrue((ev["message"] as? String ?? "").contains("unknown cmd convert"), "\(ev)")
        XCTAssertFalse(FileManager.default.fileExists(atPath: "/tmp/qmc-no.partial"))

        // each golden request: the engine decodes the new shape and, the blobs being absent, names the first missing LOGICAL path
        for (name, id, expect) in [("generate-acestep.json", "ace", "dit/qmc-model.json"), ("generate-stableaudio3.json", "sa3", "dit/qmc-model.json"),
                                   ("generate-heartmula.json", "heart", "lm/qmc-model.json")] {
            var r = try fixtureJSON(name)
            r["id"] = id
            r["takes"] = [["seed": 1, "out": scratch.appendingPathComponent("\(id).wav").path]]
            e.send(r)
            let j = e.wait(timeout: 30) { $0["id"] as? String == id && terminalEvents.contains(eventName($0)) }
            let t = j.map { e.snapshot()[$0] } ?? [:]
            XCTAssertEqual(t["code"] as? String, "weights", "\(name): \(t)")
            XCTAssertTrue((t["message"] as? String ?? "").contains(expect), "\(name): \(t)")
        }
        // the retired form is `invalid`
        var old = try fixtureJSON("generate-acestep.json")
        old["id"] = "old"
        old["weights"] = ["converted": "/a", "shared": "/b"]
        e.send(old)
        let k = e.wait(timeout: 30) { $0["id"] as? String == "old" && terminalEvents.contains(eventName($0)) }
        XCTAssertEqual(k.flatMap { e.snapshot()[$0]["code"] as? String }, "invalid")
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
    }

    /// D13: the engine finds its SwiftPM resource bundle (`genres_vocab.txt`) next to the executable, with no weights. `scripts/build-app.sh`
    /// copies the bundle beside the packaged `qmc-engine` and runs this same mode on it.
    func testSelfCheckLoadsTheBundledResource() throws {
        let e = try EngineProcess(arguments: ["--self-check"])
        let i = e.wait(timeout: 30) { eventName($0) == "self-check" || eventName($0) == "error" }
        let ev = i.map { e.snapshot()[$0] } ?? [:]
        XCTAssertEqual(eventName(ev), "self-check", "\(ev)\n\(e.stderrLog)")
        XCTAssertGreaterThan(ev["genres"] as? Int ?? 0, 100_000)
        XCTAssertEqual(e.waitExit(timeout: 10), 0)
        // and the build script copies the bundle and fails the build without it
        let script = try String(contentsOf: sourcesRoot.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("scripts/build-app.sh"), encoding: .utf8)
        XCTAssertTrue(script.contains("QMCEngine_QMCEngine.bundle") && script.contains("genres_vocab.txt") && script.contains("--self-check"))
    }
}

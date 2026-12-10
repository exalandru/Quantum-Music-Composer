import Foundation
import XCTest

@testable import QMCCore

/// The developer's custom rewriter in the core: the folder turned into the job the engine runs (model id `custom-rewriter`, bits and
/// group size from the folder's `config.json`, the logical paths the engine reads), the folder errors, and the Settings that keep the toggle
/// and the folder (src/engine/PROTOCOL.md § weights, § enhance).
final class CustomRewriterTests: XCTestCase {
    var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("qmc-custom-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: root) }

    /// A Stylus-shaped folder: quantized config, two shards, the index, the marker and the tokenizer files.
    func stylusFolder(name: String = "stylus", quantization: String? = #""quantization": {"bits": 8, "group_size": 64}"#) throws -> URL {
        let d = root.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        let config = "{\"model_type\": \"gemma4\"\(quantization.map { ", " + $0 } ?? "")}"
        try Data(config.utf8).write(to: d.appendingPathComponent("config.json"))
        for shard in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
            try Data("SHARD".utf8).write(to: d.appendingPathComponent(shard))
        }
        try Data("{}".utf8).write(to: d.appendingPathComponent("model.safetensors.index.json"))
        try Data(#"{"model":"stylus-4b","version":"1.5","promptFormat":1}"#.utf8).write(to: d.appendingPathComponent("stylus.json"))
        for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"] {
            try Data("{}".utf8).write(to: d.appendingPathComponent(f))
        }
        return d
    }

    // MARK: the job

    func testTheFolderBecomesTheStoreShapedJob() throws {
        let folder = try stylusFolder()
        let weights = try CustomRewriterFolder.engineWeights(folder: folder)
        XCTAssertEqual(weights.models.count, 1)
        let m = weights.models[0]
        XCTAssertEqual(m.modelId, "custom-rewriter")
        XCTAssertEqual(m.variant, "q8")
        XCTAssertEqual(m.bits, 8)
        XCTAssertEqual(m.groupSize, 64)
        let p = folder.path
        XCTAssertEqual(m.files, [
            "model/config.json": "\(p)/config.json",
            "model/model-00001-of-00002.safetensors": "\(p)/model-00001-of-00002.safetensors",
            "model/model-00002-of-00002.safetensors": "\(p)/model-00002-of-00002.safetensors",
            "model/model.safetensors.index.json": "\(p)/model.safetensors.index.json",
            "model/stylus.json": "\(p)/stylus.json",
            "tokenizer/tokenizer.json": "\(p)/tokenizer.json",
            "tokenizer/tokenizer_config.json": "\(p)/tokenizer_config.json",
            "tokenizer/chat_template.jinja": "\(p)/chat_template.jinja",
            "tokenizer/generation_config.json": "\(p)/generation_config.json",
        ])
        // The wire form the engine validates: `models` with the facts and the logical paths.
        let json = try XCTUnwrap((weights.json()["models"] as? [[String: Any]])?.first)
        XCTAssertEqual(json["modelId"] as? String, "custom-rewriter")
        XCTAssertEqual(json["bits"] as? Int, 8)
        XCTAssertEqual(json["groupSize"] as? Int, 64)
    }

    func testAFolderWithoutMarkerOrQuantizationIsAnUnquantizedGemmaShapedJob() throws {
        let folder = try stylusFolder(name: "plain", quantization: nil)
        try FileManager.default.removeItem(at: folder.appendingPathComponent("stylus.json"))
        try FileManager.default.removeItem(at: folder.appendingPathComponent("generation_config.json"))
        try FileManager.default.removeItem(at: folder.appendingPathComponent("chat_template.jinja"))
        let m = try CustomRewriterFolder.engineWeights(folder: folder).models[0]
        XCTAssertEqual(m.variant, "native")
        XCTAssertEqual(m.bits, 0)
        XCTAssertEqual(m.groupSize, 0)
        XCTAssertNil(m.files["model/stylus.json"], "no marker, no marker file in the job (the engine keeps the Gemma prompts)")
        XCTAssertEqual(Set(m.files.keys), [
            "model/config.json", "model/model-00001-of-00002.safetensors", "model/model-00002-of-00002.safetensors",
            "model/model.safetensors.index.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
        ])
    }

    // MARK: bad folders

    func testABadFolderSaysWhy() throws {
        XCTAssertEqual(try errorOf(root.appendingPathComponent("missing")),
                       .notAFolder(root.appendingPathComponent("missing").path))

        let file = root.appendingPathComponent("a-file.txt")
        try Data("x".utf8).write(to: file)
        XCTAssertEqual(try errorOf(file), .notAFolder(file.path))

        let noConfig = try stylusFolder(name: "no-config")
        try FileManager.default.removeItem(at: noConfig.appendingPathComponent("config.json"))
        XCTAssertEqual(try errorOf(noConfig), .missingFile("config.json", inFolder: noConfig.path))

        let noWeights = try stylusFolder(name: "no-weights")
        for f in try FileManager.default.contentsOfDirectory(atPath: noWeights.path) where f.hasSuffix(".safetensors") {
            try FileManager.default.removeItem(at: noWeights.appendingPathComponent(f))
        }
        XCTAssertEqual(try errorOf(noWeights), .missingFile("*.safetensors", inFolder: noWeights.path))

        let noTokenizer = try stylusFolder(name: "no-tokenizer")
        try FileManager.default.removeItem(at: noTokenizer.appendingPathComponent("tokenizer.json"))
        XCTAssertEqual(try errorOf(noTokenizer), .missingFile("tokenizer.json", inFolder: noTokenizer.path))
    }

    func testTheErrorsSayWhatIsWrong() {
        XCTAssertEqual(CustomRewriterFolderError.notAFolder("/x").errorDescription, "The custom rewriter folder is not a folder: /x")
        XCTAssertEqual(CustomRewriterFolderError.missingFile("config.json", inFolder: "/x").errorDescription,
                       "The custom rewriter folder has no config.json: /x")
    }

    private func errorOf(_ folder: URL) throws -> CustomRewriterFolderError {
        do {
            _ = try CustomRewriterFolder.engineWeights(folder: folder)
            XCTFail("\(folder.lastPathComponent) should be refused")
            return .notAFolder("")
        } catch let error as CustomRewriterFolderError {
            return error
        }
    }

    // MARK: Settings

    func testTheToggleAndTheFolderAreRememberedAndDefaultOff() throws {
        let url = root.appendingPathComponent("settings.json")
        XCTAssertFalse(Settings.load(from: url).customRewriterEnabled, "off by default")
        XCTAssertNil(Settings.load(from: url).customRewriterFolder)

        var s = Settings()
        s.customRewriterFolder = "/Volumes/Models/stylus"   // remembered while the toggle is off
        try s.save(to: url)
        var loaded = Settings.load(from: url)
        XCTAssertFalse(loaded.customRewriterEnabled)
        XCTAssertEqual(loaded.customRewriterFolder, "/Volumes/Models/stylus")

        loaded.customRewriterEnabled = true
        try loaded.save(to: url)
        XCTAssertEqual(Settings.load(from: url), loaded)
        XCTAssertEqual(Settings.load(from: url).defaultFormat, Settings().defaultFormat, "the other settings keep their values")
    }
}

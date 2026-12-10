import Foundation

/// The developer's custom rewriter (Settings → "Use custom rewriter"): any local MLX text-model folder, turned into the same job shape
/// the store produces, so the engine runs it with no change to the protocol. The engine detects the prompt format from the folder's
/// `stylus.json` marker (Stylus when present, the Gemma prompts otherwise). The job's model id is `custom-rewriter`. No store lease is
/// involved: the folder is the job's files.
public enum CustomRewriterFolder {
    /// The job's model id (the engine accepts it for the rewriter slot next to `gemma-4-e4b-it`).
    public static let modelId = "custom-rewriter"
    /// Files the job carries under `model/` besides `config.json` and the weights (the index, the Stylus marker).
    static let modelExtraFiles = ["model.safetensors.index.json", "stylus.json"]
    /// Files the job carries under `tokenizer/` when the folder has them.
    static let tokenizerFiles = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]
    /// The tokenizer files loading needs: a folder without them is refused.
    static let requiredTokenizerFiles = ["tokenizer.json", "tokenizer_config.json"]

    /// The job's `weights` for the folder: `model/config.json`, every `*.safetensors`, the index and `stylus.json` under `model/`, the tokenizer
    /// files under `tokenizer/`. `bits` and `groupSize` are the folder `config.json`'s `quantization` (`bits`, `group_size`); a folder without
    /// them is not quantized (0 / 0). A folder that lacks what loading needs throws `CustomRewriterFolderError`.
    public static func engineWeights(folder: URL) throws -> JobWeights {
        let path = folder.path
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory), isDirectory.boolValue,
              let names = try? FileManager.default.contentsOfDirectory(atPath: path)
        else {
            throw CustomRewriterFolderError.notAFolder(path)
        }
        guard names.contains("config.json") else { throw CustomRewriterFolderError.missingFile("config.json", inFolder: path) }
        let safetensors = names.filter { $0.hasSuffix(".safetensors") }.sorted()
        guard !safetensors.isEmpty else { throw CustomRewriterFolderError.missingFile("*.safetensors", inFolder: path) }
        for name in requiredTokenizerFiles where !names.contains(name) {
            throw CustomRewriterFolderError.missingFile(name, inFolder: path)
        }

        var bits = 0, groupSize = 0
        if let data = try? Data(contentsOf: folder.appendingPathComponent("config.json")),
           let config = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
           let quantization = config["quantization"] as? [String: Any] {
            bits = (quantization["bits"] as? Int) ?? 0
            groupSize = (quantization["group_size"] as? Int) ?? 0
        }

        var files: [String: String] = ["model/config.json": folder.appendingPathComponent("config.json").path]
        for name in safetensors + names.filter({ modelExtraFiles.contains($0) }) {
            files["model/" + name] = folder.appendingPathComponent(name).path
        }
        for name in tokenizerFiles where names.contains(name) {
            files["tokenizer/" + name] = folder.appendingPathComponent(name).path
        }
        let variant = bits > 0 ? "q\(bits)" : "native"
        return JobWeights(models: [JobModel(modelId: modelId, variant: variant, bits: bits, groupSize: groupSize, files: files)])
    }
}

/// Why a custom rewriter folder cannot be used; the message is what Settings and the Enhance note show.
public enum CustomRewriterFolderError: Error, LocalizedError, Equatable {
    case notAFolder(String)
    case missingFile(String, inFolder: String)

    public var errorDescription: String? {
        switch self {
        case .notAFolder(let path):
            return "The custom rewriter folder is not a folder: \(path)"
        case .missingFile(let name, let folder):
            return "The custom rewriter folder has no \(name): \(folder)"
        }
    }
}

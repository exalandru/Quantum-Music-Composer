import Foundation
import QuantumRewriting

/// The developer's custom rewriter (Settings → "Use custom rewriter"): any local MLX text-model folder, turned into the same job shape
/// the store produces, so the engine runs it with no change to the protocol. The folder rules (`QuantumRewriting.CustomRewriterFolder`) are
/// shared with Quantum Image Studio; this type maps the result to the engine job type. The engine detects the prompt format from the
/// folder's `stylus.json` marker (Stylus when present, the generic prompts otherwise). The job's model id is `custom-rewriter`. No store
/// lease is involved: the folder is the job's files.
public enum CustomRewriterFolder {
    /// The job's model id (the engine accepts it for the rewriter slot next to `gemma-4-e4b-it` and `stylus-4b`).
    public static let modelId = RewriterModelIds.custom

    /// The job's `weights` for the folder: `model/config.json`, every `*.safetensors`, the index and `stylus.json` under `model/`, the tokenizer
    /// files under `tokenizer/`. `bits` and `groupSize` are the folder `config.json`'s `quantization` (`bits`, `group_size`); a folder without
    /// them is not quantized (0 / 0). A folder that lacks what loading needs throws `CustomRewriterFolderError`.
    public static func engineWeights(folder: URL) throws -> JobWeights {
        let w = try QuantumRewriting.CustomRewriterFolder.weights(folder: folder)
        return JobWeights(models: [JobModel(modelId: w.modelId, variant: w.variant, bits: w.bits, groupSize: w.groupSize, files: w.files)])
    }
}

/// Why a custom rewriter folder cannot be used; the message is what Settings and the Enhance note show (the shared error of `QuantumRewriting`).
public typealias CustomRewriterFolderError = QuantumRewriting.CustomRewriterFolderError

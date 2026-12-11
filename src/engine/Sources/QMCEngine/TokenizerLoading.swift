import Foundation
import Hub
import QuantumRewriting
import Tokenizers

/// Tokenizers built from the job's files with swift-transformers' data-based initializer (`AutoTokenizer.from(tokenizerConfig:tokenizerData:strict:)`),
/// so no tokenizer needs a model folder (D9): `tokenizer.json` and `tokenizer_config.json` are read through the file map. The checks are
/// `QuantumRewriting.TokenizerPolicy`'s: strict loading and a `tokenizer_class` in `tokenizer_config.json` (the published ones have it).
public enum TokenizerLoading {
    /// `prefix` is the logical prefix of the model part that holds the tokenizer (`"planner/"`, `"text_encoder/"`, or `""` for a part-relative map).
    public static func tokenizer(_ files: ModelFiles, prefix: String = "") throws -> any Tokenizer {
        func object(_ name: String) throws -> [String: Any] {
            do { return try TokenizerPolicy.jsonObject(at: try files.url(prefix + name), named: prefix + name) } catch let error as RewriterError {
                throw QMCError.weights(error.message)
            }
        }
        func config(_ object: [String: Any]) -> Config { Config(Dictionary(uniqueKeysWithValues: object.map { (NSString(string: $0.key), $0.value) })) }
        let tokenizerConfig = try object("tokenizer_config.json")
        do { try TokenizerPolicy.requireTokenizerClass(in: tokenizerConfig, named: prefix + "tokenizer_config.json") } catch let error as RewriterError {
            throw QMCError.weights(error.message)
        }
        let data = try object("tokenizer.json")
        return try AutoTokenizer.from(tokenizerConfig: config(tokenizerConfig), tokenizerData: config(data), strict: TokenizerPolicy.strict)
    }
}

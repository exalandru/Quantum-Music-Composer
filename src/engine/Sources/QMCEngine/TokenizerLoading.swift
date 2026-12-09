import Foundation
import Hub
import Tokenizers

/// Tokenizers built from the job's files with swift-transformers' data-based initializer (`AutoTokenizer.from(tokenizerConfig:tokenizerData:)`),
/// so no tokenizer needs a model folder (D9): `tokenizer.json` and `tokenizer_config.json` are read through the file map.
public enum TokenizerLoading {
    /// `prefix` is the logical prefix of the model part that holds the tokenizer (`"planner/"`, `"text_encoder/"`, or `""` for a part-relative map).
    /// `tokenizer_config.json` must name its `tokenizer_class` (the published ones do).
    public static func tokenizer(_ files: ModelFiles, prefix: String = "") throws -> any Tokenizer {
        func object(_ name: String) throws -> [NSString: Any] {
            let u = try files.url(prefix + name)
            guard let d = try? Data(contentsOf: u), let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else {
                throw QMCError.weights("\(prefix + name) is not a JSON object: \(u.path)")
            }
            return Dictionary(uniqueKeysWithValues: o.map { (NSString(string: $0.key), $0.value) })
        }
        let config = try object("tokenizer_config.json")
        guard config["tokenizer_class"] is String else { throw QMCError.weights("\(prefix)tokenizer_config.json has no tokenizer_class") }
        let data = try object("tokenizer.json")
        return try AutoTokenizer.from(tokenizerConfig: Config(config), tokenizerData: Config(data))
    }
}

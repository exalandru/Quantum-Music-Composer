import Foundation
import MLX
import MLXNN
import Hub
import Tokenizers

// HeartMuLa 3B happy-new-year (HeartMuLa/HeartMuLa-oss-3B-happy-new-year) + HeartCodec (HeartMuLa/HeartCodec-oss-20260123), ported from
// HeartMuLa/heartlib @ 5858ca8 (torch). Parts of the structure (prompt layout, frame loop, windowing, SQ-Codec decoder, Llama-3 RoPE
// table) follow the MIT-licensed xocialize/mlx-heartmula-swift, which was read and adapted: see NOTICE. PORT-NOTES.md ("P7a").

// MARK: - Constants of the checkpoints (validated against the config.json files by `HeartConfig`)

public enum Heart {
    public static let sampleRate = 48_000
    public static let channels = 2
    public static let codebooks = 8
    /// 8192 codes + the special ids (any id >= `audioEOS` ends the song).
    public static let audioVocab = 8197
    public static let audioEOS = 8193
    public static let textVocab = 128_256
    public static let muqDim = 512
    public static let bosID = 128_000
    public static let eosID = 128_001
    /// One frame is 80 ms (12.5 Hz).
    public static let frameMs = 80
    public static let framesPerSecond = 12.5
    public static let dim = 3072

    // QMC 0.3 defaults (`heartmula.py`): cfg 3.0 (heartlib's own default is 1.5), top-k 50, temperature 1.0, 120 s default, 360 s cap.
    public static let defaultCFG: Float = 3.0
    public static let defaultTopK = 50
    public static let defaultTemperature: Float = 1.0
    public static let defaultSeconds = 120.0
    public static let maxSeconds = 360.0
    public static let minSeconds = 10.0
    /// What QMC 0.3 sends as the lyrics of an instrumental request.
    public static let instrumentalLyrics = "[Intro]\n\n[Interlude]\n\n[Interlude]\n\n[Outro]"

    /// Cap of the generation loop: the reference runs `max_audio_length_ms // 80` frames after the first one.
    public static func maxFrames(seconds: Double) -> Int { Int(seconds * 1000) / frameMs }

    /// QMC 0.3 `normalize_tags`: comma-separated, newlines separate too, no empty entries; `instrumental` is appended on request.
    public static func normalizeTags(_ prompt: String, instrumental: Bool) -> String {
        var tags = prompt.replacingOccurrences(of: "\n", with: ",").components(separatedBy: ",")
            .map { $0.pyStrip() }.filter { !$0.isEmpty }
        if instrumental && !tags.contains(where: { $0.lowercased() == "instrumental" }) { tags.append("instrumental") }
        return tags.joined(separator: ",")
    }
}

/// The numbers of the two `config.json` files this port is written for; any other checkpoint is refused.
public enum HeartConfig {
    public static func validateMula(_ url: URL) throws {
        guard let data = try? Data(contentsOf: url), let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw QMCError.weights("HeartMuLa config.json missing or unreadable: \(url.path)")
        }
        func int(_ k: String) -> Int? { (o[k] as? NSNumber)?.intValue }
        guard o["backbone_flavor"] as? String == "llama-3B", o["decoder_flavor"] as? String == "llama-300M",
              int("text_vocab_size") == Heart.textVocab, int("audio_vocab_size") == Heart.audioVocab,
              int("audio_num_codebooks") == Heart.codebooks, int("muq_dim") == Heart.muqDim
        else { throw QMCError.weights("config.json is not HeartMuLa 3B (llama-3B + llama-300M, 8 codebooks): \(url.path)") }
    }

    public static func validateCodec(_ url: URL) throws {
        guard let data = try? Data(contentsOf: url), let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw QMCError.weights("HeartCodec config.json missing or unreadable: \(url.path)")
        }
        func int(_ k: String) -> Int? { (o[k] as? NSNumber)?.intValue }
        func ints(_ k: String) -> [Int]? { (o[k] as? [NSNumber])?.map(\.intValue) }
        guard int("dim") == 512, int("codebook_size") == 8192, int("codebook_dim") == 32, int("num_quantizers") == 8,
              int("attention_head_dim") == 64, int("in_channels") == 1024, int("num_attention_heads") == 24, int("num_layers") == 24,
              int("num_layers_2") == 6, int("out_channels") == 256, int("sample_rate") == Heart.sampleRate, int("num_samples") == 2,
              ints("upsample_factors") == [5, 4, 4, 4, 3], ints("upsample_kernel_sizes") == [10, 8, 8, 8, 6],
              int("latent_hidden_dim") == 128, int("default_kernel_size") == 7, int("delay_kernel_size") == 5, int("init_channel") == 64,
              int("res_kernel_size") == 7, o["norm_type"] as? String == "ada_norm_single", o["causal"] as? Bool == true
        else { throw QMCError.weights("config.json is not HeartCodec-oss-20260123: \(url.path)") }
    }
}

// MARK: - Prompt

/// `HeartMuLaGenPipeline.preprocess`: `[tags ids ; one MuQ slot ; lyrics ids]`, the text column only (the audio columns are masked off).
public struct HeartPrompt {
    public let tagsIDs: [Int32]
    public let lyricsIDs: [Int32]
    /// Text token of every prompt position (the MuQ slot holds 0).
    public let text: [Int32]
    public let muqIndex: Int
    public var length: Int { text.count }
}

/// The Llama-3 tokenizer of `HeartMuLaGen` (`tokenizer.json`).
public struct HeartTokenizer {
    let tok: any Tokenizer
    public init(directory: URL) async throws {
        guard FileManager.default.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path) else {
            throw QMCError.weights("tokenizer.json missing: \(directory.path)")
        }
        // HeartMuLaGen ships `tokenizer.json` without a `tokenizer_config.json`: build the minimal config the library asks for
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("tokenizer.json")),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { throw QMCError.weights("tokenizer.json unreadable: \(directory.path)") }
        let dict = Dictionary(uniqueKeysWithValues: obj.map { (NSString(string: $0.key), $0.value) })
        tok = try AutoTokenizer.from(
            tokenizerConfig: Config(["tokenizer_class": "PreTrainedTokenizerFast"]), tokenizerData: Config(dict))
    }

    /// Tags are lower-cased and wrapped in `<tag>…</tag>` unless already; lyrics are lower-cased; each side gets BOS / EOS when missing.
    public func prompt(tags: String, lyrics: String) -> HeartPrompt {
        var t = tags.lowercased()
        if !t.hasPrefix("<tag>") { t = "<tag>" + t }
        if !t.hasSuffix("</tag>") { t += "</tag>" }
        func ids(_ s: String) -> [Int32] {
            var out = tok.encode(text: s, addSpecialTokens: false).map(Int32.init)
            if out.first != Int32(Heart.bosID) { out.insert(Int32(Heart.bosID), at: 0) }
            if out.last != Int32(Heart.eosID) { out.append(Int32(Heart.eosID)) }
            return out
        }
        let tagIDs = ids(t), lyricIDs = ids(lyrics.lowercased())
        return HeartPrompt(
            tagsIDs: tagIDs, lyricsIDs: lyricIDs, text: tagIDs + [0] + lyricIDs, muqIndex: tagIDs.count)
    }
}

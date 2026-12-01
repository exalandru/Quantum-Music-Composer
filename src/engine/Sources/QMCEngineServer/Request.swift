import Foundation
import QMCEngine

/// JSON `true`/`false` (an NSNumber of 1 also bridges to Bool, so `is Bool` cannot tell them apart).
func isBool(_ v: Any) -> Bool {
    guard let n = v as? NSNumber else { return false }
    return CFGetTypeID(n) == CFBooleanGetTypeID()
}

/// A validated `generate` request (acestep).
struct GenerateRequest {
    struct Take {
        let seed: UInt64
        let out: String
    }

    static let knownParams: Set<String> = [
        "steps", "guidance", "ditCfg", "shift", "planner", "plannerTemperature", "temperature", "lmCfg", "topK", "topP", "plannerSeed",
    ]

    let id: String
    let variant: ACEVariant
    let weights: [String: String]
    let prompt: String
    let lyrics: String
    let instrumental: Bool
    let bpm: Int?
    let key: String?
    let timeSignature: Int?
    let duration: Double?
    let language: String?
    let takes: [Take]
    let usePlanner: Bool
    let steps: Int?
    let guidance: Float?
    let shift: Double?
    let plannerTemperature: Float?
    let lmCfg: Float?
    let topK: Int?
    let topP: Float?
    let plannerSeed: UInt64?
    let format: String

    static let families = ["acestep", "stableaudio3", "heartmula"]

    static func parse(_ o: [String: Any]) throws -> GenerateRequest {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("generate needs a string id") }
        guard let family = o["family"] as? String else { throw bad("generate needs a family") }
        guard families.contains(family) else {
            let known = ["minimax3", "yue2"]
            throw bad(known.contains(family) ? "family \(family) is not built yet" : "unknown family \(family)")
        }
        guard let vname = o["variant"] as? String, let variant = ACEVariant(rawValue: vname) else {
            throw bad("variant must be turbo or sft for acestep")
        }
        guard let w = o["weights"] as? [String: Any] else { throw bad("generate needs weights") }
        var weights: [String: String] = [:]
        for (k, v) in w {
            guard let s = v as? String, s.hasPrefix("/") else { throw bad("weights.\(k) must be an absolute path") }
            weights[k] = s
        }
        let prompt = (o["prompt"] as? String) ?? ""
        let lyrics = (o["lyrics"] as? String) ?? ""
        if prompt.count > 1000 { throw bad("prompt is longer than 1000 characters") }
        if lyrics.count > 4096 { throw bad("lyrics are longer than 4096 characters") }
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw bad("prompt and lyrics are both empty")
        }
        func int(_ k: String) throws -> Int? {
            guard let v = o[k], !(v is NSNull) else { return nil }
            guard let n = v as? NSNumber, n.doubleValue == n.doubleValue.rounded(), !isBool(v) else { throw bad("\(k) must be an integer") }
            return n.intValue
        }
        let bpm = try int("bpm")
        if let b = bpm, !(30 ... 300).contains(b) { throw bad("bpm must be 30...300") }
        let ts = try int("timeSignature")
        if let t = ts, ![2, 3, 4, 6].contains(t) { throw bad("timeSignature must be 2, 3, 4 or 6") }
        var duration: Double?
        if let v = o["duration"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v) else { throw bad("duration must be a number") }
            duration = n.doubleValue
            if !(10 ... 600).contains(duration!) { throw bad("duration must be 10...600 seconds for acestep") }
        }
        guard let rawTakes = o["takes"] as? [[String: Any]], (1 ... 8).contains(rawTakes.count) else { throw bad("takes must hold 1 to 8 entries") }
        var takes: [Take] = []
        for t in rawTakes {
            guard let n = t["seed"] as? NSNumber, !isBool(t["seed"] as Any), n.doubleValue >= 0, let out = t["out"] as? String, out.hasPrefix("/") else {
                throw bad("each take needs a uint64 seed and an absolute out path")
            }
            takes.append(Take(seed: n.uint64Value, out: out))
        }
        let format = (o["format"] as? String) ?? "wav"
        guard ["wav", "flac"].contains(format) else { throw bad("format must be wav or flac") }
        let p = (o["params"] as? [String: Any]) ?? [:]
        for k in p.keys where !knownParams.contains(k) { throw bad("unknown param \(k)") }
        func num(_ k: String, _ r: ClosedRange<Double>) throws -> Double? {
            guard let v = p[k], !(v is NSNull) else { return nil }
            guard let n = v as? NSNumber, !isBool(v), r.contains(n.doubleValue) else { throw bad("params.\(k) must be a number in \(r.lowerBound)...\(r.upperBound)") }
            return n.doubleValue
        }
        var planner = true
        if let v = p["planner"], !(v is NSNull) {
            guard let b = v as? Bool else { throw bad("params.planner must be a boolean") }
            planner = b
        }
        let steps = try num("steps", 1 ... 200).map { Int($0) }
        let guidance = try num("guidance", 1 ... 30) ?? num("ditCfg", 1 ... 30)
        let temp = try num("plannerTemperature", 0 ... 2) ?? num("temperature", 0 ... 2)
        return GenerateRequest(
            id: id, variant: variant, weights: weights, prompt: prompt, lyrics: lyrics, instrumental: (o["instrumental"] as? Bool) ?? false,
            bpm: bpm, key: (o["key"] as? String).flatMap { $0.isEmpty ? nil : $0 }, timeSignature: ts, duration: duration,
            language: (o["language"] as? String).flatMap { $0.isEmpty ? nil : $0 }, takes: takes, usePlanner: planner, steps: steps,
            guidance: guidance.map { Float($0) }, shift: try num("shift", 0.1 ... 20), plannerTemperature: temp.map { Float($0) },
            lmCfg: try num("lmCfg", 1 ... 10).map { Float($0) }, topK: try num("topK", 0 ... 100_000).map { Int($0) },
            topP: try num("topP", 0.01 ... 1).map { Float($0) },
            plannerSeed: (p["plannerSeed"] as? NSNumber)?.uint64Value, format: format)
    }

    /// The engine request. Without the planner a missing duration falls back to 30 s.
    func aceRequest() -> ACERequest {
        let noWords = instrumental && lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        var r = ACERequest(caption: prompt, lyrics: noWords ? "[Instrumental]" : lyrics, duration: duration ?? (usePlanner ? -1 : 30))
        r.language = language
        r.planner = usePlanner
        r.bpm = bpm
        r.timeSignature = timeSignature.map(String.init)
        r.keyScale = key
        r.steps = steps
        r.shift = shift
        // turbo has no CFG (the pinned flow forces guidance 1.0); sft defaults to 4.0
        r.guidance = variant == .turbo ? nil : guidance
        return r
    }
}

/// A validated `convert` request.
struct ConvertCommand {
    let id: String
    let variant: ACEVariant
    let sources: ConvertSources
    let bits: Int
    let out: URL
    let part: ConvertPart

    static func parse(_ o: [String: Any]) throws -> ConvertCommand {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("convert needs a string id") }
        guard let family = o["family"] as? String, family == "acestep" else {
            throw bad("convert is built for family acestep only")
        }
        guard let vname = o["variant"] as? String, let variant = ACEVariant(rawValue: vname) else { throw bad("variant must be turbo or sft") }
        guard let bits = (o["bits"] as? NSNumber)?.intValue, [8, 6, 4].contains(bits) else { throw bad("bits must be 8, 6 or 4") }
        guard let out = o["out"] as? String, out.hasPrefix("/") else { throw bad("out must be an absolute path") }
        guard let ps = o["part"] as? String, let part = ConvertPart(rawValue: ps) else { throw bad("part must be dit, shared or all") }
        guard let w = o["weights"] as? [String: Any] else { throw bad("convert needs weights") }
        func url(_ k: String) throws -> URL? {
            guard let v = w[k] else { return nil }
            guard let s = v as? String, s.hasPrefix("/") else { throw bad("weights.\(k) must be an absolute path") }
            return URL(fileURLWithPath: s, isDirectory: true)
        }
        var src = ConvertSources(root: try url("root"), dit: try url("dit"), planner: try url("planner"))
        if let rev = o["revision"] as? [String: String] { src.revisions = rev }
        return ConvertCommand(id: id, variant: variant, sources: src, bits: bits, out: URL(fileURLWithPath: out), part: part)
    }
}

/// A validated `generate` request for family `stableaudio3` (Stable Audio 3 Medium).
struct SA3GenerateRequest {
    static let knownParams: Set<String> = ["steps"]

    let id: String
    let weights: [String: String]
    /// The prompt as the model reads it: description + optional BPM / key words (QMC 0.3's `with_hints`).
    let prompt: String
    let duration: Double
    let takes: [GenerateRequest.Take]
    let steps: Int
    let format: String

    static func parse(_ o: [String: Any]) throws -> SA3GenerateRequest {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("generate needs a string id") }
        guard let w = o["weights"] as? [String: Any] else { throw bad("generate needs weights") }
        var weights: [String: String] = [:]
        for (k, v) in w {
            guard let s = v as? String, s.hasPrefix("/") else { throw bad("weights.\(k) must be an absolute path") }
            weights[k] = s
        }
        let prompt = ((o["prompt"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if prompt.count > 1000 { throw bad("prompt is longer than 1000 characters") }
        if prompt.isEmpty { throw bad("prompt is empty") }
        // lyrics and `instrumental` are ignored (the model is instrumental only); timeSignature / language do not apply
        for k in ["timeSignature", "language"] where !(o[k] == nil || o[k] is NSNull) { throw bad("\(k) does not apply to stableaudio3") }
        func int(_ k: String) throws -> Int? {
            guard let v = o[k], !(v is NSNull) else { return nil }
            guard let n = v as? NSNumber, n.doubleValue == n.doubleValue.rounded(), !isBool(v) else { throw bad("\(k) must be an integer") }
            return n.intValue
        }
        let bpm = try int("bpm")
        if let b = bpm, !(30 ... 300).contains(b) { throw bad("bpm must be 30...300") }
        let key = (o["key"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        var duration = 60.0
        if let v = o["duration"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v) else { throw bad("duration must be a number") }
            duration = n.doubleValue
            if !(1 ... SA3.maxSeconds).contains(duration) { throw bad("duration must be 1...380 seconds for stableaudio3") }
        }
        guard let rawTakes = o["takes"] as? [[String: Any]], (1 ... 8).contains(rawTakes.count) else { throw bad("takes must hold 1 to 8 entries") }
        var takes: [GenerateRequest.Take] = []
        for t in rawTakes {
            guard let n = t["seed"] as? NSNumber, !isBool(t["seed"] as Any), n.doubleValue >= 0, let out = t["out"] as? String, out.hasPrefix("/") else {
                throw bad("each take needs a uint64 seed and an absolute out path")
            }
            takes.append(GenerateRequest.Take(seed: n.uint64Value, out: out))
        }
        let format = (o["format"] as? String) ?? "wav"
        guard ["wav", "flac"].contains(format) else { throw bad("format must be wav or flac") }
        let p = (o["params"] as? [String: Any]) ?? [:]
        for k in p.keys where !knownParams.contains(k) { throw bad("unknown param \(k)") }
        var steps = SA3.defaultSteps
        if let v = p["steps"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v), n.doubleValue == n.doubleValue.rounded(), (1 ... 100).contains(n.intValue) else {
                throw bad("params.steps must be an integer in 1...100")
            }
            steps = n.intValue
        }
        var parts = [prompt.hasSuffix(",") ? String(prompt.dropLast()) : prompt]
        if let b = bpm { parts.append("\(b) BPM") }
        if let k = key { parts.append(k) }
        return SA3GenerateRequest(id: id, weights: weights, prompt: parts.joined(separator: ", "), duration: duration, takes: takes, steps: steps, format: format)
    }
}

/// A validated `convert` request for family `stableaudio3`.
struct SA3ConvertCommand {
    let id: String
    let snapshot: URL
    let bits: Int
    let out: URL
    let part: ConvertPart

    static func parse(_ o: [String: Any]) throws -> SA3ConvertCommand {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("convert needs a string id") }
        guard let bits = (o["bits"] as? NSNumber)?.intValue, [8, 6, 4].contains(bits) else { throw bad("bits must be 8, 6 or 4") }
        guard let out = o["out"] as? String, out.hasPrefix("/") else { throw bad("out must be an absolute path") }
        guard let ps = o["part"] as? String, let part = ConvertPart(rawValue: ps) else { throw bad("part must be dit, shared or all") }
        guard let w = o["weights"] as? [String: Any], let snap = w["snapshot"] as? String, snap.hasPrefix("/") else {
            throw bad("convert stableaudio3 needs weights.snapshot (an absolute path)")
        }
        return SA3ConvertCommand(id: id, snapshot: URL(fileURLWithPath: snap, isDirectory: true), bits: bits, out: URL(fileURLWithPath: out), part: part)
    }
}

/// A validated `generate` request for family `heartmula` (HeartMuLa 3B happy-new-year + HeartCodec).
struct HeartGenerateRequest {
    static let knownParams: Set<String> = ["temperature", "topK", "cfgScale"]

    let id: String
    let weights: [String: String]
    /// The tags as the model reads them (`Heart.normalizeTags`).
    let tags: String
    let lyrics: String
    let duration: Double
    let takes: [GenerateRequest.Take]
    let sampling: HeartSampling
    let format: String

    static func parse(_ o: [String: Any]) throws -> HeartGenerateRequest {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("generate needs a string id") }
        guard let w = o["weights"] as? [String: Any] else { throw bad("generate needs weights") }
        var weights: [String: String] = [:]
        for (k, v) in w {
            guard let s = v as? String, s.hasPrefix("/") else { throw bad("weights.\(k) must be an absolute path") }
            weights[k] = s
        }
        let prompt = (o["prompt"] as? String) ?? ""
        let lyrics = (o["lyrics"] as? String) ?? ""
        if prompt.count > 1000 { throw bad("prompt is longer than 1000 characters") }
        if lyrics.count > 4096 { throw bad("lyrics are longer than 4096 characters") }
        // HeartMuLa is conditioned on tags and lyrics only
        for k in ["bpm", "key", "timeSignature", "language"] where !(o[k] == nil || o[k] is NSNull) { throw bad("\(k) does not apply to heartmula") }
        var instrumental = false
        if let v = o["instrumental"], !(v is NSNull) {
            guard isBool(v), let b = v as? Bool else { throw bad("instrumental must be a boolean") }
            instrumental = b
        }
        // QMC 0.3: empty lyrics are an instrumental request
        let noWords = instrumental || lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let tags = Heart.normalizeTags(prompt, instrumental: noWords)
        if Heart.normalizeTags(prompt, instrumental: false).isEmpty { throw bad("HeartMuLa needs tags: give a few, separated by commas") }
        var duration = Heart.defaultSeconds
        if let v = o["duration"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v) else { throw bad("duration must be a number") }
            duration = n.doubleValue
            if !(1 ... Heart.maxSeconds).contains(duration) { throw bad("duration must be 1...\(Int(Heart.maxSeconds)) seconds for heartmula") }
        }
        guard let rawTakes = o["takes"] as? [[String: Any]], (1 ... 8).contains(rawTakes.count) else { throw bad("takes must hold 1 to 8 entries") }
        var takes: [GenerateRequest.Take] = []
        for t in rawTakes {
            guard let n = t["seed"] as? NSNumber, !isBool(t["seed"] as Any), n.doubleValue >= 0, let out = t["out"] as? String, out.hasPrefix("/") else {
                throw bad("each take needs a uint64 seed and an absolute out path")
            }
            takes.append(GenerateRequest.Take(seed: n.uint64Value, out: out))
        }
        let format = (o["format"] as? String) ?? "wav"
        guard ["wav", "flac"].contains(format) else { throw bad("format must be wav or flac") }
        let p = (o["params"] as? [String: Any]) ?? [:]
        for k in p.keys where !knownParams.contains(k) { throw bad("unknown param \(k)") }
        func num(_ k: String, _ r: ClosedRange<Double>) throws -> Double? {
            guard let v = p[k], !(v is NSNull) else { return nil }
            guard let n = v as? NSNumber, !isBool(v), r.contains(n.doubleValue) else { throw bad("params.\(k) must be a number in \(r.lowerBound)...\(r.upperBound)") }
            return n.doubleValue
        }
        var s = HeartSampling()
        if let t = try num("temperature", 0.1 ... 2) { s.temperature = Float(t) }
        if let k = try num("topK", 1 ... 200) {
            guard k == k.rounded() else { throw bad("params.topK must be an integer") }
            s.topK = Int(k)
        }
        if let c = try num("cfgScale", 1 ... 10) { s.cfgScale = Float(c) }
        return HeartGenerateRequest(
            id: id, weights: weights, tags: tags, lyrics: noWords ? Heart.instrumentalLyrics : lyrics, duration: duration, takes: takes, sampling: s, format: format)
    }
}

/// A validated `convert` request for family `heartmula`.
struct HeartConvertCommand {
    let id: String
    let mula: URL
    let codec: URL
    let gen: URL
    let bits: Int
    let out: URL
    let part: HeartPart

    static func parse(_ o: [String: Any]) throws -> HeartConvertCommand {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("convert needs a string id") }
        guard let bits = (o["bits"] as? NSNumber)?.intValue, [8, 6, 4].contains(bits) else { throw bad("bits must be 8, 6 or 4") }
        guard let out = o["out"] as? String, out.hasPrefix("/") else { throw bad("out must be an absolute path") }
        guard let ps = o["part"] as? String, let part = HeartPart(rawValue: ps) else { throw bad("part must be lm, codec or all") }
        guard let w = o["weights"] as? [String: Any] else { throw bad("convert needs weights") }
        func url(_ k: String) throws -> URL {
            guard let s = w[k] as? String, s.hasPrefix("/") else { throw bad("convert heartmula needs weights.\(k) (an absolute path)") }
            return URL(fileURLWithPath: s, isDirectory: true)
        }
        return HeartConvertCommand(id: id, mula: try url("mula"), codec: try url("codec"), gen: try url("gen"), bits: bits, out: URL(fileURLWithPath: out), part: part)
    }
}

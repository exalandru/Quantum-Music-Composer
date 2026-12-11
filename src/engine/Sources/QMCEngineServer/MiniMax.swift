import Darwin
import Foundation
import MLX
import QMCEngine

/// MiniMax Music 3, family `minimax3`: the engine's own MLX pipeline (`QMCEngine.MiniMaxPipeline`; the interim `mm-synth` child process is gone).
/// What lives here is the protocol side: the request rules ported from QMC 0.3 (caption hints, lyrics for an instrumental, ranges) and the take files.
enum MiniMaxServe {
    static let maxSeconds = MiniMax.maxSeconds
    static let minSeconds = 10.0
    static let defaultSeconds = 120.0
    static let sampleRate = MiniMax.sampleRate
}

/// A validated `generate` request for family `minimax3`.
struct MiniMaxGenerateRequest {
    static let knownParams: Set<String> = ["steps", "lmCfg", "ditCfg", "topK"]

    let id: String
    /// Where the weights are (the store model `minimax-music3` or a raw snapshot folder).
    let layout: MiniMaxWeightLayout
    /// The description with tempo and key worked in (`MiniMax.captionWithHints`).
    let caption: String
    let lyrics: String
    let duration: Double
    let takes: [GenerateRequest.Take]
    let steps: Int
    let lmCfg: Double
    let ditCfg: Double
    let topK: Int
    let format: String

    static func parse(_ o: [String: Any]) throws -> MiniMaxGenerateRequest {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("generate needs a string id") }
        guard let w = o["weights"] as? [String: Any] else { throw bad("generate needs weights") }
        let spec = try parseWeights(w)
        if case .raw(let r) = spec, r["snapshot"] == nil { throw bad("weights needs {models: [{modelId: \"\(MiniMaxWeightLayout.modelId)\", …}]} or {snapshot}") }
        let prompt = ((o["prompt"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let lyrics = (o["lyrics"] as? String) ?? ""
        if (o["prompt"] as? String ?? "").count > PromptLimits.limit("minimax3") { throw bad("prompt is longer than \(PromptLimits.limit("minimax3")) characters") }
        if lyrics.count > 4096 { throw bad("lyrics are longer than 4096 characters") }
        if prompt.isEmpty { throw bad("MiniMax Music 3 needs a description") }
        for k in ["timeSignature", "language"] where !(o[k] == nil || o[k] is NSNull) { throw bad("\(k) does not apply to minimax3") }
        var instrumental = false
        if let v = o["instrumental"], !(v is NSNull) {
            guard isBool(v), let b = v as? Bool else { throw bad("instrumental must be a boolean") }
            instrumental = b
        }
        func int(_ k: String) throws -> Int? {
            guard let v = o[k], !(v is NSNull) else { return nil }
            guard let n = v as? NSNumber, n.doubleValue == n.doubleValue.rounded(), !isBool(v) else { throw bad("\(k) must be an integer") }
            return n.intValue
        }
        let bpm = try int("bpm")
        if let b = bpm, !(30 ... 300).contains(b) { throw bad("bpm must be 30...300") }
        let key = (o["key"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        var duration = MiniMaxServe.defaultSeconds
        if let v = o["duration"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v) else { throw bad("duration must be a number") }
            duration = n.doubleValue
            if !(MiniMaxServe.minSeconds ... MiniMaxServe.maxSeconds).contains(duration) {
                throw bad("duration must be \(Int(MiniMaxServe.minSeconds))...\(Int(MiniMaxServe.maxSeconds)) seconds for minimax3")
            }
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
        func num(_ k: String, _ r: ClosedRange<Double>, default d: Double, integer: Bool = false) throws -> Double {
            guard let v = p[k], !(v is NSNull) else { return d }
            guard let n = v as? NSNumber, !isBool(v), r.contains(n.doubleValue) else { throw bad("params.\(k) must be a number in \(r.lowerBound)...\(r.upperBound)") }
            if integer && n.doubleValue != n.doubleValue.rounded() { throw bad("params.\(k) must be an integer") }
            return n.doubleValue
        }
        let caption = MiniMax.captionWithHints(prompt: prompt, bpm: bpm, key: key, instrumental: instrumental || lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        let noWords = instrumental || lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let steps = Int(try num("steps", 4 ... 60, default: 30, integer: true)), lmCfg = try num("lmCfg", 1 ... 4, default: 1.5)
        let ditCfg = try num("ditCfg", 1 ... 4, default: 1.7), topK = Int(try num("topK", 1 ... 200, default: 50, integer: true))
        // the files last: a request that is wrong in itself is refused before any weights are looked at
        let layout: MiniMaxWeightLayout
        switch spec {
        case .models(let job): layout = try MiniMaxWeightLayout.job(job)
        case .raw(let r): layout = try MiniMaxWeightLayout.raw(snapshot: URL(fileURLWithPath: r["snapshot"]!, isDirectory: true))
        }
        return MiniMaxGenerateRequest(
            id: id, layout: layout, caption: caption, lyrics: noWords ? MiniMax.instrumentalLyrics : lyrics,
            duration: duration, takes: takes, steps: steps, lmCfg: lmCfg, ditCfg: ditCfg, topK: topK, format: format)
    }
}

extension Server {
    func runGenerateMiniMax(_ o: [String: Any]) async -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        var completed: [Int] = []
        var peakBytes = 0
        do {
            let req = try MiniMaxGenerateRequest.parse(o)
            let t0 = Date()
            pipeline.unload()  // one family resident at a time
            let pipe = MiniMaxPipeline(layout: req.layout)
            if let c = ProcessInfo.processInfo.environment["QMC_MINIMAX_COMPUTE"], c == "fp32" { pipe.compute = .float32 }  // measurement knob
            let hooks = makeHooks(id)
            if shouldStop { throw QMCError.cancelled }
            var mr = MiniMaxRequest(caption: req.caption, lyrics: req.lyrics, duration: req.duration)
            mr.steps = req.steps
            mr.lmCfg = Float(req.lmCfg)
            mr.ditCfg = Float(req.ditCfg)
            mr.topK = req.topK
            let prepared = try await pipe.prepare(mr, hooks: hooks)
            Out.log("minimax3: \(prepared.promptTokens) prompt tokens")
            for (i, take) in req.takes.enumerated() {
                if shouldStop { throw QMCError.cancelled }
                let tt = Date()
                let r = try pipe.render(prepared, seed: take.seed, take: i, hooks: hooks)
                if shouldStop { throw QMCError.cancelled }
                let tm = r.timings
                peakBytes = max(peakBytes, tm.lmPeakBytes, tm.ditPeakBytes, tm.vocoderPeakBytes)
                Out.log(String(
                    format: "minimax3 take %d: %d frames%@, %d windows; plan %.1f s (load %.1f, MLX peak %.2f GB, footprint %.2f GB), diffuse %.1f s (load %.1f, peak %.2f GB, footprint %.2f GB), decode %.1f s (load %.1f, peak %.2f GB, footprint %.2f GB)",
                    i, tm.frames, tm.endedOnEOS ? " (end token)" : " (cap)", tm.windows, tm.lm, tm.loadLM, Double(tm.lmPeakBytes) / 1e9, tm.lmFootprintGB,
                    tm.dit, tm.loadDiT, Double(tm.ditPeakBytes) / 1e9, tm.ditFootprintGB, tm.vocoder, tm.loadVocoder, Double(tm.vocoderPeakBytes) / 1e9, tm.vocoderFootprintGB))
                try writeMiniMaxTake(r.audio, to: take.out, format: req.format)
                completed.append(i)
                Out.emit([
                    "event": "take", "id": id, "take": i, "seed": take.seed, "out": take.out, "seconds": Date().timeIntervalSince(tt),
                    "duration": Double(r.audio.dim(0)) / Double(MiniMaxServe.sampleRate), "sampleRate": MiniMaxServe.sampleRate,
                ])
            }
            return [
                "event": "done", "id": id, "seconds": Date().timeIntervalSince(t0), "peakMemoryGB": Double(peakBytes) / 1e9,
                "peakFootprintGB": lifetimePeakFootprintGB(),
            ]
        } catch {
            removePart()
            return terminal(error, id: id, completed: completed)
        }
    }

    /// One take: `<out>.part`, then renamed. `audio` is `[N, 2]`, already interleaved-ready.
    private func writeMiniMaxTake(_ audio: MLXArray, to out: String, format: String) throws {
        let part = out + ".part"
        setPart(part)
        defer { setPart(nil) }
        let fm = FileManager.default
        try fm.createDirectory(atPath: (out as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try? fm.removeItem(atPath: part)
        let samples = hostFloats(audio)
        if format == "flac" {
            try AudioFile.writeFLAC(url: URL(fileURLWithPath: part), interleaved: samples, channels: 2, sampleRate: MiniMaxServe.sampleRate)
        } else {
            try AudioFile.writeWAV24(url: URL(fileURLWithPath: part), interleaved: samples, channels: 2, sampleRate: MiniMaxServe.sampleRate)
        }
        if fm.fileExists(atPath: out) { try fm.removeItem(atPath: out) }
        try fm.moveItem(atPath: part, toPath: out)
    }
}

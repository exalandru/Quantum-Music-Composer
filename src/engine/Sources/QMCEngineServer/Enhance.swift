import Foundation
import MLX
import QMCEngine

/// A validated `enhance` request (src/engine/PROTOCOL.md § enhance).
struct EnhanceRequest {
    let id: String
    let weights: JobModel
    let target: String
    let prompt: String
    let instrumental: Bool
    let hasLyrics: Bool
    let language: String
    /// Test mode: temperature 0, and the seed of every sampled token otherwise.
    let greedy: Bool
    let seed: UInt64?

    static func parse(_ o: [String: Any]) throws -> EnhanceRequest {
        func bad(_ m: String) -> ProtoError { ProtoError("invalid", m) }
        guard let id = o["id"] as? String, !id.isEmpty else { throw bad("enhance needs a string id") }
        guard let target = o["target"] as? String else { throw bad("enhance needs a target family") }
        guard EnhanceRules.families.contains(target) else {
            throw bad("unknown family \(target)")
        }
        guard let w = o["weights"] as? [String: Any] else { throw bad("enhance needs weights") }
        // The rewriter's files decide its prompt format (the stylus.json marker), not the id: the id only names the job's model.
        guard case .models(let jw) = try parseWeights(w), let model = jw.models.first(where: { PromptRewriter.acceptedModelIds.contains($0.modelId) }) else {
            throw bad("enhance needs weights.models with an entry for \(PromptRewriter.modelId) or \(PromptRewriter.customModelId)")
        }
        guard let prompt = o["prompt"] as? String else { throw bad("enhance needs a prompt") }
        if prompt.enhLength > PromptLimits.limit(target) { throw bad("prompt is longer than \(PromptLimits.limit(target)) characters") }
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { throw bad("Write a few words first: there is nothing to build on") }
        func flag(_ k: String) throws -> Bool {
            guard let v = o[k], !(v is NSNull) else { return false }
            guard isBool(v), let b = v as? Bool else { throw bad("\(k) must be a boolean") }
            return b
        }
        var seed: UInt64?
        if let v = o["seed"], !(v is NSNull) {
            guard let n = v as? NSNumber, !isBool(v), n.doubleValue >= 0, n.doubleValue == n.doubleValue.rounded() else { throw bad("seed must be a non-negative integer") }
            seed = n.uint64Value
        }
        return EnhanceRequest(id: id, weights: model, target: target, prompt: prompt,
                              instrumental: try flag("instrumental"), hasLyrics: try flag("hasLyrics"),
                              language: (o["language"] as? String) ?? "unknown", greedy: try flag("greedy"), seed: seed)
    }
}

/// The rewriter's own resident slot (the music models have theirs in `ResidentPipeline`).
final class ResidentRewriter: @unchecked Sendable {
    private var rewriter: PromptRewriter?
    private let lock = NSLock()

    var isResident: Bool { lock.withLock { rewriter != nil } }

    func unload() {
        let old = lock.withLock { () -> PromptRewriter? in let r = rewriter; rewriter = nil; return r }
        old?.close()  // the view directory goes with the model
        MLX.Memory.clearCache()
    }

    /// The loaded rewriter for the job's model, loading it (and emitting `loading` / `loaded`) when it is not resident.
    func get(_ model: JobModel, hooks: (loading: () -> Void, loaded: (Double) -> Void)) async throws -> PromptRewriter {
        let key = "\(model.modelId)|\(model.bits)|\(model.groupSize)|\(model.files.signature)"
        let current = lock.withLock { rewriter }
        if let current, current.key == key { return current }
        if current != nil { unload() }
        try PromptRewriter.validate(model.files)
        hooks.loading()
        let r = try await PromptRewriter.load(files: model.files, bits: model.bits, groupSize: model.groupSize, key: key, viewName: model.modelId)
        hooks.loaded(r.loadSeconds)
        lock.withLock { rewriter = r }
        return r
    }
}

extension Server {
    func runEnhance(_ o: [String: Any]) async -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        do {
            let req = try EnhanceRequest.parse(o)
            let t0 = Date()
            guard let ctx = EnhanceContext.forFamily(req.target, instrumental: req.instrumental, hasLyrics: req.hasLyrics, language: req.language) else {
                throw ProtoError("invalid", "unknown family \(req.target)")
            }
            // 0.3: a description at the limit is not sent to the model (and the weights are not even read).
            let text = req.prompt.enhStrip
            if text.enhLength >= PromptLimits.full(ctx.family) {
                return ["event": "done", "id": id, "seconds": Date().timeIntervalSince(t0), "prompt": text, "changed": false,
                        "note": "The description is already as full as the limit allows.", "attempts": 0, "rewriterResident": rewriter.isResident]
            }
            if shouldStop { throw QMCError.cancelled }
            // Residency: beside a music model only where both fit the budget; else the music model goes first and the rewriter goes after.
            let together = RewriterResidency.coResident()
            if !together { pipeline.unload() }
            let r = try await rewriter.get(req.weights, hooks: (
                loading: { Out.emit(["event": "loading", "id": id, "component": "rewriter"]) },
                loaded: { Out.emit(["event": "loaded", "id": id, "component": "rewriter", "seconds": $0]) }))
            Out.emit(["event": "stage", "id": id, "stage": "rewrite"])
            MLX.Memory.peakMemory = 0
            var attempts = 0
            let result = try await r.enhance(
                text, ctx, greedy: req.greedy, seed: req.seed ?? UInt64.random(in: 0 ... UInt64(Int32.max)),
                shouldCancel: { self.shouldStop }, onAttempt: { attempts = $0 },
                onToken: { attempt, n in
                    if n % 8 == 0 { Out.emit(["event": "progress", "id": id, "stage": "rewrite", "step": n, "steps": r.maxTokens(ctx), "attempt": attempt]) }
                })
            let peak = Double(MLX.Memory.peakMemory) / 1e9
            if !together { rewriter.unload() }
            return [
                "event": "done", "id": id, "seconds": Date().timeIntervalSince(t0), "prompt": result.prompt, "changed": result.changed,
                "note": result.note, "attempts": max(result.attempts, attempts), "peakMemoryGB": peak, "peakFootprintGB": lifetimePeakFootprintGB(),
                "rewriterResident": rewriter.isResident,
            ]
        } catch let e as EnhanceFailed {
            if !RewriterResidency.coResident() { rewriter.unload() }
            Out.log("enhancer refused; last reply: \(e.reply)")
            return ["event": "error", "id": id, "code": "runtime", "message": e.message, "completed": [Int]()]
        } catch {
            if !RewriterResidency.coResident() { rewriter.unload() }
            return terminal(error, id: id, completed: [])
        }
    }
}

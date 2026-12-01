import Darwin
import Foundation
import MLX
import QMCEngine

/// One `qmc-engine --serve` process: reads JSON lines from stdin, runs one job at a time, answers on stdout.
final class Server: @unchecked Sendable {
    private let lock = NSLock()
    private var activeID: String?
    private var cancelRequested = false
    private var quitRequested = false
    private var currentPart: String?
    let pipeline = ResidentPipeline()
    let rewriter = ResidentRewriter()
    private var currentScratch: String?
    private var currentChild: pid_t = 0

    func run() {
        Out.emit(["event": "ready", "protocol": 1, "pid": Int(getpid()), "families": GenerateRequest.families + (MiniMax.synth == nil ? [] : ["minimax3"])])
        startOrphanWatch()
        while let line = readLine(strippingNewline: true) {
            handle(line)
        }
        // stdin EOF = quit
        lock.lock(); quitRequested = true; cancelRequested = activeID != nil; let busy = activeID != nil; lock.unlock()
        if !busy { exit(0) }
        while true { sleep(1) }  // the job exits the process after its terminal event
    }

    private func startOrphanWatch() {
        let t = Thread {
            while true {
                sleep(2)
                if getppid() == 1 { Out.log("parent is gone, exiting"); self.abandon(); exit(0) }
            }
        }
        t.start()
    }

    func setPart(_ p: String?) { lock.lock(); currentPart = p; lock.unlock() }

    func removePart() {
        lock.lock(); let p = currentPart; lock.unlock()
        if let p { try? FileManager.default.removeItem(atPath: p) }
    }

    func setScratch(_ p: String?) { lock.lock(); currentScratch = p; lock.unlock() }
    /// The `mm-synth` child being run (its pid is its process group id), `nil` between takes.
    func setChild(_ pid: pid_t?) { lock.lock(); currentChild = pid ?? 0; lock.unlock() }

    /// The engine is leaving without finishing its request (SIGTERM, parent gone): the take being written goes, and so does a
    /// running `mm-synth` with everything in its group. The child never outlives the engine.
    func abandon() {
        lock.lock(); let c = currentChild; let s = currentScratch; lock.unlock()
        if c > 0 { killpg(c, SIGKILL) }
        removePart()
        if let s { try? FileManager.default.removeItem(atPath: s) }
    }

    var shouldStop: Bool { lock.lock(); defer { lock.unlock() }; return cancelRequested || quitRequested }

    private func begin(_ id: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if activeID != nil { return false }
        activeID = id
        cancelRequested = false
        return true
    }

    /// The request is over: the engine accepts the next one *before* the terminal event reaches the host (a host that sends its next
    /// request on seeing it must not get `busy`), then the terminal event goes out, then a pending `quit` exits.
    private func finish(_ terminal: [String: Any]) {
        lock.lock(); activeID = nil; cancelRequested = false; let q = quitRequested; lock.unlock()
        Out.emit(terminal)
        if q { exit(0) }
    }

    private func handle(_ line: String) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return }
        guard let data = trimmed.data(using: .utf8), let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = o["cmd"] as? String
        else {
            Out.emit(["event": "error", "code": "invalid", "message": "not a JSON object with a cmd", "completed": [Int]()])
            return
        }
        switch cmd {
        case "generate", "convert", "enhance":
            let id = (o["id"] as? String) ?? ""
            guard begin(id) else {
                Out.emit(["event": "error", "id": id, "code": "busy", "message": "another request is running", "completed": [Int]()])
                return
            }
            Task.detached { [self] in
                switch cmd {
                case "generate": finish(await runGenerate(o))
                case "enhance": finish(await runEnhance(o))
                default: finish(runConvert(o))
                }
            }
        case "cancel":
            lock.lock(); if activeID != nil, (o["id"] as? String) == activeID { cancelRequested = true }; lock.unlock()
        case "unload":
            lock.lock(); let busy = activeID != nil; lock.unlock()
            if busy {
                Out.emit(["event": "error", "code": "busy", "message": "cannot unload while a request is running", "completed": [Int]()])
            } else {
                pipeline.unload()
                rewriter.unload()
                Out.emit(["event": "unloaded"])
            }
        case "quit":
            lock.lock(); quitRequested = true; let busy = activeID != nil; lock.unlock()
            if !busy { exit(0) }
        default:
            Out.emit(["event": "error", "id": (o["id"] as? String) ?? "", "code": "invalid", "message": "unknown cmd \(cmd)", "completed": [Int]()])
        }
    }

    // MARK: convert

    private func runConvert(_ o: [String: Any]) -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        rewriter.unload()  // convert unloads every resident model first (it is memory-heavy)
        do {
            if (o["family"] as? String) == "heartmula" {
                let c = try HeartConvertCommand.parse(o)
                pipeline.unload()
                let r = try HeartConverter.convert(
                    HeartConvertRequest(mula: c.mula, codec: c.codec, gen: c.gen, bits: c.bits, out: c.out, part: c.part),
                    progress: { p in
                        Out.emit(["event": "convert_progress", "id": id, "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                    },
                    isCancelled: { self.shouldStop })
                MLX.Memory.clearCache()
                return [
                    "event": "converted", "id": id, "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB,
                    "peakFootprintGB": r.peakFootprintGB,
                ]
            }
            if (o["family"] as? String) == "stableaudio3" {
                let c = try SA3ConvertCommand.parse(o)
                pipeline.unload()
                let r = try SA3Converter.convert(
                    SA3ConvertRequest(snapshot: c.snapshot, bits: c.bits, out: c.out, part: c.part),
                    progress: { p in
                        Out.emit(["event": "convert_progress", "id": id, "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                    },
                    isCancelled: { self.shouldStop })
                MLX.Memory.clearCache()
                return [
                    "event": "converted", "id": id, "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB,
                    "peakFootprintGB": r.peakFootprintGB,
                ]
            }
            let c = try ConvertCommand.parse(o)
            pipeline.unload()
            let req = ConvertRequest(variant: c.variant, sources: c.sources, bits: c.bits, out: c.out, part: c.part)
            let r = try QMCConverter.convert(
                req,
                progress: { p in
                    Out.emit(["event": "convert_progress", "id": id, "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                },
                isCancelled: { self.shouldStop })
            MLX.Memory.clearCache()
            return [
                "event": "converted", "id": id, "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB,
                "peakFootprintGB": r.peakFootprintGB,
            ]
        } catch {
            MLX.Memory.clearCache()
            return terminal(error, id: id, completed: [])
        }
    }

    // MARK: generate

    func terminal(_ error: Error, id: String, completed: [Int]) -> [String: Any] {
        func err(_ code: String, _ m: String) -> [String: Any] { ["event": "error", "id": id, "code": code, "message": m, "completed": completed] }
        if let q = error as? QMCError {
            switch q {
            case .cancelled: return ["event": "cancelled", "id": id, "completed": completed]
            case .weights(let m): return err("weights", m)
            case .invalid(let m): return err("invalid", m)
            default: return err("runtime", q.description)
            }
        } else if let p = error as? ProtoError {
            return err(p.code, p.message)
        }
        return err("runtime", "\(error)")
    }

    private func makeHooks(_ id: String) -> ACEHooks {
        var hooks = ACEHooks()
        hooks.isCancelled = { self.shouldStop }
        hooks.loading = { Out.emit(["event": "loading", "id": id, "component": $0]) }
        hooks.loaded = { Out.emit(["event": "loaded", "id": id, "component": $0, "seconds": $1]) }
        hooks.stage = { s, take in
            var e: [String: Any] = ["event": "stage", "id": id, "stage": s]
            if let take { e["take"] = take }
            Out.emit(e)
        }
        hooks.progress = { s, take, step, steps in
            var e: [String: Any] = ["event": "progress", "id": id, "stage": s, "step": step, "steps": steps]
            if let take { e["take"] = take }
            Out.emit(e)
        }
        return hooks
    }

    /// Writes one take (`<out>.part`, then rename) and reports it.
    private func writeTake(_ audio: MLXArray, to out: String, format: String, sampleRate: Int) throws {
        let part = out + ".part"
        setPart(part)
        defer { setPart(nil) }
        try FileManager.default.createDirectory(atPath: (out as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(atPath: part)
        let samples = hostFloats(audio)
        if format == "flac" {
            try AudioFile.writeFLAC(url: URL(fileURLWithPath: part), interleaved: samples, channels: 2, sampleRate: sampleRate)
        } else {
            try AudioFile.writeWAV24(url: URL(fileURLWithPath: part), interleaved: samples, channels: 2, sampleRate: sampleRate)
        }
        if FileManager.default.fileExists(atPath: out) { try FileManager.default.removeItem(atPath: out) }
        try FileManager.default.moveItem(atPath: part, toPath: out)
    }

    private func runGenerateSA3(_ o: [String: Any]) async -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        var completed: [Int] = []
        do {
            let req = try SA3GenerateRequest.parse(o)
            let t0 = Date()
            let pipe = try pipeline.configureSA3(for: req)
            let hooks = makeHooks(id)
            if shouldStop { throw QMCError.cancelled }
            var sa = SA3Request(prompt: req.prompt, duration: req.duration)
            sa.steps = req.steps
            let prepared = try await pipe.prepare(sa, hooks: hooks)
            for (i, take) in req.takes.enumerated() {
                if shouldStop { throw QMCError.cancelled }
                let tt = Date()
                let r = try pipe.render(prepared, seed: take.seed, take: i, hooks: hooks)
                if shouldStop { throw QMCError.cancelled }
                try writeTake(r.audio, to: take.out, format: req.format, sampleRate: SA3.sampleRate)
                completed.append(i)
                Out.emit([
                    "event": "take", "id": id, "take": i, "seed": take.seed, "out": take.out, "seconds": Date().timeIntervalSince(tt),
                    "duration": Double(r.audio.dim(1)) / Double(SA3.sampleRate), "sampleRate": SA3.sampleRate,
                ])
            }
            return [
                "event": "done", "id": id, "seconds": Date().timeIntervalSince(t0), "peakMemoryGB": Double(Memory.peakMemory) / 1e9,
                "peakFootprintGB": lifetimePeakFootprintGB(),
            ]
        } catch {
            removePart()
            return terminal(error, id: id, completed: completed)
        }
    }

    private func runGenerateHeart(_ o: [String: Any]) async -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        var completed: [Int] = []
        do {
            let req = try HeartGenerateRequest.parse(o)
            let t0 = Date()
            let pipe = try pipeline.configureHeart(for: req)
            let hooks = makeHooks(id)
            if shouldStop { throw QMCError.cancelled }
            var hr = HeartRequest(tags: req.tags, lyrics: req.lyrics, duration: req.duration)
            hr.sampling = req.sampling
            let prepared = try await pipe.prepare(hr, hooks: hooks)
            var peakBytes = 0  // MLX's peak over the takes (the pipeline resets the counter between its stages)
            for (i, take) in req.takes.enumerated() {
                if shouldStop { throw QMCError.cancelled }
                let tt = Date()
                let r = try pipe.render(prepared, seed: take.seed, take: i, hooks: hooks)
                if shouldStop { throw QMCError.cancelled }
                try writeTake(r.audio, to: take.out, format: req.format, sampleRate: Heart.sampleRate)
                let tm = r.timings
                peakBytes = max(peakBytes, tm.peakMemoryBytes)
                Out.log(String(format: "heartmula take %d: %d frames%@, lm %.1f s (load %.2f), codec %.1f s (load %.2f), MLX peak lm %.2f GB codec %.2f GB", i, tm.frames,
                               tm.endedOnEOS ? " (end token)" : " (cap)", tm.lm, tm.load, tm.codec, tm.codecLoad, Double(tm.lmPeakMemoryBytes) / 1e9, Double(tm.codecPeakMemoryBytes) / 1e9))
                completed.append(i)
                Out.emit([
                    "event": "take", "id": id, "take": i, "seed": take.seed, "out": take.out, "seconds": Date().timeIntervalSince(tt),
                    "duration": Double(r.audio.dim(0)) / Double(Heart.sampleRate), "sampleRate": Heart.sampleRate,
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

    private func runGenerate(_ o: [String: Any]) async -> [String: Any] {
        let id = (o["id"] as? String) ?? ""
        // The rewriter stays beside a music model only where both fit the memory budget (RewriterResidency).
        if !RewriterResidency.coResident() { rewriter.unload() }
        if (o["family"] as? String) == "stableaudio3" { return await runGenerateSA3(o) }
        if (o["family"] as? String) == "heartmula" { return await runGenerateHeart(o) }
        if (o["family"] as? String) == "minimax3" { return await runGenerateMiniMax(o) }
        var completed: [Int] = []
        do {
            let req = try GenerateRequest.parse(o)
            let t0 = Date()
            let pipe = try pipeline.configure(for: req)
            let hooks0 = makeHooks(id)
            var hooks = hooks0
            hooks.planned = { plan, eff in
                var meta: [String: Any] = ["plannedOnce": true, "caption": eff.caption, "lyrics": eff.lyrics]
                if let b = eff.bpm { meta["bpm"] = b }
                if let k = eff.keyScale { meta["key"] = k }
                if let t = eff.timeSignature.flatMap({ Int($0) }) { meta["timeSignature"] = t }
                meta["duration"] = eff.duration
                if let l = plan.metadata.language ?? eff.language { meta["language"] = l }
                Out.emit(["event": "planned", "id": id, "meta": meta])
            }
            var ace = req.aceRequest()
            var opts = PlannerOptions()
            opts.seed = req.plannerSeed ?? req.takes[0].seed
            if let t = req.plannerTemperature { opts.temperature = t }
            if let c = req.lmCfg { opts.cfgScale = c }
            if let k = req.topK { opts.topK = k }
            if let p = req.topP { opts.topP = p }
            pipe.plannerOptions = opts
            ace.seed = req.takes[0].seed
            if shouldStop { throw QMCError.cancelled }
            let prepared = try await pipe.prepare(ace, hooks: hooks)
            for (i, take) in req.takes.enumerated() {
                if shouldStop { throw QMCError.cancelled }
                let tt = Date()
                let r = try pipe.render(prepared, seed: take.seed, take: i, hooks: hooks)
                if shouldStop { throw QMCError.cancelled }
                let part = take.out + ".part"
                setPart(part)
                defer { setPart(nil) }
                try FileManager.default.createDirectory(atPath: (take.out as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
                try? FileManager.default.removeItem(atPath: part)
                let samples = hostFloats(r.audio)
                if req.format == "flac" {
                    try AudioFile.writeFLAC(url: URL(fileURLWithPath: part), interleaved: samples, channels: 2, sampleRate: OobleckDecoder.sampleRate)
                } else {
                    try AudioFile.writeWAV24(url: URL(fileURLWithPath: part), interleaved: samples, channels: 2, sampleRate: OobleckDecoder.sampleRate)
                }
                if FileManager.default.fileExists(atPath: take.out) { try FileManager.default.removeItem(atPath: take.out) }
                try FileManager.default.moveItem(atPath: part, toPath: take.out)
                completed.append(i)
                Out.emit([
                    "event": "take", "id": id, "take": i, "seed": take.seed, "out": take.out, "seconds": Date().timeIntervalSince(tt),
                    "duration": Double(r.audio.dim(1)) / Double(OobleckDecoder.sampleRate), "sampleRate": OobleckDecoder.sampleRate,
                ])
            }
            return [
                "event": "done", "id": id, "seconds": Date().timeIntervalSince(t0), "peakMemoryGB": Double(Memory.peakMemory) / 1e9,
                "peakFootprintGB": lifetimePeakFootprintGB(),
            ]
        } catch {
            removePart()
            return terminal(error, id: id, completed: completed)
        }
    }
}

/// The resident part of the engine: one family at a time (an ACE pipeline or an SA3 pipeline; the DiT and the decoder stay between
/// requests of the same family, another family's request releases the previous one first).
final class ResidentPipeline: @unchecked Sendable {
    private var pipeline: ACEPipeline?
    private var key: String?
    private var sa3: SA3Pipeline?
    private var sa3Key: String?
    private var heart: HeartPipeline?
    private var heartKey: String?
    private let lock = NSLock()

    func unload() {
        lock.lock(); defer { lock.unlock() }
        pipeline?.unload()
        pipeline = nil
        key = nil
        sa3?.unload()
        sa3 = nil
        sa3Key = nil
        heart?.unload()
        heart = nil
        heartKey = nil
        MLX.Memory.clearCache()
    }

    func configureHeart(for r: HeartGenerateRequest) throws -> HeartPipeline {
        lock.lock(); defer { lock.unlock() }
        let w = r.weights
        let layout: HeartWeightLayout
        if let c = w["converted"] {
            guard let s = w["shared"] else { throw QMCError.weights("weights.shared is missing (the converted LM needs the converted codec directory)") }
            layout = try HeartWeightLayout.converted(lm: URL(fileURLWithPath: c, isDirectory: true), codec: URL(fileURLWithPath: s, isDirectory: true))
        } else if let m = w["mula"], let c = w["codec"], let g = w["gen"] {
            let l = HeartWeightLayout.raw(mula: URL(fileURLWithPath: m, isDirectory: true), codec: URL(fileURLWithPath: c, isDirectory: true), gen: URL(fileURLWithPath: g, isDirectory: true))
            try l.validateRaw()
            layout = l
        } else {
            throw QMCError.weights("weights needs {converted, shared} or {mula, codec, gen}")
        }
        if pipeline != nil { pipeline?.unload(); pipeline = nil; key = nil }
        if sa3 != nil { sa3?.unload(); sa3 = nil; sa3Key = nil }
        let k = "\(layout.lmFiles.map(\.path).joined(separator: ","))|\(layout.mula?.path ?? "")|\(layout.codecFiles.map(\.path).joined(separator: ","))|\(layout.codecDir?.path ?? "")|\(layout.bits)"
        if let p = heart {
            if k != heartKey { p.reconfigure(layout: layout) }
        } else {
            heart = HeartPipeline(layout: layout)
        }
        // measurement knob (tools/bench/footprints.sh): keep the LM and the codec resident together
        heart!.residency = ProcessInfo.processInfo.environment["QMC_HEART_RESIDENCY"] == "coexist" ? .coexist : .sequential
        heartKey = k
        return heart!
    }

    func configureSA3(for r: SA3GenerateRequest) throws -> SA3Pipeline {
        lock.lock(); defer { lock.unlock() }
        let w = r.weights
        let layout: SA3WeightLayout
        if let c = w["converted"] {
            guard let s = w["shared"] else { throw QMCError.weights("weights.shared is missing (the converted DiT needs the converted shared part)") }
            layout = try SA3WeightLayout.converted(dit: URL(fileURLWithPath: c, isDirectory: true), shared: URL(fileURLWithPath: s, isDirectory: true))
        } else if let snap = w["snapshot"] {
            let l = SA3WeightLayout.raw(snapshot: URL(fileURLWithPath: snap, isDirectory: true))
            try l.validateRaw()
            layout = l
        } else {
            throw QMCError.weights("weights needs {converted, shared} or {snapshot}")
        }
        if pipeline != nil {
            pipeline?.unload()
            pipeline = nil
            key = nil
        }
        if heart != nil { heart?.unload(); heart = nil; heartKey = nil }
        let k = "\(layout.ditFiles.map(\.path).joined(separator: ","))|\(layout.decoderFiles.map(\.path).joined(separator: ","))|\(layout.bits)"
        if let p = sa3 {
            if k != sa3Key { p.reconfigure(layout: layout) }
        } else {
            let p = SA3Pipeline(layout: layout, precision: .fp32)
            p.keepResident = true
            sa3 = p
        }
        sa3Key = k
        return sa3!
    }

    func configure(for r: GenerateRequest) throws -> ACEPipeline {
        lock.lock(); defer { lock.unlock() }
        if sa3 != nil {
            sa3?.unload()
            sa3 = nil
            sa3Key = nil
        }
        if heart != nil { heart?.unload(); heart = nil; heartKey = nil }
        let w = r.weights
        let layout: ACEWeightLayout
        if let c = w["converted"] {
            guard let s = w["shared"] else { throw QMCError.weights("weights.shared is missing (the converted DiT needs the converted shared part)") }
            layout = try ACEWeightLayout.converted(dit: URL(fileURLWithPath: c, isDirectory: true), shared: URL(fileURLWithPath: s, isDirectory: true), variant: r.variant)
            if r.usePlanner, !FileManager.default.fileExists(atPath: layout.planner!.appendingPathComponent("config.json").path) {
                throw QMCError.weights("planner weights missing: \(layout.planner!.path)")
            }
            if r.usePlanner { try validateSafetensors(in: layout.planner!) }
        } else if let root = w["root"], let dit = w["dit"] {
            let l = ACEWeightLayout.raw(
                bundle: URL(fileURLWithPath: root, isDirectory: true), variantDirectory: URL(fileURLWithPath: dit, isDirectory: true),
                planner: w["planner"].map { URL(fileURLWithPath: $0, isDirectory: true) })
            try l.validateRaw(needsPlanner: r.usePlanner)
            layout = l
        } else {
            throw QMCError.weights("weights needs {converted, shared} or {root, dit[, planner]}")
        }
        let k = "\(r.variant.rawValue)|\(layout.dit.path)|\(layout.vae.path)|\(layout.planner?.path ?? "")|\(layout.bits)"
        if let p = pipeline {
            if k != key { p.reconfigure(layout: layout, variant: r.variant) }
        } else {
            let p = ACEPipeline(layout: layout, variant: r.variant, precision: .fp32)
            p.keepResident = true
            pipeline = p
        }
        key = k
        return pipeline!
    }
}

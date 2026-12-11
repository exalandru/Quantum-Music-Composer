import Foundation
import MLX
import XCTest

@testable import QMCEngine

/// MiniMax Music 3 AR stage (global Qwen3-8B LM, depth decoder, frame loop) against the diffusers reference @ dafe3733, goldens from
/// tools/goldens/minimax_capture.py (`ar_short`, `ar_twowin`, `ar_eos`, `ar_longctx`, `bf16`; CPU fp32, sampler draws recorded).
/// fp32 compute on the bf16 checkpoint bytes (weights are cast at use, bit-identical to the reference's fp32 pipeline). Real-weight tests need
/// QMC_MINIMAX_REF (the raw reference folder) and QMC_MINIMAX_GOLDENS; absent inputs skip with the reason. Each test scopes its weights.
final class MiniMaxARTests: XCTestCase {
    static let goldens = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QMC/goldens/minimax3", isDirectory: true)
    static let ref = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QMC_MINIMAX_REF"] ?? "$QUANTUM_DEV_DATA/QMC/models/minimax-music3-ref", isDirectory: true)

    /// Measured on the first GPU run (fp32 compute vs the CPU fp32 reference), see build/agents/minimax-b3b4/REPORT.md.
    static let tolLayer = 1e-5, tolHidden = 1e-5, tolLogits = 1e-5, tolPerVector = 3e-5, tolFrameHiddens = 3e-5, tolDepth = 1e-5

    override func setUpWithError() throws {
        TestSupport.configureMetal()
        Memory.cacheLimit = 2 << 30
    }

    override func tearDown() { Memory.clearCache() }

    // MARK: helpers

    func golden(_ name: String) throws -> (t: [String: MLXArray], meta: [String: Any]) {
        let u = Self.goldens.appendingPathComponent(name + ".safetensors"), m = Self.goldens.appendingPathComponent(name + "_meta.json")
        guard FileManager.default.fileExists(atPath: u.path), FileManager.default.fileExists(atPath: m.path) else {
            throw XCTSkip("golden \(name) missing in \(Self.goldens.path); run tools/goldens/minimax_capture.py")
        }
        return (try loadSafetensors(u), try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: m)) as? [String: Any]))
    }

    func dir(_ name: String) throws -> URL {
        let d = Self.ref.appendingPathComponent(name, isDirectory: true)
        guard FileManager.default.fileExists(atPath: d.appendingPathComponent("config.json").path) else { throw XCTSkip("\(d.path) missing (QMC_MINIMAX_REF)") }
        return d
    }

    struct Dist { var rel: Double, maxAbs: Double, rms: Double, refRms: Double }

    /// Distances on the GPU in fp32 (CPU loops over 8 M doubles in a debug test build take minutes).
    func dist(_ a: MLXArray, _ b: MLXArray) -> Dist {
        precondition(a.shape == b.shape, "shape \(a.shape) vs \(b.shape)")
        let x = a.asType(.float32), y = b.asType(.float32), d = x - y
        let n = Float(x.size)
        let num = (d * d).sum(), den = (y * y).sum(), mx = abs(d).max()
        eval(num, den, mx)
        let nu = Double(num.item(Float.self)), de = Double(den.item(Float.self))
        return Dist(rel: (nu / max(de, 1e-30)).squareRoot(), maxAbs: Double(mx.item(Float.self)), rms: (nu / Double(n)).squareRoot(), refRms: (de / Double(n)).squareRoot())
    }

    @discardableResult
    func check(_ label: String, _ a: MLXArray, _ b: MLXArray, tol: Double, file: StaticString = #filePath, line: UInt = #line) -> Dist {
        let d = dist(a, b)
        TestSupport.log(label, (d.rel, d.maxAbs), tolRel: tol)
        XCTAssertLessThanOrEqual(d.rel, tol, "\(label): relL2 \(d.rel) maxAbs \(d.maxAbs)", file: file, line: line)
        return d
    }

    func int32(_ a: MLXArray) -> [Int32] { eval(a); return a.asType(.int32).asArray(Int32.self) }

    /// A mutated pipeline must NOT satisfy the same parity bound: asserts the distance is at least 100x the tolerance.
    func assertMutationDetected(_ label: String, _ a: MLXArray, _ b: MLXArray, tol: Double, file: StaticString = #filePath, line: UInt = #line) {
        let d = dist(a, b)
        print("MUTATION \(label): relL2 \(d.rel) maxAbs \(d.maxAbs) (bound \(tol))")
        XCTAssertGreaterThan(d.rel, 100 * tol, "mutation '\(label)' was NOT detected: relL2 \(d.rel)", file: file, line: line)
    }

    // MARK: sampler (no weights)

    /// Guided logits + top-50 restriction == the reference's sampler input, and the recorded draws give the recorded token, for every iteration of every AR golden.
    func testGlobalSamplerReplaysGoldens() throws {
        for name in ["ar_short", "ar_twowin", "ar_eos"] {
            let (g, meta) = try golden(name)
            let logits = g["global_logits"]!, input = g["global_sampler_in"]!, q = g["global_q"]!
            let tokens = int32(g["global_token"]!.asType(.int32))
            let banned = meta["eos_banned"] as? Bool ?? false
            let forced = meta["forced_eos_at"] as? Int
            let n = logits.dim(0)
            var mine: [MLXArray] = [], pattern = 0, differing: [Int] = [], mutated: [MLXArray] = [], mutatedDiffering = 0
            for it in 0 ..< n {
                let gd = MiniMaxARSampler.guidedGlobal(logits[it], cfg: 1.5, topK: 50, banEOS: banned)
                mine.append(gd)
                mutated.append(MiniMaxARSampler.guidedGlobal(logits[it], cfg: 1.4, topK: 50, banEOS: banned))
                if forced == it { continue }  // the capture overrode the sampled token there
                let idx = int32(MiniMaxARSampler.sample(gd, topK: 50, q: q[it]))[0]
                if MiniMaxAR.allowedIDs[Int(idx)] != tokens[it] { differing.append(it) }
                let m = int32(MiniMaxARSampler.sample(mutated.last!, topK: 50, q: q[it]))[0]
                if MiniMaxAR.allowedIDs[Int(m)] != tokens[it] { mutatedDiffering += 1 }
            }
            let a = concatenated(mine, axis: 0), b = concatenated(mutated, axis: 0)
            // -inf positions must coincide exactly; the finite part is compared by value
            let infA = isInf(a), infB = isInf(input)
            pattern = Int((infA .!= infB).sum().item(Int32.self))
            XCTAssertEqual(pattern, 0, "\(name): -inf pattern of the sampler input differs at \(pattern) positions")
            let fin = MLX.logicalNot(infB)
            check("\(name) global sampler input", MLX.where(fin, a, MLXArray(Float(0))), MLX.where(fin, input, MLXArray(Float(0))), tol: 1e-6)
            XCTAssertEqual(differing, [], "\(name): sampled tokens differ from the recorded ones at iterations \(differing)")
            assertMutationDetected("\(name) CFG 1.5 -> 1.4 (sampler input)", MLX.where(fin, b, MLXArray(Float(0))), MLX.where(fin, input, MLXArray(Float(0))), tol: 1e-6)
            print("[mm-ar] \(name): \(n) iterations, sampler tokens differing 0; CFG 1.4 would change \(mutatedDiffering) tokens")
        }
    }

    func testDepthSamplerReplaysGoldens() throws {
        var totalMutated = 0
        defer { XCTAssertGreaterThan(totalMutated, 0, "CFG 1.4 mutation changed no depth token on any golden") }
        for name in ["ar_short", "ar_twowin", "ar_eos"] {
            let (g, _) = try golden(name)
            let logits = g["depth_logits"]!, q = g["depth_q"]!
            let tokens = g["depth_token"]!.asType(.int32)
            let n = logits.dim(0)
            var picked: [MLXArray] = [], mutated = 0
            for it in 0 ..< n {
                for i in 0 ..< 7 {
                    picked.append(MiniMaxARSampler.sample(MiniMaxARSampler.guided(logits[it, i], cfg: 1.5), topK: 50, q: q[it, i]))
                    if int32(MiniMaxARSampler.sample(MiniMaxARSampler.guided(logits[it, i], cfg: 1.4), topK: 50, q: q[it, i]))[0] != int32(tokens[it, i])[0] { mutated += 1 }
                }
            }
            let mine = concatenated(picked, axis: 0).reshaped([n, 7])
            let bad = Int((mine .!= tokens).sum().item(Int32.self))
            XCTAssertEqual(bad, 0, "\(name): depth tokens differing from the recorded ones")
            totalMutated += mutated
            print("[mm-ar] \(name): \(n * 7) depth tokens, differing \(bad); CFG 1.4 would change \(mutated)")
        }
    }

    // MARK: depth decoder (depth weights + embedding table only)

    func testDepthTeacherForcedAndFeedback() throws {
        let lmDir = try dir("language_model"), depthDir = try dir("rvq_depth_decoder")
        try autoreleasepool {
            let table = try MiniMaxGlobalLM.loadEmbedTable(directory: lmDir)
            let dec = try MiniMaxDepthDecoder(directory: depthDir, compute: .float32)
            let embedToken: (MLXArray) -> MLXArray = { take(table, $0.asType(.int32), axis: 0).asType(.float32) }
            func run(_ g: [String: MLXArray], _ its: Range<Int>) -> (hid: MLXArray, log: MLXArray, seq: MLXArray, fb: MLXArray) {
                var hid: [MLXArray] = [], log: [MLXArray] = [], seqs: [MLXArray] = [], fbs: [MLXArray] = []
                for it in its {
                    let last = g["last_hidden"]![it], codes = g["codes"]![it].asType(.int32)  // [2, 4096], [8]
                    var seq = [dec.project(last).expandedDimensions(axis: 1)]
                    seq.append(dec.project(embedToken(broadcast(codes[0 ..< 1] + Int32(MiniMaxAR.audioCodeOffset), to: [2]))).expandedDimensions(axis: 1))
                    for i in 1 ... 7 {
                        let full = dec.forward(concatenated(seq, axis: 1))
                        let h = full[0..., full.dim(1) - 1, 0...]
                        hid.append(h)
                        log.append(dec.head(i, h))
                        if i == 7 { seqs.append(concatenated(seq, axis: 1)) } else {
                            seq.append(dec.project(dec.embedResidual(broadcast(codes[i ..< (i + 1)], to: [2]), codebook: i)).expandedDimensions(axis: 1))
                        }
                    }
                    if it < g["feedback"]!.dim(0) { fbs.append(dec.embedFrame(broadcast(codes.reshaped([1, 8]), to: [2, 8]), embedToken: embedToken).expandedDimensions(axis: 0)) }
                    if it % 16 == 15 { eval(hid + log + seqs + fbs) }
                }
                return (stacked(hid, axis: 0), stacked(log, axis: 0), stacked(seqs, axis: 0), concatenated(fbs, axis: 0))
            }
            for name in ["ar_short", "ar_twowin"] {
                let (g, _) = try golden(name)
                let n = g["codes"]!.dim(0), its = 0 ..< (name == "ar_twowin" ? 64 : n)
                let r = run(g, its)
                let nfb = r.fb.dim(0)
                check("\(name) depth hidden (teacher-forced, \(its.count) its x 7)", r.hid.reshaped([its.count, 7, 2, 4096]), g["depth_hidden"]![its], tol: Self.tolDepth)
                check("\(name) depth logits", r.log.reshaped([its.count, 7, 2, 1024]), g["depth_logits"]![its], tol: Self.tolDepth)
                check("\(name) depth sequence (offsets)", r.seq, g["depth_seq_last"]![its], tol: Self.tolDepth)
                check("\(name) feedback embedding", r.fb.reshaped([nfb, 2, 1, 4096]), g["feedback"]![0 ..< nfb], tol: Self.tolDepth)
            }
            // mutation: row offset stride 1000 instead of 1024 -> sequence and feedback must be rejected
            let (g, _) = try golden("ar_short")
            dec.residualOffsetStride = 1000
            let m = run(g, 0 ..< 8)
            assertMutationDetected("depth audio_embeddings offset 1024 -> 1000 (sequence)", m.seq, g["depth_seq_last"]![0 ..< 8], tol: Self.tolDepth)
            assertMutationDetected("depth audio_embeddings offset 1024 -> 1000 (feedback)", m.fb.reshaped([8, 2, 1, 4096]), g["feedback"]![0 ..< 8], tol: Self.tolDepth)
        }
        print("[mm-ar] depth test footprint peak \(String(format: "%.1f", lifetimePeakFootprintGB())) GB")
    }

    // MARK: global LM

    func testGlobalLMPrefillTeacherForcedAndRoPEMutation() throws {
        let lmDir = try dir("language_model")
        try autoreleasepool {
            let lm = try MiniMaxGlobalLM(directory: lmDir, compute: .float32)
            print("[mm-ar] LM loaded, footprint \(String(format: "%.1f", currentFootprintGB())) GB")
            for name in ["ar_short", "ar_twowin"] {
                let (g, _) = try golden(name)
                let ids = g["text_ids"]!.asType(.int32)
                let len = ids.dim(1), n = g["last_hidden"]!.dim(0)
                let caches = lm.newCaches(batch: 2, capacity: len + n + 1)
                var layerOut: [Int: MLXArray] = [:]
                let pre = lm.forward(lm.embedTokens(ids), caches: caches) { i, x in if [0, 17, 35].contains(i) { layerOut[i] = x } }
                var last = pre[0..., len - 1, 0...]
                for li in [0, 17, 35] { check("\(name) prefill layer \(li)", layerOut[li]!, g["prefill_layer\(li)"]!, tol: Self.tolLayer) }
                check("\(name) prefill hidden", last, g["prefill_hidden"]!, tol: Self.tolPerVector)
                var hs: [MLXArray] = [], ls: [MLXArray] = [], worst = (h: 0.0, l: 0.0)
                for it in 0 ..< n {
                    if it > 0 { last = lm.forward(g["feedback"]![it - 1], caches: caches)[0..., 0, 0...] }
                    let lg = lm.logits(last)
                    let dh = dist(last, g["last_hidden"]![it]), dl = dist(lg, g["global_logits"]![it])
                    worst = (max(worst.h, dh.rel), max(worst.l, dl.rel))
                    hs.append(last); ls.append(lg)
                    if it % 32 == 31 { eval(hs + ls) }
                }
                let H = stacked(hs, axis: 0), L = stacked(ls, axis: 0)
                check("\(name) teacher-forced last hidden (\(n) its, worst per-it relL2 \(worst.h))", H, g["last_hidden"]!, tol: Self.tolHidden)
                check("\(name) teacher-forced logits (worst per-it relL2 \(worst.l))", L, g["global_logits"]!, tol: Self.tolLogits)
                XCTAssertLessThanOrEqual(worst.h, Self.tolPerVector, "\(name): per-iteration hidden")
                XCTAssertLessThanOrEqual(worst.l, Self.tolPerVector, "\(name): per-iteration logits")
                // the top-50 membership of the conditional row decides the sampler: recorded vs ours
                let top = { (x: MLXArray) -> MLXArray in sorted(argSort(x[0..., 0, 0...], axis: -1)[0..., (x.dim(-1) - 50)...], axis: -1) }
                let badRows = Int((top(L) .!= top(g["global_logits"]!)).any(axis: -1).sum().item(Int32.self))
                XCTAssertEqual(badRows, 0, "\(name): \(badRows) of \(n) iterations have a different conditional top-50 set")
            }
            // mutation: interleaved-pair RoPE instead of rotate-half
            let (g, _) = try golden("ar_short")
            let ids = g["text_ids"]!.asType(.int32)
            lm.ropeInterleaved = true
            var out: [Int: MLXArray] = [:]
            _ = lm.forward(lm.embedTokens(ids), caches: lm.newCaches(batch: 2, capacity: ids.dim(1) + 1)) { i, x in if i == 0 || i == 35 { out[i] = x } }
            assertMutationDetected("RoPE rotate-half -> interleaved (layer 0)", out[0]!, g["prefill_layer0"]!, tol: Self.tolLayer)
            assertMutationDetected("RoPE rotate-half -> interleaved (layer 35)", out[35]!, g["prefill_layer35"]!, tol: Self.tolLayer)
        }
        print("[mm-ar] LM test footprint peak \(String(format: "%.1f", lifetimePeakFootprintGB())) GB")
    }

    func testGlobalLMLongContextAndIncrementalKV() throws {
        let lmDir = try dir("language_model")
        let (g, _) = try golden("ar_longctx")
        try autoreleasepool {
            let lm = try MiniMaxGlobalLM(directory: lmDir, compute: .float32)
            let ids = g["text_ids"]!.asType(.int32)
            XCTAssertEqual(ids.dim(1), 5000)
            let caches = lm.newCaches(batch: 2, capacity: 5000 + 2)
            let pre = lm.forward(lm.embedTokens(ids), caches: caches)
            let last = pre[0..., 4999, 0...]
            check("longctx 5000-token prefill hidden", last, g["last_hidden"]!, tol: 2e-5)
            check("longctx 5000-token prefill logits", lm.logits(last), g["logits"]!, tol: 2e-5)
            // the capture's layer hooks kept the LAST call: the incremental step (shape [2,1,4096]); compare both candidate positions to document which
            var step: [Int: MLXArray] = [:]
            let h2 = lm.forward(g["feedback"]!.reshaped([2, 1, 4096]), caches: caches) { i, x in if [0, 17, 35].contains(i) { step[i] = x } }[0..., 0, 0...]
            for li in [0, 17, 35] { check("longctx KV-step layer \(li) (golden prefill_layer\(li)_last4 = step output)", step[li]!, g["prefill_layer\(li)_last4"]!, tol: 2e-5) }
            check("longctx KV step hidden at position 5000", h2, g["step_hidden"]!, tol: 2e-5)
            check("longctx KV step logits", lm.logits(h2), g["step_logits"]!, tol: 2e-5)
        }
        Memory.clearCache()
        try autoreleasepool {
            // incremental KV == full forward at 6000 positions (batch 1, fp32 weights as the model, random token embeddings)
            let lm = try MiniMaxGlobalLM(directory: lmDir, compute: .float32)
            let total = 6000, tail = 30
            let key = MLXRandom.key(7)
            let toks = MLXRandom.randInt(low: 0, high: 150_000, [1, total], key: key)
            let emb = lm.embedTokens(toks)
            let full = lm.forward(emb, caches: lm.newCaches(batch: 1, capacity: total))
            eval(full)
            let fullTail = full[0..., (total - tail)..., 0...]
            let caches = lm.newCaches(batch: 1, capacity: total)
            _ = lm.forward(emb[0..., ..<(total - tail), 0...], caches: caches)
            var steps: [MLXArray] = []
            for p in (total - tail) ..< total {
                steps.append(lm.forward(emb[0..., p ..< (p + 1), 0...], caches: caches))
                if p % 8 == 0 { eval(steps) }
            }
            check("incremental KV (5970 prefill + 30 steps) == full forward at 6000", concatenated(steps, axis: 1), fullTail, tol: 1e-5)
        }
        print("[mm-ar] longctx test footprint peak \(String(format: "%.1f", lifetimePeakFootprintGB())) GB")
    }

    // MARK: frame loop

    func testFrameLoopRecordedDrawsIdenticalCodes() throws {
        let lmDir = try dir("language_model"), depthDir = try dir("rvq_depth_decoder")
        try autoreleasepool {
            let lm = try MiniMaxGlobalLM(directory: lmDir, compute: .float32)
            let depth = try MiniMaxDepthDecoder(directory: depthDir, compute: .float32)
            let loop = MiniMaxFrameLoop(lm: lm, depth: depth)
            print("[mm-ar] LM + depth loaded, footprint \(String(format: "%.1f", currentFootprintGB())) GB")

            func run(_ g: [String: MLXArray], _ meta: [String: Any], config c: MiniMaxARConfig? = nil, frames: Int? = nil, trace: MiniMaxARTrace?) throws -> MiniMaxARResult {
                let rnd = MiniMaxARRandom(seed: 0)
                rnd.globalOverride = { g["global_q"]![$0] }
                rnd.depthOverride = { g["depth_q"]![$0, $1] }
                var cfg = c ?? MiniMaxARConfig()
                if c == nil {
                    cfg.banEOS = meta["eos_banned"] as? Bool ?? false
                    cfg.forceEOSAt = meta["forced_eos_at"] as? Int
                }
                return try loop.generate(textIDs: g["text_ids"]!.asType(.int32), maxFrames: frames ?? (meta["max_frames"] as! Int), config: cfg, random: rnd, trace: trace)
            }

            for name in ["ar_eos", "ar_short", "ar_twowin"] {
                let (g, meta) = try golden(name)
                let tr = MiniMaxARTrace()
                let t0 = Date()
                let r = try run(g, meta, trace: tr)
                let secs = Date().timeIntervalSince(t0)
                // stop / cap rules
                XCTAssertEqual(r.frames, meta["frames"] as? Int, "\(name): frames")
                XCTAssertEqual(r.iterations, meta["iterations"] as? Int, "\(name): iterations (frame 0 is discarded, so iterations = frames + 1 (+ the EOS iteration))")
                XCTAssertEqual(r.endedOnEOS, meta["stopped_on_eos"] as? Bool, "\(name): EOS stop")
                XCTAssertEqual(r.frameHiddens.shape, [1, r.frames, 32768])
                // codes and tokens: exact
                let goldCodes = g["codes"]!.asType(.int32)
                XCTAssertEqual(r.iterationCodes.shape, goldCodes.shape, "\(name): code rows")
                let badCodes = Int((r.iterationCodes .!= goldCodes).sum().item(Int32.self))
                XCTAssertEqual(badCodes, 0, "\(name): \(badCodes) differing codes of \(goldCodes.size) (free-running, recorded draws)")
                let toks = int32(concatenated(tr.tokens, axis: 0)).map { MiniMaxAR.allowedIDs[Int($0)] }
                XCTAssertEqual(toks, int32(g["global_token"]!), "\(name): global tokens")
                // tensors
                let n = tr.lastHidden.count
                check("\(name) free-running last_hidden (\(n) its)", stacked(tr.lastHidden, axis: 0), g["last_hidden"]![0 ..< n], tol: Self.tolFrameHiddens)
                check("\(name) free-running global logits", stacked(tr.logits, axis: 0), g["global_logits"]![0 ..< n], tol: Self.tolFrameHiddens)
                let nd = tr.depth.count
                check("\(name) free-running depth hidden", stacked(tr.depth.map { stacked($0.hidden, axis: 0) }, axis: 0), g["depth_hidden"]![0 ..< nd], tol: Self.tolFrameHiddens)
                check("\(name) free-running depth logits", stacked(tr.depth.map { stacked($0.logits, axis: 0) }, axis: 0), g["depth_logits"]![0 ..< nd], tol: Self.tolFrameHiddens)
                check("\(name) free-running feedback", stacked(tr.feedback, axis: 0), g["feedback"]![0 ..< tr.feedback.count], tol: Self.tolFrameHiddens)
                check("\(name) frame_hiddens [1,\(r.frames),32768]", r.frameHiddens, g["frame_hiddens"]!, tol: Self.tolFrameHiddens)
                print("[mm-ar] \(name): \(r.iterations) iterations, \(r.frames) frames, codes differing \(badCodes) of \(goldCodes.size), \(String(format: "%.1f", secs)) s, footprint \(String(format: "%.1f", currentFootprintGB())) GB")
            }

            // zero-frame request is an error, not an empty song
            let (g0, m0) = try golden("ar_short")
            XCTAssertThrowsError(try run(g0, m0, frames: 0, trace: nil))

            // mutations on a 4-frame run: CFG 1.5 -> 1.4 (global and depth) and the depth embedding offset
            var cfg = MiniMaxARConfig()
            let ref4 = try run(g0, m0, frames: 4, trace: nil)
            check("ar_short 4-frame run reproduces the golden frame_hiddens", ref4.frameHiddens, g0["frame_hiddens"]![0..., ..<4, 0...], tol: Self.tolFrameHiddens)
            // CFG 1.4 is too mild to flip a code in 4 frames (the sampler-input test shows its 8e-3 effect); the 250-frame run flips codes
            let (g2, m2) = try golden("ar_twowin")
            cfg.cfgScale = 1.4
            cfg.banEOS = true
            let mutCFG = try run(g2, m2, config: cfg, trace: nil)
            let codeDiff = Int((mutCFG.iterationCodes .!= g2["codes"]!.asType(.int32)[0 ..< mutCFG.iterationCodes.dim(0)]).sum().item(Int32.self))
            print("MUTATION CFG 1.5 -> 1.4 (ar_twowin free-running): \(codeDiff) differing codes, \(mutCFG.frames) frames")
            XCTAssertGreaterThan(codeDiff, 0, "CFG 1.4 changed no code")
            depth.residualOffsetStride = 1000
            let mutOff = try run(g0, m0, frames: 4, trace: nil)
            depth.residualOffsetStride = MiniMaxAR.audioVocab
            assertMutationDetected("depth offset 1024 -> 1000 (frame_hiddens)", mutOff.frameHiddens, g0["frame_hiddens"]![0..., ..<4, 0...], tol: Self.tolFrameHiddens)
            lm.ropeInterleaved = true
            let mutRope = try run(g0, m0, frames: 4, trace: nil)
            lm.ropeInterleaved = false
            assertMutationDetected("RoPE interleaved (frame_hiddens)", mutRope.frameHiddens, g0["frame_hiddens"]![0..., ..<4, 0...], tol: Self.tolFrameHiddens)
        }
        print("[mm-ar] frame-loop test footprint peak \(String(format: "%.1f", lifetimePeakFootprintGB())) GB")
    }

    // MARK: bf16

    /// The port's bf16 compute against the reference's own bf16-vs-fp32 distance (the yardstick of `bf16.safetensors`): ours vs the fp32 golden must stay
    /// within 1.5x of the reference's own rms distance, on the same teacher-forced inputs (24 iterations of `ar_twowin`).
    func testBF16WithinReferenceYardstick() throws {
        let lmDir = try dir("language_model"), depthDir = try dir("rvq_depth_decoder")
        let (g, _) = try golden("ar_twowin")
        let (b, bmeta) = try golden("bf16")
        let yard = try XCTUnwrap(bmeta["distances_bf16_vs_fp32"] as? [String: [String: Double]])
        let n = 24
        try autoreleasepool {
            let lm = try MiniMaxGlobalLM(directory: lmDir, compute: .bfloat16)
            let dec = try MiniMaxDepthDecoder(directory: depthDir, compute: .bfloat16)
            let ids = g["text_ids"]!.asType(.int32), len = ids.dim(1)
            let caches = lm.newCaches(batch: 2, capacity: len + n + 1)
            var last = lm.forward(lm.embedTokens(ids), caches: caches)[0..., len - 1, 0...]
            var lasts: [MLXArray] = [], logs: [MLXArray] = [], dl: [MLXArray] = [], dh: [MLXArray] = []
            for it in 0 ..< n {
                lasts.append(last.asType(.float32))
                logs.append(lm.logits(last))
                let codes = g["codes"]![it].asType(.int32)
                var seq = [dec.project(last).expandedDimensions(axis: 1), dec.project(lm.embedTokens(broadcast(codes[0 ..< 1] + Int32(MiniMaxAR.audioCodeOffset), to: [2]))).expandedDimensions(axis: 1)]
                var hl: [MLXArray] = [], hh: [MLXArray] = []
                for i in 1 ... 7 {
                    let full = dec.forward(concatenated(seq, axis: 1))
                    let h = full[0..., full.dim(1) - 1, 0...]
                    hh.append(h.asType(.float32))
                    hl.append(dec.head(i, h))
                    if i < 7 { seq.append(dec.project(dec.embedResidual(broadcast(codes[i ..< (i + 1)], to: [2]), codebook: i)).expandedDimensions(axis: 1)) }
                }
                dl.append(stacked(hl, axis: 0)); dh.append(stacked(hh, axis: 0))
                let fb = dec.embedFrame(broadcast(codes.reshaped([1, 8]), to: [2, 8]), embedToken: lm.embedTokens)
                last = lm.forward(fb, caches: caches)[0..., 0, 0...]
                if it % 8 == 7 { eval(lasts + logs + dl + dh + [last]) }
            }
            let ours: [(String, MLXArray, MLXArray, MLXArray)] = [
                ("lm_last_hidden", stacked(lasts, axis: 0), g["last_hidden"]![0 ..< n], b["lm_last_hidden"]!),
                ("lm_logits", stacked(logs, axis: 0), g["global_logits"]![0 ..< n], b["lm_logits"]!),
                ("depth_logits", stacked(dl, axis: 0), g["depth_logits"]![0 ..< n], b["depth_logits"]!),
                ("depth_hidden", stacked(dh, axis: 0), g["depth_hidden"]![0 ..< n], b["depth_hidden"]!),
            ]
            for (name, mine, fp32, refBF16) in ours {
                let d = dist(mine, fp32), r = dist(refBF16, fp32), direct = dist(mine, refBF16)
                let bound = 1.5 * yard[name]!["rms"]!
                print("[mm-ar] bf16 \(name): ours-vs-fp32 rms \(d.rms) (max \(d.maxAbs)); reference bf16-vs-fp32 rms \(r.rms) (max \(r.maxAbs)), yardstick meta \(yard[name]!["rms"]!); bound 1.5x = \(bound); ours-vs-reference-bf16 rms \(direct.rms)")
                XCTAssertLessThanOrEqual(d.rms, bound, "\(name): bf16 rms distance to fp32 exceeds 1.5x the reference's own")
                XCTAssertLessThanOrEqual(d.maxAbs, 1.5 * yard[name]!["max_abs"]!, "\(name): bf16 max-abs distance to fp32 exceeds 1.5x the reference's own")
            }
        }
        print("[mm-ar] bf16 test footprint peak \(String(format: "%.1f", lifetimePeakFootprintGB())) GB")
    }
}

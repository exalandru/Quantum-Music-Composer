import Foundation
import MLX
import QMCEngine

// qmc-bench: caption + lyrics -> WAV for ACE-Step XL turbo / SFT from the downloaded weights.
//
//   qmc-bench --variant turbo|sft [--out file.wav] [--duration 30] [--seed 4242] [--precision fp32|bf16 (default fp32)]
//             [--caption "..."] [--lyrics "..."] [--steps N] [--guidance G] [--noise-from-golden]
//             [--planner --track track.json [--language fr] [--planner-precision bf16|fp32] [--planner-seed N]]
//
// Without --planner the silence-latent path (P1a) runs. With --planner the 5 Hz planner (acestep-5Hz-lm-4B) writes the
// chain of thought and the semantic codes first; caption/lyrics/bpm/key/language default to the request in the track.json given by
// --track (required, read-only) when not passed on the command line.
//
// Environment: QMC_HF_HOME (default $QUANTUM_DEV_DATA/QMC/hf; one of the two is required), QMC_MLX_METALLIB (optional non-fast-math metallib).

func arg(_ name: String) -> String? {
    guard let i = CommandLine.arguments.firstIndex(of: name), i + 1 < CommandLine.arguments.count else { return nil }
    return CommandLine.arguments[i + 1]
}

func flag(_ name: String) -> Bool { CommandLine.arguments.contains(name) }

func snapshot(_ repo: String, hub: URL) -> URL? {
    let dir = hub.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--")).appendingPathComponent("snapshots")
    guard let first = try? FileManager.default.contentsOfDirectory(atPath: dir.path).sorted().first else { return nil }
    return dir.appendingPathComponent(first, isDirectory: true)
}

@main
struct Bench {
    static func main() async throws {
        configureMetalLibrary()
        let variantName = arg("--variant") ?? "turbo"
        guard let variant = ACEVariant(rawValue: variantName) else { fatalError("--variant turbo|sft") }
        let env = ProcessInfo.processInfo.environment
        guard let hfHome = env["QMC_HF_HOME"] ?? env["QUANTUM_DEV_DATA"].map({ $0 + "/QMC/hf" }) else {
            fatalError("set QMC_HF_HOME, or QUANTUM_DEV_DATA (the folder that holds QMC/hf)")
        }
        let hub = URL(fileURLWithPath: hfHome + "/hub")
        guard let bundle = snapshot("ACE-Step/Ace-Step1.5", hub: hub),
              let vdir = snapshot(variant == .turbo ? "ACE-Step/acestep-v15-xl-turbo" : "ACE-Step/acestep-v15-xl-sft", hub: hub)
        else { fatalError("weights not found under \(hub.path)") }
        let usePlanner = flag("--planner")
        if flag("--profile-planner") {
            guard let pdir = snapshot("ACE-Step/acestep-5Hz-lm-4B", hub: hub) else { fatalError("planner weights not found") }
            let p = Planner(directory: pdir, precision: (arg("--planner-precision") ?? "bf16") == "fp32" ? .fp32 : .bf16)
            let r = try await p.profileDecode()
            print(String(format: "PROFILE ms/step: forward=%.1f forward+sampler=%.1f two forwards (CFG)=%.1f", r.forward, r.forwardSampler, r.cfgForward))
            return
        }

        var req = ACERequest(
            caption: arg("--caption") ?? "Warm synthwave with analog bass, gated drums and shimmering arpeggios, nostalgic night drive",
            lyrics: arg("--lyrics") ?? "[Verse]\nNeon lights are fading on the road tonight\nEngines hum a lullaby beneath the amber sky\n\n[Chorus]\nDrive, drive, into the afterglow\nHold the line, never let it go\n",
            duration: Double(arg("--duration") ?? "30")!)
        req.planner = usePlanner
        if usePlanner {
            guard let track = arg("--track") else { fatalError("--planner needs --track <track.json>") }
            let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: track))) as! [String: Any]
            let r = obj["request"] as! [String: Any]
            if arg("--caption") == nil { req.caption = r["prompt"] as! String }
            if arg("--lyrics") == nil { req.lyrics = r["lyrics"] as! String }
            req.bpm = (r["bpm"] as? Int)
            req.keyScale = r["key"] as? String
            req.language = arg("--language") ?? (r["language"] as? String)
            if let ts = r["time_signature"] as? String, !ts.isEmpty { req.timeSignature = ts }
        } else {
            req.bpm = 100
            req.timeSignature = "4"
            req.keyScale = "A minor"
            req.language = arg("--language") ?? "en"
        }
        req.seed = UInt64(arg("--seed") ?? "4242")!
        req.steps = arg("--steps").flatMap { Int($0) }
        req.guidance = arg("--guidance").flatMap { Float($0) }
        let precision: DiTPrecision = (arg("--precision") ?? "fp32") == "bf16" ? .bf16 : .fp32
        let out = URL(fileURLWithPath: arg("--out") ?? "build/bench-\(variantName).wav")

        let pipe = ACEPipeline(bundle: bundle, variantDirectory: vdir, variant: variant, precision: precision)
        if usePlanner {
            guard let pdir = snapshot("ACE-Step/acestep-5Hz-lm-4B", hub: hub) else { fatalError("planner weights not found under \(hub.path)") }
            pipe.layout.setPlanner(directory: pdir)
            pipe.plannerPrecision = (arg("--planner-precision") ?? "bf16") == "fp32" ? .fp32 : .bf16
            pipe.plannerOptions.seed = UInt64(arg("--planner-seed") ?? "1234")!
        }
        var lastStage = ""
        let wall = Date()
        var result = try await pipe.generate(req) { stage, i, n in
            if stage != lastStage { print("[stage] \(stage)"); lastStage = stage }
            if stage == "diffusion" && (i == 1 || i == n) { print("  step \(i)/\(n)") }
        }
        if let n = arg("--repeat").flatMap({ Int($0) }), n > 1 {  // later runs are warm (kernels compiled, page cache hot)
            for _ in 1 ..< n {
                let w = Date()
                result = try await pipe.generate(req)
                let t = result.timings
                print(String(format: "REPEAT wall=%.1fs plan=%.2fs (phase1 %.2fs / phase2 %.2fs) diffuse=%.2fs", Date().timeIntervalSince(w), t.plan,
                             result.plan?.timings.phase1 ?? 0, result.plan?.timings.phase2 ?? 0, t.dit))
            }
        }
        try FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
        try ACEPipeline.writeWAV(result.audio, to: out)
        let floatOut = out.deletingPathExtension().appendingPathExtension("f32.wav")
        try ACEPipeline.writeFloatWAV(result.audio, to: floatOut)
        if let p = result.plan {
            print("PLANNER CoT (\(p.timings.phase1Tokens) phase-1 tokens, \(p.codes.count) codes, \(p.timings.phase2Tokens) phase-2 tokens):")
            print(p.cotText)
            print(String(format: "PLANNER load(weights+tokenizer+FSM tables)=%.2fs phase1=%.2fs phase2=%.2fs (%.1f tok/s with CFG)", p.timings.load, p.timings.phase1, p.timings.phase2, Double(p.timings.phase2Tokens) / max(p.timings.phase2, 1e-9)))
        }
        let t = result.timings
        let audioSeconds = Double(result.audio.dim(1)) / Double(OobleckDecoder.sampleRate)
        let total = t.plan + t.text + t.condition + t.load + t.dit + t.vae
        print(String(format: "BENCH variant=%@ precision=%@ planner=%@ audio=%.1fs wall=%.1fs plan=%.2fs encode(text+condition)=%.2fs dit_load=%.2fs diffuse=%.2fs decode(vae)=%.2fs mlx_peak=%.2fGB plan_peak=%.2fGB rtf=%.2fx",
                     variantName, precision == .bf16 ? "bf16" : "fp32", usePlanner ? "on" : "off", audioSeconds, Date().timeIntervalSince(wall), t.plan, t.text + t.condition, t.load, t.dit, t.vae,
                     Double(t.peakMemoryBytes) / 1e9, Double(t.planPeakMemoryBytes) / 1e9, audioSeconds / total))
        print("wrote \(out.path)")
    }
}

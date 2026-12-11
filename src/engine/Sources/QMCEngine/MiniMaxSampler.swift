import Foundation
import MLX

/// MiniMax Music 3 flow-matching sampler (diffusers @ dafe3733 `denoise.py:48-216`, `scheduling_flow_match_euler_discrete.py`, guider
/// `classifier_free_guidance.py`): 30 uniform Euler steps from t = 0 (noise) to 1, linear CFG 1.7 over two batch-1 passes (the unconditional
/// branch conditions on zeros), the overlap of a window re-imposed on every step, the 172-latent carry between windows.
public enum MiniMaxSchedule {
    /// `np.linspace(1, 1/N, N)` (float64) -> float32 -> `1 - sigma` (the scheduler's `invert_sigmas`), plus the terminal 1: N + 1 values.
    /// `t[i]` is the DiT time of step i, `t[i + 1] - t[i]` its Euler step (computed in float32).
    public static func timesteps(steps n: Int) -> [Float] {
        precondition(n >= 1)
        var out: [Float] = []
        for i in 0 ..< n {
            // numpy linspace: start + i * step with step = (stop - start) / (num - 1); the last element is `stop` exactly
            let s: Double = n == 1 ? 1 : (i == n - 1 ? 1.0 / Double(n) : 1.0 + Double(i) * ((1.0 / Double(n) - 1.0) / Double(n - 1)))
            out.append(1 - Float(s))
        }
        out.append(1)
        return out
    }
}

public struct MiniMaxSamplerOptions {
    public var steps = 30
    public var guidance: Float = 1.7
    /// Re-impose the previous window's latents on the overlap at every step (the reference does; false exists for the mutation test).
    public var blendOverlap = true
    public init(steps: Int = 30, guidance: Float = 1.7, blendOverlap: Bool = true) {
        self.steps = steps
        self.guidance = guidance
        self.blendOverlap = blendOverlap
    }
}

/// What a window leaves for the next one (`ChunkUpdateStep`).
public struct MiniMaxCarry {
    public let latent: MLXArray  // [1, 128, <=172]
    public let condition: MLXArray  // [1, <=172, 2048]
}

/// One finished step, handed to the observer (tests, progress, cancel). `latentsIn` is after the overlap re-imposition.
public struct MiniMaxStep {
    public let window: Int, step: Int, t: Float
    public let latentsIn: MLXArray, velocityCond: MLXArray, velocityUncond: MLXArray, velocityGuided: MLXArray, latentsOut: MLXArray
}

public final class MiniMaxSampler {
    public let dit: MiniMaxDiT
    public let options: MiniMaxSamplerOptions

    public init(dit: MiniMaxDiT, options: MiniMaxSamplerOptions = MiniMaxSamplerOptions()) {
        self.dit = dit
        self.options = options
    }

    /// `previous_latent[..., :overlap]` re-imposed: `(1 - (1 - 1e-6) t) * noise_prompt + t * previous`, float32 as torch does it
    /// (`(1 - 1e-6)` is rounded to Float32 before it meets the tensor `t`).
    static func blend(noisePrompt: MLXArray, previous: MLXArray, t: Float) -> MLXArray {
        let a: Float = 1 - Float(1 - 1e-6) * t
        return a * noisePrompt + t * previous
    }

    /// Denoises one window. `noise` `[1, 128, L]` is the initial latent, `condition` `[1, L, 2048]` already spliced with the previous window's.
    /// `observer` returns false to stop (the result is then the latents so far). Returns the window's latents after the post-loop overlap restore.
    public func denoise(
        window: Int = 0, noise: MLXArray, condition: MLXArray, previous: MLXArray?, observer: ((MiniMaxStep) throws -> Bool)? = nil
    ) throws -> MLXArray {
        let l = noise.dim(2)
        let overlap = MiniMaxFrames.overlap(previousLatents: previous?.dim(2), windowLatents: l)
        let ts = MiniMaxSchedule.timesteps(steps: options.steps)
        let uncond = zeros(like: condition)
        let noisePrompt = overlap > 0 ? noise[0..., 0..., ..<overlap] : nil
        let prev = overlap > 0 ? previous![0..., 0..., ..<overlap] : nil
        var latents = noise
        for i in 0 ..< options.steps {
            let t = ts[i]
            if let np = noisePrompt, let pv = prev, options.blendOverlap {
                latents = concatenated([Self.blend(noisePrompt: np, previous: pv, t: t), latents[0..., 0..., overlap...]], axis: 2)
            }
            let vc = dit(latents, t: t, condition: condition)
            let vu = dit(latents, t: t, condition: uncond)
            let v = vu + options.guidance * (vc - vu)
            let next = latents + (ts[i + 1] - t) * v
            if let obs = observer {
                eval(next, v, vc, vu)
                let go = try obs(MiniMaxStep(window: window, step: i, t: t, latentsIn: latents, velocityCond: vc, velocityUncond: vu, velocityGuided: v, latentsOut: next))
                latents = next
                if !go { return latents }
            } else {
                eval(next)
                latents = next
            }
        }
        if let pv = prev, options.blendOverlap { latents = concatenated([pv, latents[0..., 0..., overlap...]], axis: 2) }
        eval(latents)
        return latents
    }

    /// The whole song: for every window of `frameHiddens` `[1, F, 32768]` encode, splice the previous condition, denoise, carry.
    /// `noise(window, latentLength)` supplies the window's initial latents (the engine's seeded RNG; the tests feed the recorded noise).
    /// Returns the windows' latents (uncropped) in order.
    public func run(
        frameHiddens: MLXArray, encoder: MiniMaxConditionEncoder, noise: (Int, Int) -> MLXArray,
        observer: ((MiniMaxStep) throws -> Bool)? = nil, windowDone: ((Int, MLXArray) throws -> Void)? = nil
    ) throws -> [MLXArray] {
        let frames = frameHiddens.dim(1)
        var out: [MLXArray] = []
        var carry: MiniMaxCarry?
        for (k, start) in MiniMaxFrames.chunkStarts(frames: frames).enumerated() {
            let r = MiniMaxFrames.window(k, frames: frames)
            precondition(r.lowerBound == start)
            var cond = encoder(frameHiddens[0..., r, 0...])
            let l = cond.dim(1)
            let overlap = MiniMaxFrames.overlap(previousLatents: carry?.latent.dim(2), windowLatents: l)
            if let c = carry, overlap > 0 {
                cond = concatenated([c.condition[0..., ..<overlap, 0...], cond[0..., overlap..., 0...]], axis: 1)
            }
            let z = try denoise(window: k, noise: noise(k, l), condition: cond, previous: carry?.latent, observer: observer)
            out.append(z)
            let keep = MiniMaxFrames.carryRange(latents: l)
            carry = MiniMaxCarry(latent: z[0..., 0..., keep], condition: cond[0..., keep, 0...])
            try windowDone?(k, z)
        }
        return out
    }
}

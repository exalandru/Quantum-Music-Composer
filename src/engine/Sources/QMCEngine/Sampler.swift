import Foundation
import MLX

// MARK: - Schedule

/// `t_i = 1 - i/N` for `i in 0 ..< N` (no trailing 0), then `t' = s t / (1 + (s - 1) t)` for shift `s != 1`.
/// Evaluated in Double like the reference; the Euler step casts `t_i - t_{i+1}` to Float32.
public func timestepSchedule(steps: Int, shift: Double) -> [Double] {
    var raw = (0 ..< steps).map { 1.0 - Double($0) / Double(steps) }
    if shift != 1.0 { raw = raw.map { shift * $0 / (1.0 + (shift - 1.0) * $0) } }
    return raw
}

// MARK: - APG (torch semantics)

/// `acestep.models.common.apg_guidance.apg_forward(..., dims=[1])` with `MomentumBuffer(momentum=-0.75)`:
///
///     running = diff + (-0.75) * running          (state carried across steps)
///     diff    = running * min(1, 2.5 / ||running||_2 over the time axis)
///     out     = cond + (scale - 1) * (diff - <diff, c^> c^),  c^ = cond / ||cond||_2 over the time axis
///
/// The MLX-py port of this function accumulates with momentum +1 (a defect QMC patched); this is the torch
/// definition. Like torch, the projection runs in float64 (here on the host), everything else in float32.
public final class APGGuidance {
    public static let defaultMomentum: Float = -0.75
    public let momentum: Float
    public let normThreshold: Float
    private var running: MLXArray?

    public init(momentum: Float = APGGuidance.defaultMomentum, normThreshold: Float = 2.5) {
        self.momentum = momentum
        self.normThreshold = normThreshold
    }

    public func reset() { running = nil }

    /// `cond`, `uncond` `[B, T, C]` fp32.
    public func callAsFunction(cond: MLXArray, uncond: MLXArray, scale: Float) -> MLXArray {
        var diff = cond - uncond
        if let r = running { diff = diff + Float(momentum) * r }
        running = diff
        if normThreshold > 0 {
            let n = sqrt(sum(diff * diff, axis: 1, keepDims: true))
            diff = diff * minimum(MLXArray(Float(1)), MLXArray(normThreshold) / n)
        }
        let (b, t, c) = (cond.dim(0), cond.dim(1), cond.dim(2))
        let d = hostFloats(diff), p = hostFloats(cond)
        var orth = [Float](repeating: 0, count: b * t * c)
        for bi in 0 ..< b {
            for ci in 0 ..< c {
                var normSq = 0.0
                for ti in 0 ..< t {
                    let v = Double(p[(bi * t + ti) * c + ci])
                    normSq += v * v
                }
                let inv = 1.0 / max(normSq.squareRoot(), 1e-12)  // F.normalize(eps=1e-12)
                var dot = 0.0
                for ti in 0 ..< t {
                    dot += Double(d[(bi * t + ti) * c + ci]) * (Double(p[(bi * t + ti) * c + ci]) * inv)
                }
                for ti in 0 ..< t {
                    let i = (bi * t + ti) * c + ci
                    let v1 = Double(p[i]) * inv
                    orth[i] = Float(Double(d[i]) - dot * v1)
                }
            }
        }
        let o = MLXArray(orth, [b, t, c])
        return cond + Float(scale - 1) * o
    }
}

// MARK: - DCW (Haar)

/// Differential Correction in Wavelet domain, mode `double`, Haar, along the time axis of `[B, T, C]`.
public func dcwHaar(next x: MLXArray, denoised y: MLXArray, t: Double, scaler: Double = 0.05, highScaler: Double = 0.02) -> MLXArray {
    let lowS = t * scaler, highS = (1.0 - t) * highScaler
    if lowS == 0 && highS == 0 { return x }
    let tt = x.dim(1)
    let r2 = Float(1.0 / 2.0.squareRoot())
    func dwt(_ a: MLXArray) -> (MLXArray, MLXArray) {
        var a = a
        if a.dim(1) % 2 == 1 { a = concatenated([a, MLXArray.zeros([a.dim(0), 1, a.dim(2)], dtype: a.dtype)], axis: 1) }
        let even = a[0..., .stride(from: 0, by: 2), 0...], odd = a[0..., .stride(from: 1, by: 2), 0...]
        return ((even + odd) * r2, (even - odd) * r2)
    }
    var (xl, xh) = dwt(x)
    let (yl, yh) = dwt(y)
    if lowS != 0 { xl = xl + Float(lowS) * (xl - yl) }
    if highS != 0 { xh = xh + Float(highS) * (xh - yh) }
    let even = (xl + xh) * r2, odd = (xl - xh) * r2
    let st = stacked([even, odd], axis: 2)
    return st.reshaped([x.dim(0), -1, x.dim(2)])[0..., ..<tt, 0...]
}

// MARK: - Solver

public struct SolveConfig {
    public var steps: Int
    public var shift: Double
    public var guidance: Float  // > 1 enables CFG + APG (SFT); 1 = none (turbo)
    public var cfgIntervalStart: Double
    public var cfgIntervalEnd: Double
    public var dcw: Bool

    public init(steps: Int, shift: Double = 3.0, guidance: Float = 1.0, cfgIntervalStart: Double = 0, cfgIntervalEnd: Double = 1, dcw: Bool = false) {
        self.steps = steps
        self.shift = shift
        self.guidance = guidance
        self.cfgIntervalStart = cfgIntervalStart
        self.cfgIntervalEnd = cfgIntervalEnd
        self.dcw = dcw
    }

    /// Turbo: 8 steps, no CFG, DCW on. SFT: 32 steps, guidance 4, DCW off (QMC's defaults).
    public static let turbo = SolveConfig(steps: 8, shift: 3.0, guidance: 1.0, dcw: true)
    public static let sft = SolveConfig(steps: 32, shift: 3.0, guidance: 4.0, dcw: false)
}

public struct StepRecord {
    public let index: Int
    public let t: Double
    public let velocity: MLXArray  // after CFG/APG
    public let latent: MLXArray  // after the Euler step and DCW
    public let predCond: MLXArray?
    public let predUncond: MLXArray?
}

public enum FlowSampler {
    /// Flow-matching Euler solve from `noise` `[1, T, 64]` (fed in, never drawn here) to the clean latents.
    /// `encoder` `[1, L, 2048]`; `ctx` `[1, T, 128]`; `nullCondition` `[1, 1, 2048]`.
    public static func solve(
        dit: ACEDiT, encoder: MLXArray, nullCondition: MLXArray, ctx: MLXArray, noise: MLXArray, config: SolveConfig,
        onStep: ((StepRecord) throws -> Void)? = nil
    ) throws -> MLXArray {
        let cfg = config.guidance > 1.0
        let cond: DiTCondition
        let ctxB: MLXArray
        if cfg {
            let nullE = broadcast(nullCondition, to: encoder.shape)
            cond = dit.prepare(encoder: concatenated([encoder, nullE], axis: 0))
            ctxB = concatenated([ctx, ctx], axis: 0)
        } else {
            cond = dit.prepare(encoder: encoder)
            ctxB = ctx
        }
        let schedule = timestepSchedule(steps: config.steps, shift: config.shift)
        let apg = APGGuidance()
        var xt = noise
        for (i, t) in schedule.enumerated() {
            let tv = MLXArray([Float](repeating: Float(t), count: cfg ? 2 : 1))
            let xin = cfg ? concatenated([xt, xt], axis: 0) : xt
            var v = dit(xin, t: tv, ctx: ctxB, cond: cond)
            var pc: MLXArray?, pu: MLXArray?
            if cfg {
                let c = v[0 ..< 1], u = v[1 ..< 2]
                pc = c
                pu = u
                if t >= config.cfgIntervalStart && t <= config.cfgIntervalEnd {
                    v = apg(cond: c, uncond: u, scale: config.guidance)
                } else {
                    v = c
                }
            }
            let before = xt
            if i == schedule.count - 1 {
                xt = before - v * Float(t)
            } else {
                xt = before - v * Float(t - schedule[i + 1])
            }
            if config.dcw {
                let denoised = before - v * Float(t)
                xt = dcwHaar(next: xt, denoised: denoised, t: t)
            }
            eval(xt)
            try onStep?(StepRecord(index: i, t: t, velocity: v, latent: xt, predCond: pc, predUncond: pu))
        }
        return xt
    }
}

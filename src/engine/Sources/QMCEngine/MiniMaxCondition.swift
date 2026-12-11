import Foundation
import MLX

/// MiniMax Music 3 condition encoder (diffusers @ dafe3733 `condition_embedder_minimax_music3.py:28-76`): the 8 stacked hidden states of a frame
/// are mixed with learned softmax weights, scaled, projected by a Conv1d(4096 -> 2048, k3, pad 1) and resampled from the 25 Hz frame rate to the
/// 86.13 Hz latent rate with torch's `nearest` rule. fp32 (the checkpoint's dtype).
public final class MiniMaxConditionEncoder {
    public static let layers = 8, hiddenDim = 4096, outDim = 2048

    let mixWeights: MLXArray  // softmax(layer_weight_logits) [1, 8] fp32
    let scale: MLXArray  // [1]
    let convW: MLXArray  // [2048, 3, 4096] (MLX NLC layout)
    let convB: MLXArray

    /// `files`: `condition_encoder/diffusion_pytorch_model.safetensors` (any file name).
    public init(files: [URL]) throws {
        let w = try Weights(files: files, castFloats: .float32)
        let logits = try w.take("layer_weight_logits", dtype: .float32)
        guard logits.shape == [Self.layers] else { throw QMCError.shape("layer_weight_logits \(logits.shape)") }
        mixWeights = softmax(logits, axis: 0).reshaped([1, Self.layers])
        scale = try w.take("layer_scale", dtype: .float32)
        convW = try w.take("proj.weight", dtype: .float32).swappedAxes(1, 2)
        convB = try w.take("proj.bias", dtype: .float32)
        guard convW.shape == [Self.outDim, 3, Self.hiddenDim] else { throw QMCError.shape("proj.weight \(convW.shape)") }
        let extra = w.unused()
        guard extra.isEmpty else { throw QMCError.config("condition encoder: unexpected tensors \(extra)") }
        eval([mixWeights, scale, convW, convB])
    }

    /// Intermediates of one call, for the parity tests.
    public struct Probe {
        public var mixed: MLXArray = MLXArray(0)  // [B, T, 4096] after softmax mix and scale
        public var conv: MLXArray = MLXArray(0)  // [B, T, 2048]
    }

    /// `[B, T, 8 * 4096]` frame hiddens (layer-major: feature = layer * 4096 + h) -> `[B, L, 2048]`, `L = MiniMaxFrames.latentLength(frames: T)`.
    public func callAsFunction(_ hidden: MLXArray, probe: UnsafeMutablePointer<Probe>? = nil) -> MLXArray {
        let b = hidden.dim(0), t = hidden.dim(1)
        precondition(hidden.dim(2) == Self.layers * Self.hiddenDim, "frame hidden width \(hidden.dim(2))")
        let x = hidden.asType(.float32).reshaped([b, t, Self.layers, Self.hiddenDim])
        // einsum("blht,l->bht"): one batched matrix product over the layer axis
        let mixed = scale * matmul(mixWeights, x).reshaped([b, t, Self.hiddenDim])
        let conv = conv1d(mixed, convW, padding: 1) + convB
        probe?.pointee.mixed = mixed
        probe?.pointee.conv = conv
        let l = MiniMaxFrames.latentLength(frames: t)
        let idx = MLXArray(MiniMaxFrames.nearestIndices(from: t, to: l).map { Int32($0) })
        return conv.take(idx, axis: 1)
    }
}

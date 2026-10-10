"""The MLX guidance step must equal ACE-Step's PyTorch reference, step after step (the momentum is the point)."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
from acestep.models.common.apg_guidance import MomentumBuffer, apg_forward  # noqa: E402
from acestep.models.mlx import dit_generate  # noqa: E402

from qmc.engines import acestep_patches  # noqa: E402


def run(fn_torch, fn_mlx, steps=12, scale=7.0):
    rng = np.random.default_rng(0)
    buf, state = MomentumBuffer(), {}
    worst = 0.0
    for _ in range(steps):
        cond = rng.normal(size=(1, 150, 64)).astype(np.float32)
        uncond = cond + rng.normal(scale=0.4, size=cond.shape).astype(np.float32)
        ref = fn_torch(torch.from_numpy(cond), torch.from_numpy(uncond), scale, buf)
        got = fn_mlx(mx.array(cond), mx.array(uncond), scale, state)
        worst = max(worst, float(np.abs(np.array(got) - ref.numpy()).max()))
    return worst


def torch_ref(cond, uncond, scale, buf):
    return apg_forward(pred_cond=cond, pred_uncond=uncond, guidance_scale=scale, momentum_buffer=buf, dims=[1])


def test_patched_matches_pytorch_across_steps():
    assert run(torch_ref, acestep_patches.mlx_apg_forward) < 1e-3


def test_upstream_port_still_diverges():
    """If this starts failing, upstream fixed it: delete acestep_patches and its install() call."""
    assert run(torch_ref, dit_generate._mlx_apg_forward) > 1e-2

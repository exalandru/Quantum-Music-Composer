"""Workarounds for defects in the pinned ACE-Step commit. Each one states what is wrong and how to retire it.

APG momentum (MLX DiT, every model that uses guidance: SFT and Base; turbo has none)
----------------------------------------------------------------------------------
`acestep/models/mlx/dit_generate.py::_mlx_apg_forward` says it mirrors the PyTorch `apg_forward`. It does not:
PyTorch keeps `MomentumBuffer(momentum=-0.75)` and feeds the guidance `running = diff + (-0.75) * running`, a damped
alternating average. The MLX port does `running = diff + running`: a momentum of +1, so the guidance difference
accumulates over the 50 steps instead of averaging out. The result is over-driven guidance that shows up as
broadband energy above the model's 16 kHz cutoff (+25 dB in a measured A/B) and the "low-bitrate codec" sound.

Retire when upstream's MLX port matches `tests/test_apg_parity.py`, which pins that equivalence.

Step reporting and cancellation (the MLX diffusion loop)
--------------------------------------------------------
The loop is `for step_idx in tqdm(range(num_steps), ...)` and has no callback. `dit_generate.tqdm` is looked up in the
module at call time, so a wrapper there sees every step: it tells the active `Run` where it is and lets it stop the
song between two steps. Cancellation raises `qmc.engines.base.Cancelled`, a `BaseException` — see its docstring for why
an ordinary exception would start the whole song over on PyTorch.
"""

from __future__ import annotations

from qmc.engines.base import Cancelled, Run

MOMENTUM = -0.75  # acestep.models.common.apg_guidance.MomentumBuffer's default
_installed = False

#: The run whose steps are being counted. Set by the engine around `generate_music`, under the engine's own lock, so
#: there is at most one at a time.
active_run: Run | None = None


def mlx_apg_forward(pred_cond, pred_uncond, guidance_scale, momentum_state=None, norm_threshold=2.5):
    """`apg_forward(..., dims=[1])` in MLX, with PyTorch's momentum. Same signature as the function it replaces."""
    import mlx.core as mx

    diff = pred_cond - pred_uncond
    if momentum_state is not None:
        diff = diff + MOMENTUM * momentum_state.get("running", 0)
        momentum_state["running"] = diff
    if norm_threshold > 0:
        norm = mx.sqrt((diff * diff).sum(axis=1, keepdims=True))
        diff = diff * mx.minimum(mx.ones_like(norm), norm_threshold / norm)
    v1 = pred_cond / mx.sqrt((pred_cond * pred_cond).sum(axis=1, keepdims=True))
    orthogonal = diff - (diff * v1).sum(axis=1, keepdims=True) * v1
    return pred_cond + (guidance_scale - 1) * orthogonal


def tracked_tqdm(iterable, *args, **kwargs):
    """Drop-in for the loop's `tqdm`: same bar, plus step reports and a cancellation point before each step."""
    from tqdm import tqdm

    steps = list(iterable)
    run = active_run
    for index, item in enumerate(tqdm(steps, *args, **kwargs)):
        if run is not None:
            run.check()
            run.step(index, len(steps))
        yield item


def _silence_cancelled_in_threads() -> None:
    """The library's diffusion thread dies on `Cancelled`; that is the intended outcome, not a traceback."""
    import threading

    previous = threading.excepthook

    def hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is Cancelled:
            return
        previous(args)

    threading.excepthook = hook


def install() -> None:
    """Idempotent. `_apply_cfg` looks the function up in the module at call time, so replacing it there is enough."""
    global _installed
    if _installed:
        return
    import acestep.models.mlx.dit_generate as dit_generate

    dit_generate._mlx_apg_forward = mlx_apg_forward
    dit_generate.tqdm = tracked_tqdm
    _silence_cancelled_in_threads()
    _installed = True

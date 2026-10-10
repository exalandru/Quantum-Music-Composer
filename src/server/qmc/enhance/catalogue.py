"""Which small language model rewrites a prompt, and where its weights are.

Qwen3-4B-Instruct-2507 at 4 bits, as re-packaged by mlx-community: the model Quantum Diffusion Server settled on for the
same job, 2.3 GB, Apache-2.0. It is pinned to a revision like every other weight here.
"""

from __future__ import annotations

ID = "prompt-enhancer"
LABEL = "Prompt enhancer"
MODEL_ID = "qwen3-4b"
MODEL_LABEL = "Qwen3 4B Instruct 2507 (4-bit)"
REPO = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
EXPECTED_BYTES = 2_279_000_000
DESCRIPTION = (
    "Rewrites a rough description into one the music model understands: the format that model was trained on, the "
    "gaps filled in. A button beside the description box. Loaded for a few seconds, then gone."
)

#: What the model may take to answer, in tokens. The input is at most `prompt.LIMIT` characters, so this is a ceiling
#: for a runaway, not a budget.
MAX_NEW_TOKENS = 450
TEMPERATURE = 0.6
TOP_P = 0.9
#: A press of the button that takes longer than this is a stuck one.
TIMEOUT_S = 180

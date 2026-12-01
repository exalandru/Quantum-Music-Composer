#!/bin/sh
# SA3 goldens environment (separate from build/goldens-venv: torch 2.7.1 + transformers 5 pins).
# Reference = Stability's official stable-audio-3 (PyTorch path) at a pinned commit; its optimized/mlx path
# (the second witness) is read from the same checkout and runs on the MLX core mlx-swift 0.33.0 embeds (0.32.4).
# The checkout lives in build/sa3-ref/stable-audio-3 (git clone https://github.com/Stability-AI/stable-audio-3.git).
set -eu
cd "$(dirname "$0")/../.."
SA3_COMMIT=4007b6f2987bcb760626c2b4ae3e3541753984e9
V=build/goldens-venv-sa3
uv venv -q "$V" --python 3.12
uv pip install -q --python "$V/bin/python" \
    "stable-audio-3 @ git+https://github.com/Stability-AI/stable-audio-3.git@$SA3_COMMIT"
uv pip install -q --python "$V/bin/python" sentencepiece
uv pip install -q --python "$V/bin/python" --no-deps "mlx==0.32.4" "mlx-metal==0.32.4"
"$V/bin/python" -c "import importlib.metadata as m; print('torch', m.version('torch'), 'transformers', m.version('transformers'), 'mlx', m.version('mlx'), 'stable-audio-3', m.version('stable-audio-3'))"

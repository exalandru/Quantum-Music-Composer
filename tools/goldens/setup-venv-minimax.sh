#!/bin/sh
# MiniMax-Music3 goldens environment (separate from ACE/SA3/Heart). Reference = HF diffusers modular pipeline @ dafe3733 (PR #14456),
# transformers >= 5 (the LM config carries `rope_parameters`; 4.x silently falls back to rope_theta 10000: the capture asserts 1e6).
set -eu
cd "$(dirname "$0")/../.."
V="${QMC_MINIMAX_VENV:-build/goldens-venv-minimax}"
DIFFUSERS=dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d
uv venv -q "$V" --python 3.11
uv pip install -q --python "$V/bin/python" torch "transformers>=5" huggingface_hub safetensors numpy soundfile accelerate \
  "diffusers @ git+https://github.com/huggingface/diffusers@$DIFFUSERS"
"$V/bin/python" -c "import importlib.metadata as m; print({k: m.version(k) for k in ['torch','transformers','diffusers','numpy','safetensors','tokenizers']})"

#!/bin/sh
# SA3 Medium weights (gated; access granted to the account whose token is in ~/.cache/huggingface/token), pinned revision,
# into HF_HOME=$QUANTUM_DEV_DATA/QMC/hf. The token is read here and never printed. Disk floor: 60 GB free afterwards.
set -eu
: "${QUANTUM_DEV_DATA:?set QUANTUM_DEV_DATA to the folder that holds the developer data (QMC/hf, QMC/goldens, ...)}"
cd "$(dirname "$0")/../.."
export HF_HOME="$QUANTUM_DEV_DATA/QMC/hf"
HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); export HF_TOKEN
need=12
free=$(df -g "$QUANTUM_DEV_DATA" | awk 'NR==2{print $4}')
if [ $((free - need)) -lt 60 ]; then echo "STOP: $free GB free, need $need, floor 60"; exit 3; fi
build/goldens-venv/bin/python - <<'PY' >/dev/null
from huggingface_hub import snapshot_download
snapshot_download("stabilityai/stable-audio-3-medium", revision="d4d3579395a8ac0df4ab13b5b1d7138ce7290f81",
                  allow_patterns=["model.safetensors", "model_config.json", "t5gemma-b-b-ul2/*", "LICENSE.md", "NOTICE"])
PY
echo DONE

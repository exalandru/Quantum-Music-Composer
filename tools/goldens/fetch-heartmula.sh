#!/bin/sh
# HeartMuLa weights (Apache-2.0, not gated), pinned revisions, into HF_HOME=$QUANTUM_DEV_DATA/QMC/hf.
# If a download needs a token, it is read from ~/.cache/huggingface/token here and never printed.
# The codec encoder lives in the same safetensors shards as the decoder (not separable by file); the whole repo is fetched.
# Disk floor: 60 GB free afterwards.
set -eu
: "${QUANTUM_DEV_DATA:?set QUANTUM_DEV_DATA to the folder that holds the developer data (QMC/hf, QMC/goldens, ...)}"
cd "$(dirname "$0")/../.."
export HF_HOME="$QUANTUM_DEV_DATA/QMC/hf"
if [ -f "$HOME/.cache/huggingface/token" ]; then HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); export HF_TOKEN; fi
need=24
free=$(df -g "$QUANTUM_DEV_DATA" | awk 'NR==2{print $4}')
if [ $((free - need)) -lt 60 ]; then echo "STOP: $free GB free, need $need, floor 60"; exit 3; fi
build/goldens-venv/bin/python - <<'PY' >/dev/null
from huggingface_hub import snapshot_download
snapshot_download("HeartMuLa/HeartMuLa-oss-3B-happy-new-year", revision="41d4faafc5bde6990bf8505daa70840fb3c4a3e7")
snapshot_download("HeartMuLa/HeartCodec-oss-20260123", revision="58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f")
snapshot_download("HeartMuLa/HeartMuLaGen", revision="6f76e891c10ef8ae50fa6f2fb48fab783f3ce1d7")
PY
echo DONE

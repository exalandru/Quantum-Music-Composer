#!/bin/sh
# MiniMax-Music3 reference weights, diffusers layout only (~28.5 GB), pinned HF revision, into $QUANTUM_DEV_DATA/QMC/models/minimax-music3-ref.
# NOT downloaded: qwen_7B/ (training layout, 22.8 GB), flowmatching_vae.pth, dav.pth, assets/. Disk floor: 40 GB free afterwards.
set -eu
: "${QUANTUM_DEV_DATA:?set QUANTUM_DEV_DATA to the folder that holds the developer data (QMC/hf, QMC/goldens, ...)}"
REV=1b525ccb685ae809f33027c51c351eeb5833cf72
DST="$QUANTUM_DEV_DATA/QMC/models/minimax-music3-ref"
need=29
free=$(df -g "$QUANTUM_DEV_DATA" | awk 'NR==2{print $4}')
if [ $((free - need)) -lt 40 ]; then echo "STOP: $free GB free, need $need, floor 40"; exit 3; fi
"${QMC_MINIMAX_VENV:-build/goldens-venv-minimax}/bin/hf" download MiniMaxAI/MiniMax-Music3 --revision "$REV" --local-dir "$DST" \
  --include "language_model/*" --include "rvq_depth_decoder/*" --include "condition_encoder/*" --include "transformer/*" --include "vocoder/*" \
  --include "scheduler/*" --include "tokenizer/*" --include "scripts/*" --include config.json --include modular_model_index.json --include LICENSE --include README.md
echo DONE

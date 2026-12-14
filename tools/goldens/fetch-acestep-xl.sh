#!/bin/sh
# Dev weights for the engine work, pinned revisions, into HF_HOME=$QUANTUM_DEV_DATA/QMC/hf.
# Planner (acestep-5Hz-lm-4B) and the base variant are NOT downloaded at this step.
# Disk floor: stops if fewer than 40 GB would remain.
set -eu
: "${QUANTUM_DEV_DATA:?set QUANTUM_DEV_DATA to the folder that holds the developer data (QMC/hf, QMC/goldens, ...)}"
export HF_HOME="$QUANTUM_DEV_DATA/QMC/hf"
fetch() { # repo rev needed_gb [include...]
  repo=$1; rev=$2; need=$3; shift 3
  free=$(df -g "$QUANTUM_DEV_DATA" | awk 'NR==2{print $4}')
  if [ $((free - need)) -lt 40 ]; then echo "STOP: $free GB free, need $need, floor 40"; exit 3; fi
  inc=""; for p in "$@"; do inc="$inc --include $p"; done
  # shellcheck disable=SC2086
  hf download "$repo" --revision "$rev" $inc
}
fetch ACE-Step/Ace-Step1.5 19671f406d603126926c1b7e2adc169acbcade22 2 "vae/*" "Qwen3-Embedding-0.6B/*" "config.json"
fetch ACE-Step/acestep-v15-xl-turbo d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee 21
fetch ACE-Step/acestep-v15-xl-sft d06de46b4622f781cf07f4a013a67d591ca52819 21
echo DONE

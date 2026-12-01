#!/bin/sh
# HeartMuLa goldens environment (separate from the ACE and SA3 ones: heartlib pins numpy 2.0.2, transformers 4.57.0, torchtune 0.4.0).
# Reference = HeartMuLa/heartlib at a pinned commit, torch fp32 on CPU. The checkout lives in build/heart-ref/heartlib.
# 5858ca8 is what QMC 0.3 pinned; `git diff 5858ca8 origin/main -- src` is empty (origin/main 1647883 only touched README / assets), the README recommends
# happy-new-year + HeartCodec-oss-20260123 without naming a commit, and `feat/happy-new-year` is an older lineage: 5858ca8 stays.
set -eu
cd "$(dirname "$0")/../.."
HEART_COMMIT=5858ca8f1ffe58d62be7c007ea55f1033c5ca456
V=build/goldens-venv-heart
mkdir -p build/heart-ref
[ -d build/heart-ref/heartlib ] || git clone -q https://github.com/HeartMuLa/heartlib.git build/heart-ref/heartlib
git -C build/heart-ref/heartlib checkout -q "$HEART_COMMIT"
uv venv -q "$V" --python 3.10
uv pip install -q --python "$V/bin/python" -e build/heart-ref/heartlib "pyarrow<21"
"$V/bin/python" -c "import importlib.metadata as m; print('torch', m.version('torch'), 'transformers', m.version('transformers'), 'torchtune', m.version('torchtune'))"

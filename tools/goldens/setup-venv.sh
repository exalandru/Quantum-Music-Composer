#!/bin/sh
# Goldens environment: the pinned ACE-Step 1.5 commit (same as src/server/pyproject.toml) on the exact
# MLX core that mlx-swift 0.33.0 embeds (0.32.4). The QMC .venv is left alone.
set -eu
cd "$(dirname "$0")/../.."
V=build/goldens-venv
uv venv -q "$V" --python 3.12
uv pip install -q --python "$V/bin/python" \
    "ace-step @ git+https://github.com/ace-step/ACE-Step-1.5.git@ca1e85fe9430179831e6bc6be790c332190a3866"
uv pip install -q --python "$V/bin/python" --no-deps "mlx==0.32.4" "mlx-metal==0.32.4"
"$V/bin/python" -c "import importlib.metadata as m; print('mlx', m.version('mlx'), 'ace-step', m.version('ace-step'))"

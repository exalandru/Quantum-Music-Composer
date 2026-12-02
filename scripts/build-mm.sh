#!/usr/bin/env bash
# Build `mm-synth`, the native MiniMax Music 3 runtime, as ONE static executable: build/native/mm-synth.
#
# minimaxmusic.cpp is a ggml port of MiniMax Music 3 with a Metal backend. Statically linked it depends on system
# frameworks only, so the app carries it as a single file in Contents/Helpers (scripts/build-app.sh). Pinned to a commit, like
# every other dependency here. Needs: git, cmake, Xcode's command line tools. Idempotent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MM_URL="https://github.com/ServeurpersoCom/minimaxmusic.cpp.git"
MM_COMMIT="06668b14ab87c106127c9012411aecde92d2c03b"
SRC="$ROOT/build/mm-src"
OUT="$ROOT/build/native"

command -v cmake >/dev/null || { echo "cmake is required (brew install cmake)"; exit 1; }
command -v git >/dev/null || { echo "git is required"; exit 1; }

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin "$MM_URL"
fi
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)" != "$MM_COMMIT" ]; then
  echo "==> fetching minimaxmusic.cpp $MM_COMMIT"
  git -C "$SRC" fetch --depth 1 origin "$MM_COMMIT"
  git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
git -C "$SRC" submodule update --init --recursive --depth 1

echo "==> building mm-synth (static, Metal)"
cmake -S "$SRC" -B "$SRC/build-static" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF >/dev/null
cmake --build "$SRC/build-static" --target mm-synth -j "$(sysctl -n hw.ncpu)"

mkdir -p "$OUT"
cp "$SRC/build-static/mm-synth" "$OUT/mm-synth"

if otool -L "$OUT/mm-synth" | tail -n +2 | grep -v -E "^\s+(/usr/lib/|/System/Library/)" | grep -q .; then
  echo "mm-synth links a non-system library and cannot be bundled as one file:"
  otool -L "$OUT/mm-synth"
  exit 1
fi
echo "==> $OUT/mm-synth ($(du -h "$OUT/mm-synth" | cut -f1))"

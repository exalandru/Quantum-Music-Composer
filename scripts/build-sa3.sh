#!/usr/bin/env bash
# Build `sa3-generate`, the native Stable Audio 3 runtime, as ONE static executable: build/native/sa3-generate.
#
# Stable Audio 3 Medium cannot run in Stability's PyTorch library on a Mac (it needs CUDA and Flash Attention 2).
# sa3.cpp is a ggml port with a Metal backend. Statically linked, it depends on system frameworks only, so the
# menubar app carries it as a single file (scripts/bundle-menubar.sh) and nothing is compiled on the user's machine.
#
# Pinned to a commit, like every other dependency here: a resolution must never move the model code under saved
# seeds. The same commit and weights give byte-identical audio (the build is deterministic on Metal).
#
# Needs: git, cmake, and Xcode's command line tools. Idempotent: a second run only rebuilds what changed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SA3_URL="https://github.com/betweentwomidnights/sa3.cpp.git"
SA3_COMMIT="3602b87393f439773ea022138530a53a164b333e"
SRC="$ROOT/build/sa3-src"
OUT="$ROOT/build/native"

command -v cmake >/dev/null || { echo "cmake is required (brew install cmake)"; exit 1; }
command -v git >/dev/null || { echo "git is required"; exit 1; }

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin "$SA3_URL"
fi
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)" != "$SA3_COMMIT" ]; then
  echo "==> fetching sa3.cpp $SA3_COMMIT"
  git -C "$SRC" fetch --depth 1 origin "$SA3_COMMIT"
  git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
# ggml is a submodule, pinned by sa3.cpp's own commit.
git -C "$SRC" submodule update --init --recursive --depth 1

echo "==> building sa3-generate (static, Metal)"
cmake -S "$SRC" -B "$SRC/build-static" -DCMAKE_BUILD_TYPE=Release -DSA3_METAL=ON -DBUILD_SHARED_LIBS=OFF \
  -DSA3_BUILD_SAT=OFF >/dev/null
cmake --build "$SRC/build-static" --target sa3-generate -j "$(sysctl -n hw.ncpu)"

mkdir -p "$OUT"
cp "$SRC/build-static/bin/sa3-generate" "$OUT/sa3-generate"

# Nothing but system libraries: this is what makes it bundleable as one file.
if otool -L "$OUT/sa3-generate" | tail -n +2 | grep -v -E "^\s+(/usr/lib/|/System/Library/)" | grep -q .; then
  echo "sa3-generate links a non-system library and cannot be bundled as one file:"
  otool -L "$OUT/sa3-generate"
  exit 1
fi
echo "==> $OUT/sa3-generate ($(du -h "$OUT/sa3-generate" | cut -f1))"

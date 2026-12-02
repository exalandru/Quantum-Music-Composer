#!/bin/bash
#
# README screenshots (assets/screenshots/*.png) from a COPY of the real library, never the live one.
# The copy lives under $TMPDIR (cloned on APFS), its settings point at a models folder inside the copy, and the projects named in
# QMC_README_HIDE (comma-separated, default "Tests") are deleted from the copy. QMCVerify then opens QMC_README_PROJECT
# (default "Synthwave") with the stub engine running a request and writes main, models, generation-settings and install.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIB="${QMC_README_LIBRARY:-$HOME/Library/Application Support/com.exalandru.qmc}"
COPY="${TMPDIR:-/tmp}/qmc-readme-library"
OUT="$ROOT/build/readme-shots"
HIDE="${QMC_README_HIDE:-Tests}"

[ -f "$LIB/library.sqlite" ] || { echo "no library at $LIB"; exit 1; }
rm -rf "$COPY" "$OUT"
mkdir -p "$COPY" "$OUT"
sqlite3 "$LIB/library.sqlite" ".backup '$COPY/library.sqlite'"
for d in audio peaks; do [ -d "$LIB/$d" ] && cp -cR "$LIB/$d" "$COPY/$d" 2>/dev/null || cp -R "$LIB/$d" "$COPY/$d"; done
[ -f "$LIB/ui.json" ] && cp "$LIB/ui.json" "$COPY/ui.json"
# Keep the preferences, drop the folders that point outside the copy.
python3 - "$LIB/settings.json" "$COPY/settings.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for k in ("modelsFolder", "localHFCache"):
    s.pop(k, None)
s["rewriterInstalled"] = True
json.dump(s, open(sys.argv[2], "w"), indent=2)
PY
IFS=',' read -ra titles <<< "$HIDE"
for t in "${titles[@]}"; do
    [ -n "$t" ] && sqlite3 "$COPY/library.sqlite" "PRAGMA foreign_keys=ON; DELETE FROM projects WHERE title = '${t//\'/\'\'}';"
done

swift build --package-path "$ROOT/src/app" --product QMCVerify
swift build --package-path "$ROOT/src/app" --product StubQMCEngine
BIN="$(swift build --package-path "$ROOT/src/app" --show-bin-path)"
QMC_DATA_ROOT="$COPY" "$BIN/QMCVerify" readme-shots "$OUT"

mkdir -p "$ROOT/assets/screenshots"
for n in main models generation-settings install; do cp "$OUT/$n.png" "$ROOT/assets/screenshots/$n.png"; done
rm -rf "$COPY"
echo "==> assets/screenshots: main, models, generation-settings, install"

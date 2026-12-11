#!/bin/bash
#
# Assemble `dist/Quantum Music Composer.app` around the SwiftPM `QMC` executable (the native SwiftUI app).
# Bundle id com.exalandru.qmc, the existing icon from assets/, `qmc-engine` + its MLX metallib, its SwiftPM resource bundle (genres_vocab.txt) and
# `mm-synth` (the MiniMax Music 3 runtime, interim, built by scripts/build-mm.sh) in Contents/Helpers/, ad-hoc signed. The test stub
# are never copied into the bundle.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$ROOT/src/app"
APP="$ROOT/dist/Quantum Music Composer.app"
VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
[ -n "$VERSION" ] || { echo "VERSION is empty"; exit 1; }
# CFBundleVersion: one integer, the repo's commit count (monotonic on this branch). Override with BUILD=<n>.
BUILD="${BUILD:-$(git -C "$ROOT" rev-list --count HEAD)}"
PRERELEASE="${PRERELEASE-rc.1}"   # QuantumPrerelease: test-version marker (`rc.1`), read by the in-app update check; empty for a final: PRERELEASE= scripts/build-app.sh
[ -n "$BUILD" ] || { echo "BUILD is empty (git rev-list --count HEAD failed)"; exit 1; }
ENGINE_PKG="$ROOT/src/engine"

echo "==> building QMC (release)"
swift build --package-path "$PKG" -c release --product QMC
BIN="$(swift build --package-path "$PKG" -c release --show-bin-path)/QMC"
[ -x "$BIN" ] || { echo "the QMC binary is missing at $BIN"; exit 1; }

echo "==> building qmc-engine (release)"
swift build --package-path "$ENGINE_PKG" -c release --product qmc-engine
ENGINE_BIN_DIR="$(swift build --package-path "$ENGINE_PKG" -c release --show-bin-path)"
ENGINE="$ENGINE_BIN_DIR/qmc-engine"
METALLIB_BUNDLE="$ENGINE_BIN_DIR/mlx-swift_Cmlx.bundle"
METALLIB="$METALLIB_BUNDLE/Contents/Resources/default.metallib"
[ -x "$ENGINE" ] || { echo "the qmc-engine binary is missing at $ENGINE"; exit 1; }
[ -f "$METALLIB" ] || { echo "the MLX metallib is missing at $METALLIB"; exit 1; }
# The engine's own SwiftPM resource bundle (`Bundle.module`: the planner's genres_vocab.txt). The generated accessor looks for it NEXT TO the
# executable (Bundle.main.bundleURL of a command-line tool) and `fatalError`s when it is not there, so it must sit beside `qmc-engine` in Helpers/.
ENGINE_RES_NAME="QMCEngine_QMCEngine.bundle"
ENGINE_RES_BUNDLE="$ENGINE_BIN_DIR/$ENGINE_RES_NAME"
ENGINE_RES_FILE="Contents/Resources/genres_vocab.txt"
[ -f "$ENGINE_RES_BUNDLE/$ENGINE_RES_FILE" ] || { echo "the engine resource bundle is missing or lacks genres_vocab.txt at $ENGINE_RES_BUNDLE/$ENGINE_RES_FILE"; exit 1; }

echo "==> building mm-synth (MiniMax Music 3 runtime)"
"$ROOT/scripts/build-mm.sh"
MM="$ROOT/build/native/mm-synth"
[ -x "$MM" ] || { echo "the mm-synth binary is missing at $MM"; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP/Contents/Helpers"
cp "$BIN" "$APP/Contents/MacOS/QMC"
# The engine and its MLX metallib (as `mlx.metallib`, the app points QMC_MLX_METALLIB at it; the SwiftPM bundle is kept next to it
# so MLX's own lookup works too).
cp "$ENGINE" "$APP/Contents/Helpers/qmc-engine"
cp "$METALLIB" "$APP/Contents/Helpers/mlx.metallib"
# The MiniMax runtime: one static executable (system frameworks only), run by the engine as a child (QMC_MM_SYNTH).
cp "$MM" "$APP/Contents/Helpers/mm-synth"
cp -R "$METALLIB_BUNDLE" "$APP/Contents/Helpers/mlx-swift_Cmlx.bundle"
cp -R "$ENGINE_RES_BUNDLE" "$APP/Contents/Helpers/$ENGINE_RES_NAME"
# fail the build when the shipped engine could not find its resource (the same file the accessor opens, next to the executable)
[ -f "$APP/Contents/Helpers/$ENGINE_RES_NAME/$ENGINE_RES_FILE" ] || { echo "the app's Helpers/ lacks $ENGINE_RES_NAME/$ENGINE_RES_FILE (next to qmc-engine)"; exit 1; }
cp "$ROOT/assets/icons/icon.icns" "$APP/Contents/Resources/icon.icns"
cp "$ROOT/THIRD-PARTY-NOTICES.md" "$APP/Contents/Resources/THIRD-PARTY-NOTICES.md"
# The model requirements the Models sheet shows (store spec §3.3), and the QuantumKit packages' resources (QuantumModels: the suite icons;
# QuantumUI) that are read through their SwiftPM resource bundles. No model weights are bundled: the app installs them from the shared store.
REQ="$PKG/Sources/QMCCore/Resources/quantum-requirements.json"
[ -f "$REQ" ] || { echo "quantum-requirements.json is missing at $REQ"; exit 1; }
cp "$REQ" "$APP/Contents/Resources/quantum-requirements.json"
KIT_BUNDLES=("$(dirname "$BIN")"/QuantumKit_*.bundle)
[ -e "${KIT_BUNDLES[0]}" ] || { echo "the QuantumKit resource bundles are missing next to $BIN"; exit 1; }
cp -R "${KIT_BUNDLES[@]}" "$APP/Contents/Resources/"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>com.exalandru.qmc</string>
  <key>CFBundleName</key><string>Quantum Music Composer</string>
  <key>CFBundleDisplayName</key><string>Quantum Music Composer</string>
  <key>CFBundleExecutable</key><string>QMC</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$BUILD</string>
  <key>QuantumPrerelease</key><string>$PRERELEASE</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.music</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST

# Helpers first (inside-out), then the app.
for h in "$APP/Contents/Helpers/mlx-swift_Cmlx.bundle" "$APP/Contents/Helpers/$ENGINE_RES_NAME" "$APP/Contents/Helpers/qmc-engine" "$APP/Contents/Helpers/mm-synth"; do
  codesign --force --sign - "$h"
done
codesign --force --sign - "$APP/Contents/Helpers/mlx.metallib" 2>/dev/null || true
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"
# the signed, assembled engine loads its bundled resource (no weights, no GPU): a missing bundle would be a fatalError here, at build time
SELF_CHECK="$("$APP/Contents/Helpers/qmc-engine" --self-check)" || { echo "qmc-engine --self-check failed: $SELF_CHECK"; exit 1; }
echo "==> engine self-check: $SELF_CHECK"
echo "==> $APP"

#!/bin/bash
#
# Assemble `dist/Quantum Music Composer.app` around the SwiftPM `QMC` executable (the native SwiftUI app).
# Bundle id com.exalandru.qmc, the existing icon from assets/, `qmc-engine` + its MLX metallib and `mm-synth` (the MiniMax Music 3 runtime, interim,
# built by scripts/build-mm.sh) in Contents/Helpers/, ad-hoc signed. The dev-only QMCVerify and the test stub
# are never copied into the bundle.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$ROOT/src/app"
APP="$ROOT/dist/Quantum Music Composer.app"
VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
[ -n "$VERSION" ] || { echo "VERSION is empty"; exit 1; }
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
cp "$ROOT/assets/icons/icon.icns" "$APP/Contents/Resources/icon.icns"
cp "$ROOT/THIRD-PARTY-NOTICES.md" "$APP/Contents/Resources/THIRD-PARTY-NOTICES.md"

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
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.music</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST

# Helpers first (inside-out), then the app.
for h in "$APP/Contents/Helpers/mlx-swift_Cmlx.bundle" "$APP/Contents/Helpers/qmc-engine" "$APP/Contents/Helpers/mm-synth"; do
  codesign --force --sign - "$h"
done
codesign --force --sign - "$APP/Contents/Helpers/mlx.metallib" 2>/dev/null || true
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"
echo "==> $APP"

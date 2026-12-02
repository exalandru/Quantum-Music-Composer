ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DIST := $(ROOT)/dist
APP := $(DIST)/Quantum Music Composer.app
INSTALL := /Applications/Quantum Music Composer.app

.PHONY: help app dmg install run test test-app test-engine mm readme-shots dmg-background dmg-preview app-icon clean

help:
	@printf '%s\n' \
		'make app            Build dist/Quantum Music Composer.app (app, engine, MiniMax runtime; ad-hoc signed)' \
		'make dmg            Package the app into dist/Quantum-Music-Composer-<version>.dmg' \
		'make install        Copy the app to /Applications (refuses while it is running)' \
		'make run            Build and open the app' \
		'make test           Run the app and engine test suites (the engine suite takes a long time)' \
		'make test-app       Run the app test suite only (stub engine, a few minutes)' \
		'make test-engine    Run the engine test suite only (parity against goldens, see tools/goldens)' \
		'make mm             Build the MiniMax Music 3 runtime alone (needs git and cmake)' \
		'make readme-shots   Refresh assets/screenshots from a copy of the library' \
		'make dmg-background Re-render the disk image background (rare)' \
		'make app-icon       Repack icon.icns from assets/icons/png (rare)' \
		'make clean          Remove dist/ and the SwiftPM build directories'

app:
	"$(ROOT)/scripts/build-app.sh"

dmg: app
	"$(ROOT)/scripts/make-dmg.sh"

install: app
	@if pgrep -x QMC >/dev/null; then echo "Quantum Music Composer is running: quit it first."; exit 1; fi
	rm -rf "$(INSTALL)"
	cp -R "$(APP)" "$(INSTALL)"
	@echo "==> $(INSTALL)"

run: app
	open "$(APP)"

test: test-app test-engine

# The SwiftUI app (QMCCore + QMCUI) with the stub engine. The guard kills the whole process tree on a time or memory limit;
# never run it under `timeout` or `&`. Wait for any `swiftpm-testing-helper` of src/engine first.
test-app:
	cd "$(ROOT)/src/app" && TEST_TIMEOUT_S=$${TEST_TIMEOUT_S:-900} TEST_MEM_LIMIT_GB=$${TEST_MEM_LIMIT_GB:-8} "$(ROOT)/scripts/swift-test-guarded.sh"

# The MLX Swift engine (parity against goldens in $QUANTUM_DEV_DATA/QMC/goldens, see tools/goldens). Winograd off: the goldens
# were captured without it. Never run `swift test` under `timeout` or `&`: the guard kills the whole process tree.
test-engine:
	cd "$(ROOT)/src/engine" && swift build --product qmc-engine && MLX_CONV_WINOGRAD=0 TEST_TIMEOUT_S=$${TEST_TIMEOUT_S:-3000} TEST_MEM_LIMIT_GB=$${TEST_MEM_LIMIT_GB:-60} "$(ROOT)/scripts/swift-test-guarded.sh"

# MiniMax Music 3: ggml with Metal, one static executable (build/native/mm-synth). `make app` builds it too.
mm:
	"$(ROOT)/scripts/build-mm.sh"

readme-shots:
	"$(ROOT)/scripts/readme-shots.sh"

# The disk image's background. NOT part of `dmg`: the rendered PNGs are committed, so packaging needs no Python
# and produces the same bytes everywhere. Run it only after editing the artwork, and commit the result.
dmg-background:
	uv run --no-project --with numpy --with pillow python "$(ROOT)/scripts/dmg-background.py"

# Composite the real icons onto the background at their final coordinates, to /tmp.
dmg-preview:
	uv run --no-project --with pillow python "$(ROOT)/scripts/dmg-preview.py"

# Pack assets/icons/png/*.png into assets/icons/icon.icns. NOT part of any build: the .icns is committed.
app-icon:
	node "$(ROOT)/scripts/pack-app-icon.mjs"

clean:
	rm -rf "$(DIST)" "$(ROOT)/src/app/.build" "$(ROOT)/src/engine/.build"

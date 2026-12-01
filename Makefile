ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SERVER_DIR := $(ROOT)/src/server
DASHBOARD_DIR := $(ROOT)/src/dashboard
MENUBAR_DIR := $(ROOT)/src/menubar
DIST_DIR := $(ROOT)/dist
# The native Stable Audio runtime: built by `make sa3`, carried by the app, and handed to a dev server here.
SA3 := $(ROOT)/build/native/sa3-generate
MM := $(ROOT)/build/native/mm-synth

export UV_PROJECT_ENVIRONMENT := $(ROOT)/.venv

.PHONY: help install install-server install-dashboard dev-server dev-dashboard \
	test test-server test-dashboard test-app test-engine test-native-app build-native-app lint build build-server build-dashboard build-app build-dmg dmg-background dmg-preview sa3 mm app-icon clean

help:
	@printf '%s\n' \
		'make install          Install server and dashboard dependencies (ACE-Step included)' \
		'make dev-server       Run the composer at http://127.0.0.1:8870' \
		'make dev-dashboard    Run the dashboard against a running server' \
		'make test             Run the test suites' \
		'make lint             Run ruff and the TypeScript check' \
		'make build            Build the wheel, QMC.app and the DMG' \
		'make build-dashboard  Build the web dashboard into the Python package' \
		'make build-server     Build the wheel, dashboard included' \
		'make build-app        Build QMC.app: wheel, uv and the Stable Audio runtime included' \
		'make build-dmg        Package QMC.app into dist/app/QMC-<version>.dmg' \
		'make dmg-background   Re-render the disk image background (rarely needed)' \
		'make mm               Build the native MiniMax Music 3 runtime (needs cmake)' \
		'make sa3              Build the native Stable Audio runtime (needs cmake)' \
		'make app-icon         Repack icon.icns from assets/icons/png (rare)' \
		'make clean            Remove dist/ and build artifacts'

install: install-server install-dashboard

install-server:
	uv sync --project "$(SERVER_DIR)"

install-dashboard:
	npm --prefix "$(DASHBOARD_DIR)" install

dev-server:
	QMC_SA3="$(SA3)" QMC_MM="$(MM)" uv run --project "$(SERVER_DIR)" qmc serve

# Vite serves the page and proxies the API to a server you start separately (`make dev-server` in another terminal).
# Same-origin in development as in production, which is what the control plane requires.
dev-dashboard:
	npm --prefix "$(DASHBOARD_DIR)" run dev

test: test-server test-dashboard test-app

test-server:
	uv run --project "$(SERVER_DIR)" python -m pytest "$(SERVER_DIR)/tests"

test-dashboard:
	npm --prefix "$(DASHBOARD_DIR)" test

test-app:
	swift test --package-path "$(MENUBAR_DIR)"

# MLX Swift engine (parity against goldens in $QUANTUM_DEV_DATA/QMC/goldens, see tools/goldens). Winograd off: the goldens
# were captured without it. Never run `swift test` under `timeout` or `&`: the guard kills the whole process tree.
test-engine:
	cd "$(ROOT)/src/engine" && swift build --product qmc-engine && MLX_CONV_WINOGRAD=0 TEST_TIMEOUT_S=$${TEST_TIMEOUT_S:-3000} TEST_MEM_LIMIT_GB=$${TEST_MEM_LIMIT_GB:-60} "$(ROOT)/scripts/swift-test-guarded.sh"

# The native SwiftUI app (QMCCore + QMCUI) with the stub engine. The guard kills the whole process tree on a time or
# memory limit; never run it under `timeout` or `&`. Wait for any `swiftpm-testing-helper` of src/engine first.
test-native-app:
	cd "$(ROOT)/src/app" && TEST_TIMEOUT_S=$${TEST_TIMEOUT_S:-900} TEST_MEM_LIMIT_GB=$${TEST_MEM_LIMIT_GB:-8} "$(ROOT)/scripts/swift-test-guarded.sh"

# dist/native/Quantum Music Composer.app (com.exalandru.qmc, ad-hoc signed). The old `build-app` is unchanged.
build-native-app:
	"$(ROOT)/scripts/build-native-app.sh"

lint:
	uv run --project "$(SERVER_DIR)" ruff check "$(SERVER_DIR)" "$(ROOT)/scripts"
	npm --prefix "$(DASHBOARD_DIR)" run typecheck

# The built dashboard is package data (`qmc/_dashboard`), served at /dashboard.
build-dashboard:
	npm --prefix "$(DASHBOARD_DIR)" run build

build: build-server build-app build-dmg

# The wheel carries `qmc/_dashboard`, so building the front end is not an optional preceding step: it is part of
# producing a correct wheel. The guard turns "shipped a server with no interface" from something discovered after
# installing into something that fails here.
build-server: build-dashboard
	@test -f "$(SERVER_DIR)/qmc/_dashboard/index.html" \
		|| { echo "qmc/_dashboard/index.html is missing: the wheel would ship without a dashboard."; exit 1; }
	mkdir -p "$(DIST_DIR)/server"
	uv build "$(SERVER_DIR)" --out-dir "$(DIST_DIR)/server"

# Stable Audio 3 Medium has no Python path on a Mac: sa3.cpp is compiled once into one static executable.
sa3:
	"$(ROOT)/scripts/build-sa3.sh"

# MiniMax Music 3 likewise: ggml with Metal, one static executable.
mm:
	"$(ROOT)/scripts/build-mm.sh"

# The app bundles the wheel and the native runtimes, so none can be missing when it is built.
build-app: build-server sa3 mm
	"$(ROOT)/scripts/bundle-menubar.sh"

build-dmg: build-app
	"$(ROOT)/scripts/make-dmg.sh"

# The disk image's background. NOT part of `build-dmg`: the rendered PNGs are committed, so packaging needs no Python
# and produces the same bytes everywhere. Run it only after editing the artwork, and commit the result.
dmg-background:
	uv run --project "$(SERVER_DIR)" python "$(ROOT)/scripts/dmg-background.py"

# Composite the real icons onto the background at their final coordinates, to /tmp.
dmg-preview:
	uv run --project "$(SERVER_DIR)" python "$(ROOT)/scripts/dmg-preview.py"

# Pack assets/icons/png/*.png into assets/icons/icon.icns. NOT part of any build: the .icns is committed.
app-icon:
	node "$(MENUBAR_DIR)/pack-app-icon.mjs"

clean:
	rm -rf "$(DIST_DIR)" "$(MENUBAR_DIR)/.build"

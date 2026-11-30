# Quantum Music Composer

Local music generation on Apple Silicon, in the spirit of Quantum Diffusion Server: a prompt-and-browse **composer** page, a **dashboard**, and a **menubar app**, all over models that run on your Mac. No account, nothing leaves the machine.

Engines: **ACE-Step 1.5** (the XL 4B diffusion models, turbo, SFT and Base, about 20 GB each, with the 4B planner; MLX. The 2B models and the smaller planners are not offered) and **HeartMuLa 3B** (PyTorch MPS; conditioned on comma-separated tags and lyrics, with no tempo, key or language control; it runs in a virtual environment of its own, one worker process per song, because heartlib's pins conflict with ACE-Step's). **Stable Audio 3** (instrumental, described in prose, up to 6 minutes: **Medium** runs natively through `sa3.cpp` with Metal, built by `make sa3` into one static executable that the app carries, with GGUF weights that need no account; **Small-Music** and its base run through PyTorch, and their weights are gated on Hugging Face, so the account must have accepted the licence on the model page). **MiniMax Music 3** (complete songs up to 6 minutes from a structured description and lyrics, 44.1 kHz; runs natively through `minimaxmusic.cpp` with Metal, built by `make mm` into one static executable that the app carries; Q8 GGUF weights, about 13 GB, no account; slow, about six times real time on an M3 Ultra, with the best quality we have measured). Engines that cannot share ACE-Step's dependencies run in their own environment (`engines/isolated.py`). The **prompt enhancer** (the wand beside the description) is a small local model, Qwen3-4B at 4 bits (2.3 GB, downloaded from the Models tab), run in a process of its own for a few seconds per press. It writes each engine's recommended format, fills what the idea leaves open, keeps what was asked, and never states tempo or key (the fields do) nor lyrics, sections or timings; every rule is enforced in code (`qmc/enhance/prompt.py`), not left to the model. Engines are plug-ins: one module in `src/server/qmc/engines/` plus one line in its `__init__.py`. Each declares its own parameters and models, and the pages render them.

## What it is

- **Composer** (`/`): description (1000 characters at most, for every engine), with a wand button that rewrites it, lyrics or instrumental, BPM, key, length, vocal language, seed (empty = random, always recorded), and the engine's own settings. Each track keeps its prompt, lyrics and seed.
- **Dashboard** (`/dashboard`): Dashboard (live progress, memory, Cancel, Free memory), Models (install/remove), Configuration (port, idle release, storage, admin password), Logs.
- **Menubar app** (`QMC.app`): installs the server from the wheel it carries, starts/stops it, opens the composer and dashboard, shows status in the menu.

## Commands

```sh
make install     # uv and npm dependencies; pulls ACE-Step at a pinned commit
make sa3 mm      # the native Stable Audio and MiniMax runtimes (need cmake); `make dev-server` hands them to the server
make dev-server  # http://127.0.0.1:8870
make test        # server, dashboard and menubar suites
make lint
make build       # the wheel and dist/app/QMC.app (builds the native runtimes too)
```

`make help` lists the rest.

## Layout

```text
src/server/      Python package (FastAPI), tests, built dashboard (qmc/_dashboard, gitignored)
src/dashboard/   React sources for /dashboard
src/menubar/     Swift menubar app (SwiftPM)
```

Data (configuration, tracks, weights) lives in `~/Library/Application Support/com.exalandru.qmc` (override with `QMC_HOME`). The server listens on `127.0.0.1:8870` only.

## Network access

Off by default: the server listens on `127.0.0.1`. In the dashboard's Configuration, **Reachable from the local network** makes it listen on `0.0.0.0`, and is offered only once an **admin password** and a **composer password** exist (the server also refuses to start exposed without them, and says so in its log: it stays on loopback instead).

- **Admin password**: the dashboard and its control plane. Asked for whenever one is set; "Always" makes one mandatory even on this machine.
- **Composer password**: the composer page. "Only from the network" leaves it open for whoever sits at the machine; "Always" asks here too. It opens the composer and nothing else.
- **API key**: for other applications, `Authorization: Bearer <key>` on `/api`. It never opens the control plane.
- The menubar app and the CLI use a token file, so a forgotten password does not lock you out.
- The connection is plain HTTP: use it on a network you trust. Host names the server does not know (a DNS alias, a proxy) go in `server.allowed_hosts`.

## Things worth knowing

- ACE-Step's MLX guidance step differs from its PyTorch reference (SFT/Base sound metallic). `engines/acestep_patches.py` fixes it; `tests/test_apg_parity.py` fails the day upstream does.
- Cancelling takes effect at the next diffusion step.
- The app installs from a wheel depending on ACE-Step by git commit: first install needs network and `git`. The installer then downloads only the prompt enhancer (about 2.3 GB, skippable). ACE-Step's core weights (about 10 GB: VAE, text encoder, 4B planner) and each XL diffusion model (about 20 GB) download when first chosen.

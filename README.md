# Quantum Music Composer

![Quantum Music Composer: the composer, a project's takes and the player](assets/screenshots/main.png)

Quantum Music Composer (QMC) is a native macOS app that writes music entirely on your Mac. Describe a song, add lyrics or
keep it instrumental, and get finished tracks back: no account, no subscription, no per-song cost, and no prompt or track
ever leaves the machine.

Once a day QMC asks `api.github.com` whether a newer release exists (one request that carries nothing about you, your prompts
or your tracks; it stays silent when you are offline, and it never installs anything). To turn it off, switch off
**Tell me when a new version is available** in Settings.

It brings four music models under one composer, so you pick the one that suits the song:

- **ACE-Step 1.5 XL** writes songs with vocals from your lyrics, or instrumentals, up to 10 minutes. *Turbo* is the
  fastest; *SFT* takes longer and follows the description more closely. A planner can draft the song's structure (and
  its lyrics, when you leave them empty) before the music is made.
- **MiniMax-Music3** writes complete songs up to 6 minutes from a structured description and lyrics, in 44.1 kHz stereo. It
  is slow: about four to five times real time. It runs on QMC's own MLX engine (8, 6 or 4 bit weights).
- **Stable Audio 3 Medium** makes instrumentals up to 6 minutes 20 seconds (380 s) from a description written like a catalogue entry.
- **HeartMuLa 3B** sings your lyrics over a style you give as comma-separated tags.

## What you can do

- **Compose**: a description of up to 900 (ACE-Step), 1250 (Stable Audio 3), 400 (HeartMuLa) or 4600 (MiniMax Music 3) characters, tempo, key, length, vocal language, lyrics or an Instrumental
  switch, and the number of takes to make. Fields a model cannot use are greyed out and keep their value for the next one.
- **Enhance a description**: the wand rewrites your idea in the format the chosen model understands best, keeps what you
  asked for and fills in what you left open. Undo puts your own words back. **Settings → Use custom rewriter** swaps the
  store's Stylus 4B for another local MLX text-model folder (a folder with a `stylus.json` marker is written to in
  Stylus's prompt format). Enhance does not rewrite a request that asks for nude or sexual depictions of minors: it
  says so in place and leaves your description as it was.
- **Tune each model** in its generation settings (steps, guidance, the planner, the seed, WAV or FLAC). Every value is
  saved with the track.
- **Browse your takes**: each request keeps its prompt, settings, lyrics and takes together, with a waveform, the seed
  and a favourite star. Filter by model, instrumental or vocal, or favourites.
- **Reuse anything**: the prompt, the whole settings, or one take's seed, to make variations of what you liked.
- **Listen** in the player at the bottom: play / pause with Space, previous and next take, loop, seek on the waveform.
- **Take it further**: drag a take straight into Finder, Logic Pro or any DAW, or show it in Finder.
- **Organise** your work in projects, and search across every project's titles and prompts.
- **Queue as much as you like**: requests from any project wait their turn, with live progress, a time estimate, Cancel
  and Pause. The status bar shows what is loaded and how much memory and disk it uses.

| Choosing a model | Generation settings |
|---|---|
| ![The model picker](assets/screenshots/models.png) | ![Generation settings of ACE-Step XL SFT](assets/screenshots/generation-settings.png) |

## Requirements

- A Mac with Apple Silicon (M1 or later) running macOS 14 or newer.
- **Memory**: QMC reads this Mac's memory and marks the precision it recommends in the Models sheet (8 bits when the
  measured peak plus 8 GB kept free fits, else 6, and for MiniMax-Music3 else 4).
  It does not warn or refuse a generation that would not fit, so check the table: it gives the smallest Mac memory each
  model needs (its peak memory while generating, plus 8 GB kept free for the rest of the Mac).
- **Disk**: room for the models you install (what you download is what is stored: nothing is converted on your Mac) and
  for your tracks. The Models sheet shows the exact numbers for the precision you pick.

| Model | Mac memory | Download = on disk (8 bits) |
|---|---|---|
| Stable Audio 3 Medium | 16 GB | 2.9 GB |
| ACE-Step XL Turbo or SFT, the first one | 24 GB | 11.9 GB |
| ACE-Step XL, the second one | 24 GB | +4.7 GB |
| HeartMuLa 3B (with its tokenizer) | 24 GB | 11.2 GB |
| MiniMax-Music3 | 24 GB (measured up to a 2:41 song; longer songs need more) | 12.9 GB (6 bits 10.5 GB, 4 bits 8.8 GB) |
| Enhance (description rewriter, Stylus 4B, 8 bits) | | 7.4 GB |

The two ACE-Step XL models share their planner, text encoder and VAE, stored once. The 6 and 4 bit precisions of the
ACE-Step, Stable Audio and HeartMuLa models are smaller; the Models sheet lists them.

## Install

1. Download `Quantum-Music-Composer-1.1.0.dmg`, open it and drag **Quantum Music Composer** onto **Applications**.
2. The app is not notarized yet. The first time, macOS will refuse to open it: go to **System Settings › Privacy & Security** and click **Open Anyway** (shown after the first launch attempt), or clear the quarantine flag once
   with `xattr -dr com.apple.quarantine "/Applications/Quantum Music Composer.app"`.
3. Launch it.

Everything QMC needs to run the models is inside the app; there is nothing else to install.

## First run: installing a model

![The Models sheet: the four music models with their licences, precisions and sizes](assets/screenshots/models-sheet.png)

QMC ships without model weights. Models live in the **Quantum Suite model store**, shared with the other Quantum apps: a
model another app already installed is not downloaded again. Open **Models** in the toolbar to see what you can install,
how big it is and what it is for. Pick a precision (QMC marks the one it recommends for your Mac's memory), press **Get**,
and keep working: progress stays in the status bar. Press **Remove** to give the space back. Generate on a model that is
not installed opens the same sheet, on that model, and says what is missing.

The files are downloaded ready to run: QMC does not convert anything on your Mac, and it needs no account or token.
**Stable Audio 3** and **MiniMax-Music3** ask you to accept their licence in the sheet before the first download.

## Where your files are

Everything is under `~/Library/Application Support/com.exalandru.qmc/`:

| What | Where |
|---|---|
| Your tracks | `audio/` |
| Projects, prompts and the settings of every track | `library.sqlite` |
| Waveform peaks of your tracks | `peaks/` |
| Preferences | `settings.json` |
| Window layout, filters and the unsent draft | `ui.json` |
| The engine's log | `logs/engine.log` |

**Settings → Show in Finder** opens it. The models are not in that folder: they are in the shared Quantum Suite model
store (the Models sheet shows where, and removes them). To remove QMC completely, delete the app and that folder, and
remove its models from the Models sheet first if no other Quantum app uses them.

## Models and licences

Each model keeps its own licence; QMC shows it in the Models sheet. Check it before commercial use.

| Model | Maker | Licence |
|---|---|---|
| [ACE-Step 1.5 XL](https://github.com/ace-step/ACE-Step-1.5) (Turbo, SFT, planner) | ACE-Step | MIT |
| [MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3), 8, 6 and 4 bit MLX weights from the Quantum Suite model store ([quantum-suite/MiniMax-Music3-Quantum-MLX](https://huggingface.co/quantum-suite/MiniMax-Music3-Quantum-MLX); not an official MiniMax release) | MiniMax | MiniMax-Music3 Community (shows "MiniMax-Music3" in the app; its Acceptable Use Policy applies) |
| [Stable Audio 3 Medium](https://huggingface.co/stabilityai/stable-audio-3-medium) | Stability AI | Stability AI Community, plus the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for its text encoder |
| [HeartMuLa 3B](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year) and HeartCodec; its tokenizer is fetched from [HeartMuLaGen](https://huggingface.co/HeartMuLa/HeartMuLaGen) at install | HeartMuLa | Apache-2.0 |
| Enhance: Stylus 4B (8 bit MLX weights from the Quantum Suite model store; fine-tuned from [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it)) | Exalandru, from Google DeepMind's Gemma 4 | Apache-2.0 ([Gemma 4 licence](https://ai.google.dev/gemma/docs/gemma_4_license)) |

QMC itself is Apache-2.0 (see [LICENSE](LICENSE)). The full notices ship in the app (`Quantum Music Composer.app/Contents/Resources/THIRD-PARTY-NOTICES.md`) and sit at the repository root as [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## Building from source

You need Xcode 16 or later and the suite's shared package, QuantumKit, checked out **next to this folder**: both Swift packages
refer to it as `../QuantumKit` (relative to the repository root), so a clone of QMC alone does not resolve.

```sh
git clone https://github.com/exalandru/Quantum-Kit.git QuantumKit   # a sibling of this repository, not inside it
```

```sh
make app       # dist/Quantum Music Composer.app
make install   # copy it to /Applications
make dmg       # dist/Quantum-Music-Composer-<version>.dmg
make test      # app and engine test suites
make help      # every target
```

The app lives in `src/app` and the engine that runs every model in `src/engine`. The real-weight engine tests read the
models QMC installed into a model store: set `QP_STORE_ROOT` (see `src/engine/PROTOCOL.md`).

Parity tests and golden captures need upstream checkpoints: set `QUANTUM_DEV_DATA` to the folder that holds them; without it those tests skip.

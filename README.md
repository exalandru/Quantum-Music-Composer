# Quantum Music Composer

![Quantum Music Composer: the composer, a project's takes and the player](assets/screenshots/main.png)

Quantum Music Composer (QMC) is a native macOS app that writes music entirely on your Mac. Describe a song, add lyrics or
keep it instrumental, and get finished tracks back: no account, no subscription, no per-song cost, and no prompt or track
ever leaves the machine.

It brings four music models under one composer, so you pick the one that suits the song:

- **ACE-Step 1.5 XL** writes songs with vocals from your lyrics, or instrumentals, up to 10 minutes. *Turbo* is the
  fastest; *SFT* takes longer and follows the description more closely. A planner can draft the song's structure (and
  its lyrics, when you leave them empty) before the music is made.
- **MiniMax Music 3** writes complete songs up to 6 minutes from a structured description and lyrics. It is slow: about
  six times real time.
- **Stable Audio 3 Medium** makes instrumentals up to 6 minutes from a description written like a catalogue entry.
- **HeartMuLa 3B** sings your lyrics over a style you give as comma-separated tags.

## What you can do

- **Compose**: a description of up to 1000 characters, tempo, key, length, vocal language, lyrics or an Instrumental
  switch, and the number of takes to make. Fields a model cannot use are greyed out and keep their value for the next one.
- **Enhance a description**: the wand rewrites your idea in the format the chosen model understands best, keeps what you
  asked for and fills in what you left open. Undo puts your own words back.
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
- **Memory**: QMC measures this Mac, recommends a precision per model and warns before a model would not fit. The table
  gives the smallest Mac memory each model needs (its peak memory while generating, plus 8 GB kept free for the rest of
  the Mac).
- **Disk**: room for the models you install plus their download while they install (the install sheet shows the exact
  numbers), and for your tracks.

| Model | Mac memory | Download | On disk (6 bits / 8 bits) |
|---|---|---|---|
| Stable Audio 3 Medium | 16 GB | 10.4 GB | 2.6 / 2.9 GB |
| ACE-Step XL Turbo or SFT, the first one | 24 GB | 29.9 GB | 9.7 / 11.8 GB |
| ACE-Step XL, the second one | 24 GB | 20.0 GB | +3.7 / +4.7 GB |
| HeartMuLa 3B | 24 GB | 22.4 GB | 10.4 / 11.2 GB |
| MiniMax Music 3 | 24 GB | 12.8 GB | 12.8 GB (8 bits only) |
| Enhance (description rewriter) | | 5.2 GB | 5.2 GB |

The two ACE-Step XL models share their planner, text encoder and VAE, downloaded once.

## Install

1. Download `Quantum-Music-Composer-1.0.0.dmg`, open it and drag **Quantum Music Composer** onto **Applications**.
2. The app is not notarized yet. The first time, right-click it and choose **Open**, or clear the quarantine flag once
   with `xattr -dr com.apple.quarantine "/Applications/Quantum Music Composer.app"`.
3. Launch it.

Everything QMC needs to run the models is inside the app; there is nothing else to install.

## First run: installing a model

![Installing MiniMax Music 3](assets/screenshots/install.png)

QMC ships without model weights. Pick a model in the picker at the top of the composer: until it is installed, the
Generate button reads **Download** and opens the install sheet. The sheet shows what will be downloaded, what stays on
disk, the free space, and the precision QMC recommends for your Mac:

- **8 bits** stays closest to the original model.
- **6 bits** is smaller and lighter, for Macs with less memory.

**Install** downloads the official weights from Hugging Face, converts them on your Mac, checks the result and deletes the
download, so only the converted model stays on disk (MiniMax Music 3's weights are used as published). You can close the sheet and keep working: progress stays in the
status bar. Enhance installs from **Settings**.

**Stable Audio 3** is licence-gated: accept the licence on its
[Hugging Face page](https://huggingface.co/stabilityai/stable-audio-3-medium) with your account, then paste a Hugging Face
access token (read) in the install sheet or in Settings. QMC keeps the token in your Keychain and checks access before
downloading.

## Where your files are

Everything is under `~/Library/Application Support/com.exalandru.qmc/`:

| What | Where |
|---|---|
| Your tracks | `audio/` |
| Projects, prompts and the settings of every track | `library.sqlite` |
| Models | `models/`, or the folder you choose in Settings |
| Preferences | `settings.json` |

**Settings → Show in Finder** opens it. To remove QMC completely, delete the app and that folder.

## Models and licences

Each model keeps its own licence; QMC shows it on the install sheet. Check it before commercial use.

| Model | Maker | Licence |
|---|---|---|
| [ACE-Step 1.5 XL](https://github.com/ace-step/ACE-Step-1.5) (Turbo, SFT, planner) | ACE-Step | MIT |
| [MiniMax Music 3](https://huggingface.co/MiniMaxAI/MiniMax-Music3), Q8 weights from [Serveurperso](https://huggingface.co/Serveurperso/MiniMax-Music3-GGUF) | MiniMax | MiniMax-Music3 Community |
| [Stable Audio 3 Medium](https://huggingface.co/stabilityai/stable-audio-3-medium) | Stability AI | Stability AI Community, plus the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for its text encoder |
| [HeartMuLa 3B](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year) and HeartCodec | HeartMuLa | Apache-2.0 |
| Enhance: [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it), 4 bit weights from [MLX Community](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit) | Google DeepMind | Apache-2.0 ([Gemma 4 licence](https://ai.google.dev/gemma/docs/gemma_4_license)) |

QMC itself is Apache-2.0 (see [LICENSE](LICENSE)). The full notices ship in the app (`Quantum Music Composer.app/Contents/Resources/THIRD-PARTY-NOTICES.md`) and sit at the repository root as [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## Building from source

You need Xcode, plus `git` and `cmake` for the MiniMax Music 3 runtime.

```sh
make app       # dist/Quantum Music Composer.app
make install   # copy it to /Applications
make dmg       # dist/Quantum-Music-Composer-<version>.dmg
make test      # app and engine test suites
make help      # every target
```

The app lives in `src/app` and the engine that runs every model in `src/engine`. `make readme-shots` refreshes the
screenshots above from a copy of your library, never the library itself.

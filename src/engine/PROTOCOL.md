# qmc-engine `--serve` protocol, version 1

The app (`QMCCore.EngineHost`) talks to one persistent `qmc-engine --serve` process over pipes. One JSON
object per line, UTF-8, `\n`-terminated. **stdout carries protocol lines only**; logs go to stderr (the host
redirects them to `<data>/logs/engine.log`). Modelled on Quantum Image Studio's `src/engine/PROTOCOL.md`.
This file is the contract as built (moved from `.hermes/plans/PROTOCOL-draft.md`; the differences are listed at the end).
Built and witnessed: families `acestep` (`turbo`, `sft`), `stableaudio3` (Medium) and `heartmula` (3B happy-new-year + HeartCodec), `convert` for all three; and `minimax3` (MiniMax Music 3, interim: the engine runs the bundled `mm-synth` as a child process, no `convert`; see item 12). Every other family answers `error` `invalid` "… not built yet".

## Lifetime
- Spawned with `posix_spawn` in its own process group (`POSIX_SPAWN_SETPGROUP`); prints `ready` first.
- Exits (0) on `quit`, on stdin EOF, when `getppid() == 1` (polled every 2 s), on `SIGTERM` (the take being written is removed
  first). The host owns the idle policy (sends `unload` after the Settings delay). Never outlives the app.
- `quit` / EOF while a request runs: the request ends `cancelled` (finished takes stay), then the process exits 0.
- Host stop sequence: `quit`, then `SIGTERM` to the group after 3 s, `SIGKILL` after 10 s. A running `mm-synth` child is in its own
  group (item 12); it does not need the host's group kill: the engine kills it on `quit` / EOF / `SIGTERM` / parent gone, and a
  watchdog in the child's group does so if the engine itself is `SIGKILL`ed.
- A request is accepted again **before** its terminal event is written: a host that sends the next request on seeing `done` /
  `cancelled` / `error` never gets `busy`.

## Requests (stdin)

| `cmd` | Meaning |
|---|---|
| `generate` | One request, one or more takes (seeds). One GPU job at a time: `error` `busy` (with the new request's `id`) otherwise. |
| `convert` | Official snapshot → MLX affine prequantized directory (8 / 6 / 4 bits, group 64), atomic `<out>.partial/` rename. Unloads residents first. |
| `enhance` | Rewrite the description of a request for a target family with the local rewriter LLM (Gemma 4 E4B instruction tuned, 4 bits, as published, thinking off). One GPU job at a time like `generate` (`busy`). See § enhance. |
| `cancel` `{id}` | Cooperative: between load phases, planner tokens, diffusion steps, VAE chunks, tensors (`convert`). For `minimax3`: `SIGTERM` to the child's process group, `SIGKILL` after 5 s; the terminal event is written when the group is gone. Stale or unknown id ignored. |
| `unload` | Release every resident model (`Memory.clearCache()`), answer `unloaded`. While a request runs: `error` `busy` without `id`, nothing released. |
| `quit` | Exit after the current boundary; a running request ends `cancelled`. |

A line that is not a JSON object with a `cmd` → `error` `invalid` without `id`; an unknown `cmd` → `error` `invalid` with the line's `id` if any.

### `generate`

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id` | string | yes | echoed on every event |
| `family` | `acestep` \| `stableaudio3` \| `heartmula` \| `minimax3` | yes | any other family → `error` `invalid` |
| `variant` | `turbo` \| `sft` (acestep) | acestep | |
| `weights` | object of absolute paths | yes | stableaudio3, converted (product path): `{"converted": <dit dir>, "shared": <shared dir>}` (`convert --family stableaudio3`; family, part and bits are checked); raw (parity tests): `{"snapshot": <stable-audio-3-medium snapshot, with t5gemma-b-b-ul2/>}`. acestep, converted (the product path): `{"converted": <dit dir>, "shared": <shared dir>}`, both written by `convert` (`qmc-model.json` inside; bits, variant and family are checked; every file the manifest lists must exist at its size with an intact header). acestep, raw official snapshots (parity tests): `{"root": <Ace-Step1.5 snapshot>, "dit": <variant snapshot>, "planner": <acestep-5Hz-lm-4B snapshot, only needed when the planner runs>}`. MiniMax interim `{"gguf": <dir>}`. Missing/truncated file → `error` `weights` naming it. The engine never downloads |
| `prompt` | string | yes* | description / tags / style; ≤ 1000 chars (`*` may be empty for acestep when lyrics are given; both empty → `invalid`) |
| `lyrics` | string | no | ≤ 4096; ignored by instrumental-only families. `instrumental` with empty lyrics sends `[Instrumental]` as the lyrics (as QMC 0.3) |
| `instrumental` | bool | no | default false |
| `bpm` | int 30–300 | no | absent = auto (planner). stableaudio3: appended to the prompt as `, <bpm> BPM` (as QMC 0.3) |
| `key` | string (`"D minor"`) | no | absent = auto. stableaudio3: appended to the prompt (as QMC 0.3) |
| `timeSignature` | `2`\|`3`\|`4`\|`6` | no | acestep only (stableaudio3: `invalid` when present) |
| `duration` | float s, 10–600 (acestep), 1–380 (stableaudio3, default 60) | no | absent = the planner decides; without the planner 30 s |
| `language` | ISO code | no | acestep only; absent = auto (stableaudio3: `invalid` when present) |
| `takes` | array of `{"seed": uint64, "out": string}` | yes | 1..8; seeds concrete (the app draws them); `out` absolute, written `<out>.part` → rename (an existing file is replaced). The planner and the encoders run **once** per request |
| `params` | object | no | stableaudio3: `steps` (1–100, default 8) only (Medium takes no guidance and no negative prompt; any other key → `invalid`). acestep: `steps` (1–200), `guidance` / `ditCfg` (1–30, sft only; turbo has no CFG and ignores it), `shift` (0.1–20), `planner` (bool, default true), `plannerTemperature` / `temperature` (0–2, default 0.85), `lmCfg` (1–10, default 2), `topK`, `topP`, `plannerSeed` (default: the first take's seed). Unknown keys → `invalid` |
| `format` | `wav` \| `flac` | no | default `wav`: 24-bit PCM at the family's native rate (acestep 48 kHz, stableaudio3 44.1 kHz, 2 channels). `flac`: 24-bit through AVFoundation. The extension of `out` is the caller's choice |

The planner runs once per request (same lyrics/metadata, different diffusion seeds) — `meta.plannedOnce`.

### `convert`
`{id, family: "acestep", variant: "turbo"|"sft", weights: {"root": <Ace-Step1.5 snapshot>, "dit": <variant snapshot>, "planner": <lm-4B snapshot>}, bits: 8|6|4, out, part: "dit"|"shared"|"all", revision?: {…}}`.
- `dit`: needs `weights.dit`; `out` is the DiT directory (`converted` in a `generate`).
- `shared`: needs `root`, `dit` (its condition side, identical in both variants, and `silence_latent.pt`) and `planner`; `out` is the shared directory (`shared` in a `generate`):
  `text_encoder/`, `condition/`, `vae/`, `planner/` (weights + tokenizer files), `silence_latent.safetensors`.
- `all`: `out/dit` and `out/shared`, each with its own manifest, plus a top-level manifest with `part: "all"`.
- Existing `out` → `error` `invalid`. Every source is validated first (`error` `weights` naming the file); nothing is written then.
- Work happens in `<out>.partial/`, renamed to `<out>` at the end; removed on cancel and on error.
- `qmc-model.json`: `{format, family, variant, part, bits, group: 64, sourceRevision: {repo: revision}, files: [{name, bytes}], tensors: [{name, file, dtype, shape, quantized}], createdBy}`.
- The same conversion is available without the protocol: `qmc-engine convert --variant … --part … --bits … --out … [--root … --dit … --planner …]` (events on stdout).

### `convert`, family `stableaudio3`
`{id, family: "stableaudio3", weights: {"snapshot": <stable-audio-3-medium snapshot>}, bits: 8|6|4, out, part: "dit"|"shared"|"all"}`. `out` rules, `.partial` rename, cancel and refusals are as for acestep.
- `dit`: `model.model.*` (24 blocks, quantized per PORT-NOTES), the conditioner tables (padding embedding, seconds embedder), `model_config.json`. The per-layer local-embedding MLP is folded into one constant (`local_embed_const`) because the text-to-audio inpaint inputs are zero.
- `shared`: `text_encoder/` (T5Gemma encoder bf16 + tokenizer files) and `decoder/` (SAME-L decoder, weight norm folded, bf16 transformer matrices, fp32 elsewhere; the bottleneck `running_std`). Not quantized (measured, PORT-NOTES): the shared part is the same at every `bits`.
- `convert_progress.component`: `dit` \| `text_encoder` \| `decoder`. `qmc-model.json`: `family: "stableaudio3"`, no `variant`, `sourceRevision` `{"stabilityai/stable-audio-3-medium": <commit>}`.
- Without the protocol: `qmc-engine convert --family stableaudio3 --part … --bits … --out … [--snapshot …]`.

### `enhance`
Rewrites **the description only** (QMC 0.3 `qmc/enhance`, the behaviour contract): ACE-Step's caption, Stable Audio's prompt, MiniMax's structured caption, HeartMuLa's tags.
Lyrics are never sent and never touched; the engine learns only whether there are any.

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id` | string | yes | echoed on every event |
| `weights` | `{"rewriter": <dir>}` | yes | absolute path of the published directory (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `*.safetensors`; if `qmc-model.json` is there, every file it lists must have its size). Missing / truncated → `error` `weights` naming the file. The engine never downloads |
| `target` | `acestep` \| `stableaudio3` \| `heartmula` \| `minimax3` | yes | picks the profile (what the model wants its description to look like); any other value → `invalid` "unknown family" |
| `prompt` | string | yes | ≤ 1000 characters, not blank (`invalid` "Write a few words first…") |
| `instrumental` | bool | no | the toggle |
| `hasLyrics` | bool | no | whether there are lyrics (not the lyrics). The piece counts as instrumental when `instrumental`, when the family does not sing (Stable Audio) or when there are no lyrics (0.3 `context_for`) |
| `language` | string | no | informational (as 0.3) |
| `greedy`, `seed` | bool, uint | no | the deterministic test mode: temperature 0 and a seeded sampler. The product samples at 0.3's temperature 0.6 / top-p 0.9 with a fresh seed |

Procedure = 0.3's: a description of 850 characters or more is answered unchanged without reading the weights (`changed: false`, `note`); otherwise up to 3 attempts of
system prompt (per-family profile, tempo / key / voice / negation rules) + the idea, each reply cleaned (`<think>`, fences, labels, quotes), repaired (structured captions),
and checked (`check`: length, chatter, markdown, placeholders, section tags, durations and timestamps, tempo and key where the family has a field, vocals in an instrumental piece,
negation where the family cannot read it, headings and fields of a structured caption, the tag-list shape, and that the user's words were not dropped); a refusal is sent back to the model with the broken
rules named; on the last attempt a reply that is over the limit and nothing else is cut at its last whole line or sentence. 450 new tokens at most per attempt. All of it is Swift (`EnhanceRules.swift`),
tested differentially against 0.3's Python (`Tests/QMCEngineTests/Fixtures`).

Events: `loading` / `loaded` `component: "rewriter"` (when it is not resident), `stage` `rewrite`, `progress` `stage: "rewrite"` (`step` = tokens of this attempt so far, every 8; `steps` 450; `attempt`), and the terminal
`done` with **`prompt`** (the description to use; the request's own when nothing changed), **`changed`**, **`note`** (why it was left as it was, else ""), `attempts`, `seconds`, `peakMemoryGB`, `peakFootprintGB`,
`rewriterResident` (whether the rewriter stayed loaded). Errors: `invalid`, `weights`, `busy` (another request is running), `runtime` with 0.3's words when every attempt was refused
("The enhancer could not write a valid description this time: <the broken rules>."). `cancel` is honoured before every token (`cancelled`); nothing is written anywhere.

## Events (stdout)

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families` (`["acestep", "stableaudio3", "heartmula"]`, plus `"minimax3"` when the `mm-synth` runtime is configured, item 12) | once |
| `loading` / `loaded` | `id`, `component` (`planner` \| `text_encoder` \| `condition` \| `dit` \| `vae`; stableaudio3: `text_encoder` \| `dit` \| `decoder`; later `rewriter`, `runtime`), `seconds` (loaded) | component not resident |
| `stage` | `id`, `stage` (`plan` \| `encode` \| `diffuse` \| `decode`), `take` (0-based; only `diffuse` and `decode`) | phase change |
| `progress` | `id`, `stage`, `step`, `steps`, `take` (diffuse/decode) | `plan`: every 8 planner tokens, `step` = tokens so far in the phase, `steps` = 0 in phase 1 (unknown) and the number of codes (5 × duration) in phase 2. `diffuse`: after each step, 1-based, `steps` total. `decode`: before each VAE chunk, `step` = chunk index (0-based), `steps` = chunk count |
| `planned` | `id`, `meta` (`bpm`, `key`, `timeSignature` (int), `duration`, `language`, `caption`, `lyrics`, `plannedOnce: true`) | after the planner (only when it ran). `lyrics` are the lyrics sent to the DiT (the planner does not rewrite them) |
| `take` | `id`, `take`, `seed`, `out`, `seconds`, `duration` (audio s), `sampleRate` | one take written |
| `done` | `id`, `seconds`, `peakMemoryGB` (MLX), `peakFootprintGB` (kernel lifetime peak of `phys_footprint` of the process) | all takes written |
| `convert_progress` | `id`, `component` (`dit` \| `text_encoder` \| `condition` \| `vae` \| `planner` \| `silence_latent`), `tensor`, `tensors` (counted over the whole request), `bytesWritten` | after each tensor |
| `converted` | `id`, `out`, `bytes`, `seconds`, `peakMemoryGB`, `peakFootprintGB` | `convert` finished, `<out>.partial` renamed |
| `cancelled` | `id`, `completed` (take indices written; `[]` for `convert`) | cancel / quit honoured; finished takes stay, `.part` / `.partial` removed |
| `error` | `id`?, `code` (`busy` \| `invalid` \| `weights` \| `runtime` \| `internal`), `message`, `completed` | failure, same cleanup |
| `unloaded` | — | answer to `unload` |

Exactly one terminal event per accepted request (`done` | `cancelled` | `error`; `converted` | `cancelled` | `error` for `convert`).

## Residency
- One family resident at a time; another family's request releases the previous one first.
- **acestep**: the planner (4B) and the DiT never coexist. Order per request: *(DiT dropped if resident and the planner runs)* → planner
  loads, plans, is released → text encoder and condition modules load, encode, are released → DiT (if not resident) + VAE (if not resident)
  → one DiT solve and one VAE decode per take. DiT + VAE stay resident between requests of the same variant that do not use the planner;
  with the planner on (the default) the DiT is reloaded each request (0.1–2 s from the page cache). Switching `turbo`/`sft` swaps the DiT
  only (the VAE stays); the text encoder, the condition modules and the planner are never resident between requests. `unload` releases all.
- `convert` unloads everything first.
- **The rewriter** (Gemma 4 E4B, 4 bit) has its own slot beside the music family's. Rule (`RewriterResidency`): it stays resident after an `enhance` only where the largest music peak (14.0 GB: HeartMuLa 8 bit 13.86, MiniMax's child
  13.58, ACE-Step SFT 12.99; the app's `ModelFootprints`) **plus the rewriter's own peak (5.6 GB) plus the 8 GB the app keeps free** fits the physical memory: 27.6 GB, so from 32 GB up; below that an `enhance` first unloads the music
  family and unloads the rewriter when it is done, and a `generate` unloads the rewriter first. `convert` and `unload` always release it. Measured (release build, M3 Ultra 96 GB; `build/agents/p11/residency.py`: one fresh engine process per scenario, `phys_footprint` read from the kernel with `proc_pid_rusage` between requests, and the `peakFootprintGB` / `peakMemoryGB` of the terminal `done`): the rewriter alone, one `enhance` of an ACE-Step description (load included), 4.98 GB MLX peak, 5.53 GB `phys_footprint` peak, 4.69 GB resident afterwards (2.59 GB after `unload`, 0.01 GB before the first request); beside a music family it adds 4.3–4.8 GB to the engine's lifetime peak (ACE-Step SFT 20 s: 11.17 → 15.64 GB; HeartMuLa 20 s: 13.34 → 18.18; Stable Audio 20 s: 5.12 → 9.45). The weights alone are 5.2 GB on disk.

- **stableaudio3**: per request: `stage` `encode` → the T5Gemma encoder loads, encodes, is released → DiT + decoder (if not resident) → per take: `diffuse` (one progress event per step), `decode` (one progress event per decoder chunk of 128 latents, `step` = chunk index, `steps` = chunk count), `take`. DiT and decoder stay resident between requests of this family (1.5 GB + 0.85 GB); another family's request, `convert` or `unload` releases them. No planner: no `plan` stage, no `planned` event.

## MiniMax Music 3 (interim, plan D9)
See item 12 of *Changes from the draft*: `family: "minimax3"`, served by the bundled static `mm-synth` as a child process of the engine; replaced by the MLX port without a protocol change.

## Changes from the draft
1. `weights` for acestep: converted = `{converted, shared}` as drafted; the raw form is `{root, dit, planner}` (three snapshots), not one `root`.
2. `convert` takes `weights: {root, dit, planner}` (the draft showed only `root`) and an optional `revision`; `shared` is a directory with sub-parts, `all` = `dit/` + `shared/`.
3. `done` gained `peakFootprintGB`; `converted` carries both peaks; `convert_progress.component` names as above (QIS-like fields).
4. `progress` for `stage: plan` (no `take`, `steps` 0 while unknown) and for `decode` (per VAE chunk) are specified; `planned.meta` also carries `plannedOnce`.
5. `stage` events of `plan` and `encode` have no `take` (the app starts a take on the first event that has one).
6. Durations 10–600 for acestep; `unload` while busy answers `busy` without `id`. (`enhance` was `invalid` "not built" until P9.)
7. The terminal event is written after the engine is free again (see Lifetime). The DiT is dropped before the planner loads, so with the planner on it is reloaded per request.
8. `EngineHost`'s decoder (`EngineEventParser`) parses every event except `convert_progress` / `converted` (returns `nil`, the line is ignored): the app has no convert client yet.
9. P6a: family `stableaudio3` (Medium): `ready.families` gains it; `generate` fields as in the table above (duration 1–380, `params.steps` only, 44.1 kHz output, bpm/key folded into the prompt); `convert` with `weights.snapshot`; `loading`/`loaded`/`convert_progress` `component` gained `decoder`. No event or field was removed or renamed. The app's `EngineEventParser` already accepts every event used (`loading`, `loaded`, `stage`, `progress`, `take`, `done`, `error`, `cancelled`); `convert_progress` / `converted` are still ignored there.
10. P7a: family `heartmula` (HeartMuLa 3B happy-new-year + HeartCodec-oss-20260123). Additions only; nothing was removed or renamed.
    - `ready.families` gains `heartmula`. `error` `invalid` "family heartmula is not built yet" is gone.
    - `generate`, `family: "heartmula"`. `weights`, converted (product): `{"converted": <lm dir>, "shared": <codec dir>}` (`convert --family heartmula`; family and part are checked (see item 11: the codec is not tied to the LM's `bits`); the lm directory also carries `config.json`, `tokenizer.json`, `gen_config.json`); raw (parity tests):
      `{"mula": <HeartMuLa-oss-3B-happy-new-year snapshot>, "codec": <HeartCodec-oss-20260123 snapshot>, "gen": <HeartMuLaGen snapshot>}`.
      `prompt` = the **tags** (≤ 1000 chars; comma- or newline-separated, normalised as QMC 0.3 `normalize_tags`: stripped, empty entries dropped; at least one tag, else `invalid`).
      `lyrics` (≤ 4096): sung text with section markers. `instrumental: true`, or empty / blank lyrics, sends QMC 0.3's `[Intro]\n\n[Interlude]\n\n[Interlude]\n\n[Outro]` as the lyrics
      and appends the tag `instrumental` (QMC 0.3: `instrumental or not lyrics.strip()`). `bpm`, `key`, `timeSignature`, `language` → `invalid` "does not apply to heartmula"
      (the model has no such control). `duration`: seconds, 1–360, default 120 (QMC 0.3 cap 360, default 120; above 360 → `invalid`, where 0.3 silently clamped); it is an upper bound:
      the model ends a song by itself with an end token, so `take.duration` may be shorter. The loop runs `int(duration · 1000) / 80` frames after the first one (as the reference),
      so a request for 5 s yields at most 63 frames = 5.04 s. `takes`, `format` as for the other families (output 48 kHz stereo, 24-bit).
      `params` (unknown key → `invalid`): `temperature` (0.1–2, default 1.0), `topK` (integer 1–200, default 50), `cfgScale` (1–10, default 3.0; QMC 0.3 values; `1` turns the
      unconditional branch off). The seed of a take seeds the sampler (MLX streams, not torch's: a 0.3 seed does not reproduce a 0.3 song) and the codec's per-window noise.
    - `convert`, `family: "heartmula"`: `{id, family, weights: {"mula", "codec", "gen"} (the three snapshots), bits: 8|6|4, out, part: "lm"|"codec"|"all"}`. `lm`: the Linears of the
      28 + 3 layers at `bits`, everything else bf16 (rules in PORT-NOTES); `codec`: the decoder half of HeartCodec, fp32, weight norm folded, the encoder and the EMA state dropped;
      `all`: `out/lm` and `out/codec` plus a top-level manifest with `part: "all"`. `.partial` rename, cancel and refusals as for the other families.
      `convert_progress.component`: `lm` | `codec`. `qmc-model.json`: `family: "heartmula"`, `part` `lm` | `codec`, `sourceRevision` of the three repositories.
      Without the protocol: `qmc-engine convert --family heartmula --part … --bits … --out … [--mula … --codec … --gen …]`.
    - Events. `loading` / `loaded` `component`: `lm` | `codec`. `stage`: `encode` (no `take`), then per take `generate` (the LM) and `decode` (the codec), each with `take`.
      `progress` `stage: "generate"`: one event per frame, before the frame is computed; `step` = frames already generated (1-based, the prompt pass counts as the first),
      `steps` = the cap + 1 (an upper bound: the song may end earlier). `progress` `stage: "decode"`: before each codec window, `step` = window index (0-based), `steps` = window count
      (windows are 29.76 s with a 4.16 s overlap; 1 for a song of up to 372 frames = 29.76 s). `take`: `duration` = seconds actually written. `done` as before. No `planned` event, no planner.
    - Cancel: honoured before every LM frame (≈ 30–80 ms), before every codec Euler step (10 per window) and before every window; the cancelled take writes nothing, finished takes stay.
    - Residency: one family at a time. Per take the LM loads, generates and is **released**, then the codec loads, decodes and is released (`.sequential`); nothing of the family stays
      resident between takes or requests except the tokenizer (`unload` drops it; measured against keeping both, PORT-NOTES "P7a"). Another family's request, `convert` and `unload` release it.
    - The app's `EngineEventParser` (read, not changed) takes `stage` / `component` as free strings and needs no change to parse these events; how the app's progress view labels the new stage names `generate` / `decode` is the app step's.
11. P7c: the heartmula codec manifest. Changed (the only manifest change; nothing shipped with the old one): `qmc-model.json` of the `codec` part has `bits: 0` (it is unquantized) and a new
    optional field `estimatorDType` (`"fp32"` default, `"bf16"` only if the converter's `estimatorBF16` rule was set), the dtype its unquantized weights are stored in. The engine loads the codec at that
    dtype and never derives it from the LM's `bits`; the former rule "`bits` of lm and codec must be equal" is gone, so one codec directory pairs with an LM of any precision (`weights.shared`).
    A codec manifest without `estimatorDType` or with `bits` > 0 (the 0.6.0 format, stamped with the LM's bits) is refused with `error` `weights` "... converted by an older version ... reinstall HeartMuLa".
    `convert --part codec` ignores `bits` for the manifest (it still must be 8, 6 or 4 to be a valid request). No other family's manifest has `estimatorDType`.
12. P8: family `minimax3` (MiniMax Music 3, Q8 GGUF), interim runtime (plan D9). Additions only; nothing was removed or renamed.
    - **The runtime.** The engine stays the app's single process. `minimax3` is served by running `mm-synth` (minimaxmusic.cpp, static, Metal) as a **child of the engine**, one process
      per take; the app never spawns it. The host gives the path in the engine's environment: `QMC_MM_SYNTH=<absolute path>` (the app: `Contents/Helpers/mm-synth`; a checkout:
      `build/native/mm-synth` from `make mm`). `ready.families` lists `minimax3` **only when `QMC_MM_SYNTH` is an executable file**; without it a `minimax3` request answers `error` `runtime`
      "The MiniMax Music 3 runtime (mm-synth) was not found…". The one MiniMax-specific environment variable; `QMC_MLX_METALLIB` does not apply.
    - **No conversion.** The weights are the Q8 GGUF set 0.3 used, as downloaded (`Serveurperso/MiniMax-Music3-GGUF` at `d4f7a6402a4ca10c8b3ca2f648c8a46c103558bc`): `weights: {"gguf": <dir>}` with
      `MiniMax-Music3-language_model-Q8_0.gguf`, `…rvq_depth_decoder-Q8_0.gguf`, `…transformer-Q8_0.gguf`, `…condition_encoder-F32.gguf`, `…vocoder-F32.gguf`. A missing file, or one that does not start
      with `GGUF`, → `error` `weights` naming it. If the directory has a `qmc-model.json` (the app's installer writes one: `family: "minimax3"`, `files: [{name, bytes}]`), every listed file must have
      its size. `convert` for this family: `error` `invalid` (not applicable).
    - `generate` fields. `prompt` = the description (1..1000 chars, required: `invalid` when blank). `lyrics` ≤ 4096; `instrumental`, or blank lyrics, sends QMC 0.3's `[Intro]…[Outro]` structure
      tags as the lyrics and appends `Instrumental, no vocals.` to the caption. `bpm` (30–300) and `key` (`"D minor"`) are put into the caption as QMC 0.3 did (`bpm is 92.`, `key is D, and scale is minor.`),
      on the `Basic Attributes:` line of a structured caption, and not at all when the caption already says `bpm` / `key`. `timeSignature`, `language` → `invalid` "does not apply to minimax3". `duration`
      10–360 s, default 120 (above 360 → `invalid`; 0.3 clamped silently). `takes` 1..8, `format` `wav` | `flac` as the other families (44.1 kHz stereo 24-bit; `mm-synth` writes the 24-bit WAV, which is
      moved to `<out>.part` and renamed; FLAC is encoded from it by the same code as the other families). `params` (unknown key → `invalid`): `steps` (integer 4–60, default 30), `lmCfg` (1–4, 1.5),
      `ditCfg` (1–4, 1.7), `topK` (integer 1–200, 50). The seed of a take is both `seed` and `lm_seed` of `mm-synth`.
    - **Events**, per take (every event carries `take`, plan included; there is no `planned`, and the planner runs once per take): `stage` `plan` (at the start; the model loads first) →
      `progress` `plan` (`step` = the `[AR] Frame i/n` line, the child logs every 100th frame, `steps` = n) → `stage` `diffuse` → `progress` `diffuse` (`step` = windows finished: the child's
      `[DiT] Window i/n` line is printed when window i is done; `steps` = n) → `stage` `decode` → `progress` `decode` (before each decoder window: `step` = index, `steps` = window count) → `take`.
      `loading` / `loaded` are not sent. `done.peakFootprintGB` = the child's lifetime peak `phys_footprint` sampled every 0.25 s while it runs (a lower bound of the true peak); no `peakMemoryGB`.
    - **Process rules.** The child runs in its **own process group** (it leads it; stdin `/dev/null`, stdout+stderr one pipe, no other descriptor inherited, default signal dispositions). Cancel,
      `quit`, stdin EOF = `SIGTERM` to the group, `SIGKILL` after 5 s, and after any exit a final `SIGKILL` to the group (nothing of it outlives the request); the terminal event (`cancelled`)
      is written after that. Engine `SIGTERM` / parent gone → the group is killed (`SIGKILL`) and the scratch directory removed before exit. Engine `SIGKILL`: a small watchdog shell in the child's group
      (started by the `/bin/sh -c … exec mm-synth` wrapper, redirected away from the pipe) polls the engine's pid every 0.5 s and kills the group when it is gone; it ends with the child otherwise.
      A non-zero exit → `error` `runtime` "mm-synth failed (exit N): <last four non-progress lines of its output>"; death by signal → "mm-synth was terminated by signal N: …"; exit 0 without a WAV →
      "MiniMax Music 3 finished without writing audio". The scratch directory (`$TMPDIR/qmc-minimax-<uuid>`: the job file, the WAV, the replay JSON `mm-synth` writes) is removed in every case.
    - **Residency.** Nothing of MiniMax is resident in the engine (the child frees its models at exit). A `minimax3` request first releases whatever family is resident (`unload`), so the child has
      the GPU; the next request of another family loads again.
13. P9: `enhance` (§ enhance above). Additions only; nothing was removed or renamed. `weights` for it is `{"rewriter": <dir>}` (an object like every other family's, the draft showed a bare directory);
    its terminal event is the existing `done` carrying `prompt` / `changed` / `note` / `attempts` / `rewriterResident` (a host tells it from a `generate`'s `done` by the `prompt` field); `loading` / `loaded` gain `component` `rewriter`; `stage` `rewrite` and
    `progress` `stage: "rewrite"` are new names of free strings. `EngineEventParser` maps a `done` with a `prompt` to a new `EngineEvent.enhanced` (terminal); the app's host finishes the request `done`. The app's `qmc-model.json` for the rewriter
    (`family: "rewriter"`, `part: "model"`, `bits: 4`) is written by its installer, read by the app and checked by the engine when present. mlx-swift-lm gains the `MLXHuggingFace` product (the tokenizer loader macro) in the engine package.

## Enhance parity (Gemma 4 E4B)
`EnhanceParityTests` compares the engine (mlx-swift-lm 3.33.0) with mlx-lm 0.32.2 (mlx 0.32.5; `build/agents/p11/parity_py.py`, venv `build/enhance-gemma-venv`) on the revision pinned in `ModelSources.rewriter`, greedy, over the 38 message lists the rules produce for the 32 cases of `build/enhance_eval.py`. Prompt token ids (chat template with `enable_thinking` false, tokenizer): identical in all 38. Free-running generated ids: identical in 14 of 38; every one of the 24 first divergences is a near-tie (full-forward logit gap between the two candidates at most 0.25, two bf16 units at the logits' scale) that the one-token cached decode step of either stack decides differently. Teacher-forced through the engine's model in one forward pass, the reference's own paths give the reference's logit margins at 2677 of 2707 positions exactly, 29 positions one bf16 unit (0.125) away and one two units: the network is the same function. The test asserts what holds (identical prompts, margins within two units at under 3 % of the positions, every divergence a tie) and reports the rest (`QMC_ENHANCE_PARITY_REPORT`).

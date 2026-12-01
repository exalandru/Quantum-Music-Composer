# qmc-engine `--serve` protocol, version 1

The app (`QMCCore.EngineHost`) talks to one persistent `qmc-engine --serve` process over pipes. One JSON
object per line, UTF-8, `\n`-terminated. **stdout carries protocol lines only**; logs go to stderr (the host
redirects them to `<data>/logs/engine.log`). Modelled on Quantum Image Studio's `src/engine/PROTOCOL.md`.
This file is the contract as built (moved from `.hermes/plans/PROTOCOL-draft.md`; the differences are listed at the end).
Built and witnessed: families `acestep` (`turbo`, `sft`) and `stableaudio3` (Medium), `convert` for both. Every other family answers `error` `invalid` "… not built yet".

## Lifetime
- Spawned with `posix_spawn` in its own process group (`POSIX_SPAWN_SETPGROUP`); prints `ready` first.
- Exits (0) on `quit`, on stdin EOF, when `getppid() == 1` (polled every 2 s), on `SIGTERM` (the take being written is removed
  first). The host owns the idle policy (sends `unload` after the Settings delay). Never outlives the app.
- `quit` / EOF while a request runs: the request ends `cancelled` (finished takes stay), then the process exits 0.
- Host stop sequence: `quit`, then `SIGTERM` to the group after 3 s, `SIGKILL` after 10 s. The group kill
  also reaches a running `mm-synth` child (see MiniMax below).
- A request is accepted again **before** its terminal event is written: a host that sends the next request on seeing `done` /
  `cancelled` / `error` never gets `busy`.

## Requests (stdin)

| `cmd` | Meaning |
|---|---|
| `generate` | One request, one or more takes (seeds). One GPU job at a time: `error` `busy` (with the new request's `id`) otherwise. |
| `convert` | Official snapshot → MLX affine prequantized directory (8 / 6 / 4 bits, group 64), atomic `<out>.partial/` rename. Unloads residents first. |
| `enhance` | Rewrite a description for a target model with the local rewriter LLM. **Not built:** `error` `invalid`. |
| `cancel` `{id}` | Cooperative: between load phases, planner tokens, diffusion steps, VAE chunks, tensors (`convert`). For MiniMax: `SIGTERM` to the `mm-synth` child. Stale or unknown id ignored. |
| `unload` | Release every resident model (`Memory.clearCache()`), answer `unloaded`. While a request runs: `error` `busy` without `id`, nothing released. |
| `quit` | Exit after the current boundary; a running request ends `cancelled`. |

A line that is not a JSON object with a `cmd` → `error` `invalid` without `id`; an unknown `cmd` → `error` `invalid` with the line's `id` if any.

### `generate`

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id` | string | yes | echoed on every event |
| `family` | `acestep` \| `stableaudio3` \| `heartmula` \| `minimax3` \| `yue2` | yes | families not built yet → `error` `invalid` |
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
Not built (`error` `invalid`). Planned: `{id, weights: <dir>, target: <family>, prompt, instrumental, hasLyrics, language}` → `done` with `prompt`,
`changed`, `note`. Rules = QMC 0.3 `qmc/enhance/prompt.py` (enforced in Swift, not left to the model).

## Events (stdout)

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families` (`["acestep", "stableaudio3"]`) | once |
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
- The rewriter has its own slot (as QIS: kept on Macs ≥ 48 GB, released before heavy work otherwise) — not built.

- **stableaudio3**: per request: `stage` `encode` → the T5Gemma encoder loads, encodes, is released → DiT + decoder (if not resident) → per take: `diffuse` (one progress event per step), `decode` (one progress event per decoder chunk of 128 latents, `step` = chunk index, `steps` = chunk count), `take`. DiT and decoder stay resident between requests of this family (1.5 GB + 0.85 GB); another family's request, `convert` or `unload` releases them. No planner: no `plan` stage, no `planned` event.

## MiniMax Music 3 (interim, plan D9) — not built
`family: "minimax3"` with `weights.gguf` is served by spawning the bundled static `mm-synth`
(`Contents/Helpers/mm-synth`) per take with a request JSON (caption, lyrics, duration, steps, seed, lm_seed, lm_cfg,
dit_cfg, lm_top_k, output_format `wav24`), mapping its stdout (`[AR] Frame i/n`, `[DiT] Window i/n`, `[VAE] …`) to
`progress` and its exit to `take`/`error` (`runtime`). Replaced by the MLX port without a protocol change.

## Changes from the draft
1. `weights` for acestep: converted = `{converted, shared}` as drafted; the raw form is `{root, dit, planner}` (three snapshots), not one `root`.
2. `convert` takes `weights: {root, dit, planner}` (the draft showed only `root`) and an optional `revision`; `shared` is a directory with sub-parts, `all` = `dit/` + `shared/`.
3. `done` gained `peakFootprintGB`; `converted` carries both peaks; `convert_progress.component` names as above (QIS-like fields).
4. `progress` for `stage: plan` (no `take`, `steps` 0 while unknown) and for `decode` (per VAE chunk) are specified; `planned.meta` also carries `plannedOnce`.
5. `stage` events of `plan` and `encode` have no `take` (the app starts a take on the first event that has one).
6. Durations 10–600 for acestep; `enhance` answers `invalid` (not built); `unload` while busy answers `busy` without `id`.
7. The terminal event is written after the engine is free again (see Lifetime). The DiT is dropped before the planner loads, so with the planner on it is reloaded per request.
8. `EngineHost`'s decoder (`EngineEventParser`) parses every event except `convert_progress` / `converted` (returns `nil`, the line is ignored): the app has no convert client yet.
9. P6a: family `stableaudio3` (Medium): `ready.families` gains it; `generate` fields as in the table above (duration 1–380, `params.steps` only, 44.1 kHz output, bpm/key folded into the prompt); `convert` with `weights.snapshot`; `loading`/`loaded`/`convert_progress` `component` gained `decoder`. No event or field was removed or renamed. The app's `EngineEventParser` already accepts every event used (`loading`, `loaded`, `stage`, `progress`, `take`, `done`, `error`, `cancelled`); `convert_progress` / `converted` are still ignored there.

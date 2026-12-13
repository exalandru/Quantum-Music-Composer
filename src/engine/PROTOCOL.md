# qmc-engine `--serve` protocol, version 1

The app (`QMCCore.EngineHost`) talks to one persistent `qmc-engine --serve` process over pipes. One JSON
object per line, UTF-8, `\n`-terminated. **stdout carries protocol lines only**; logs go to stderr (the host
redirects them to `<data>/logs/engine.log`). Modelled on Quantum Image Studio's `src/engine/PROTOCOL.md`.
This file is the contract as built (moved from `.hermes/plans/PROTOCOL-draft.md`; the differences are listed at the end).
Built and witnessed: families `acestep` (`turbo`, `sft`), `stableaudio3` (Medium) and `heartmula` (3B happy-new-year + HeartCodec), and `minimax3` (MiniMax Music 3, the engine's own MLX pipeline; item 12). Conversion is an offline tool (`qmc-engine convert …`, § Offline conversion), not a `--serve` request. Every other family answers `error` `invalid` "… not built yet".

## Lifetime
- Spawned with `posix_spawn` in its own process group (`POSIX_SPAWN_SETPGROUP`); prints `ready` first.
- Exits (0) on `quit`, on stdin EOF, when `getppid() == 1` (polled every 2 s), on `SIGTERM` (the take being written is removed
  first). The host owns the idle policy (sends `unload` after the Settings delay). Never outlives the app.
- `quit` / EOF while a request runs: the request ends `cancelled` (finished takes stay), then the process exits 0.
- Host stop sequence: `quit`, then `SIGTERM` to the group after 3 s, `SIGKILL` after 10 s.
- A request is accepted again **before** its terminal event is written: a host that sends the next request on seeing `done` /
  `cancelled` / `error` never gets `busy`.

## Requests (stdin)

| `cmd` | Meaning |
|---|---|
| `generate` | One request, one or more takes (seeds). One GPU job at a time: `error` `busy` (with the new request's `id`) otherwise. |
| `enhance` | Rewrite the description of a request for a target family with the local rewriter LLM (Stylus 4B, the store's `stylus-4b`, or a developer's custom folder; thinking off). One GPU job at a time like `generate` (`busy`). See § enhance. |
| `cancel` `{id}` | Cooperative: between load phases, planner tokens, diffusion steps, VAE chunks. For `minimax3`: between AR frames, diffusion steps and decoder windows. Stale or unknown id ignored. |
| `unload` | Release every resident model (`Memory.clearCache()`), answer `unloaded`. While a request runs: `error` `busy` without `id`, nothing released. |
| `quit` | Exit after the current boundary; a running request ends `cancelled`. |

A line that is not a JSON object with a `cmd` → `error` `invalid` without `id`; an unknown `cmd` (`convert` included: it is not a serve request) → `error` `invalid` with the line's `id` (an empty string `""` when the line has none; `Server.swift:115`).

### `generate`

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id` | string | yes | echoed on every event |
| `family` | `acestep` \| `stableaudio3` \| `heartmula` \| `minimax3` | yes | any other family → `error` `invalid` |
| `variant` | `turbo` \| `sft` (acestep) | acestep | |
| `weights` | object | yes | The files of the models the job needs: the store form `{"models": [...]}` (§ `weights`), or one of the raw parity forms (§ `weights`, raw forms). MiniMax: the store form with model `minimax-music3`, or the raw form `{snapshot}` (§ `weights`, MiniMax). A file the job does not name, or that is not on disk → `error` `weights` naming its logical path; a malformed object, or the retired `{converted, shared}` form and the retired MiniMax `{gguf: <dir>}` form → `error` `invalid`. The engine never downloads |
| `prompt` | string | yes* | description / tags / style; ≤ the family's limit (`*` may be empty for acestep when lyrics are given; both empty → `invalid`). Limits, § Description limits |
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

### `weights` (store form)

```json
"weights": { "models": [ { "modelId": "acestep-15-xl-sft", "variant": "q8", "bits": 8, "groupSize": 64,
                           "files": { "dit/config.json": "/abs/blob", "dit/model-00001.safetensors": "/abs/blob", "…": "…" } } ] }
```

- One entry per store model the job needs. `modelId` and `variant` are the store's (`variant` is the precision, e.g. `q8`); `bits` and `groupSize` are the store manifest's `quantization` (`0` / `0` for an unquantized model; a part that is not quantized inside a quantized model, the HeartCodec, keeps its own `qmc-model.json` facts).
- `files` maps every **manifest logical path** the model uses to the **absolute path** of the file that holds it. The path may have **no extension** (the store keeps blobs under their sha256). The engine never lists a directory and never reads a sibling of a blob: it asks the map for a logical path, or lists the map by logical prefix and suffix (`dit/` + `.safetensors`, sorted by logical path). Weights are read by one loader (`mlx_load_safetensors`) whatever the file is called.
- Which models and logical paths each family reads:

| Job | Models | Logical paths read |
|---|---|---|
| `generate` acestep (`variant` `turbo` \| `sft`) | exactly one: `acestep-15-xl-sft` or `acestep-15-xl-turbo` | `dit/config.json`, `dit/model-*.safetensors`, `dit/qmc-model.json`, `condition/model-*.safetensors`, `text_encoder/{model-*.safetensors, tokenizer.json, tokenizer_config.json}`, `vae/{config.json, diffusion_pytorch_model-*.safetensors}`, `silence_latent/silence_latent.safetensors`, `shared/qmc-model.json`; with the planner: `planner/{config.json, model-*.safetensors, tokenizer.json, tokenizer_config.json}` |
| `generate` stableaudio3 | exactly one: `sa3-medium` | `dit/{model_config.json, qmc-model.json, model-*.safetensors}`, `decoder/model-*.safetensors`, `text_encoder/{model-*.safetensors, tokenizer.json, tokenizer_config.json}`, `shared/qmc-model.json` |
| `generate` heartmula | `heartmula-3b` and `heartmula-tokenizer` | `lm/{config.json, qmc-model.json, model-*.safetensors}`, `codec/{config.json, qmc-model.json, model-*.safetensors}` of `heartmula-3b`; `tokenizer/tokenizer.json` of `heartmula-tokenizer` (its `files` is `{"tokenizer/tokenizer.json": …}`) |
| `enhance` | `stylus-4b` or `custom-rewriter` | `model/{config.json, model-*.safetensors, model.safetensors.index.json, stylus.json (Stylus only)}`, `tokenizer/{tokenizer.json, tokenizer_config.json, …}` |

- Facts checked from the map (not file sizes: the store verified the sha256 of every blob): acestep `dit/qmc-model.json` family / part / `variant` equal to the request's, `shared/qmc-model.json` family / part, both `bits` equal to the job's; stableaudio3 family / part / `bits`; heartmula `lm` and `codec` family / part, the LM's `bits`, and for the codec `bits` 0 plus `estimatorDType` (the dtype its weights are stored in). A mismatch → `error` `weights`.
- **Group size.** The job's `groupSize` is used by every quantized Linear of the model. After the weights of a quantized part are loaded the engine checks `bits` and `groupSize` against the `.scales` and packed `.weight` shapes of one quantized Linear (`packed.last × 32 / bits == scales.last × groupSize`); a mismatch → `error` `weights`. For the rewriter the same check reads the safetensors headers.
- Validation: `weights.models` is a non-empty array of objects; `modelId` unique and non-empty; `bits` ∈ {0, 2, 3, 4, 5, 6, 8}; `groupSize` ∈ {32, 64, 128} (or 0 with `bits` 0); `files` non-empty, keys relative logical paths (no leading `/`, no `.` / `..` component), values absolute paths. `models` cannot be combined with other `weights` keys. Anything else → `error` `invalid`. The pre-store `{"converted": …, "shared": …}` form is refused with `error` `invalid`.
- Folder-only third-party APIs. Tokenizers are built from the map (`tokenizer.json` + `tokenizer_config.json`, swift-transformers' data-based initializer; the HeartMuLa one from `tokenizer.json` alone). The only API that needs a folder is mlx-swift-lm's `loadContainer(from:)` for the rewriter: for it the engine builds a *view directory* `<temp>/qmc-engine-<pid>/views/<modelId>/` of symlinks, `model/*` and `tokenizer/*` flattened into one folder (what that loader wants), before the load; it is removed when the rewriter is unloaded and (whatever is left) at engine exit. QMC's own weight loading never goes through a view.

### Tests on store weights
The real-weight serve suites (`ServeProtocolTests`, `SA3ServeTests`, `HeartServeTests`, `EnhanceServeTests`, the shared-part check of `SA3QuantParityTests`) build `weights` from the store: `StoreWeights` (test target) resolves `acestep-15-xl-*`, `sa3-medium`, `heartmula-3b` + `heartmula-tokenizer` and `stylus-4b` at q8 through QuantumStore under the requirement key `com.exalandru.qmc`, from the store at `QP_STORE_ROOT` (the models QMC installed there; the leases are released when the test bundle ends). Without `QP_STORE_ROOT`, or without a model, the test skips and says which. The suites that read raw upstream snapshots, or convert them (`ConvertTests`, `SA3ConvertTests`, `HeartConvertTests`, the 8-vs-6-bit parity tests, the goldens-from-snapshot parity tests), keep their own environment (`QMC_HF_HOME`, `QMC_GOLDENS`, …) and skip when the snapshots are absent.

### `weights`, raw forms (parity tests; the models directly from the official snapshots, as before)
- acestep: `{"root": <Ace-Step1.5 snapshot>, "dit": <variant snapshot>, "planner": <acestep-5Hz-lm-4B snapshot, only needed when the planner runs>}`.
- stableaudio3: `{"snapshot": <stable-audio-3-medium snapshot, with t5gemma-b-b-ul2/>}`.
- heartmula: `{"mula": <HeartMuLa-oss-3B-happy-new-year snapshot>, "codec": <HeartCodec-oss-20260123 snapshot>, "gen": <HeartMuLaGen snapshot>}`.
- minimax3: `{"snapshot": <MiniMaxAI/MiniMax-Music3 snapshot: language_model/, rvq_depth_decoder/, transformer/, condition_encoder/, vocoder/, tokenizer/>}`.
- Their files are validated first (`error` `weights` naming the file; headers complete).

## Offline conversion (CLI only, not a `--serve` request)

`qmc-engine convert …` turns the official snapshots into MLX affine prequantized directories (8 / 6 / 4 bits, group 64). It is the publishing tool QuantumPublish runs; its output is unchanged by the job contract above, and a `convert` request on `--serve` answers `error` `invalid` (unknown cmd). Events (`convert_progress`, `converted`, `error`) go to stdout as JSON lines. Work happens in `<out>.partial/`, renamed to `<out>` at the end; an existing `out` is refused; every source is validated first.

- acestep: `qmc-engine convert --variant turbo|sft --part dit|shared|all --bits 8|6|4 --out DIR [--root Ace-Step1.5-snapshot --dit variant-snapshot --planner lm-4B-snapshot]`. `dit`: `out` is the DiT directory; `shared`: `text_encoder/`, `condition/`, `vae/`, `planner/` (weights + tokenizer files), `silence_latent.safetensors`; `all`: `out/dit` and `out/shared` plus a top-level manifest with `part: "all"`.
- stableaudio3: `qmc-engine convert --family stableaudio3 --part dit|shared|all --bits 8|6|4 --out DIR [--snapshot DIR]`. `dit`: `model.model.*` (24 blocks, quantized per PORT-NOTES), the conditioner tables, `model_config.json` (the per-layer local-embedding MLP is folded into one constant, `local_embed_const`); `shared`: `text_encoder/` (T5Gemma encoder bf16 + tokenizer files) and `decoder/` (SAME-L decoder, weight norm folded; the bottleneck `running_std`), not quantized.
- minimax3: `qmc-engine convert --family minimax3 --part variant|shared|all [--bits 8|6|4] --out DIR [--snapshot DIR]`. `variant`: `lm/` (the 36 layers' Linears at `bits`; embeddings, norms, q/k-norm bf16; `lm_head` sliced to the 16 385 rows the sampler can see, bf16) and `dit/` (the 36 blocks' Linears at `max(bits, 6)`; everything else fp32); `shared`: `depth/` (the 4 layers' Linears at 8 bits, the rest bf16), `cond/` and `vocoder/` (fp32, weight norm kept), `tokenizer/`; `all` = both, in one folder. Each tensor part writes `model-NNNNN.safetensors` (about 1 GB) and `qmc-model.json`; `config.json` of the official folders is copied. Rules and their measurements: PORT-NOTES.md "MiniMax Music 3 quantization".
- heartmula: `qmc-engine convert --family heartmula --part lm|codec|all --bits 8|6|4 --out DIR [--mula DIR --codec DIR --gen DIR]`. `lm`: the Linears of the 28 + 3 layers at `bits`, everything else bf16; `codec`: the decoder half of HeartCodec, fp32, weight norm folded, the encoder and the EMA state dropped.
- `convert_progress.component`: `dit` \| `text_encoder` \| `condition` \| `vae` \| `planner` \| `silence_latent` \| `decoder` \| `lm` \| `codec`.
- `qmc-model.json`: `{format, family, variant, part, bits, group: 64, sourceRevision: {repo: revision}, files: [{name, bytes}], tensors: [{name, file, dtype, shape, quantized}], createdBy}` (heartmula `codec`: `bits` 0 and `estimatorDType`). The engine reads it only for the facts listed under `weights`.

### `enhance`
Rewrites **the description only** (QMC 0.3 `qmc/enhance`, the behaviour contract): ACE-Step's caption, Stable Audio's prompt, MiniMax's structured caption, HeartMuLa's tags.
Lyrics are never sent and never touched; the engine learns only whether there are any.

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id` | string | yes | echoed on every event |
| `weights` | `{"models": [{modelId: "stylus-4b" \| "custom-rewriter", …}]}` | yes | the store form, § `weights` (`model/…` and `tokenizer/…` logical paths); `custom-rewriter` is a developer's local folder (the app's Settings toggle), built the same way. A missing file → `error` `weights` naming its logical path. The engine never downloads |
| `target` | `acestep` \| `stableaudio3` \| `heartmula` \| `minimax3` | yes | picks the profile (what the model wants its description to look like); any other value → `invalid` "unknown family" |
| `prompt` | string | yes | ≤ the target family's limit (§ Description limits), not blank (`invalid` "Write a few words first…") |
| `instrumental` | bool | no | the toggle |
| `hasLyrics` | bool | no | whether there are lyrics (not the lyrics). The piece counts as instrumental when `instrumental`, when the family does not sing (Stable Audio) or when there are no lyrics (0.3 `context_for`) |
| `language` | string | no | informational (as 0.3) |
| `greedy`, `seed` | bool, uint | no | the deterministic test mode: temperature 0 and a seeded sampler. The product samples at 0.3's temperature 0.6 / top-p 0.9 with a fresh seed |

Procedure = 0.3's: a description of 85 % of its family's limit or more (§ Description limits) is answered unchanged without reading the weights (`changed: false`, `note`); otherwise up to 3 attempts of
system prompt (per-family profile, tempo / key / voice / negation rules) + the idea, each reply cleaned (`<think>`, fences, labels, quotes), repaired (structured captions),
and checked (`check`: length, chatter, markdown, placeholders, section tags, durations and timestamps, tempo and key where the family has a field, vocals in an instrumental piece,
negation where the family cannot read it, headings and fields of a structured caption, the tag-list shape, and that the user's words were not dropped); a refusal is sent back to the model with the broken
rules named; on the last attempt a reply that is over the limit and nothing else is cut at its last whole line or sentence. 450 new tokens at most per attempt (Stylus: see below). All of it is Swift (`EnhanceRules.swift`),
tested differentially against 0.3's Python (`Tests/QMCEngineTests/Fixtures`).

Events: `loading` / `loaded` `component: "rewriter"` (when it is not resident), `stage` `rewrite`, `progress` `stage: "rewrite"` (`step` = tokens of this attempt so far, every 8; `steps` = the attempt's budget: 450, or 1,400 / 1,500 for Stylus; `attempt`), and the terminal
`done` with **`prompt`** (the description to use; the request's own when nothing changed), **`changed`**, **`note`** (why it was left as it was, else ""), `attempts`, `seconds`, `peakMemoryGB`, `peakFootprintGB`,
`rewriterResident` (whether the rewriter stayed loaded). **Prompt format.** The format is detected from the rewriter's files, never from the model id: a `model/stylus.json` marker with `promptFormat` 1 (the Stylus weights) selects Stylus; no marker is the generic format above (a custom folder), unchanged; any other `promptFormat` is `error` `weights`. Stylus (QuantumStylus `docs/HF-USAGE.md`): the verbatim system prompt, the user turn `Target: <ace-step-1.5 | stable-audio-3 | heartmula | minimax-music-3>, <sung | instrumental>` + one blank line + the idea, thinking off, greedy (temperature 0) on every attempt, 1,400 new tokens (1,500 for `minimax3`). A retry in either format appends the failed reply and the broken rules (the same wording). `check` and the cut are the same; `repair` is the generic format's (a Stylus caption is kept as written).
For `minimax3` the Stylus caption must have the official MiniMax Music 3 shape (`StylusPrompts.miniMaxShape`): exactly sixteen non-empty lines, in this order, each starting with its label (`Global Metadata`, `Basic Attributes:`, … `Embellishments, Textures & Spatial FX:`), every labelled field non-empty; an instrumental piece says None on the `Vocal…` and `Harmony/…` lines, and its other lines name no voice. The generic format keeps its own short shape.

**Description limits.** One table per engine (`PromptLimits.swift`, pinned by `PromptLimitsTests`; the app pins the same four numbers): acestep 900, stableaudio3 1250, heartmula 400, minimax3 4600 characters (Python `len`). Every prompt the engine takes (`generate`, `enhance`) is refused over its family's limit with `invalid` naming it. The Enhance "already as full" threshold is 85 % of the family's limit (765, 1062, 340, 3910).

Errors: `invalid`, `weights`, `busy` (another request is running), `runtime` with 0.3's words when every attempt was refused
("The enhancer could not write a valid description this time: <the broken rules>."). `cancel` is honoured before every token (`cancelled`); nothing is written anywhere.

## Events (stdout)

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families` (`["acestep", "stableaudio3", "heartmula", "minimax3"]`) | once |
| `loading` / `loaded` | `id`, `component` (`planner` \| `text_encoder` \| `condition` \| `dit` \| `vae`; stableaudio3: `text_encoder` \| `dit` \| `decoder`; heartmula: `lm` \| `codec`; enhance: `rewriter`; minimax3: `language_model` \| `diffusion_transformer` \| `vocoder`), `seconds` (loaded) | component not resident |
| `stage` | `id`, `stage` (`plan` \| `encode` \| `diffuse` \| `decode`; heartmula: `encode` \| `generate` \| `decode`; enhance: `rewrite`), `take` (0-based; only `diffuse`, `generate` and `decode`; every stage of minimax3 carries it) | phase change |
| `progress` | `id`, `stage`, `step`, `steps`, `take` (diffuse/decode) | `plan`: every 8 planner tokens, `step` = tokens so far in the phase, `steps` = 0 in phase 1 (unknown) and the number of codes (5 × duration) in phase 2. `diffuse`: after each step, 1-based, `steps` total. `decode`: before each VAE chunk, `step` = chunk index (0-based), `steps` = chunk count |
| `planned` | `id`, `meta` (`bpm`, `key`, `timeSignature` (int), `duration`, `language`, `caption`, `lyrics`, `plannedOnce: true`) | after the planner (only when it ran). `lyrics` are the lyrics sent to the DiT (the planner does not rewrite them) |
| `take` | `id`, `take`, `seed`, `out`, `seconds`, `duration` (audio s), `sampleRate` | one take written |
| `done` | `id`, `seconds`, `peakMemoryGB` (MLX), `peakFootprintGB` (kernel lifetime peak of `phys_footprint` of the process) | all takes written. minimax3: `peakMemoryGB` = the largest of the three stage peaks (MLX), the stage peaks go to stderr. An `enhance` answered without reading the weights (description already full) carries neither peak |
| `convert_progress` / `converted` | only of the offline CLI (`qmc-engine convert …`), never on `--serve` | see § Offline conversion |
| `cancelled` | `id`, `completed` (take indices written) | cancel / quit honoured; finished takes stay, `.part` removed |
| `error` | `id`?, `code` (`busy` \| `invalid` \| `weights` \| `runtime` \| `internal`), `message`, `completed` | failure, same cleanup |
| `unloaded` | — | answer to `unload` |

Exactly one terminal event per accepted request (`done` | `cancelled` | `error`).

## Residency
- One family resident at a time; another family's request releases the previous one first.
- **acestep**: the planner (4B) and the DiT never coexist. Order per request: *(DiT dropped if resident and the planner runs)* → planner
  loads, plans, is released → text encoder and condition modules load, encode, are released → DiT (if not resident) + VAE (if not resident)
  → one DiT solve and one VAE decode per take. DiT + VAE stay resident between requests of the same variant that do not use the planner;
  with the planner on (the default) the DiT is reloaded each request (0.1–2 s from the page cache). Switching `turbo`/`sft` swaps the DiT
  only (the VAE stays); the text encoder, the condition modules and the planner are never resident between requests. `unload` releases all.
- **The rewriter** (Stylus 4B, the store's `stylus-4b` at q8) has its own slot beside the music family's. Rule (`RewriterResidency`): it stays resident after an `enhance` only where the largest music peak (15.82 GB: MiniMax-Music3 q8 for the longest song measured, 161.76 s, `tools/bench/footprints-minimax.json`; a 360 s song was never measured; HeartMuLa 8 bit 13.86,
  ACE-Step SFT 12.99; the app's `ModelFootprints`) **plus the rewriter's own peak (9.2 GB) plus the 8 GB the app keeps free** fits the physical memory: 33.0 GB, so from 36 GB up (not on a 32 GB Mac); below that an `enhance` first unloads the music
  family and unloads the rewriter when it is done, and a `generate` unloads the rewriter first. `unload` always releases it. Measured on Stylus 4B q8 (the local `Stylus-4B-q8` quant, the files of the store's `stylus-4b` q8; 7.4 GB on disk; release build, M3 Ultra 96 GB, a fresh engine process per target, one greedy `enhance` each, load included, `build/agents/gemma-out/measure.py`): `done` `peakMemoryGB` (MLX) 8.16 (acestep), 8.50 (stableaudio3), 8.16 (heartmula), 8.17 (minimax3); `peakFootprintGB` 8.73, 9.10, 8.70, 8.71. What the rewriter adds to a music family's peak when both are resident was measured with an earlier 4-bit rewriter (+4.3–4.8 GB: ACE-Step SFT 20 s 11.17 → 15.64 GB; HeartMuLa 13.34 → 18.18; Stable Audio 5.12 → 9.45) and **not re-measured with Stylus**; the rule above uses the q8 peak of the rewriter alone, which is the conservative bound.
- **stableaudio3**: per request: `stage` `encode` → the T5Gemma encoder loads, encodes, is released → DiT + decoder (if not resident) → per take: `diffuse` (one progress event per step), `decode` (one progress event per decoder chunk of 128 latents, `step` = chunk index, `steps` = chunk count), `take`. DiT and decoder stay resident between requests of this family (1.5 GB + 0.85 GB); another family's request or `unload` releases them. No planner: no `plan` stage, no `planned` event.

## MiniMax Music 3
See item 12 of *Changes from the draft*: `family: "minimax3"`, served by the engine's own MLX pipeline (`MiniMaxPipeline`); `weights` is the store model `minimax-music3` (logical paths `lm/`, `dit/`, `depth/`, `cond/`, `vocoder/`, `tokenizer/`) or the raw official snapshot `{snapshot}`.

## Changes from the draft
1. `weights` for acestep: the raw form is `{root, dit, planner}` (three snapshots), not one `root`; the product form is the store file map (item 14).
2. The offline `convert` takes the sources `{root, dit, planner}` (the draft showed only `root`); `shared` is a directory with sub-parts, `all` = `dit/` + `shared/`. It left `--serve` in item 14.
3. `done` gained `peakFootprintGB`; the CLI's `converted` carries both peaks (QIS-like fields).
4. `progress` for `stage: plan` (no `take`, `steps` 0 while unknown) and for `decode` (per VAE chunk) are specified; `planned.meta` also carries `plannedOnce`.
5. `stage` events of `plan` and `encode` have no `take` (the app starts a take on the first event that has one).
6. Durations 10–600 for acestep; `unload` while busy answers `busy` without `id`. (`enhance` was `invalid` "not built" until P9.)
7. The terminal event is written after the engine is free again (see Lifetime). The DiT is dropped before the planner loads, so with the planner on it is reloaded per request.
8. `EngineHost`'s decoder (`EngineEventParser`) parses every serve event.
9. P6a: family `stableaudio3` (Medium): `ready.families` gains it; `generate` fields as in the table above (duration 1–380, `params.steps` only, 44.1 kHz output, bpm/key folded into the prompt); `loading`/`loaded` `component` gained `decoder`. No event or field was removed or renamed. The app's `EngineEventParser` already accepts every event used (`loading`, `loaded`, `stage`, `progress`, `take`, `done`, `error`, `cancelled`).
10. P7a: family `heartmula` (HeartMuLa 3B happy-new-year + HeartCodec-oss-20260123). Additions only; nothing was removed or renamed.
    - `ready.families` gains `heartmula`. `error` `invalid` "family heartmula is not built yet" is gone.
    - `generate`, `family: "heartmula"`. `weights`: the store form (`heartmula-3b` + `heartmula-tokenizer`, § `weights`); raw (parity tests): § `weights`, raw forms.
      `prompt` = the **tags** (≤ 400 chars, the heartmula limit; comma- or newline-separated, normalised as QMC 0.3 `normalize_tags`: stripped, empty entries dropped; at least one tag, else `invalid`).
      `lyrics` (≤ 4096): sung text with section markers. `instrumental: true`, or empty / blank lyrics, sends QMC 0.3's `[Intro]\n\n[Interlude]\n\n[Interlude]\n\n[Outro]` as the lyrics
      and appends the tag `instrumental` (QMC 0.3: `instrumental or not lyrics.strip()`). `bpm`, `key`, `timeSignature`, `language` → `invalid` "does not apply to heartmula"
      (the model has no such control). `duration`: seconds, 1–360, default 120 (QMC 0.3 cap 360, default 120; above 360 → `invalid`, where 0.3 silently clamped); it is an upper bound:
      the model ends a song by itself with an end token, so `take.duration` may be shorter. The loop runs `int(duration · 1000) / 80` frames after the first one (as the reference),
      so a request for 5 s yields at most 63 frames = 5.04 s. `takes`, `format` as for the other families (output 48 kHz stereo, 24-bit).
      `params` (unknown key → `invalid`): `temperature` (0.1–2, default 1.0), `topK` (integer 1–200, default 50), `cfgScale` (1–10, default 3.0; QMC 0.3 values; `1` turns the
      unconditional branch off). The seed of a take seeds the sampler (MLX streams, not torch's: a 0.3 seed does not reproduce a 0.3 song) and the codec's per-window noise.
    - Offline conversion of the family: § Offline conversion. `convert_progress.component`: `lm` | `codec`; `qmc-model.json`: `family: "heartmula"`, `part` `lm` | `codec`, `sourceRevision` of the three repositories.
    - Events. `loading` / `loaded` `component`: `lm` | `codec`. `stage`: `encode` (no `take`), then per take `generate` (the LM) and `decode` (the codec), each with `take`.
      `progress` `stage: "generate"`: one event per frame, before the frame is computed; `step` = frames already generated (1-based, the prompt pass counts as the first),
      `steps` = the cap + 1 (an upper bound: the song may end earlier). `progress` `stage: "decode"`: before each codec window, `step` = window index (0-based), `steps` = window count
      (windows are 29.76 s with a 4.16 s overlap; 1 for a song of up to 372 frames = 29.76 s). `take`: `duration` = seconds actually written. `done` as before. No `planned` event, no planner.
    - Cancel: honoured before every LM frame (≈ 30–80 ms), before every codec Euler step (10 per window) and before every window; the cancelled take writes nothing, finished takes stay.
    - Residency: one family at a time. Per take the LM loads, generates and is **released**, then the codec loads, decodes and is released (`.sequential`); nothing of the family stays
      resident between takes or requests except the tokenizer (`unload` drops it; measured against keeping both, PORT-NOTES "P7a"). Another family's request and `unload` release it.
    - The app's `EngineEventParser` (read, not changed) takes `stage` / `component` as free strings and needs no change to parse these events; how the app's progress view labels the new stage names `generate` / `decode` is the app step's.
11. P7c: the heartmula codec manifest. Changed (the only manifest change; nothing shipped with the old one): `qmc-model.json` of the `codec` part has `bits: 0` (it is unquantized) and a new
    optional field `estimatorDType` (`"fp32"` default, `"bf16"` only if the converter's `estimatorBF16` rule was set), the dtype its unquantized weights are stored in. The engine loads the codec at that
    dtype and never derives it from the LM's `bits`; the former rule "`bits` of lm and codec must be equal" is gone, so one codec part pairs with an LM of any precision.
    A codec manifest without `estimatorDType` or with `bits` > 0 (the 0.6.0 format, stamped with the LM's bits) is refused with `error` `weights`.
    `convert --part codec` ignores `bits` for the manifest (it still must be 8, 6 or 4 to be a valid request). No other family's manifest has `estimatorDType`.
12. P8: family `minimax3` (MiniMax Music 3). Additions only. First served by the bundled `mm-synth` (minimaxmusic.cpp) as a child process; since B7 by the engine itself, with no protocol change except what is listed here (the `mm-synth` runtime, `QMC_MM_SYNTH` and the GGUF weights are gone).
    - **The pipeline** (`MiniMaxPipeline`, diffusers @ dafe3733 ported): three stages that never overlap in memory. *plan*: the global LM (Qwen3-8B) and the depth decoder write the 25 Hz frame hiddens
      (CFG 1.5, top-k 50, 9000 frames = 360 s at most, 5000 prompt tokens at most); both are released when it ends. *diffuse*: the condition encoder and the DiT (36 blocks, 30 Euler steps, CFG 1.7, windows of
      200 frames / hop 100 with a 172-latent overlap) turn the hiddens into latents; the DiT is released when it ends. *decode*: the Flow-VAE decoder turns the latents into audio. Native 44.1 kHz stereo (no resampling).
      LM, depth decoder and DiT compute in bf16 (measured against the reference's own bf16, build/agents/minimax-b7b9/REPORT.md); the condition encoder, the sampler arithmetic and the vocoder are fp32.
      The take's seed seeds the LM draws (Exp(1), MLX key) and one MLX key per DiT window; a seed reproduces a take on this engine, not on the PyTorch reference.
    - **Weights.** `weights: {"models": [{modelId: "minimax-music3", variant: "q8"|"q6"|"q4", bits, groupSize: 64, files: {…}}]}`, logical paths `lm/{config.json, qmc-model.json, model-*.safetensors}`,
      `dit/{config.json, qmc-model.json, model-*.safetensors}`, `depth/{…}`, `cond/{…}`, `vocoder/{…}`, `tokenizer/{tokenizer.json, tokenizer_config.json}`. The LM and the DiT carry the variant's bits
      (the DiT never below 6, `MiniMaxRules.ditMinBits`); the depth decoder is 8-bit in every variant and `cond`, `vocoder`, `tokenizer` are shared (`bits` 0 in their `qmc-model.json`). A `qmc-model.json` whose bits do not match the job →
      `error` `weights`. Raw form (parity tests, measurements): `{"snapshot": <abs path of the official MiniMaxAI/MiniMax-Music3 folder>}` (bf16 LM / fp32 DiT).
    - `generate` fields. `prompt` = the description (1..4600 chars for minimax3, the family limit otherwise; required: `invalid` when blank). `lyrics` ≤ 4096; `instrumental`, or blank lyrics, sends QMC 0.3's `[Intro]…[Outro]` structure
      tags as the lyrics and appends `Instrumental, no vocals.` to the caption. `bpm` (30–300) and `key` (`"D minor"`) are put into the caption as QMC 0.3 did (`bpm is 92.`, `key is D, and scale is minor.`),
      on the `Basic Attributes:` line of a structured caption, and not at all when the caption already says `bpm` / `key`. `timeSignature`, `language` → `invalid` "does not apply to minimax3". `duration`
      10–360 s, default 120 (above 360 → `invalid`); it is the song's **maximum**: the model ends the song itself with its end token when it is done (a 360 s request gave a 161.8 s song), the `take` event and the file carry the real length. `takes` 1..8, `format` `wav` | `flac` as the other families (44.1 kHz stereo 24-bit). `params` (unknown key → `invalid`): `steps` (integer 4–60, default 30), `lmCfg` (1–4, 1.5),
      `ditCfg` (1–4, 1.7), `topK` (integer 1–200, 50; the LM's conditional top-k restriction and its sampler).
    - **Events**, per take (every event carries `take`): `stage` `plan` → `loading` / `loaded` `language_model` → `progress` `plan` (`step` = AR iteration, every 10th, `steps` = the frame cap) → `stage` `diffuse` → `loading` / `loaded`
      `diffusion_transformer` → `progress` `diffuse` (`step` = DiT steps done over all windows, `steps` = windows × steps) → `stage` `decode` → `loading` / `loaded` `vocoder` → `progress` `decode` (`step` = windows decoded, `steps` = windows) → `take`.
      `done.peakMemoryGB` = the largest MLX stage peak, `done.peakFootprintGB` = the process's lifetime peak `phys_footprint`. stderr carries one line per take with the three stage peaks and times.
    - **Cancel / quit / EOF** are cooperative: checked before every AR iteration, every DiT step and every decoder window; the take being written (`<out>.part`) is removed; finished takes stay.
    - **Residency.** Nothing of MiniMax stays resident between requests; a `minimax3` request first releases whatever family is resident (`unload`), the next request of another family loads again. Measured peaks (release build, M3 Ultra 96 GB, `tools/bench/footprints-minimax.json`): a 30 s song, MLX / process footprint GB: q8 plan 10.7 / 11.2, diffuse 3.6 / 3.7, decode 8.5 / 2.3; q6 9.0 / 9.4, 3.0 / 3.1, 8.5; q4 7.2 / 7.7, 3.0 / 3.1, 8.5; the raw bf16 / fp32 reference weights 17.7 / 18.2, 6.4 / 5.9, 8.5. The plan stage grows with the song (KV cache of the 8B language model, batch 2, plus the attention over it): q8 MLX peak 10.7 GB at 750 frames, 12.8 at 3000, 15.3 at 4039 (161 s); a song of the full 9000 frames (360 s) has not been measured (extrapolated: 27-30 GB). The DiT stage and the decode stage do not grow with the song (windows).

13. P9: `enhance` (§ enhance above). Additions only; nothing was removed or renamed. `weights` for it is an object like every other family's (the draft showed a bare directory; the store form since item 14);
    its terminal event is the existing `done` carrying `prompt` / `changed` / `note` / `attempts` / `rewriterResident` (a host tells it from a `generate`'s `done` by the `prompt` field); `loading` / `loaded` gain `component` `rewriter`; `stage` `rewrite` and
    `progress` `stage: "rewrite"` are new names of free strings. `EngineEventParser` maps a `done` with a `prompt` to a new `EngineEvent.enhanced` (terminal); the app's host finishes the request `done`. mlx-swift-lm gains the `MLXHuggingFace` product (the tokenizer loader macro) in the engine package.

14. A1a: the store job contract. Changed (nothing shipped with the old forms): `weights` of a `generate` for acestep / stableaudio3 / heartmula and of `enhance` is the store file map `{models: [{modelId, variant, bits, groupSize, files}]}` (§ `weights`); the converted-directory forms `{converted, shared}` and `{rewriter}` are gone (`{converted, shared}` → `error` `invalid`); the raw parity forms are unchanged. (A1b: MiniMax's `{gguf: <dir>}` became the store form with model `minimax-music3-gguf`, logical paths `gguf/<name>`, since B9 the model `minimax-music3`; HeartMuLa's tokenizer logical path is `tokenizer/tokenizer.json`.) The `convert` request left `--serve` (the offline `qmc-engine convert …` CLI stays, output unchanged). The engine reads weights through one extension-independent loader, takes the quantization group size from the job, and no longer verifies file sizes against `qmc-model.json` (the store verified every blob's sha256). The ACE silence latent is read from `silence_latent/silence_latent.safetensors`; the `QMC_SILENCE_LATENT` / `QMC_GOLDENS` environment reads are gone from the engine.

## Enhance parity (history: Gemma 4 E4B, the former default rewriter)
The mlx-lm parity of the rewriter (38 message lists, greedy; prompt token ids identical in all 38, 24 of the first divergences near-ties of at most 0.25 in logit gap) was measured with the 4-bit `mlx-community/gemma-4-e4b-it-4bit` weights, which the product no longer uses (it loads the store's q8 `stylus-4b`, which replaced it). `EnhanceParityTests` and the engine code only it used (`PromptRewriter.load(from:)`, the flat-directory validation, `margins`, `logitGap`) were deleted in A3: the 4-bit snapshot it ran on is not available, and a test that cannot run proves nothing about q8. The model code under the rewriter is mlx-swift-lm's; what this repository still tests of it is `EnhanceServeTests` (the real engine, q8 store weights: determinism, residency, cancel) and `EnhanceRulesTests` (the rules).

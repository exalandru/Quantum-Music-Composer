# QMCEngine — ACE-Step 1.5 XL port notes (turbo + SFT, text2music, 5 Hz planner)

Reference: `ace-step @ ca1e85fe9430179831e6bc6be790c332190a3866` (the commit QMC 0.3 pinned), torch 2.12.1 / MLX 0.32.4
(= the core mlx-swift 0.33.0 embeds). Weights: `ACE-Step/Ace-Step1.5@19671f406d603126926c1b7e2adc169acbcade22` (vae, Qwen3-Embedding-0.6B),
`acestep-v15-xl-turbo@d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee`, `acestep-v15-xl-sft@d06de46b4622f781cf07f4a013a67d591ca52819`.
Goldens: `tools/goldens/acestep_xl_capture.py` -> `$QUANTUM_DEV_DATA/QMC/goldens/acestep-xl/` (outside the repo, 124 MB). Run the tests with `make test-engine`.
The Swift code is our own; the xocialize `mlx-ace-step-swift` port was not cloned or consulted (see `NOTICE`).

## Which generation path the end-to-end golden uses

`thinking=False` / no planner. In the pinned code a request without `audio_code_hints` (`conditioning_masks._build_chunk_masks_and_src_latents`)
gets `src_latents = silence_latent[:T]` (the first T frames of `silence_latent.pt`, tiled beyond 15000), `chunk_masks = 1`, `is_covers = False`;
the timbre reference is `silence_latent[:, :750]`. So `context_latents = cat(silence[:T], ones[T,64])` and the semantic hints are never used.
This is a real path, not a stub. The planner-code path (codes -> FSQ `get_output_from_indices` -> detokenizer -> `src_latents`) is covered block by block with a
fixed random code array (seeded, 150 codes -> 750 frames) plus one DiT velocity whose context comes from those hints (`context_hints`).

## Dtype contract (identical in `acestep_xl_capture.dit_forward` and `ACEDiT`)

| Part | Dtype |
|---|---|
| Qwen3-Embedding, lyric/timbre encoders, detokenizer, FSQ | fp32 compute (weights bf16 on disk for Qwen, fp32 in the XL checkpoint; read as fp32) |
| DiT weights in memory | bf16, except `decoder.time_embed*` (fp32) |
| DiT compute | `.fp32` (default since P1b, see "Activation dtype default") or `.bf16` (weights cast per use; no second resident copy) |
| Timestep: sinusoid, 3-Linear MLP | fp32 (frequencies computed on the host in Double), result cast to the compute dtype |
| RoPE tables | host Double -> Float32 once; applied to q/k in fp32 and cast back |
| Latent state, CFG, APG, Euler, DCW | fp32 |
| APG projection | Double on the host (torch runs it in float64) |
| VAE | fp32, weight-norm fused in fp32 from the bf16 checkpoint |

**Finding (premise differs from the brief).** The shipping MLX-py DiT is *not* bf16: `dit_convert.convert_decoder_weights` does `value.float().numpy()`,
so QMC runs fp32 activations on bf16-rounded weights (about 17 GB resident, not 10 GB). The engine keeps bf16 weights and offers both compute modes.

**Finding: bf16 compute is chaotic for turbo.** In the Python bf16 DiT a 1e-7 relative perturbation of the input moves the velocity by 5.6 % relL2
(`build/agents/p1a/exp_rope.py`); bf16 vs fp32 compute is 13.7 % relL2 (turbo) and 2.6 % (SFT) for one velocity, 5.5 % / 9.3 % for the final latents of a full solve.
Two bf16 implementations therefore cannot agree bit-for-bit. The parity contract is: per-block parity in `.fp32` (~1e-5), `.bf16` asserted against the fp32 reference with the
Python bf16 path's own distance as the yardstick (Swift bf16 12.3 % vs Python 13.7 % turbo velocity; 5.1 % vs 5.5 % turbo final latents; 2.5 % vs 2.6 % / 8.9 % vs 9.3 % SFT).
Rounding fp32 checkpoint weights to bf16 alone moves a turbo velocity by 3.7 % (SFT 0.7 %): torch fp32 with the original weights vs MLX fp32 with bf16 weights.

## Per-block parity (relL2 / max abs vs golden; test = `make test-engine`)

| Block | Reference | relL2 | max abs | Tolerance (relL2) | Why this tolerance |
|---|---|---|---|---|---|
| Tokenizer ids (caption prompt = `SFT_GEN_PROMPT`, lyrics) | transformers tokenizer | ids equal | - | exact | |
| Qwen3-Embedding `last_hidden_state` (76 tokens) | torch fp32 CPU | 3.4e-6 | 1.5e-4 | 2e-5 | fp32 reduction order |
| Qwen3 `embed_tokens` (lyrics) | torch | 0 | 0 | 1e-7 | table lookup |
| text_projector | torch fp32 | 0 | 0 | 2e-5 | |
| Lyric encoder (8 L, sliding/full) | torch fp32 | 1.2e-5 | 5.9e-5 | 3e-5 | fp32 SDPA order, torch pow vs host RoPE table |
| Timbre encoder (751 tokens, sliding window live) | torch fp32 | 1.3e-7 | 2.4e-7 | 5e-5 | |
| Packed `encoder_hidden_states` [lyric \| timbre \| text] | torch fp32 | 5.8e-7 | 5.9e-5 | 5e-5 | |
| FSQ `get_output_from_indices` (150 codes) | vector_quantize_pytorch | 3.1e-8 | 7.5e-9 | 1e-7 | |
| Detokenizer 150 codes -> 750 frames / 12 codes -> 60 | torch fp32 | 7.4e-7 / 8.9e-7 | 1.2e-5 | 5e-6 | |
| `context_latents` silence / planner-code hints | torch | 0 / 5.9e-7 | 0 / 1.2e-5 | 1e-9 / 5e-6 | |
| DiT velocity T=750 (375 tokens), cond / uncond / hints / CFG batch / T=61 odd | MLX-py DiT, fp32 compute | turbo 6.7e-6 / 1.5e-5 / 6.6e-6 / 9.4e-6 / 4.1e-6; SFT 2.4e-6 x5 | 7e-4 / 2e-5 | 2e-5 | |
| Solve turbo, 8 steps, DCW haar, per step | own loop over MLX-py DiT | step 1 1.4e-7 ... step 8 8.7e-6 | 3.6e-4 | 5e-5 | error grows with the 8 steps, turbo is sensitive |
| Solve SFT, 32 steps, CFG 4.0 + APG(-0.75), per step | same + torch `apg_forward` | step 1 3.6e-8 ... step 32 8.5e-6 | 1.1e-4 | 5e-5 | |
| APG, 32 steps fed golden pred_cond/pred_uncond (momentum carried) | torch `apg_forward(dims=[1])`, float64 projection | <= 1.1e-7 | 1.8e-6 | 1e-5 | |
| Seeded noise `MLXRandom.normal(key(seed))` | `mx.random.normal(key=mx.random.key(seed))` | 6e-10 | 3e-8 | 1e-9 | MLX-Swift RNG matches MLX-py: old seeds give the old starting noise |
| VAE decode 40 frames / tiled 750 frames (512 / 64) turbo, SFT latents | MLX-py fp32 | 1.8e-6 / 1.3e-6 / 1.5e-6 | 2.1e-5 | 1e-5 | |
| VAE vs torch diffusers (200 frames, golden side only) | torch fp32 | 4.1e-6 | 6e-5 | - | |
| End to end (tokenizer ... VAE, fp32) latents vs golden solve | | turbo 4.6e-5, SFT 7.5e-5 | 1.1e-3 | 1e-3 | accumulates encoder + solve differences |
| End to end waveform vs the shipping Python path (diagnostic) | MLX-py DiT with bf16-rounded timestep embedders | turbo 1.7e-2, SFT 1.4e-2 | 0.24 | - | the shipping path also rounds the timestep embedders to bf16 |
| DiT velocity bf16 (Swift) vs fp32 ref | yardstick Python bf16 | turbo 0.123 vs 0.137; SFT 0.0247 vs 0.0256 | - | 1.5 x python | bf16 is chaotic |
| Solve final latents bf16 (Swift) vs fp32 ref | yardstick Python bf16 | turbo 0.051 vs 0.055; SFT 0.089 vs 0.093 | - | 1.5 x python | |

Mutation check: `APGGuidance.defaultMomentum` -0.75 -> +1.0 makes `testAPGMultiStepTorchSemantics` fail on steps 2..32 (31 failures) and
`testSFTDiTAndSolve` fail from step 2 (relL2 2.7e-3 at step 2, 5.0e-2 at step 14); reverted by restoring the file (`diff` clean).

## Sliding-window finding

MLX-py's mask (`|i-j| <= 128`, additive -1e9) and torch's `create_4d_mask(..., is_sliding_window=True, is_causal=False)` have **identical visibility** for
L in {31, 129, 130, 257, 258, 375} (`dit-torch-report.json`). End to end: the full torch DiT forward (torch mask, SDPA, T=750 -> 375 tokens > 257) with the engine's weights
(bf16-rounded, fp32 compute) matches the MLX fp32 forward at relL2 2.4e-5 (turbo) and 4.3e-6 (SFT). Layers with an even index are sliding. The DiT passes `attention_mask=None` and
`encoder_attention_mask=None` in both frameworks, so padded condition positions would be attended; with batch 1 and no padding this is moot.
The encoders skip the mask when L <= 129 (every pair is inside the window) and build it otherwise (timbre encoder: 751 tokens).

## Other findings

- `pack_sequences(lyric, timbre)` then `pack_sequences(that, text)` gives the order **[lyric | timbre | text]** (the inventory said text first). Verified against the golden. With all-ones masks the stable sort is the identity; padded batches are not implemented (single request).
- ResidualFSQ builds its FSQ layers with `preserve_symmetry=True`: code = `level * (2/(L-1)) - 1`, not `(level - L/2)/(L/2)`. Found by the first failing golden.
- Cross-attention K/V are computed once per solve (`DiTCondition`), also with CFG (batch 2: cond ‖ `null_condition_emb`); identical numerics.
- Turbo and SFT share the condition side: encoder outputs, FSQ/detokenizer outputs and `null_condition_emb` are bit-identical between the two checkpoints (max abs difference 0.0); only the DiT differs.
- PCM16 hides the model's >10 kHz content: libsndfile's 16-bit path vs `(x*32767).rounded()` differ by 1-5 dB in the >10 kHz band on the same float audio. Band levels are therefore compared on float32 WAVs (`*.f32.wav`).
- Chaos check scripts: `build/agents/p1a/exp_dtype.py`, `exp_rope.py` (not part of the package).

## Timings and memory (qmc-bench, release build, 30 s of audio, M-series 96 GB, weights in the page cache, SwiftPM metallib)

See `build/agents/p1a/bench.txt` for the raw lines.

| Run | wall | text | condition | DiT load | solve | VAE | MLX peak | RTF |
|---|---|---|---|---|---|---|---|---|
| turbo bf16 (8 steps) | 3.7-8.4 s | 0.2-0.45 s | 0.1-0.6 s | 0.4-4.3 s | 1.95 s | 0.95 s | 15.75 GB | 3.6-8.3x |
| turbo fp32 compute | 4.2 s | 0.22 | 0.09 | 0.42 | 2.45 | 0.97 | 15.75 GB | 7.2x |
| SFT bf16 (32 steps, CFG) | 16.5-21.0 s | 0.2 | 0.1-0.6 | 0.4-4.3 | 14.7 s | 1.0 | 15.75 GB | 1.4-1.8x |
| SFT fp32 compute | 18.4 s | 0.22 | 0.09 | 0.41 | 16.6 | 1.07 | 15.75 GB | 1.6x |

The first run after boot pays the disk read of the 20 GB fp32 shards (the ranges above are cold vs warm). The Python reference path (fp32 compute) measured in the golden run: turbo DiT 2.2 s, SFT DiT 15.6 s on the same machine.
The MLX peak is the loading transient (one 5 GB fp32 shard resident next to the converted bf16 weights, ~10 GB); steady-state during the solve is lower (peak not sampled per stage).
The product converter should write bf16 (or quantised) weights once, which removes the transient and the fp32 read.

## Spectral comparison (float32 renders, same request and noise, mean dB per band)

See `build/agents/p1a/bands.txt`. Swift minus Python reference: turbo bf16 -0.1 / -0.1 / -0.2 / -0.2 / -0.2 dB (<1k, 1-4k, 4-10k, 10-16k, >16k), SFT bf16 -0.1 / -0.1 / 0.0 / +0.2 / -0.2,
fp32 compute 0.0 everywhere. No band above 16 kHz is louder than the reference.

## Not done in this step (P1a, superseded by the P1b section below for the planner)

Planner (4B) and its FSM, LM-side CFG, covers/repaint/extend, the product converter (bf16/8-bit on-device) and the `--serve` protocol. `silence_latent.pt` is read from its safetensors export next to the goldens (a torch pickle); the converter must bundle it.

# P1b — the 5 Hz planner (`acestep-5Hz-lm-4B`) and the full caption + lyrics -> song path

Weights: `ACE-Step/acestep-5Hz-lm-4B@0a3ec94b557aea7d508da38b31cfe7341f6ff737` (bf16, 8.4 GB, `HF_HOME=$QUANTUM_DEV_DATA/QMC/hf`).
Pipeline: `ACERequest.planner` (default **true**, as QMC 0.3 ran it) -> planner (phase 1 CoT, phase 2 codes) -> the planner is released
(`Memory.clearCache()`) -> text encoder -> condition encoders + detokenizer -> DiT -> VAE. `planner = false` is the P1a silence-latent path.
The planner never coexists with the DiT: with the planner on, the MLX peak stays at the DiT load transient (15.76 GB; planner alone 8.95 GB).

## Which network, and why

mlx-swift-lm 3.33.0's `Qwen3Model` loads this checkpoint unchanged (36 layers, 2560, GQA 32/8, tied embeddings, vocab 217204, `model.`
key prefix) and runs with a KV cache, so it is used as is (no own Qwen3 for the planner). Two things came from our side: the inner
`embedTokens` is `internal`, so the loop takes the hidden state of `Qwen3Model.model` and multiplies the last position with its own
reference to the embedding table (`h @ E^T`, what `embed_tokens.as_linear` does); and `Qwen3Configuration.vocabularySize` is internal, so the vocab
size is read from the table. With the non-fast-math metallib the Swift bf16 logits are **bit-identical to mlx-lm's** (relL2 0 over 5 x 64 x 217204 values).

## What is ported (Python reference: `constrained_logits_processor.py`, `llm_inference.py` `_run_mlx_single_native`, `inference.py`, all at the pinned commit)

- `PlannerFSM.swift`: the processor, state by state (THINK_TAG ... CODES_GENERATION), prefix trees over **token-id sequences** (bpm 30-300, duration
  10-600, timesignature {2,3,4,6}, keyscale 70 values, language 51 values), a genres index (sorted array equivalent to the character trie; `genres_vocab.txt`
  is bundled as a SwiftPM resource), user-provided fields forced token by token (`" {value}\n"`), caption mode (audio codes + backtick blocked, 512-token cap,
  field-name detection after a non-indented line), `stop_at_reasoning` (EOS is forced where `</think>` would start, so phase 1 ends with `<|im_end|>`),
  the `scores.zero_()` quirk after an in-call transition. The two data-dependent decisions (greedy language token, top-1 after a caption newline) go through
  a `ScoreOracle`, which is what lets the tests replay the Python processor without the model.
- Phase 2: only the 64000 valid `<|audio_code_N|>` tokens and EOS are allowed; EOS is blocked until `int(5 x duration)` codes and forced at that count
  (`max_new_tokens = codes + 10`); LM-side CFG `uncond + 2.0 (cond - uncond)` on the raw logits (uncond prompt = `NO USER INPUT` + `<think>\n\n</think>`), then the
  fp32 masks, log-softmax, top-p 0.9, `categorical(logprobs / 0.85)` (top-k off, repetition penalty 1.0 as `inference.py`; both implemented). Chat prompts are rendered by hand
  (the Qwen3 template with an open assistant turn); the CoT block is `yaml.dump(sort_keys=True, allow_unicode=True)` -> a port of PyYAML's emitter for flat str/int
  mappings (implicit resolver, `analyze_scalar`, plain / single / double quoted writers, 80-column folding).
- `Pipeline`: the planner fills what the user left empty (`_update_metadata_from_lm`): bpm, key, time signature, duration (<= 0), and the CoT caption replaces the
  caption (`use_cot_caption`). The user's bpm, key, duration, time signature and **language** are forced into the CoT. (The pinned `inference.py` only
  passes bpm/keyscale/timesignature/duration as `user_metadata`; forcing language follows the P1b brief. `ACERequest.language == nil` lets the planner decide and the DiT lyric header reads "en".)
  With bpm + key + time signature + duration all given the pinned flow skips phase 1 (`has_all_metas`); so does ours.

## Sampling RNG

The sampler reproduces mlx-lm: `MLXRandom.seed(s)` + `categorical` give the **same draws as `mx.random.seed(s)` + mlx-lm's `make_sampler`** (24 draws on 217204-way
distributions, test `testSamplerMatchesMLXLM`), and the top-p kept-set sizes are equal. Token-level reproduction of a whole generation from a seed is *not* asserted:
bf16 logits are bit-identical only under the non-fast-math metallib (the tests', not SwiftPM's default), and the pinned Python never seeds the single-item path, so the QMC
0.3 planner output was not reproducible either. Parity is asserted teacher-forced (below) and on the FSM, plus the sampler on fixed logits.

## Parity (relL2 / test; goldens `planner*.safetensors|json` from `tools/goldens/acestep_xl_capture.py planner | planner-logits | planner-misc | planner-edge`)

| Block | Reference | Result | Tolerance |
|---|---|---|---|
| Prompt text + ids: phase 1 cond (645) / uncond (575), phase 2 cond (789) / uncond (33) | HF tokenizer + `build_formatted_prompt*` | equal | exact |
| CoT YAML (44 cases incl. folding, quoting, `no`/`yes`/`~` languages, empty) | PyYAML `yaml.dump` via `_format_metadata_as_cot` | equal | exact |
| `parse_lm_output` metadata (4 generations) | Python | equal | exact |
| FSM allowed sets, 691 steps: 4 real CoT generations (free / all user fields / genres on / QMC flow) + 2 scripted walks (bpm 300 and 30, duration 600 and 10, `F# minor`, `Bb major`, `yue`, genres trie) | the Python processor, set recorded at every step | **0 mismatches** | identical |
| Sampler: 24 categorical draws, top-p kept sets, repetition penalty | mlx-lm `make_sampler` after `mx.random.seed` | equal | exact |
| Teacher-forced logits, fp32 compute, 5 x 64 positions x 217204 (phase 1 head/generation, phase 2 head/generation, phase 2 uncond) | torch fp32 CPU, same bf16-origin weights | relL2 5.6e-7 ... 7.0e-6, max abs 4e-4, argmax 64/64 per block | 3e-5 |
| Teacher-forced logits, bf16 compute | torch fp32 (yardstick: mlx-lm bf16 vs the same fp32) | 2.080e-2 / 2.156e-2 / 2.080e-2 / 5.761e-3 / 4.007e-3 = mlx-lm's own distance | 1.5 x yardstick |
| bf16 Swift vs bf16 mlx-lm, same logits | mlx-lm | relL2 0, max abs 0 | 1e-6 |
| End to end (real model): 10 s -> exactly 50 codes then EOS; user bpm / key / duration / language verbatim in the CoT (phase 1 text and the phase 2 prompt); all five fields forced in phase 1 | | pass | exact |

Argmax agreement of bf16 logits with the fp32 reference is 28/64 and 13/64 on the code positions (flat distributions over 64000 codes; bf16 rounding of the logits
reorders near-ties). That is the bf16 numerics of the shipping Python path too (mlx-lm gives the same logits bit for bit), not a port error.

## Mutation check

`PlannerVocab.bpmRange` `30 ... 300` -> `30 ... 301`: `testFSMAllowedSetsEqualPythonProcessor` fails with 2 mismatches (`edge_max` and `edge_min` step 8, state BPM_VALUE,
Swift allows token 16 = digit `1` after the prefix `3,0`); the four sampled CoTs do not visit that prefix (bpm 90-120), so the scripted walks are the part of the witness
that proves the bound. Reverted by restoring the saved file (`diff` clean). Log: `build/agents/p1b/mutation.log`.

## Findings worth keeping

- **Python `str.strip()` is not Foundation's trimming.** U+200B is not whitespace in Python; two genre tokens (` \u200b`, ` \u200b\u200b`) were allowed by Swift only until `PyStrip` followed Python's `isspace`. Port string-processing code against Python's definitions, and compare at every step.
- Genres: with `skip_genres` the pinned flow never emits them; with genres on, the first value token cannot carry a leading space (the trie has none), so the output reads `genres:Children's music`.
- `stop_at_reasoning` forces EOS instead of `</think>` (remaining 8 <= 10 chars), so the phase-1 text ends with `<|im_end|>` and `parse_lm_output` takes its "no `</think>`" branch.
- The tokenizer has 65535 `<|audio_code_N|>` tokens, only N <= 63999 are valid; the other 1535 are neither blocked in the caption nor allowed in phase 2 (as Python).
- Host-side `arange(217204)` per step in the top-p inverse permutation cost 17 ms/token; `MLXArray.arange(n, dtype:)` on the device brings the loop to the network floor (forward 14.9 ms,
  forward + sampler 16.6 ms, two CFG forwards 20.4 ms per step, bf16 4B).
- Planner speed (release, bf16, 30 s request, 147 + 151 tokens): phase 1 2.7 s (55 tok/s; the Python bridge path: 59), phase 2 3.7 s (41 tok/s with CFG; Python: 47.6), load 0.8-2.0 s.
- The planner CoT for the French track at bpm 115 / C major / 30 s / fr is the same for turbo and SFT (planner seed 1234); see `build/agents/p1b/bench-planner-*.txt`.

## Activation dtype default (DiT)

fp32 compute costs 1.15x (turbo) and 1.10x (SFT) the bf16 wall time for 30 s (diffuse alone 1.27x / 1.12x; release, warm, one run each: turbo 3.4 s -> 3.9 s, SFT 15.5 s -> 17.1 s,
`build/agents/p1b/dtype-bench.txt`), under the 1.35x limit, so **`.fp32` is the default** (`ACEPipeline`, `ACEDiT`, `qmc-bench`); `.bf16` stays selectable (`--precision bf16`).

## Not done

covers/repaint/extend, batched/padded conditions, GPU-tier dependent
`max_duration` (the constraint uses 600 s, the value the pinned GPU config returns on this 96 GB Mac).


# P4 — `qmc-engine --serve` (protocol v1, `PROTOCOL.md`) and the on-device converter

Executable `qmc-engine` (target `QMCEngineServer`): `--serve`, `--self-check` and `convert` (today `convert` is the offline publishing CLI only, no `--serve` request and no on-device converter in the app: `main.swift:6-17`, `Server.swift:114-115`; the title below is the P4 state). The library keeps the P1 API; `ACEPipeline` now splits a request into
`prepare` (planner, text encoder, condition modules: once) and `render` (DiT + VAE: once per take) and reports through `ACEHooks` (events, cancel).

## Conversion rules (per module; `QuantRules`, `QMCConverter`)

Affine, group 64, 8 or 6 bits (4 accepted, never the default), MLX packing; weights are cast to bf16 first (the bf16-weight reference), `scales` / `biases` stored bf16.
A tensor is quantized when it is a 2-D `.weight` whose input dimension is a multiple of 64 and the module is on the list:

| Module | Quantized | Stored as is (dtype) |
|---|---|---|
| DiT `decoder.*` | all Linears of the 32 layers (self/cross attention q,k,v,o; MLP gate, up, down) and `condition_embedder` | norms, `scale_shift_table`s, `proj_in`/`proj_out` conv kernels, biases: bf16; `time_embed*` (all of it): fp32 as the reference keeps it |
| Condition encoder (`encoder.*`: lyric + timbre encoders, text projector), detokenizer (`detokenizer.*`) | their Linears (including the three `embed_tokens` Linears and `detokenizer.proj_out`) | norms, biases, `special_token(s)`, `null_condition_emb`: source dtype (fp32; tiny) |
| `tokenizer.quantizer.*` | nothing (`project_out` has 6 inputs) | source dtype |
| Qwen3-Embedding-0.6B text encoder | **nothing** | bf16 as shipped. Quantized it moved `last_hidden_state` by 6.2 % (8 bit) / 14 % (6 bit) relL2 for a 0.4 GB saving |
| Planner (Qwen3 4B) | the 36 layers' Linears | `model.embed_tokens` (the tied output head, kept exact) and norms: bf16 |
| VAE (decoder only; `encoder.*` is not written) | nothing (conv kernels and weight-norm pairs) | source dtype |
| `silence_latent.pt` -> `silence_latent.safetensors` | - | fp32 `[1, 15000, 64]` (the `.pt` stores `[1, 64, 15000]`; the converter reads the torch zip without torch and transposes) |

Not written: `tokenizer.attention_pooler.*`, `tokenizer.audio_acoustic_proj.*` (the audio tokenizer, unused by text2music).
Deviation from the brief's "everything else bf16": the condition side keeps its fp32 source dtype (the reference computes it in fp32 and the tensors are tiny).
Streaming: each tensor is `pread` from the shard, cast, quantized, evaluated and parked in a ~1 GB output buffer written as one shard; the MLX buffer cache is capped at 256 MB
during a conversion. Peak footprint 1.9 GB (DiT) / 4.6 GB (shared, the 1.1 GB embedding table dominates) against 20 GB of fp32 input.
Two things found on the way: `FileHandle.read` returns autoreleased NSData that piled up to 17.9 GB footprint in one loop (`pread` into an own buffer: 1.9 GB), and an HF snapshot's
shards are symlinks, so `attributesOfItem` reports the link's 76 bytes (truncation check resolves symlinks first).

## Quantized parity (fixtures: `$QUANTUM_DEV_DATA/QMC/converted/fixtures/<variant><bits>/{dit,shared}`; test `QuantParityTests`, lines in `build/agents/p4/qparity.log`)

DiT: reference = the raw checkpoint at bf16 weights and fp32 compute (what P1a asserted against the goldens), same golden inputs; one velocity (cond, T=750) and the full golden solve
(turbo 8 steps; SFT 32 steps, CFG 4 + APG). relL2:

| | velocity 8 bit | solve 8 bit | velocity 6 bit | solve 6 bit | bf16-compute floor (P1a, same inputs) |
|---|---|---|---|---|---|
| turbo | 8.94e-2 | 6.34e-2 | 2.15e-1 | 3.24e-1 | velocity 1.23e-1, solve 5.1e-2 |
| SFT | 1.65e-2 | 8.96e-2 | 4.96e-2 | 1.26e-1 | velocity 2.5e-2, solve 8.9e-2 |

Bounds (`QuantBounds`): 1.5 x the measured value of that variant and bit width, rounded up to two significant digits (the factor P1 uses against its bf16 yardsticks): velocity / solve turbo 8 0.14 / 0.096, turbo 6 0.33 / 0.49,
SFT 8 0.025 / 0.14, SFT 6 0.075 / 0.19. Per variant, because one shared bound would be 8x too loose for SFT. Also asserted: 6-bit velocity is further from the reference than 8-bit (a loader that ignored the bit width would pass otherwise).
Reading: 8-bit costs about what bf16 compute itself costs (turbo's solve is chaotic: the reference's own bf16 floor is 5 %); 6-bit turbo is 3.2e-1 on the final latents, 6x its bf16 floor. No audio quality claim is made.

Condition side (shared part, from the turbo snapshot): packed `encoder_hidden_states` 7.70e-3 (8) / 2.34e-2 (6) relL2, detokenizer hints (150 codes) 3.28e-3 / 9.20e-3; bounds 0.012 / 0.036 and 0.005 / 0.014. The stored text encoder equals the raw one (3.4e-6).

Planner (bf16 compute as shipped; 5 teacher-forced blocks x 64 x 217204, torch fp32 reference): worst relL2 3.90e-2 (8) / 1.175e-1 (6), the unquantized bf16 network 2.16e-2. Bounds 0.059 / 0.18.
Argmax agreement on the three peaked blocks (phase-1 rows, phase-2 head): 186/192 (8) / 179/192 (6) against 191/192 unquantized bf16; bound 180 / 172. On the phase-2 code rows (flat over 64000 codes) agreement is 20/64, 17/64 (8) and 16/64, 16/64 (6) vs 28/64, 13/64 for the unquantized bf16 network: near-ties, reported, not asserted.

Mutation: `bits: r.bits` -> `bits: r.bits == 6 ? 5 : r.bits` in the converter's `quantized(...)` call (6-bit files written with 5 bits; the loader infers the width from the shapes, so everything loads): `testDiTTurbo` fails,
6-bit velocity relL2 0.471 > 0.33 (the solve, 0.264 < 0.49, would not have caught it: chaos swallows the difference, so the velocity check is the sharp one). Reverted by restoring the saved file (`diff` clean). Log `build/agents/p4/mutation.log`.

## Serving

Residency is in PROTOCOL.md. Measured on the 8-bit fixtures (debug test build, 10 s clips): planner 4.7 s (load 0.7 s + 170 + 50 tokens), DiT load 0.14 s (lazy; first solve pays the page-in), VAE 0.26 s.
FLAC: `AVAudioFile` picks the container from the extension (a `.part` name came out as CAF holding FLAC; a symlink alias failed with -54), so the FLAC is written as `<tmp>.flac` and moved to `<out>.part`.
`JSONSerialization` bridges the number 1 to `Bool` (`1 is Bool` is true): the request parser checks `CFBooleanGetTypeID`.

## Footprints (feed `ModelFootprints` / the Models sheet recommendation; `tools/bench/footprints.sh` -> `tools/bench/footprints-acestep.json`)

M3 Ultra 96 GB, release build, one GPU job at a time, fresh engine process per measurement, weights just written (page cache warm). Generation: 30 s, planner on (bits of the planner = bits of the DiT),
1 take, the variant's defaults (turbo 8 steps; SFT 32 steps, guidance 4), French lyrics, bpm 115, C major. Footprint = kernel lifetime peak of `phys_footprint` (engine `done.peakFootprintGB`; `/usr/bin/time -l` of the whole process agrees to 0.01 GB); MLX peak is the allocator's active peak.

| variant | bits | dit on disk | shared on disk | convert wall (dit + shared) | convert peak footprint | generate 30 s wall | generate peak footprint | MLX peak |
|---|---|---|---|---|---|---|---|---|
| turbo | 8 | 4.71 GB | 7.10 GB | 10.5 s | 4.61 GB | 8.1 s | 11.99 GB | 11.94 GB |
| turbo | 6 | 3.69 GB | 6.01 GB | 8.7 s | 4.61 GB | 8.2 s | 11.98 GB | 10.92 GB |
| SFT | 8 | 4.71 GB | 7.10 GB | 9.1 s | 4.61 GB | 21.2 s | 12.99 GB | 11.94 GB |
| SFT | 6 | 3.69 GB | 6.01 GB | 8.7 s | 4.61 GB | 21.4 s | 11.98 GB | 10.92 GB |

(The shared part is the same for both variants up to the source snapshot it was built from.) The conversion reads 20 GB of fp32 per variant from a warm cache: the times say nothing about a cold disk.
**MLX buffer cache.** Without a limit the engine reached a 33.9 GB footprint at an 11.9 GB MLX peak (30 s, planner, turbo 8) in 10.8 s; `Memory.cacheLimit` 512 MB gives 13.0 GB in 8.3 s (256 MB: 12.8 GB, 1 GB: 13.2 GB, 2 GB: 14.6 GB, all 8.2 s).
`qmc-engine` therefore sets 512 MB at start (`QMC_MLX_CACHE_MB` overrides). The stage where the peak falls was not measured per stage (the 6-bit rows are 1.0 GB below the 8-bit ones, which both the DiT and the planner explain).
The app's placeholder `memoryGB: [8: 9, 6: 7]` in `Catalogue.swift` was below these measurements (12.0-13.0 GB at 30 s with the planner); it is gone: `Catalogue.swift:144,149` now carry the measured 11.99 / 11.98 and 12.99 / 11.98.

# Stable Audio 3 Medium (P6a)

Reference: Stability-AI/stable-audio-3 @ `3a82c807b69cf4b7c5c05270011a5d5e47abac18` (PyTorch, fp32 on CPU for the goldens; its `optimized/mlx` as a second reader). Weights: `stabilityai/stable-audio-3-medium` @ `d4d3579395a8ac0df4ab13b5b1d7138ce7290f81` (13 files: the DiT + SAME-L + SAME encoder + conditioner in one 9.2 GB fp32 `model.safetensors`, T5Gemma `t5gemma-b-b-ul2` bf16). Goldens: `tools/goldens/sa3_medium_capture.py` (cases a = 8 s, case b = 3 s, 8 steps; the recorded decoder noise is replayed), `build/goldens-venv-sa3`, `$QUANTUM_DEV_DATA/QMC/goldens/sa3-medium`.

## What the reference does that a reading of the config does not tell
- Latent length: `ceil((duration + 6 s) * 44100 / 4096)` latents (6 s of headroom), clamped to `sample_size / 4096`; a padding mask (valid = `ceil(duration * sr / 4096) + 64`) zeroes V of the padded latents in self-attention; audio past `duration` is zeroed, then clamped to [-1, 1] and truncated.
- The DiT's `seconds_total` uses an Expo Fourier embedding. Two traps found by the first golden: Swift's `Float.pi` is 3.1415925 (torch's fp32 π is 3.1415927: 1 ulp of the argument = 1.6 % of the embedding), and the frequency table has to come from torch's fp32 pipeline (embedded as bit patterns, `sa3ExpoFrequencyBits`). Mutation below is that bug.
- Text-to-audio feeds zeros as inpaint inputs, so `to_local_embed(0)` is one constant vector per layer: the converter folds the 24 MLPs into `local_embed_const`.
- DiT norms, biases and the scale/shift tables are fp32 even when the weights are bf16 (bf16 there costs 5e-3 in the first velocity).
- Eval-time stochasticity of the decoder (mask noise 0.1 on the 16 new tokens per latent, soft-norm `noise_regularize` 1e-3 * running_std) is reproduced; the official MLX port drops both. Effect on the audio measured in torch: 0.74 % relL2 (a), 0.22 % (b).
- Schedule: `linspace(1, 0, steps+1)` through LogSNRShift (logsnr -6.2..2.0 over the effective sequence length, endpoints exact), ping-pong sampler `denoised = x - t * v`, `x = (1 - t') * denoised + t' * noise`; Medium has no CFG, no APG, no negative prompt (QMC 0.3 learned that a non-empty one turns the base model's output into loud noise).
- The reference runs the T5Gemma encoder in bf16 (transformers keeps the checkpoint dtype); the engine computes it in fp32 by default (`SA3Pipeline.precision`), so end-to-end goldens are checked against a reference run with its T5 upcast to fp32 (`t5fp32`), and the reference's own bf16-vs-fp32 distance is the yardstick for bf16 compute.

## Parity (fp32 compute, raw checkpoint; `build/agents/p6a/parity*.tsv`)
| block | relL2 | bound |
|---|---|---|
| schedule | 0 (exact) | 0 |
| seconds embedding (8 s, 384/400 s, 59.5 s) | <= 3.6e-7 | 2e-6 |
| T5Gemma fp32 vs torch fp32 | 3.3e-6 | 1e-5 |
| DiT velocity (8 steps, a, b) | 2.1e-6 .. 5.1e-6 | 2e-5 |
| DiT hidden after layers 0/1/11/23 | <= 1.6e-6 | 5e-6 |
| ping-pong trajectory, injected noise | step 0: 4e-8, step 6: 2.4e-5; final 3.4e-5 (a), 4.5e-6 (b) | 1e-4 |
| SAME-L chunks (noise injected) | 7.6e-6 / 7.3e-6 / 3.2e-6 | 2e-5 |
| audio (stitched, masked, clamped) | 7.6e-6 / 3.2e-6 | 2e-5 |
| end to end, tokenizer -> audio, vs reference with T5 fp32 | audio 1.1e-5 (b) | 1e-3 |
bf16 DiT compute (weights bf16, activations bf16) vs the reference's own bf16 DiT: bound 1.5 x the reference's distance to its fp32 self (final latents 11.5 % (a) / 4.7 % (b)): chaotic at 8 steps, so the velocity of a single step is the sharp check.

## Convert rules (measured before chosen, case a, in-memory quantization of the raw checkpoint, all vs the fp32 golden)
| module | candidate | metric | result |
|---|---|---|---|
| DiT Linears (24 blocks: qkv, out, cross q/kv/out, ff in/out, embedders) | bf16 weights | velocity step 0 / 3 / solve | 4.4e-3 / 6.1e-3 / 0.108 |
| | 8 bit | | 2.7e-2 / 3.0e-2 / 0.182 |
| | 6 bit | | 7.6e-2 / 6.5e-2 / 0.384 |
| | 4 bit | | 0.27 / 0.23 / 0.62 |
| T5Gemma encoder layers | bf16 (as shipped) | hidden vs torch fp32 | 3e-6 (torch's own bf16 = 1.9e-2) |
| | 8 / 6 / 4 bit | | 2.2e-2 / 6.4e-2 / 0.28 |
| SAME-L decoder transformer Linears | fp32 / bf16 | chunk 0 | 7.6e-6 / 1.9e-3 |
| | 8 / 6 / 4 bit | | 8.0e-3 / 2.4e-2 / 0.10 |
Decisions: **DiT**: Linears of the 24 blocks and the condition embedders quantized at 8 or 6 bits (4 is accepted, measured at 0.27, never a default); norms, biases, scale/shift tables, `to_local_embed` (folded), conv and embeddings stay fp32 (they are tiny). **T5Gemma encoder**: bf16 as shipped, not quantized (8 bit moves it by 2.2e-2, more than the reference's own bf16 rounding, to save 85 MB). **SAME-L decoder**: bf16 transformer matrices, fp32 convolutions / norms / projections, weight norm folded, not quantized (it is the last network the audio crosses; 8 bit adds 8e-3 for 0.4 GB). `SA3QuantRules` carries the rules; the 4-bit DiT is built but the decoder/T5 flags (`quantizeText`, `quantizeDecoder`) are off. Measured by `SA3QuantMeasureTests` (`QMC_SA3_MEASURE=1`).

## Quantized parity bounds (1.5 x measured, `SA3QuantParityTests`; converted directories vs the fp32 goldens, case a)
| bits | velocity step 0 | velocity step 3 | solve (final latents) |
|---|---|---|---|
| 8 | 2.72e-2 -> 4.1e-2 | 3.00e-2 -> 4.5e-2 | 0.182 -> 0.28 |
| 6 | 7.64e-2 -> 0.12 | 6.54e-2 -> 0.099 | 0.384 -> 0.58 |
Also: the converted 8-bit DiT equals quantizing the raw checkpoint at load, bit for bit (0.0); the stored T5Gemma (bf16) is 3.3e-6 from torch fp32; the stored SAME-L chunk 1.9e-3 (bound 2.9e-3). The solve is chaotic (the velocity check is the sharp one; 6-bit must sit further than 8-bit).

## Mutation
`let sa3Pi = Float(Double.pi)` -> `Float.pi` in `SA3Common.swift:97` (the bug the first golden found): `testConditionerPaddingAndSeconds` fails for all three durations (2.5e-5, 1.08e-3, 1.6e-4 against 2e-6) and `testExpoFrequencyTable` fails on the π bit pattern. Reverted by restoring the saved copy (`diff` empty). Log `build/agents/p6a/mutation.log`.

## Serving, footprints
Protocol in PROTOCOL.md (change 9). Footprints: `tools/bench/footprints-stableaudio3.json` (release build, M3 Ultra 96 GB, fresh engine process, weights page-cache warm, 8 steps, 1 take; written by `tools/bench/footprints.sh --family stableaudio3`):

| bits | dit on disk | shared on disk | convert wall (dit+shared) / peak footprint | 30 s: wall / peak footprint | 180 s: wall / peak footprint |
|---|---|---|---|---|---|
| 8 | 1.49 GB | 1.42 GB | 3.0 s / 2.28 GB | 3.5 s / 5.08 GB | 8.8 s / 5.18 GB |
| 6 | 1.14 GB | 1.42 GB | 2.4 s / 2.28 GB | 2.3 s / 4.77 GB | 8.8 s / 4.81 GB |
(The first 8-bit 30 s run includes a cold text-encoder load, 1.2 s; the 6-bit row loaded it in 0.3 s.) The ACE-Step 240 s row (turbo, 8 bit, planner on): 48.9 s wall, 11.64 GB peak footprint (plan 21.8 s, diffuse 17.3 s, decode 9.4 s); in `footprints-acestep.json` as `generate240s`.
Not claimed anywhere here: audio quality. Parity and footprints only.



# HeartMuLa 3B happy-new-year + HeartCodec (P7a)

Reference: `HeartMuLa/heartlib @ 5858ca8f1ffe58d62be7c007ea55f1033c5ca456` (QMC 0.3's pin; `origin/main` 1647883 has no change under `src/` since it, only README / assets: `git diff 5858ca8 origin/main -- src` is empty; the branch `feat/happy-new-year` (2026-02-13)
is the older lineage from before the encoder/decoder split and was not used; the README recommends happy-new-year + HeartCodec-oss-20260123 with no commit named: 5858ca8 kept), torch 2.10.0, transformers 4.57.0,
torchtune 0.4.0, fp32 on CPU (`build/goldens-venv-heart`, `tools/goldens/setup-venv-heart.sh`). Weights: `HeartMuLa/HeartMuLa-oss-3B-happy-new-year@41d4faafc5bde6990bf8505daa70840fb3c4a3e7` (15.75 GB fp32),
`HeartMuLa/HeartCodec-oss-20260123@58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f` (6.64 GB fp32; the checkpoint holds the decoder and the 84 M-parameter SQ-Codec encoder in the same shards, so the encoder is not
separable by file: the converter drops its tensors), tokenizer + `gen_config.json` from `HeartMuLa/HeartMuLaGen@6f76e891c10ef8ae50fa6f2fb48fab783f3ce1d7`. (QMC 0.3 pinned other revisions of the same repos, 41f6fc68... /
f889dab...; these are the heads of the Hub today.) Goldens: `tools/goldens/heartmula_capture.py` -> `$QUANTUM_DEV_DATA/QMC/goldens/heartmula/` (165 MB). Swift: `Heart*.swift`; parts adapted from
`xocialize/mlx-heartmula-swift` are listed in `NOTICE`.

## What the reference does that a reading of the code does not tell
- The prompt is `[tags ids ; one MuQ slot ; lyrics ids]`: tags lower-cased and wrapped in `<tag>..</tag>`, lyrics lower-cased, BOS 128000 / EOS 128001 added when missing. The MuQ slot's embedding is `muq_linear(zeros(512))`,
  i.e. the bias alone; the CFG row replaces every text embedding (and that slot) with `unconditional_text_embedding`. So `muq_linear.weight` is never used and the converter drops it.
- A frame = backbone step at batch 2 (cond, uncond) -> `codebook0_head` -> CFG `uncond + (cond - uncond) * cfg` -> top-k sample; then the 3-layer local decoder is restarted per frame ([last hidden ; embed(c0)] at positions 0, 1, then one
  embedding at positions 2..7) -> `h @ audio_head[i-1]` for codebook i. Sampling is `argmax(softmax(top-k filtered logits / T) / q)`, `q ~ Exp(1)`. The song ends when any code of the *conditional* row is >= 8193; that frame is dropped.
  The loop runs `max_audio_length_ms // 80` frames after the first one (a request for 5 s = 63 frames = 5.04 s). QMC 0.3 passes cfg 3.0 (heartlib's own default is 1.5), top-k 50, T 1.0, default 120 s, cap 360 s.
- torchtune's `Llama3ScaledRoPE`: interleaved pairs, theta from `apply_scaling` (factor 32, low 1, high 4, old context 8192) done in torch fp32 with `Tensor.__rtruediv__` = reciprocal-then-multiply; the angle is `pos * theta` rounded to fp32. Host table, as ACE/SA3.
- HeartCodec: window 29.76 s = 372 frames, hop 320 frames, 104 latents (52 frames) of in-context carried from the previous window; codes shorter than a window or not on the hop grid are *repeated* (`cat(codes, codes)`) and cut;
  10 Euler steps with CFG 1.25 on `[x; x], [ctx; ctx], [0; mu]`; `t_span = linspace(0, 1, 11)` in fp32; the estimator is a 24 + 6 block adaLN-single Llama with interleaved RoPE over the whole head (base 10000, angles in the activation dtype);
  the SQ-Codec decoder rounds its input to a 1/9 grid (`torch.round(9 x) / 9`, half to even), every conv is causal except the first (k5, symmetric), the up-convs drop their last `stride` samples, stereo is the two 128-channel halves of the 256-channel latent
  decoded as a batch; windows are blended with a float64 `linspace(0, 1, 199680)` crossfade and the song is cut to `int(F / 12.5 * 48000)` samples.
- `zero_cond_embedding1` only reaches frames outside `latent_length`, which a 29.76 s window never has: dropped by the converter. The RVQ's EMA state (`cluster_size`, `embed_avg`, `initted`) and `project_in` are encoder-side: dropped.

## Findings from the goldens
- **The first codec golden was wrong.** `np32(t) = t.to(float32).contiguous().cpu()` returns the *same storage* for a fp32 CPU tensor and the reference overwrites its window audio in place with the crossfade: the recorded SQ output of window 0 was
  the blended samples (relL2 1.8e-2 against a correct decode; 11,387 samples above 1e-3, all in the two window edges, maxAbs 0.14). The recorder now copies; this is the same trap as the "recording hooks must copy" note of the parity skill. Found by slicing
  the error by time (one window edge of 40 slices), confirmed by running the reference twice and in float64 (swift 1.3e-6 from float64, the reference's own fp32 1.2e-6).
- **`round(9 x)` makes the end-to-end audio hypersensitive to 1e-6 latent noise.** Fixed 600 codes, fp32 everywhere: one latent of 380,928 lands within 4e-6 of a rounding tie, flips one grid step, and moves ~10 samples by up to 8e-3: the full decode is
  6.8e-4 relL2 from the reference although every block is 1e-6. The test therefore asserts the stitching and SQ-Codec over the reference's *own* latents at 5e-6 (measured 1.5e-6), and the full decode at 1e-3 with the flip count asserted <= 2.
  Consequence for the precision decision below: the audio distance of any lower precision is dominated by flips and is not a usable metric; the latents and the flip count are.
- HF tokenizer: `HeartMuLaGen` ships `tokenizer.json` without `tokenizer_config.json`; swift-transformers' `AutoTokenizer.from(modelFolder:)` throws `missingConfig`: `HeartTokenizer` builds the minimal config (`PreTrainedTokenizerFast`) itself. The 4 prompts' ids are equal to the reference.
- Backbone and local decoder both run at batch 2 (cond row, unconditional row); the two rows' logits are combined by CFG for every codebook and the one sampled token is repeated to both rows, so the two KV caches see the same codes and differ only in their text.

## Dtype contract
| Part | Dtype |
|---|---|
| LM weights in memory | bf16 (embeddings, norms, heads, projection; converted Linears 8 / 6 bit), activations bf16 (the reference's `heartmula_dtype`); fp32 compute is available for the tight parity tests (raw fp32 weights) |
| LM sampling: logits, CFG, top-k, softmax | fp32 |
| RoPE tables (LM, codec) | host fp32 as torch builds them |
| Codec weights | fp32 as shipped (weight norm folded in fp32), compute fp32 |
| Codec timestep sinusoid, Euler time arithmetic, crossfade | host fp32 / fp32 / float64 |
| MLX TF32 | `MLX_ENABLE_TF32` only matters on GPUs with the NAX matmul (M5); this M3 Ultra has none, so the fp32 codec ran without TF32 here whatever the variable says. **Not verified on NAX hardware**: xocialize found the fp32 codec needs `MLX_ENABLE_TF32=0` there. The engine does not set it (it would change the other families' numerics on M5, a decision this step does not take): open item for the app step / an M5 run. |

## Parity (fp32 compute unless noted; `HeartParityTests`, `HeartCodecParityTests`; lines in `build/agents/p7a/parity*.tsv`)
| Block | Reference | relL2 | Tolerance |
|---|---|---|---|
| Prompt ids, 4 prompts (+ MuQ index, length) | tokenizers | equal | exact |
| Backbone c0 logits (cond / uncond rows), 24 teacher-forced frames, 45-token prompt | torch fp32 CPU | 1.46e-6 | 1.5e-5 |
| Last hidden | | 2.25e-6 | 1.5e-5 |
| Local decoder logits cb 1..7 (cond / uncond rows) | | 2.06e-6 | 1.5e-5 |
| CFG-guided logits, all 24 x 8 sampled rows (prefill frame 2.6e-6) | | 5.45e-6 | 1.5e-5 |
| CFG combination on the recorded raw rows | | 0 | 1e-6 |
| `sample_topk` replay: recorded guided logits + recorded exponential draws -> recorded token, 192 positions | | 0 wrong | exact |
| Free-running generation with the recorded draws (the Swift logits choose the tokens), 24 frames | | 0 differing codes of 192 | exact |
| End-token rule (id 8195 at frame 5, codebook 3 -> 5 frames kept), cap rule (1 + maxFrames) | | equal | exact |
| bf16 weights + compute vs fp32 reference (guided / c0 / cb1-7 / last hidden) | yardstick: the reference's own bf16 run | 2.22e-2 / 6.93e-3 / 8.35e-3 / 9.55e-3 vs 2.11e-2 / 6.48e-3 / 7.78e-3 / 9.37e-3 | 1.5 x the yardstick |
| RVQ dequantisation (60 frames) / `cond_feature_emb` | | 1.2e-7 / 7.0e-7 | 1e-6 |
| Flow estimator, steps 1 and 6, windows 0 and 1 (CFG batch of 2) | | 1.1e-6 .. 1.3e-6 | 2e-5 |
| 10-step CFG solve, window 0 (no in-context) / window 1 (104 in-context latents) | | 1.2e-6 / 1.2e-6 | 2e-5 |
| SQ-Codec decoder, window 0 | | 1.24e-6 | 1e-5 |
| SQ-Codec + crossfade + cut over the reference's latents, 2 windows; crossfade region alone | | 1.5e-6; 1.2e-6 | 5e-6 |
| Full decode of 600 codes (2 windows, chained in-context), one rounding-tie flip | | 6.8e-4 | 1e-3, flips <= 2 |
| Codec cancel: boundary of window 1 (window 0 = 10 Euler steps, window 1 none), mid-window (before step 4) | | as expected | exact |
Not asserted: token-level reproduction of a *torch* song from a seed (torch's `exponential_` stream is not MLX's; the draws are injected in the tests), audio quality.

## Convert rules, measured (`HeartQuantMeasureTests`, opt-in `QMC_HEART_MEASURE=1`; `build/agents/p7a/measure.tsv`)
Affine, group 64, 8 or 6 bits (4 accepted, never a default); weights are cast to bf16 first, `scales` / `biases` stored bf16.

| LM candidate (teacher-forced 24 frames, bf16 compute, vs fp32 goldens) | GB | guided | c0 | cb 1-7 | last hidden |
|---|---|---|---|---|---|
| reference's own bf16 (yardstick) | | 2.108e-2 | 6.48e-3 | 7.78e-3 | 9.37e-3 |
| 8 bit, the 31 layers' Linears (chosen) | 4.94 | 2.450e-2 | 8.57e-3 | 1.017e-2 | 1.242e-2 |
| 8 bit + `projection` | 4.93 | 2.458e-2 | 8.57e-3 | 1.037e-2 | 1.242e-2 |
| 8 bit + heads (codebook 0 + the seven) | 4.75 | 2.456e-2 | 8.63e-3 | 1.031e-2 | 1.242e-2 |
| 8 bit + both | 4.74 | 2.464e-2 | 8.63e-3 | 1.050e-2 | 1.242e-2 |
| 6 bit, the 31 layers' Linears (chosen) | 4.16 | 3.975e-2 | 1.702e-2 | 2.323e-2 | 2.767e-2 |
| 6 bit + heads | 3.92 | 3.995e-2 | 1.733e-2 | 2.373e-2 | 2.767e-2 |
8 bit sits 1.16x above the reference's own bf16 distance, 6 bit 1.9x. `projection`, `codebook0_head` and the seven audio heads cost +0.6..3 % error for 0.2 GB (4 %): left bf16, they are the last matmuls before the sampler.
Embeddings (text 0.79 GB, audio 0.40 GB), norms, `unconditional_text_embedding` and the MuQ bias stay bf16. The stacked `audio_head` `[7, 3072, 8197]` is stored as seven Linears `audio_heads.i.weight` `[8197, 3072]`.

| Codec candidate (fp32 compute unless noted) | GB | estimator steps 1/6, two windows | window latents | grid flips of 380,928 |
|---|---|---|---|---|
| reference bf16 (yardstick) | | 8.3e-3 / 3.0e-2, 8.8e-3 / 2.3e-2 | 5.57e-2, 5.06e-2 | 35,862 |
| reference fp16 | | 7.2e-4 / 1.7e-3, 8.1e-4 / 1.5e-3 | 3.33e-3, 3.19e-3 | 2,387 |
| fp32 stored (**chosen**) | 6.29 | 1.1e-6 / 1.3e-6, 1.1e-6 / 1.3e-6 | 1.2e-6, 1.2e-6 | 1 |
| bf16 stored, fp32 compute | 3.32 | 2.2e-3 / 2.3e-3, 2.2e-3 / 2.3e-3 | 3.98e-3, 3.69e-3 | 3,004 |
| bf16 stored, bf16 compute | 3.32 | 2.8e-3 / 3.3e-3, 2.8e-3 / 3.2e-3 | 4.71e-3, 4.36e-3 | 3,573 |
| 8 bit Linears | 2.04 | 2.3e-3 / 2.9e-3, 2.4e-3 / 2.9e-3 | 6.76e-3, 6.52e-3 | 5,121 |
| 6 bit Linears | 1.71 | 2.8e-3 / 5.8e-3, 3.5e-3 / 6.1e-3 | 1.76e-2, 1.76e-2 | 12,964 |
Decision: **the codec stays fp32 on disk and in compute** (6.29 GB; the encoder's 0.34 GB is dropped). The brief's bar ("bf16 only if equal within the reference's own bf16 distance") is met by bf16 storage (latents 14x inside the reference's bf16, 0.8 % of the grid values
flipped against the reference's 9.4 %, about the reference's fp16 level), but that bar only says it is not worse than torch bf16, which the authors call audibly degraded (README) and which this step cannot judge by ear or claim anything about. The saving it would
buy is 3 GB of disk and of codec-stage memory. The measurement is kept so the owner can take it: converting the estimator Linears to bf16 is `HeartRules.estimatorBF16` (one flag, plus the `weightDType` the layout reports), the loader and every test already handle it.
Nothing is quantized in the codec (8 bit moves the latents 1.7x more than bf16 storage, 6 bit 4.4x).

## Quantized parity (`HeartQuantParityTests`; converted `fixtures/heart-<bits>/{lm,codec}` vs the fp32 goldens, bf16 compute, same 24 frames)
Bounds = 1.5 x the measured value of that bit width, rounded up to two significant digits: 8 bit guided 2.450e-2 -> 3.7e-2, c0 8.568e-3 -> 1.3e-2, cb1-7 1.017e-2 -> 1.6e-2, last 1.242e-2 -> 1.9e-2;
6 bit 3.975e-2 -> 6.0e-2, 1.702e-2 -> 2.6e-2, 2.323e-2 -> 3.5e-2, 2.767e-2 -> 4.2e-2. Also asserted: 6 bit is further from the reference than 8 bit for every quantity (a loader that ignored the bit width would pass the bounds);
the converted 8-bit layer Linear equals quantizing the raw weight at load bit for bit (packed words, scales, biases); the converted codec's estimator / SQ-Codec outputs equal the raw codec's exactly (0); the folded weight-norm conv equals `g v / ||v||`
(host Double check, 1e-5) and the stored value equals the loader's fold (0); the head split is the bf16 transpose (0).

## Serving, residency, footprints
Protocol: PROTOCOL.md change 10. **Residency measured, not assumed**: LM 8 bit (5.37 GB MLX peak with the prompt pass and a KV cache of 376 frames) and the fp32 codec (10.48 GB MLX peak at 30 s: 6.3 GB of weights + the SQ-Codec's activations over
a whole 29.76 s window) *do* fit together on this 96 GB Mac, but resident together they peak at 15.43 GB MLX / 15.6-15.9 GB footprint against 10.5 / 10.8-10.9 GB when the LM is released before the codec loads, for the same wall time (17.8 s vs 18.0 s at 30 s; the codec
loads in 0.23 s from the page cache, the LM in 0.2 s). Sequential is the default (`HeartResidency.sequential`; `QMC_HEART_RESIDENCY=coexist` exists for the measurement only). An earlier version showed identical footprints for both: a `let model` in `render` kept the LM
alive through the codec stage; the stage peaks (`heartmula take ...` line on stderr) exposed it. Measured on the way: LM 376 frames in 7.5 s (50 frames/s with CFG = 4.0x real time), codec window 9.6 s for 29.8 s of audio.
`tools/bench/footprints.sh --family heartmula` -> `tools/bench/footprints-heartmula.json` (release build, M3 Ultra 96 GB, fresh engine process, weights page-cache warm, seed 1234, one take):
| bits | lm on disk | codec on disk | convert wall (lm + codec) / peak footprint | 30 s: wall / peak footprint | 120 s: wall / peak footprint (audio written) | 30 s resident together |
|---|---|---|---|---|---|---|
| 8 | 4.94 GB | 6.29 GB | 8.2 s / 8.42 GB | 18.0 s / 10.77 GB | 32.9 s / 10.92 GB (70.9 s: the model ended the song) | 17.8 s / 15.64 GB |
| 6 | 4.16 GB | 6.29 GB | 8.2 s / 8.65 GB | 17.1 s / 10.92 GB | 51.8 s / 10.89 GB (120.1 s) | |
The footprint is the codec stage's (weights + SQ-Codec activations over a whole window, identical for 30 s and 120 s). Chunking the SQ-Codec over time would lower it (it is causal); not done: the reference decodes whole windows and this step ports, it does not redesign. A 24 GB Mac has ~10.9 GB.
The 8-bit LM ended the 120 s request at 70.9 s by itself; the 6-bit one ran to the cap: whether 8 bit ends songs early more often than 6 bit is not something one seed can say (the research inventory quotes xocialize on the 8-bit LM overrunning the length cap about twice as often, unverified here; one seed, one prompt: the opposite). Not claimed.

## Mutation
`HeartFlavor.scaleFactor` 32 -> 8 (Llama-3 RoPE scaling): `testLMFP32TeacherForcedSamplerAndEOS` fails (guided logits 5.17e-4, c0 2.11e-4, last hidden 2.97e-4 against 1.5e-5); the cb1-7 logits and the bf16 test do not see it (the local decoder only sees positions 0..7; the bf16 bound is 2e-2). Reverted by restoring the saved copy, `diff` empty (`build/agents/p7a/mutation.log`).

## Not done
Reference-audio (MuQ) conditioning, 3B-RL (dropped by plan D9), the codec encoder, an SQ-Codec time-chunked decode (memory), `MLX_ENABLE_TF32` on NAX GPUs (unverifiable here), a seed-compatible RNG with torch (impossible: different streams).

## P7c: the codec is loaded at the dtype it is stored in, and is shared by every LM precision
Two defects of P7a/P7b, confirmed by reading and by measurement. (1) `HeartWeightLayout.converted` set `codecWeightDType: mc.bits > 0 ? .bfloat16 : .float32` with `mc.bits` = the LM precision the converter had stamped on the codec, while the
converter stores the codec fp32: every converted codec (the product path, `HeartServeTests`, the footprints JSON, the P7b e2e takes) ran with its estimator weights rounded to bf16, contrary to "the codec stays fp32" above. The P7a parity
tests did not see it: `HeartCodecParityTests` loads the raw snapshot and `testConvertedCodecEqualsRawCodec` passes `.float32` explicitly. Measured through the product path with the old rule (mutation, below): latents 3.8e-3 / 4.0e-3 relL2
from the reference (fp32: 1.2e-6 / 1.3e-6), 3,203 grid flips (fp32: <= 1), full decode 5.0e-2 (fp32: 6.8e-4). The LM parity is unaffected (the LM is bf16 by design). (2) The codec was tied to an LM precision (equal-bits check, stamped bits), so one
codec could not serve the 8- and the 6-bit LM.
Fix: the codec manifest carries `bits: 0` + `estimatorDType`; the layout takes the dtype from it; the equality check is gone; an old codec manifest is refused (PROTOCOL.md change 11). Witnesses: `testConvertedCodecIsLoadedAtItsStoredFP32AndDecodesLikeTheRawSnapshot`
(layout dtype, loaded estimator / condition weights are float32, latents <= 2e-5 and <= 2 flips against the raw-snapshot goldens, for the codec next to an 8- and a 6-bit LM) and `testOneCodecPairsWithEveryLMAndAnOldCodecManifestIsRefused`.
The mutation `codecWeightDType: ml.bits > 0 ? .bfloat16 : codecDType` fails the first (numbers above); the literal old rule `mc.bits > 0 ? ...` is inert now, since the manifest stamps 0.
Footprints re-measured with the fixed loader (`tools/bench/footprints.sh --family heartmula`; old = 0.6.0 numbers with the bf16-loaded codec, in brackets): the codec is the same 6.29 GB on disk, but resident as fp32 its stage peaks at
13.83 / 13.84 GB at 30 s and 13.68 / 13.86 GB at 120 s (8 / 6 bit) [10.77 / 10.92 and 10.92 / 10.89]; 30 s resident together (8 bit) 18.77 GB [15.64]; 30 s wall 15.7 s / 16.6 s [18.0 / 17.1]; convert and disk sizes unchanged.
The app's recommendation (`ModelSource.recommendedVariant`, `Footprints.swift`; the install sheet this was written for is gone) uses the new peaks (a 24 GB Mac still gets 8 bit: 13.68 + 8 headroom; 16 GB does not fit). The PORT-NOTES P7a footprint table above is the 0.6.0 measurement and is superseded by these numbers.

# MiniMax Music 3 (B1-B9)

Reference: diffusers modular pipeline @ dafe3733 (`.hermes/plans/research-minimax-mlx.md`); goldens `$QUANTUM_DEV_DATA/QMC/goldens/minimax3` (CPU fp32, `tools/goldens/minimax_capture.py`). Per-lot reports: `build/agents/minimax-{b1b2,b3b4,b5b6,b7b9}/REPORT.md`.

## Pipeline and precisions
- Stages never overlap: LM + depth decoder (plan) -> condition encoder + DiT (diffuse) -> vocoder (decode); only the frame hiddens and the latents cross a boundary. Product compute is bf16 for LM, depth decoder and DiT; the condition encoder, the Euler arithmetic and the vocoder are fp32.
- bf16 DiT on the raw fp32 weights, velocity rms vs the fp32 goldens as a multiple of the reference's own bf16-vs-fp32 distance (12 witnesses: cond / uncond, two windows, steps 0 / 15 / 29): 0.986 - 1.007. The LM and depth decoder in bf16 are <= 1.1x (B3/B4 report). Same-seed 10 s render, bf16 vs fp32 compute: 43 s vs 98 s (plan 14 s vs 64 s, diffuse 26 s vs 31 s), both clean (no NaN, rms 0.12 / 0.07).
- No windowed or chunked vocoder is needed: the largest window (689 latents) peaks at 8.5 GB MLX in the decode stage.

## MiniMax Music 3 quantization (`MiniMaxRules`, `MiniMaxQuantTests`)
Measured on the converted folders against the CPU fp32 goldens, teacher-forced (24 AR iterations of `ar_twowin`; DiT velocity at steps 0 / 15 / 29, both windows, cond and uncond). "x" = the module's error as a multiple of the reference's own bf16-vs-fp32 distance (`bf16.safetensors`); weight-only = fp32 compute on the quantized weights.
| module | 8 bit | 6 bit | 4 bit | rule |
|---|---|---|---|---|
| LM layers, hidden / logits (weight-only) | 1.19x / 1.18x | 3.2x / 3.1x | 10.8x / 8.1x | variant's bits |
| depth decoder layers, hidden / logits (weight-only) | 0.49x / 0.20x | 1.5x / 0.63x | 6.4x / 2.6x | **8 bits in every variant** (`depthMinBits`); its hidden states condition the DiT and its codes are sampled; shared by the variants |
| DiT blocks, velocity (weight-only, worst of 12) | 0.29x | 0.80x | 3.3x | variant's bits, **never below 6** (`ditMinBits`) |
Not quantized: embeddings, `lm_head` (sliced to the 16 385 rows the sampler can see: exact), norms, q/k-norm, the depth decoder's residual table, projection, position table and heads (bf16); the DiT's norms, biases, time embedding, 1x1 convs and `proj_in` / `proj_out` (fp32); the condition encoder and the vocoder (fp32, weight norm folded at load).
The F64 tensor the vocoder note of B6 mentions is in the GOLDEN `vocoder.safetensors`, not in the model's `vocoder/` (header scan: 121 x F32); the converter still reads F64 and rounds it to fp32.
Product (bf16 compute, quantized weights) rms vs the fp32 goldens, the bounds of `testQuantizedParityBounds` (= 1.5x these): LM hidden / logits q8 0.0294 / 0.0795, q6 0.0639 / 0.1624, q4 0.2115 / 0.4375 (the reference's bf16: 0.0195 / 0.0538); DiT worst velocity at steps 0 / 15 / 29: q8 0.0228 / 0.0425 / 0.0379, q6 and q4 0.0257 / 0.0531 / 0.0457 (4-bit DiT would be 0.053 / 0.138 / 0.116); depth q8 0.0056 / 0.0182 (the reference's bf16: 0.0081 / 0.0543).
`testConverterEqualsQuantizeAtLoad`: the converted packed weights, scales and biases of five Linears (LM, depth, DiT) equal `quantized(raw)` bit for bit and give identical products; embeddings, norms, the sliced head, the DiT's fp32 tensors and the shared parts equal the raw bytes.
q4 is lossy in the language model (10x the reference's own bf16 rounding in the hidden state): kept because the owner asked for it. Listening proxies of its renders: the 30 s song (seed 100) had far more energy above 16 kHz than the other variants (1e-3 vs <= 4e-6, centroid 5.7 kHz) and a 120 s song with other lyrics did not (2.4e-5, centroid 2.2 kHz); the LM changes the whole song, so the cause is not isolated and the owner should listen.

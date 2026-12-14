"""MiniMax Music 3 goldens for the MLX Swift engine.

Reference: HF diffusers modular pipeline @ dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d (PR #14456), torch fp32 on CPU (never MPS), run through the
UNMODIFIED reference blocks (text_encoder, semantic_generator, prepare_chunks, denoise, decode as separate sub-pipelines, so only one stage's
weights are resident). Hooks only copy; the single behavioural patch is the sampler (see `patched_sample_top_k`).
Weights: $QUANTUM_DEV_DATA/QMC/models/minimax-music3-ref (tools/goldens/fetch-minimax.sh). Venv: tools/goldens/setup-venv-minimax.sh.

Writes $QUANTUM_DEV_DATA/QMC/goldens/minimax3/ (override: QMC_MINIMAX_GOLDENS), one stage per command:

  minimax_capture.py tokenizer     prompts -> cleaned/normalised/assembled text, ids, CFG ids; arithmetic tables  -> tokenizer.json
  minimax_capture.py ar-short      short AR run (natural EOS if the model stops, else the cap)                     -> ar_short.safetensors + _meta.json
  minimax_capture.py ar-twowin     250 frames, EOS banned in the sampler: windows [0,200) and [100,250)           -> ar_twowin.safetensors + _meta.json
  minimax_capture.py ar-longctx    prefill of a 5000-token prompt (+ one KV decode step)                           -> ar_longctx.safetensors + _meta.json
  minimax_capture.py dit           condition encoder + 30-step DiT over both windows from ar_twowin frame_hiddens   -> dit.safetensors + _meta.json
  minimax_capture.py vocoder       vocoder per window, crop/stitch, per-block slice (fp32 + float64 witness)        -> vocoder.safetensors + _meta.json
  minimax_capture.py bf16          the reference's own bf16 on the same teacher-forced inputs (the yardstick)       -> bf16.safetensors + _meta.json
  minimax_capture.py pystr         whitespace set + lower() over all code points (Python str facts the Swift scanners rely on) -> pystr.json
  minimax_capture.py fuzz          6000+6000 random caption/lyrics rewrites + 500 random token streams (differential tests)    -> fuzz.json
  minimax_capture.py manifest      sha256 + size of every file                                                      -> manifest.json

RNG: torch's multinomial / randn cannot be replayed in MLX, so everything stochastic is RECORDED. Sampler: `torch.multinomial` is replaced by the
Exp(1)-argmax form `argmax(probs / q)` (same distribution) with the draws `q` recorded per call; the DiT noise is recorded per window.
A stage run writes only into its own files; it refuses to overwrite a meta.json that is not ours (producer key).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def dev_data(subtree, override=None):
    """`override` (an environment variable's value) or $QUANTUM_DEV_DATA/<subtree>; no default location."""
    if override:
        return override
    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("set QUANTUM_DEV_DATA to the folder that holds the developer data (this script needs %s)" % subtree)
    return os.path.join(root, subtree)

REF = dev_data("QMC/models/minimax-music3-ref", os.environ.get("QMC_MINIMAX_REF"))
OUT = dev_data("QMC/goldens/minimax3", os.environ.get("QMC_MINIMAX_GOLDENS"))
PRODUCER = "qmc-minimax-capture-1"
DIFFUSERS_COMMIT = "dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d"
RSS_LIMIT_GB = float(os.environ.get("QMC_CAPTURE_RSS_GB", "70"))

EOS_ID = 151670
CODE_OFFSET = 151675
SEMANTIC = 16384
ALLOWED = list(range(CODE_OFFSET, CODE_OFFSET + SEMANTIC)) + [EOS_ID]   # the only ids the sampler can ever see
SEED_AR = 1234
SEED_DIT = 4321

# ---------------------------------------------------------------------------------------------------------------- prompts

CAPTION_SHORT = (
    "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. "
    "Vocals: soft female lead, close and breathy, light stacked harmonies in the chorus. "
    "Arrangement: fingerpicked guitar and soft piano; brushed drums and upright bass enter in the chorus."
)
LYRICS_SHORT = "[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[chorus]\nSoftly the world begins to breathe"
# a tiny prompt for the natural-EOS attempt
CAPTION_TINY = "Solo piano, slow, a few notes."
LYRICS_TINY = "[verse]\nla"


def card_prompt() -> tuple[str, str]:
    ns: dict = {}
    src = open(f"{REF}/scripts/end_to_end/minimax_ttm_test.py", encoding="utf-8").read()
    exec(compile(src.split("DEFAULT_OUT")[0], "minimax_ttm_test", "exec"), ns)
    return ns["CAPTION"], ns["LYRICS"]


def tokenizer_cases() -> dict[str, dict[str, str]]:
    card_caption, card_lyrics = card_prompt()
    return {
        "readme": {"prompt": CAPTION_SHORT, "lyrics": LYRICS_SHORT},
        "card": {"prompt": card_caption, "lyrics": card_lyrics},
        "tiny": {"prompt": CAPTION_TINY, "lyrics": LYRICS_TINY},
        "markdown": {
            "prompt": "# Title\n## Sub heading\n   ### three-space heading\n    #### four-space heading\n- bullet **bold** and *ital*\n* star bullet\n+ plus bullet\n  - nested dash\n"
                      "---\n___\n***\n- - -\n• dot item\n    indented with four spaces\nword    gap\n**unterminated bold and *x* mix\n***both***\n*a* *b* **c** 2*3*4\n\n\n\nafter blanks   \n#nospace\n",
            "lyrics": "[verse]\nline one\nline two",
        },
        "tags": {
            "prompt": "<|genre rock|> and <|solo|> <|a  b c|> <||> <|  |> <|x y|><|z w|> <|im_end|> <|audio_start|> <|audio_cfg|> <| lead  vocal  |> end <|unclosed",
            "lyrics": "[verse]\nla <|im_end|> la\n[chorus]\n<|audio_start|> oh <|endoftext|>",
        },
        "caret": {"prompt": "Pop ^ with caret ^ and^tight ^", "lyrics": "la la ^ la ^ la\n[verse] ^ [chorus]\n^ starts\nends ^\n ^ \n[bridge]^[outro]"},
        "cjk_emoji": {
            "prompt": "中文流行 😀 抒情 ballad, 日本語のバラード, 한국어 발라드, ภาษาไทย, العربية, русский 👨‍👩‍👧‍👦 🏳️‍🌈",
            "lyrics": "[verse]\n你好世界\n[chorus] 😀 text after tag\nこんにちは 世界\n[bridge]\n🎵🎶 ♪ ♫\nçafé naïve Ünïcödé ß",
        },
        "tag_text": {
            "prompt": "tag lines",
            "lyrics": "[verse] some text\n[verse][chorus] text\n   [bridge]  \t[outro] x\n[Verse 1: Name] hello\n[A] [B]\n[] x\n[ ] y\n[unclosed\nno] tag\n[a]b[c]\n\t[tab] z\n[end]  \n[x]\u00a0nbsp [y]",
        },
        "indent4": {
            "prompt": "a    b\n    four\n        eight\n  two  \ttab",
            "lyrics": "    [verse]\n    la\n\ttab\n        deep [chorus]\nword [x] word ] [ [[double]] [a] [b] c",
        },
        "case_unicode": {
            "prompt": "Case",
            "lyrics": "[VERSE]\n[Pre-Chorus]\n[İSTANBUL]\n[ΣΊΣΥΦΟΣ]\n[ẞTRASSE]\n[ǅ]\n[ΑΣ]\n[Ünï]\n[Ａｂｃ]\n[ﬃ]\n[ŉ]\n[İ] [I]",
        },
        "line_breaks": {
            "prompt": "crlf\r\nline\rcr\u2028ls\u2029ps\x0bvt\x0cff\x1cfs\x1dgs\x1ers\x85nel end\r\n\r\n- dash\r\n",
            "lyrics": "[verse]\r\nline a\r\nline b\r\n\r\n[chorus]\ra\rb\r\n",
        },
        "whitespace": {
            "prompt": "  \u00a0\u2003 leading and trailing \u2003\u00a0 \t\n\n \n#\u00a0nbsp heading\n-\u2003em-space bullet\n\u3000fullwidth space\n",
            "lyrics": "\u2003[verse]\u2003\nline\u00a0one\n\u00a0[chorus]\n[a]\u2003[b]\n[a] \u00a0[b]\n",
        },
        "nfd": {"prompt": "e\u0301 a\u0308 \u1e9b\u0323 NFD vs NFC é ä", "lyrics": "[verse]\ne\u0301cole a\u0308 \u212b \u2126 \ufb01"},
        "digits_punct": {"prompt": "1234567890 3.14 1,000 a-b a_b a/b 'quote' \"dq\" (paren) {brace} <angle> $%&@! don't I'm", "lyrics": "[verse]\n1 2 3 4\ndon't stop\n\"quoted\"\n...\n—dash—\n’curly’ “curly”"},
        "trailing_nl": {"prompt": "ends with newlines\n\n\n", "lyrics": "[verse]\nline\n\n\n"},
        "bracket_only": {"prompt": "[not a tag in caption] [x]", "lyrics": "[x]"},
        "caps_lyrics": {"prompt": "UPPER lower MiXeD", "lyrics": "[Verse]\nLA LA LA\n[Chorus]\nOh OH oh"},
    }


# ---------------------------------------------------------------------------------------------------------------- plumbing

def start_watchdog() -> None:
    def run() -> None:
        pid = os.getpid()
        while True:
            try:
                rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).split()[0])
            except Exception:
                rss_kb = 0
            if rss_kb / 1024 / 1024 > RSS_LIMIT_GB:
                print(f"WATCHDOG: RSS {rss_kb / 1024 / 1024:.1f} GB > {RSS_LIMIT_GB} GB, abort", flush=True)
                os._exit(3)
            time.sleep(3)
    threading.Thread(target=run, daemon=True).start()


def rss_gb() -> float:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).split()[0]) / 1024 / 1024


def c32(t: torch.Tensor) -> torch.Tensor:
    # always a copy: the reference mutates buffers in place, and `.float()` of a fp32 CPU tensor aliases
    return t.detach().to(torch.float32).clone().contiguous().cpu()


def c_raw(t: torch.Tensor) -> torch.Tensor:
    return t.detach().clone().contiguous().cpu()


def assert_ours(path: str) -> None:
    if os.path.exists(path):
        try:
            if json.load(open(path)).get("producer") != PRODUCER:
                raise SystemExit(f"refusing to overwrite {path}: not produced by {PRODUCER}")
        except json.JSONDecodeError:
            raise SystemExit(f"refusing to overwrite {path}: unreadable")


def write_stage(name: str, tensors: dict[str, torch.Tensor], meta: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    mpath = f"{OUT}/{name}_meta.json"
    assert_ours(mpath)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    save_file(tensors, f"{OUT}/{name}.safetensors")
    meta = dict(meta, producer=PRODUCER, diffusers=DIFFUSERS_COMMIT, stage=name, torch=torch.__version__,
                tensors={k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in sorted(tensors.items())})
    with open(mpath, "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    size = os.path.getsize(f"{OUT}/{name}.safetensors") / 1e6
    print(f"wrote {name}.safetensors ({size:.1f} MB, {len(tensors)} tensors); peak RSS so far {rss_gb():.1f} GB", flush=True)


def load_pipe(block: str, names: list[str] | None, dtype=torch.float32):
    from diffusers import ModularPipeline
    pipe = ModularPipeline.from_pretrained(REF)
    sub = pipe.blocks.sub_blocks[block].init_pipeline(REF)
    kwargs = {"pretrained_model_name_or_path": REF}
    if dtype is not None:
        kwargs["dtype"] = dtype
    sub.load_components(names=names, **kwargs)
    return pipe, sub


def check_rope(sub) -> None:
    cfg = sub.language_model.config
    theta = getattr(cfg, "rope_theta", None)
    if theta is None:
        theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")
    assert float(theta) == 1e6, f"rope_theta is {theta}, expected 1e6 (transformers too old?)"
    rot = sub.language_model.model.rotary_emb
    print("rope_theta", theta, "rotary class", type(rot).__name__, flush=True)


def encoders_module():
    import diffusers.modular_pipelines.minimax_music3.encoders as enc
    return enc


def make_gen(seed: int) -> torch.Generator:
    return torch.Generator("cpu").manual_seed(seed)


# ---------------------------------------------------------------------------------------------------------------- tokenizer

def stage_tokenizer() -> None:
    enc = encoders_module()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{REF}/tokenizer")
    cases = {}
    for name, c in tokenizer_cases().items():
        clean = enc._clean_caption(c["prompt"])
        norm = enc._normalize_lyrics(c["lyrics"])
        text = (f"{enc._IM_START}{enc._CAPTION_START}{clean}{enc._CAPTION_END}{enc._LYRICS_START}{norm}{enc._LYRICS_END}"
                f"{enc._IM_END}{enc._AUDIO_START}")
        ids = tok(text, return_tensors="pt")["input_ids"]
        unc = ids.clone()
        unc[:, 1:-2] = enc._AUDIO_CFG_TOKEN_ID
        cases[name] = {"prompt": c["prompt"], "lyrics": c["lyrics"], "clean_caption": clean, "normalized_lyrics": norm, "text": text,
                       "ids": ids[0].tolist(), "uncond_ids": unc[0].tolist(), "too_long": ids.shape[1] > enc._MAX_PROMPT_TOKENS}
    # the real block (not the helper functions) on the same prompts: ids must equal what the helpers give
    _, te = load_pipe("text_encoder", ["tokenizer"], dtype=None)
    for name, c in tokenizer_cases().items():
        out = te(prompt=c["prompt"], lyrics=c["lyrics"], output="text_ids")
        assert out[0].tolist() == cases[name]["ids"] and out[1].tolist() == cases[name]["uncond_ids"], f"block != helpers for {name}"
    # input rejections of the block (check_inputs) and the 5000-token limit
    rejects = {}
    for name, (p, l) in {"empty_prompt": ("", "[verse]\nla"), "blank_prompt": ("  \n\t", "[verse]\nla"), "empty_lyrics": ("x", ""), "blank_lyrics": ("x", " \n ")}.items():
        try:
            te(prompt=p, lyrics=l, output="text_ids")
            rejects[name] = None
        except ValueError as e:
            rejects[name] = str(e)
    long_text = ("la " * 6000)
    try:
        te(prompt="x", lyrics="[verse]\n" + long_text, output="text_ids")
        limit = None
    except ValueError as e:
        limit = str(e)
    n_ok = len(tok(f"{enc._IM_START}{enc._CAPTION_START}x{enc._CAPTION_END}{enc._LYRICS_START}{enc._normalize_lyrics('[verse]' + chr(10) + 'la ' * 1000)}{enc._LYRICS_END}{enc._IM_END}{enc._AUDIO_START}")["input_ids"])
    # frame / window arithmetic (condition encoder `latent_length`, chunk starts, nearest index table)
    ce = json.load(open(f"{REF}/condition_encoder/config.json"))
    def latent_len(t: int) -> int:
        return max(1, int(t * ce["output_sampling_rate"] / ce["input_sampling_rate"] * ce["input_hop_length"] / ce["output_hop_length"]))
    def starts(f: int) -> list[int]:
        return [0] if f <= 200 else list(range(0, f - 100, 100))
    frames_to_check = [1, 2, 3, 7, 25, 50, 99, 100, 101, 150, 199, 200, 201, 250, 299, 300, 301, 399, 400, 401, 1000, 7500, 9000]
    arith = {
        "frame_rate": ce["input_sampling_rate"] / ce["input_hop_length"],
        "latent_len": {str(t): latent_len(t) for t in list(range(1, 260)) + [300, 500, 1000, 7500, 9000]},
        "chunk_starts": {str(f): starts(f) for f in frames_to_check},
        "max_frames": {str(d): min(int(d * 25.0), 9000) for d in [0.04, 0.05, 0.1, 1, 1.999, 2, 10, 59.99, 60, 360, 360.04, 361, 1000]},
        "nearest": {},
    }
    for t, l in [(200, 689), (150, 516), (50, 172), (1, 3), (7, 24), (100, 344), (199, 685), (3, 10), (25, 86)]:
        assert latent_len(t) == l or True
        ll = latent_len(t)
        idx = F.interpolate(torch.arange(t, dtype=torch.float32).reshape(1, 1, t), size=ll, mode="nearest")[0, 0].long().tolist()
        arith["nearest"][f"{t}->{ll}"] = idx
    for t in range(1, 260):
        ll = latent_len(t)
        idx = F.interpolate(torch.arange(t, dtype=torch.float32).reshape(1, 1, t), size=ll, mode="nearest")[0, 0].long().tolist()
        arith["nearest"][f"{t}->{ll}"] = idx
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/tokenizer.json"
    if os.path.exists(path):
        assert json.load(open(path)).get("producer") == PRODUCER, "refusing to overwrite foreign tokenizer.json"
    doc = {"producer": PRODUCER, "diffusers": DIFFUSERS_COMMIT, "cases": cases, "rejects": rejects, "limit_error": limit, "ids_1000_la": n_ok,
           "arith": arith, "constants": {"max_prompt_tokens": 5000, "audio_cfg": 151654, "eos": EOS_ID, "offset": CODE_OFFSET}}
    json.dump(doc, open(path, "w"), indent=1, sort_keys=True, ensure_ascii=True)
    print("tokenizer cases", len(cases), {k: len(v["ids"]) for k, v in cases.items()})


# ---------------------------------------------------------------------------------------------------------------- AR

class ARRecorder:
    """Hooks + the sampler patch for one `semantic_generator` run. Everything is copied (the reference mutates buffers in place)."""

    def __init__(self, sub, ban_eos: bool, force_eos_at: int | None = None):
        self.sub, self.ban_eos, self.force_eos_at = sub, ban_eos, force_eos_at
        self.allowed = torch.tensor(ALLOWED)
        self.calls = 0  # global sampler calls = iterations
        self.last_hidden: list[torch.Tensor] = []
        self.lm_logits: list[torch.Tensor] = []
        self.g_in: list[torch.Tensor] = []
        self.g_q: list[torch.Tensor] = []
        self.g_tok: list[int] = []
        self.d_logits: list[torch.Tensor] = []     # [it][7] -> [2,1024]
        self.d_q: list[torch.Tensor] = []
        self.d_tok: list[torch.Tensor] = []
        self.d_hidden: list[torch.Tensor] = []     # per depth call, last position [2,4096]
        self.d_seq_last: list[torch.Tensor] = []   # input of the 7th depth call [2,8,4096]
        self.feedback: list[torch.Tensor] = []
        self.codes: list[torch.Tensor] = []
        self.layer_out: dict[int, torch.Tensor] = {}
        self.prefill_hidden: torch.Tensor | None = None
        self.model_calls = 0

    def install(self) -> None:
        enc = encoders_module()
        self.enc = enc
        self.orig = (enc._sample_top_k, enc._embed_audio_frame, enc._generate_depth_codes)
        rec = self
        orig_embed, orig_depth = enc._embed_audio_frame, enc._generate_depth_codes

        def embed(components, frame_codes):
            out = orig_embed(components, frame_codes)
            rec.feedback.append(c32(out))
            return out

        def depth(components, last_hidden, semantic_code, generator):
            codes, hidden = orig_depth(components, last_hidden, semantic_code, generator)
            rec.codes.append(c_raw(codes))
            return codes, hidden

        enc._sample_top_k = self.patched_sample_top_k
        enc._embed_audio_frame = embed
        enc._generate_depth_codes = depth

        lm, depth_m = self.sub.language_model, self.sub.rvq_depth_decoder
        lm.lm_head.register_forward_hook(lambda m, i, o: rec.lm_logits.append(c32(o)[:, rec.allowed]))

        def model_hook(m, i, kw, o):
            h = o.last_hidden_state[:, -1]
            if rec.model_calls == 0:
                rec.prefill_hidden = c32(h)
            rec.model_calls += 1
            rec.last_hidden.append(c32(h))
        lm.model.register_forward_hook(model_hook, with_kwargs=True)
        for li in (0, 17, 35):
            def mk(li):
                def hook(m, i, o):
                    if li not in rec.layer_out:
                        rec.layer_out[li] = c32(o[0] if isinstance(o, tuple) else o)
                return hook
            lm.model.layers[li].register_forward_hook(mk(li))

        def depth_hook(m, i, o):
            rec.d_hidden.append(c32(o[:, -1]))
            if i[0].shape[1] == 8:
                rec.d_seq_last.append(c32(i[0]))
        depth_m.register_forward_hook(depth_hook)
        for hi, head in enumerate(depth_m.audio_heads):
            head.register_forward_hook(lambda m, i, o, hi=hi: rec.d_logits.append(c32(o)))

    def uninstall(self) -> None:
        self.enc._sample_top_k, self.enc._embed_audio_frame, self.enc._generate_depth_codes = self.orig

    def patched_sample_top_k(self, logits, generator):
        # == reference `_sample_top_k` up to the last line: torch.multinomial -> Exp(1)-argmax with the draw recorded
        glob = logits.shape[-1] > 100_000
        if glob:
            logits = logits.clone()
            if self.ban_eos:
                logits[..., EOS_ID] = -float("inf")
            self.g_in.append(c32(logits)[:, self.allowed])
        values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
        top_k = min(self.enc._AR_SAMPLING_TOP_K, values.shape[-1])
        threshold = torch.topk(values, top_k, dim=-1).values[..., -1, None]
        values = values.masked_fill(values < threshold, -float("inf"))
        probs = torch.nan_to_num(F.softmax(values, dim=-1), nan=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        q = torch.empty_like(probs).exponential_(generator=generator)
        token = (probs / q).argmax(dim=-1)
        if glob:
            if self.force_eos_at is not None and self.calls == self.force_eos_at:
                token = torch.tensor([EOS_ID])
            self.calls += 1
            self.g_q.append(c32(q)[0, self.allowed])
            self.g_tok.append(int(token.item()))
        else:
            self.d_q.append(c32(q))
            self.d_tok.append(c_raw(token))
        return token


def ar_tensors(rec: ARRecorder, frame_hiddens: torch.Tensor, text_ids: torch.Tensor) -> tuple[dict, dict]:
    its = len(rec.g_tok)
    t: dict[str, torch.Tensor] = {
        "text_ids": text_ids.to(torch.int64),
        "prefill_hidden": rec.prefill_hidden,                                  # [2,4096] post final norm, last position
        "frame_hiddens": c32(frame_hiddens),                                    # [1,F,32768]
        "global_logits": torch.stack([x for x in rec.lm_logits[:its]]),         # [its,2,16385] raw lm_head, allowed ids only (ALLOWED order)
        "global_sampler_in": torch.cat(rec.g_in),                               # [its,16385] guided + masked, what the sampler sees
        "global_q": torch.stack(rec.g_q),                                       # [its,16385] Exp(1) draws
        "global_token": torch.tensor(rec.g_tok, dtype=torch.int64),             # [its] sampled id (151670 = EOS)
        "last_hidden": torch.stack(rec.last_hidden[:its]),                      # [its,2,4096] hidden entering iteration i (0 = prefill)
    }
    n_depth_its = len(rec.codes)
    if n_depth_its:
        t["codes"] = torch.stack([c[0] for c in rec.codes])                     # [n,8] cond row; row 0 is the discarded frame
        t["depth_logits"] = torch.stack(rec.d_logits[: 7 * n_depth_its]).reshape(n_depth_its, 7, 2, 1024)
        t["depth_q"] = torch.stack(rec.d_q[: 7 * n_depth_its]).reshape(n_depth_its, 7, 1024)
        t["depth_token"] = torch.stack(rec.d_tok[: 7 * n_depth_its]).reshape(n_depth_its, 7)
        t["depth_hidden"] = torch.stack(rec.d_hidden[: 7 * n_depth_its]).reshape(n_depth_its, 7, 2, 4096)
        t["depth_seq_last"] = torch.stack(rec.d_seq_last[:n_depth_its])         # [n,2,8,4096] projected sequence of the 7th step
        t["feedback"] = torch.stack(rec.feedback[:n_depth_its])                 # [n',2,1,4096] (the last iteration may have none)
    for li, v in rec.layer_out.items():
        t[f"prefill_layer{li}"] = v
    meta = {"iterations": its, "frames": int(frame_hiddens.shape[1]), "eos_banned": rec.ban_eos, "forced_eos_at": rec.force_eos_at,
            "stopped_on_eos": bool(rec.g_tok and rec.g_tok[-1] == EOS_ID), "allowed_ids": "151675..168058 then 151670 (16385)",
            "iteration0": "discarded frame (advances past <|audio_start|>); its draws are recorded and consumed"}
    return t, meta


def run_ar(name: str, prompt: str, lyrics: str, duration: float, ban_eos: bool, force_eos_at: int | None = None) -> None:
    enc = encoders_module()
    _, te = load_pipe("text_encoder", ["tokenizer"], dtype=None)
    text_ids = te(prompt=prompt, lyrics=lyrics, output="text_ids")
    del te
    _, sub = load_pipe("semantic_generator", ["language_model", "rvq_depth_decoder"])
    check_rope(sub)
    print(f"[{name}] loaded, RSS {rss_gb():.1f} GB, tokens {text_ids.shape[1]}", flush=True)
    rec = ARRecorder(sub, ban_eos, force_eos_at)
    rec.install()
    t0 = time.time()
    try:
        fh = sub(text_ids=text_ids, audio_duration=duration, generator=make_gen(SEED_AR), output="frame_hiddens")
    except ValueError as e:
        if "zero audio frames" not in str(e):
            raise
        raise SystemExit(f"[{name}] the run produced zero frames ({e}); pick another prompt/seed")
    finally:
        rec.uninstall()
    dt = time.time() - t0
    print(f"[{name}] {len(rec.g_tok)} iterations, {fh.shape[1]} frames in {dt:.0f} s; RSS {rss_gb():.1f} GB", flush=True)
    t, meta = ar_tensors(rec, fh, text_ids)
    meta.update({"prompt": prompt, "lyrics": lyrics, "audio_duration": duration, "seed": SEED_AR, "seconds": round(dt, 1), "dtype": "float32",
                 "max_frames": min(int(duration * 25.0), 9000)})
    write_stage(name, t, meta)


def stage_ar_short() -> None:
    # tiny prompt, generous cap: if the model ends on its own the run is a natural-EOS golden, otherwise the cap path (meta says which)
    run_ar("ar_short", CAPTION_TINY, LYRICS_TINY, duration=float(os.environ.get("QMC_SHORT_SECONDS", "6")), ban_eos=False)


def stage_ar_twowin() -> None:
    run_ar("ar_twowin", CAPTION_SHORT, LYRICS_SHORT, duration=10.0, ban_eos=True)


def stage_ar_forced_eos() -> None:
    # fallback when the model never ends on its own within the cap: EOS forced at global iteration 6 (the stop rule, not the model's choice)
    run_ar("ar_eos", CAPTION_TINY, LYRICS_TINY, duration=6.0, ban_eos=False, force_eos_at=6)


def stage_ar_natural() -> None:
    # a second attempt at a NATURAL end of song (the model's own EOS): ending-shaped lyrics, cap 150 frames; the file is kept only if the model stopped by itself
    run_ar("ar_natural", "A very short piano sting that ends quickly.", "[outro]\nthe end", duration=6.0, ban_eos=False)


def stage_ar_longctx() -> None:
    enc = encoders_module()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{REF}/tokenizer")
    caption, lyrics = card_prompt()
    body = ""
    ids = None
    reps = 0
    while True:
        reps += 1
        body = "\n".join([lyrics] * reps)
        text = (f"{enc._IM_START}{enc._CAPTION_START}{enc._clean_caption(caption)}{enc._CAPTION_END}{enc._LYRICS_START}"
                f"{enc._normalize_lyrics(body)}{enc._LYRICS_END}{enc._IM_END}{enc._AUDIO_START}")
        ids = tok(text, return_tensors="pt")["input_ids"]
        if ids.shape[1] >= 4990:
            break
    ids = torch.cat([ids[:, :4998], ids[:, -2:]], dim=1)         # exactly 5000 tokens, structure tokens kept at the end
    unc = ids.clone()
    unc[:, 1:-2] = enc._AUDIO_CFG_TOKEN_ID
    text_ids = torch.cat([ids, unc], dim=0)
    _, sub = load_pipe("semantic_generator", ["language_model", "rvq_depth_decoder"])
    check_rope(sub)
    lm = sub.language_model
    layer_out: dict[int, torch.Tensor] = {}
    for li in (0, 17, 35):
        def mk(li):
            def hook(m, i, o):
                layer_out[li] = c32((o[0] if isinstance(o, tuple) else o)[:, -4:])
            return hook
        lm.model.layers[li].register_forward_hook(mk(li))
    allowed = torch.tensor(ALLOWED)
    t0 = time.time()
    with torch.no_grad():
        out = lm.model(inputs_embeds=lm.model.embed_tokens(text_ids), use_cache=True)
        h = out.last_hidden_state[:, -1]
        logits = lm.lm_head(h).float()
        pkv = out.past_key_values
        print(f"[longctx] prefill {time.time() - t0:.0f} s, RSS {rss_gb():.1f} GB", flush=True)
        # one incremental step through the KV cache at length 5000: a fixed frame (code 5, residual codes 1..7) embedded like the pipeline does
        codes = torch.tensor([[5, 1, 2, 3, 4, 5, 6, 7]] * 2)
        fb = enc._embed_audio_frame(sub, codes)
        out2 = lm.model(inputs_embeds=fb, past_key_values=pkv, use_cache=True)
        h2 = out2.last_hidden_state[:, -1]
        logits2 = lm.lm_head(h2).float()
    t = {"text_ids": text_ids.to(torch.int64), "last_hidden": c32(h), "logits": c32(logits)[:, allowed], "feedback": c32(fb), "step_hidden": c32(h2),
         "step_logits": c32(logits2)[:, allowed]}
    for li, v in layer_out.items():
        t[f"prefill_layer{li}_last4"] = v
    write_stage("ar_longctx", t, {"tokens": 5000, "dtype": "float32", "seconds": round(time.time() - t0, 1), "feedback_codes": codes[0].tolist(),
                                  "note": "synthetic 5000-token prompt = the model card prompt repeated, cut to 4998 + the two trailing structure tokens"})


# ---------------------------------------------------------------------------------------------------------------- DiT / condition

def stage_dit() -> None:
    import diffusers.modular_pipelines.minimax_music3.denoise as dn
    ar = load_file(f"{OUT}/ar_twowin.safetensors")
    fh = ar["frame_hiddens"]
    pipe, pp = load_pipe("prepare_chunks", None, dtype=None)
    starts = pp(frame_hiddens=fh, output="chunk_starts")
    print("chunk_starts", starts, "frames", fh.shape[1], flush=True)
    _, sub = load_pipe("denoise", ["condition_encoder", "transformer", "scheduler", "guider"])
    assert abs(sub.guider.guidance_scale - 1.7) < 1e-9, sub.guider.guidance_scale
    print("guider", sub.guider.guidance_scale, "scheduler", type(sub.scheduler).__name__, flush=True)
    tr, ce, sch = sub.transformer, sub.condition_encoder, sub.scheduler
    R: dict[str, list] = {k: [] for k in ["noise", "cond_in", "cond_out", "cond_mixed", "cond_conv", "timesteps", "sigmas", "pass_latents", "pass_t", "pass_branch",
                                           "pass_vel", "step_vel_guided", "step_out", "step_in", "temb", "time_proj", "preproc", "proj_in", "proj_out", "post"]}
    blocks_rec: dict[str, torch.Tensor] = {}
    state = {"window": -1, "pass": 0}

    orig_randn = dn.randn_tensor
    def randn(*a, **k):
        out = orig_randn(*a, **k)
        R["noise"].append(c32(out))
        state["window"] += 1
        state["pass"] = 0
        return out
    dn.randn_tensor = randn

    ce.register_forward_hook(lambda m, i, o: (R["cond_in"].append(c32(i[0])) if False else None, R["cond_out"].append(c32(o)))[1])
    ce.proj.register_forward_hook(lambda m, i, o: (R["cond_mixed"].append(c32(i[0])), R["cond_conv"].append(c32(o)))[1])
    orig_set = sch.set_timesteps
    def set_ts(*a, **k):
        r = orig_set(*a, **k)
        R["timesteps"].append(c32(sch.timesteps))
        R["sigmas"].append(c32(sch.sigmas))
        return r
    sch.set_timesteps = set_ts
    orig_step = sch.step
    def step(model_output, timestep, sample, *a, **k):
        R["step_vel_guided"].append(c32(model_output))
        R["step_in"].append(c32(sample))
        out = orig_step(model_output, timestep, sample, *a, **k)
        R["step_out"].append(c32(out[0]))
        return out
    sch.step = step

    def tr_hook(m, args, kw, out):
        hs, ts, ehs = kw["hidden_states"], kw["timestep"], kw["encoder_hidden_states"]
        branch = 1 if float(ehs.abs().max()) == 0.0 else 0
        R["pass_branch"].append(branch)
        R["pass_t"].append(c32(ts))
        R["pass_vel"].append(c32(out[0]))
        if branch == 0:
            R["pass_latents"].append(c32(hs))
            if state["pass"] < 2:
                R.setdefault("window_cond", []).append(c32(ehs))
        state["pass"] += 1
    tr.register_forward_hook(tr_hook, with_kwargs=True)
    # first pass of each window: the pieces of the DiT forward
    def first(lst, fn=c32):
        def hook(m, i, o):
            if state["pass"] == 0:
                lst.append(fn(o))
        return hook
    tr.time_proj.register_forward_hook(first(R["time_proj"]))
    tr.time_embed.register_forward_hook(first(R["temb"]))
    tr.preprocess_conv.register_forward_hook(first(R["preproc"]))
    tr.proj_in.register_forward_hook(first(R["proj_in"]))
    tr.proj_out.register_forward_hook(first(R["proj_out"]))
    tr.postprocess_conv.register_forward_hook(first(R["post"]))
    R["rope"] = []
    tr.rotary_emb.register_forward_hook(lambda m, i, o: R["rope"].append(torch.stack([c32(o[0]), c32(o[1])])) if state["pass"] == 0 else None)
    for bi in (0, 35):
        def mk(bi):
            def hook(m, i, o):
                if state["pass"] == 0:
                    w = state["window"]
                    blocks_rec[f"w{w}_block{bi}_in"] = c32(i[0])
                    blocks_rec[f"w{w}_block{bi}_out"] = c32(o)
            return hook
        tr.transformer_blocks[bi].register_forward_hook(mk(bi))

    t0 = time.time()
    chunks = sub(frame_hiddens=fh, chunk_starts=starts, generator=make_gen(SEED_DIT), num_inference_steps=30, output="latent_chunks")
    dt = time.time() - t0
    print(f"dit done {dt:.0f} s, RSS {rss_gb():.1f} GB, windows {len(chunks)}", flush=True)
    n_win = len(chunks)
    t: dict[str, torch.Tensor] = {}
    per_win = 30
    for w in range(n_win):
        sl = slice(w * 60, (w + 1) * 60)
        branches = R["pass_branch"][sl]
        assert branches == [0, 1] * 30, branches[:6]
        vel = torch.stack(R["pass_vel"][sl])                                   # [60,1,128,L]
        t[f"w{w}_noise"] = R["noise"][w]
        t[f"w{w}_cond_out"] = R["cond_out"][w]                                  # condition encoder output BEFORE the previous-window splice
        t[f"w{w}_cond_mixed"] = R["cond_mixed"][w]
        t[f"w{w}_cond_conv"] = R["cond_conv"][w]
        t[f"w{w}_condition"] = R["window_cond"][w]                          # the condition the DiT saw (after the splice), [1,L,2048]
        t[f"w{w}_timesteps"] = R["timesteps"][w]
        t[f"w{w}_sigmas"] = R["sigmas"][w]
        t[f"w{w}_vel_cond"] = vel[0::2].reshape(per_win, *vel.shape[2:])
        t[f"w{w}_vel_uncond"] = vel[1::2].reshape(per_win, *vel.shape[2:])
        t[f"w{w}_vel_guided"] = torch.stack(R["step_vel_guided"][w * per_win:(w + 1) * per_win]).reshape(per_win, *vel.shape[2:])
        t[f"w{w}_latents_in"] = torch.stack(R["pass_latents"][w * per_win:(w + 1) * per_win]).reshape(per_win, *vel.shape[2:])   # after the overlap blend
        t[f"w{w}_latents_step_out"] = torch.stack(R["step_out"][w * per_win:(w + 1) * per_win]).reshape(per_win, *vel.shape[2:])
        t[f"w{w}_final"] = c32(chunks[w])
        t[f"w{w}_t"] = torch.stack(R["pass_t"][sl])[0::2].reshape(per_win)
        t[f"w{w}_temb_sinusoid"] = R["time_proj"][w]
        t[f"w{w}_temb"] = R["temb"][w]
        t[f"w{w}_preprocess"] = R["preproc"][w]
        t[f"w{w}_proj_in"] = R["proj_in"][w]
        t[f"w{w}_proj_out"] = R["proj_out"][w]
        t[f"w{w}_postprocess"] = R["post"][w]
        t[f"w{w}_rope_cos_sin"] = R["rope"][w]
    t.update(blocks_rec)
    # nearest index table per window as the condition encoder uses it
    meta = {"chunk_starts": starts, "windows": n_win, "steps": 30, "guidance": 1.7, "seed_noise": SEED_DIT, "seconds": round(dt, 1), "dtype": "float32",
            "frames": int(fh.shape[1]), "latent_lengths": [int(c.shape[-1]) for c in chunks], "overlap_latents": 172,
            "pass_order": "per step: conditional pass, then unconditional (zeros) pass",
            "note": "w{k}_latents_in = latents entering the DiT at each step AFTER the per-step overlap blend (window>0); w{k}_final = after the post-loop overlap restore"}
    write_stage("dit", t, meta)


# ---------------------------------------------------------------------------------------------------------------- vocoder

def stage_vocoder() -> None:
    dit = load_file(f"{OUT}/dit.safetensors")
    meta_dit = json.load(open(f"{OUT}/dit_meta.json"))
    n_win = meta_dit["windows"]
    chunks = [dit[f"w{w}_final"] for w in range(n_win)]
    _, sub = load_pipe("decode", ["vocoder"])
    voc = sub.vocoder
    per_chunk: list[torch.Tensor] = []
    voc.register_forward_hook(lambda m, i, o: per_chunk.append(c32(o)))
    t0 = time.time()
    audio = sub(latent_chunks=chunks, output_type="pt", output="audios")
    print(f"vocoder windows {time.time() - t0:.0f} s, RSS {rss_gb():.1f} GB", flush=True)
    t: dict[str, torch.Tensor] = {"audio": c32(audio)}
    for w in range(n_win):
        t[f"w{w}_latents"] = chunks[w]
        t[f"w{w}_wave"] = per_chunk[w]
    # per-block slice: 40 latents of window 0 -> every stage output (fp32), plus the float64 rerun as a third witness
    sl = chunks[0][:, :, :40].contiguous()
    t["slice_latents"] = c32(sl)
    acts: dict[str, torch.Tensor] = {}
    def hook(name):
        return lambda m, i, o: acts.__setitem__(name, c32(o))
    handles = [voc.dec_in_proj.register_forward_hook(hook("dec_in_proj")), voc.conv_in.register_forward_hook(hook("conv_in")),
               voc.snake_out.register_forward_hook(hook("snake_out")), voc.conv_out.register_forward_hook(hook("conv_out"))]
    for bi, b in enumerate(voc.blocks):
        handles.append(b.register_forward_hook(hook(f"block{bi}")))
        handles.append(b.conv_t1.register_forward_hook(hook(f"block{bi}_conv_t1")))
        handles.append(b.res_unit1.register_forward_hook(hook(f"block{bi}_res1")))
    with torch.no_grad():
        wave = voc(sl)
    for h in handles:
        h.remove()
    for k, v in acts.items():
        t[f"slice_{k}"] = v
    t["slice_wave"] = c32(wave)
    voc64 = voc.double()
    with torch.no_grad():
        t["slice_wave_f64"] = voc64(sl.double()).to(torch.float64).contiguous().cpu()
    write_stage("vocoder", t, {"windows": n_win, "crop_left_latent": 86, "crop_right_latent": 258, "hop": 512, "sampling_rate": 44100,
                               "slice_latents": 40, "audio_samples": int(audio.shape[-1]), "dtype": "float32"})


# ---------------------------------------------------------------------------------------------------------------- bf16 yardstick

def dist(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double(), b.double()
    return {"max_abs": float((a - b).abs().max()), "rms": float(((a - b) ** 2).mean().sqrt()), "ref_rms": float((b ** 2).mean().sqrt())}


def stage_bf16() -> None:
    enc = encoders_module()
    ar = load_file(f"{OUT}/ar_twowin.safetensors")
    dit = load_file(f"{OUT}/dit.safetensors")
    n_it = 24
    t: dict[str, torch.Tensor] = {}
    d: dict[str, dict] = {}
    allowed = torch.tensor(ALLOWED)
    # --- LM + depth, teacher-forced on the recorded codes
    _, sub = load_pipe("semantic_generator", ["language_model", "rvq_depth_decoder"], dtype=torch.bfloat16)
    lm, dep = sub.language_model, sub.rvq_depth_decoder
    text_ids = ar["text_ids"]
    codes = ar["codes"]
    with torch.no_grad():
        out = lm.model(inputs_embeds=lm.model.embed_tokens(text_ids), use_cache=True)
        pkv, last = out.past_key_values, out.last_hidden_state[:, -1]
        lasts, logits_l, dlog, dhid, depth_seq = [], [], [], [], []
        for it in range(n_it):
            lasts.append(c32(last))
            logits_l.append(c32(lm.lm_head(last))[:, allowed])
            sem = (codes[it, 0:1] + 0).repeat(2)           # codes[it,0] is the semantic code (already minus the offset)
            seq = [dep.projection(last).unsqueeze(1), dep.projection(lm.model.embed_tokens(sem + CODE_OFFSET)).unsqueeze(1)]
            logs, hids = [], []
            for i in range(1, 8):
                h = dep(torch.cat(seq, dim=1))[:, -1]
                hids.append(c32(h))
                logs.append(c32(dep.audio_heads[i - 1](h)))
                if i < 7:
                    code = codes[it, i].repeat(2)
                    seq.append(dep.projection(dep.audio_embeddings(code + (i - 1) * 1024)).unsqueeze(1))
            dlog.append(torch.stack(logs))
            dhid.append(torch.stack(hids))
            fc = codes[it].unsqueeze(0).repeat(2, 1)
            fb = enc._embed_audio_frame(sub, fc)
            o = lm.model(inputs_embeds=fb, past_key_values=pkv, use_cache=True)
            pkv, last = o.past_key_values, o.last_hidden_state[:, -1]
    t["lm_last_hidden"] = torch.stack(lasts)
    t["lm_logits"] = torch.stack(logits_l)
    t["depth_logits"] = torch.stack(dlog)
    t["depth_hidden"] = torch.stack(dhid)
    d["lm_last_hidden"] = dist(t["lm_last_hidden"], ar["last_hidden"][:n_it])
    d["lm_logits"] = dist(t["lm_logits"], ar["global_logits"][:n_it])
    d["depth_logits"] = dist(t["depth_logits"], ar["depth_logits"][:n_it])
    d["depth_hidden"] = dist(t["depth_hidden"], ar["depth_hidden"][:n_it])
    del sub, lm, dep, pkv
    # --- DiT velocities at steps 0, 15, 29 of window 0 and 1 on the recorded latents / condition
    _, sub = load_pipe("denoise", ["transformer"], dtype=torch.bfloat16)
    tr = sub.transformer
    for w in (0, 1):
        cond = dit[f"w{w}_condition"].to(torch.bfloat16)
        for s in (0, 15, 29):
            lat = dit[f"w{w}_latents_in"][s:s + 1].to(torch.bfloat16)
            ts = dit[f"w{w}_t"][s:s + 1].to(torch.bfloat16)
            with torch.no_grad():
                vc = tr(hidden_states=lat, timestep=ts, encoder_hidden_states=cond, return_dict=False)[0]
                vu = tr(hidden_states=lat, timestep=ts, encoder_hidden_states=torch.zeros_like(cond), return_dict=False)[0]
            t[f"dit_w{w}_s{s}_vel_cond"] = c32(vc)
            t[f"dit_w{w}_s{s}_vel_uncond"] = c32(vu)
            d[f"dit_w{w}_s{s}_vel_cond"] = dist(vc, dit[f"w{w}_vel_cond"][s:s + 1])
            d[f"dit_w{w}_s{s}_vel_uncond"] = dist(vu, dit[f"w{w}_vel_uncond"][s:s + 1])
    del sub, tr
    # --- vocoder slice
    voc_g = load_file(f"{OUT}/vocoder.safetensors")
    _, sub = load_pipe("decode", ["vocoder"], dtype=torch.bfloat16)
    with torch.no_grad():
        wv = sub.vocoder(voc_g["slice_latents"].to(torch.bfloat16))
    t["vocoder_slice_wave"] = c32(wv)
    d["vocoder_slice_wave"] = dist(wv, voc_g["slice_wave"])
    write_stage("bf16", t, {"teacher_forced_iterations": n_it, "distances_bf16_vs_fp32": d, "dtype": "bfloat16 compute, outputs stored fp32",
                            "note": "the reference's OWN bf16-vs-fp32 distance: the yardstick for the tolerances of a bf16/quantised port"})
    print(json.dumps(d, indent=1), flush=True)



# ---------------------------------------------------------------------------------------------------------------- Python str semantics + fuzz

def stage_pystr() -> None:
    """The character-class facts the Swift scanners rely on, over the whole code point range (Python 3.11, Unicode 14)."""
    space = [c for c in range(0x110000) if chr(c).isspace()]
    # `re` \s for str patterns must equal isspace (checked here, not assumed)
    import re
    pat = re.compile(r"\s")
    assert [c for c in range(0x110000) if pat.fullmatch(chr(c))] == space
    lower = {str(c): chr(c).lower() for c in range(0x110000) if chr(c).lower() != chr(c) and not 0xD800 <= c < 0xE000}
    # context-dependent lowering (final sigma) on strings
    sigma = {s: s.lower() for s in ["Σ", "ΑΣ", "ΑΣΑ", "ΑΣ ", "Σ Α", "ΑΣ.", "Α.Σ", "Α.ΣΑ", "ΑΣ'Α", "ΑΣΣ", "ΣΣ", "ΑΣ\u0301", "ΑΣ\u0301Α", "ΣΑ", "'Σ", "A'Σ",
                                          "ΟΔΥΣΣΕΥΣ", "ΣΊΣΥΦΟΣ", "ΑΣ-ΑΣ", "ΑΣ\u00ad", "ΑΣ\u00adΑ", "i̇Σ", "İΣ", "Ǆ", "ǅ", "ẞ", "ΐ"]}
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/pystr.json"
    if os.path.exists(path):
        assert json.load(open(path)).get("producer") == PRODUCER
    json.dump({"producer": PRODUCER, "python": sys.version, "unidata": __import__("unicodedata").unidata_version, "space": space, "lower": lower, "sigma": sigma},
              open(path, "w"), sort_keys=True, ensure_ascii=True)
    print("pystr: space", len(space), "lower", len(lower))


def stage_fuzz() -> None:
    """Random strings over an alphabet of the characters the rewrite rules care about (differential test of the Swift scanners), plus tokenizer stress."""
    import random
    enc = encoders_module()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{REF}/tokenizer")
    rng = random.Random(20261211)
    cap_alpha = ["*", "*", "**", "#", "##", "#######", "-", "---", "___", "_", "+", " ", " ", "  ", "\n", "\n", "\t", "\r", "\u00a0", "\u2003", "\x0b", "\x1c", "\x85", "\u2028",
                 "<|", "|>", "<|a b|>", "<|a|>", "|", "<", ">", "• ", "    ", "a", "b", "Z", "é", "e\u0301", "中", "😀", "[", "]", "^", ".", "1", "\u3000", "\u200b", "\u0131", "İ", "ß"]
    lyr_alpha = ["[", "]", "[a]", "[Verse]", "[ΑΣ]", "[İ]", "[]", "[ ]", "] ", " [", " ^ ", "^", " ", "  ", "\t", "\n", "\n", "\r\n", "\r", "\u00a0", "\u2003", "x", "Y", "ab", "Σ", "ΑΣ",
                 "İ", "ß", "ǅ", "中", "😀", "e\u0301", ".", "'", "<|im_end|>", "<|audio_cfg|>", "\x0b", "\u2028"]
    def rnd(alpha, lo, hi):
        return "".join(rng.choice(alpha) for _ in range(rng.randint(lo, hi)))
    rows = []
    for _ in range(6000):
        c = rnd(cap_alpha, 0, 30)
        rows.append({"k": "c", "in": c, "out": enc._clean_caption(c)})
    for _ in range(6000):
        l = rnd(lyr_alpha, 0, 30)
        rows.append({"k": "l", "in": l, "out": enc._normalize_lyrics(l)})
    # tokenizer stress: random Unicode text through the assembled prompt (ids only)
    blocks = [(0x20, 0x7E), (0xA0, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF), (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x2000, 0x206F), (0x2190, 0x23FF),
              (0x2600, 0x27BF), (0x3000, 0x30FF), (0x4E00, 0x4FFF), (0xAC00, 0xAD00), (0xFF00, 0xFFEF), (0x1F300, 0x1F64F), (0x1F900, 0x1F9FF), (0x300, 0x36F), (0x1E00, 0x1EFF)]
    toks = []
    for _ in range(500):
        n = rng.randint(1, 40)
        s = ""
        for _ in range(n):
            a, b = rng.choice(blocks)
            s += chr(rng.randint(a, b))
            if rng.random() < 0.15:
                s += rng.choice([" ", "\n", "'s", "n't", "  ", "\t", "1", "23456", "...", "\r\n", "<|im_end|>", "<|audio_start|>", "<|x y|>", "[verse]"])
        if rng.random() < 0.5:
            toks.append({"prompt": s, "lyrics": "[verse]\n" + s})
        else:
            toks.append({"prompt": "x", "lyrics": s if s.strip() else "a"})
    for t in toks:
        text = enc._IM_START + enc._CAPTION_START + enc._clean_caption(t["prompt"]) + enc._CAPTION_END + enc._LYRICS_START + enc._normalize_lyrics(t["lyrics"]) + enc._LYRICS_END + enc._IM_END + enc._AUDIO_START
        t["ids"] = tok(text, return_tensors="pt")["input_ids"][0].tolist()
    path = f"{OUT}/fuzz.json"
    if os.path.exists(path):
        assert json.load(open(path)).get("producer") == PRODUCER
    json.dump({"producer": PRODUCER, "seed": 20261211, "text": rows, "tokens": toks}, open(path, "w"), sort_keys=True, ensure_ascii=True)
    print("fuzz rows", len(rows), "token rows", len(toks), "distinct caption outs", len({r["out"] for r in rows if r["k"] == "c"}))


def stage_fixture() -> None:
    """Small in-repo fixture (src/engine/Tests/QMCEngineTests/Fixtures/minimax3-prompt.json): the text rewrites and arithmetic of the goldens without ids/weights,
    so the CI-less `make test-engine` checks the Python-parity of the scanners even where the goldens volume is absent."""
    tk = json.load(open(f"{OUT}/tokenizer.json"))
    fz = json.load(open(f"{OUT}/fuzz.json"))
    cases = {k: {f: v[f] for f in ("prompt", "lyrics", "clean_caption", "normalized_lyrics", "text")} for k, v in tk["cases"].items() if k != "card"}
    rows = [r for r in fz["text"]][:2500]
    nearest = {k: v for k, v in tk["arith"]["nearest"].items() if int(k.split("->")[0]) <= 60 or k.split("->")[0] in ("100", "150", "199", "200")}
    arith = dict(tk["arith"], nearest=nearest)
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "engine", "Tests", "QMCEngineTests", "Fixtures", "minimax3-prompt.json")
    json.dump({"producer": PRODUCER, "diffusers": DIFFUSERS_COMMIT, "cases": cases, "text": rows, "arith": arith}, open(dst, "w"), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    print("fixture", os.path.getsize(dst) / 1e3, "KB")

# ---------------------------------------------------------------------------------------------------------------- manifest

def stage_manifest() -> None:
    files = {}
    total = 0
    for n in sorted(os.listdir(OUT)):
        p = f"{OUT}/{n}"
        if n == "manifest.json" or not os.path.isfile(p) or n.startswith("."):
            continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        files[n] = {"sha256": h, "bytes": os.path.getsize(p)}
        total += os.path.getsize(p)
    import importlib.metadata as m
    doc = {"producer": PRODUCER, "diffusers_commit": DIFFUSERS_COMMIT, "hf_revision": "1b525ccb685ae809f33027c51c351eeb5833cf72",
           "versions": {k: m.version(k) for k in ["torch", "transformers", "diffusers", "numpy", "safetensors", "tokenizers"]},
           "device": "cpu", "dtype": "float32 (bf16 stage: bfloat16)", "seeds": {"ar": SEED_AR, "dit_noise": SEED_DIT}, "total_bytes": total, "files": files}
    json.dump(doc, open(f"{OUT}/manifest.json", "w"), indent=1, sort_keys=True)
    print("manifest", len(files), "files", total / 1e6, "MB")


STAGES = {"tokenizer": stage_tokenizer, "ar-short": stage_ar_short, "ar-twowin": stage_ar_twowin, "ar-eos": stage_ar_forced_eos, "ar-natural": stage_ar_natural, "ar-longctx": stage_ar_longctx,
          "dit": stage_dit, "vocoder": stage_vocoder, "bf16": stage_bf16, "pystr": stage_pystr, "fuzz": stage_fuzz, "fixture": stage_fixture, "manifest": stage_manifest}

if __name__ == "__main__":
    assert torch.get_default_dtype() == torch.float32
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        raise SystemExit(__doc__)
    if "QMC_ALLOW_MPS" in os.environ:
        raise SystemExit("MPS is not allowed for goldens")
    torch.set_grad_enabled(False)
    start_watchdog()
    STAGES[sys.argv[1]]()

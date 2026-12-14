"""ACE-Step 1.5 XL goldens for the QMC MLX Swift engine (turbo + SFT, text2music, no planner).

Run with the goldens venv (pinned acestep commit, MLX core 0.32.4):

    build/goldens-venv/bin/python tools/goldens/acestep_xl_capture.py <stage> [--force]

One subcommand per stage, each resumable (skipped when its output exists unless --force):

    inputs     request text, tokenizer ids (SFT_GEN_PROMPT caption, formatted lyrics)
    text       Qwen3-Embedding-0.6B last_hidden_state (caption) + embed_tokens (lyrics), torch fp32 CPU
    encoder    per variant: text_projector / lyric / timbre / packed encoder_hidden_states, context_latents,
               FSQ project_out + detokenizer on a fixed code array, context with LM hints (torch fp32 CPU)
    dit        per variant: one DiT velocity, cond + uncond, MLX bf16 (the engine's dtype), T=750 (375 DiT tokens
               > 257, sliding-window check) and an odd length (padding); torch fp32 comparison + mask diff
    solve      per variant: full solve with fed-in noise. turbo: 8 steps, shift 3, DCW haar. sft: 32 steps,
               CFG 4.0 + torch APG (momentum -0.75 carried), per-step pred_cond/pred_uncond/vt/xt
    vae        chunked decode (512 frames, 64 overlap) of the turbo and SFT final latents, MLX fp32 + torch check
    reference  the Python path as it ships (MLX-py DiT fp32 compute through acestep.mlx_generate_diffusion with the
               momentum fix, VAE fp32) -> WAVs + the final latents, for the spectral comparison in qmc-bench

DiT dtype contract (shared with Swift, see src/engine/PORT-NOTES.md): weights bf16 except the two timestep
embedders (fp32); timestep, sinusoid and the timestep MLP in fp32, cast to bf16 for the modulation; RoPE tables
from float64 on the host, applied to q/k in fp32 and cast back; everything else bf16; latent state, CFG/APG,
Euler and DCW in fp32.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np


def dev_data(subtree, override=None):
    """`override` (an environment variable's value) or $QUANTUM_DEV_DATA/<subtree>; no default location."""
    if override:
        return override
    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("set QUANTUM_DEV_DATA to the folder that holds the developer data (this script needs %s)" % subtree)
    return os.path.join(root, subtree)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GOLD = dev_data("QMC/goldens/acestep-xl", os.environ.get("QMC_GOLDENS"))
HF = dev_data("QMC/hf", os.environ.get("HF_HOME"))
os.environ["HF_HOME"] = HF
os.environ.setdefault("MLX_CONV_WINOGRAD", "0")

BUNDLE = "models--ACE-Step--Ace-Step1.5"
VARIANTS = {"turbo": "models--ACE-Step--acestep-v15-xl-turbo", "sft": "models--ACE-Step--acestep-v15-xl-sft"}

CAPTION = "Warm synthwave with analog bass, gated drums and shimmering arpeggios, nostalgic night drive"
LYRICS = (
    "[Verse]\nNeon lights are fading on the road tonight\nEngines hum a lullaby beneath the amber sky\n\n"
    "[Chorus]\nDrive, drive, into the afterglow\nHold the line, never let it go\n"
)
LANGUAGE = "en"
DURATION = 30
BPM, SIG, KEY = 100, "4", "A minor"
FRAMES = DURATION * 25  # 750 latent frames -> 375 DiT tokens
ODD_FRAMES = 61  # padding path (61 -> 62 -> 31 tokens)
SEED_NOISE = 4242
SEED_CODES = 7
GUIDANCE_SFT = 4.0
STEPS_TURBO, STEPS_SFT, SHIFT = 8, 32, 3.0


def snap(repo):
    return glob.glob(os.path.join(HF, "hub", repo, "snapshots", "*"))[0]


def path(name):
    os.makedirs(GOLD, exist_ok=True)
    return os.path.join(GOLD, name)


def save(name, tensors, meta=None):
    from safetensors.numpy import save_file

    out = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32 if np.asarray(v).dtype.kind == "f" else None)) for k, v in tensors.items()}
    save_file(out, path(name), metadata={k: str(v) for k, v in (meta or {}).items()})
    print("wrote", path(name), {k: tuple(v.shape) for k, v in out.items()})


def load(name):
    from safetensors.numpy import load_file

    return load_file(path(name))


def done(name, force):
    if os.path.exists(path(name)) and not force:
        print("skip (exists)", name)
        return True
    return False


def metas_string():
    return f"- bpm: {BPM}\n- timesignature: {SIG}\n- keyscale: {KEY}\n- duration: {DURATION} seconds\n"


def prompts():
    from acestep.constants import DEFAULT_DIT_INSTRUCTION, SFT_GEN_PROMPT

    text_prompt = SFT_GEN_PROMPT.format(DEFAULT_DIT_INSTRUCTION, CAPTION, metas_string())
    lyric_text = f"# Languages\n{LANGUAGE}\n\n# Lyric\n{LYRICS}<|endoftext|>"
    return text_prompt, lyric_text


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


# ----------------------------------------------------------------------------------------------------------------
# inputs / text
# ----------------------------------------------------------------------------------------------------------------
def stage_inputs(force):
    if not done("silence.safetensors", force):
        save("silence.safetensors", {"silence": silence_latent().numpy()})
    if done("tokens.safetensors", force):
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(snap(BUNDLE), "Qwen3-Embedding-0.6B"))
    text_prompt, lyric_text = prompts()
    t = tok(text_prompt, padding="longest", truncation=True, max_length=256, return_tensors="np")
    l = tok(lyric_text, padding="longest", truncation=True, max_length=2048, return_tensors="np")
    save(
        "tokens.safetensors",
        {
            "text_ids": t["input_ids"].astype(np.int32),
            "text_mask": t["attention_mask"].astype(np.int32),
            "lyric_ids": l["input_ids"].astype(np.int32),
            "lyric_mask": l["attention_mask"].astype(np.int32),
        },
    )
    json.dump(
        {
            "caption": CAPTION,
            "lyrics": LYRICS,
            "language": LANGUAGE,
            "duration": DURATION,
            "bpm": BPM,
            "timesignature": SIG,
            "keyscale": KEY,
            "text_prompt": text_prompt,
            "lyric_text": lyric_text,
            "frames": FRAMES,
            "odd_frames": ODD_FRAMES,
            "noise_seed": SEED_NOISE,
            "codes_seed": SEED_CODES,
            "guidance_sft": GUIDANCE_SFT,
            "steps_turbo": STEPS_TURBO,
            "steps_sft": STEPS_SFT,
            "shift": SHIFT,
        },
        open(path("inputs.json"), "w"),
        indent=2,
    )


def stage_text(force):
    if done("text.safetensors", force):
        return
    import torch
    from transformers import AutoModel

    tk = load("tokens.safetensors")
    m = AutoModel.from_pretrained(os.path.join(snap(BUNDLE), "Qwen3-Embedding-0.6B"), torch_dtype=torch.float32).eval()
    with torch.no_grad():
        ids = torch.from_numpy(tk["text_ids"]).long()
        hid = m(input_ids=ids).last_hidden_state  # as conditioning_embed.infer_text_embeddings (no mask)
        lid = torch.from_numpy(tk["lyric_ids"]).long()
        lemb = m.embed_tokens(lid)
    save("text.safetensors", {"text_hidden": hid.numpy(), "lyric_embeds": lemb.numpy()})


# ----------------------------------------------------------------------------------------------------------------
# torch model (encoder side)
# ----------------------------------------------------------------------------------------------------------------
def torch_model(variant):
    import torch

    if variant == "turbo":
        from acestep.models.xl_turbo.modeling_acestep_v15_xl_turbo import AceStepConditionGenerationModel as M
    else:
        from acestep.models.xl_sft.modeling_acestep_v15_xl_base import AceStepConditionGenerationModel as M
    t0 = time.time()
    m = M.from_pretrained(snap(VARIANTS[variant]), torch_dtype=torch.float32).eval()
    print(f"loaded torch {variant} in {time.time() - t0:.1f}s")
    return m


def silence_latent():
    import torch

    s = torch.load(os.path.join(snap(VARIANTS["turbo"]), "silence_latent.pt"), weights_only=True).transpose(1, 2)
    return s  # [1,15000,64] fp32


def fixed_codes(n):
    return np.random.RandomState(SEED_CODES).randint(0, 64000, size=(n,)).astype(np.int32)


def stage_encoder(force, variants):
    import torch

    for v in variants:
        name = f"enc-{v}.safetensors"
        if done(name, force):
            continue
        tk, tx = load("tokens.safetensors"), load("text.safetensors")
        model = torch_model(v)
        sil = silence_latent()
        with torch.no_grad():
            th = torch.from_numpy(tx["text_hidden"])
            le = torch.from_numpy(tx["lyric_embeds"])
            tm = torch.from_numpy(tk["text_mask"]).bool()
            lm = torch.from_numpy(tk["lyric_mask"]).bool()
            refer = sil[:, :750, :].clone()
            order = torch.tensor([0], dtype=torch.long)
            enc = model.encoder
            text_proj = enc.text_projector(th)
            lyric_out = enc.lyric_encoder(inputs_embeds=le, attention_mask=lm).last_hidden_state
            timbre_out, timbre_mask = enc.timbre_encoder(refer, order)
            ehs, emask = enc(
                text_hidden_states=th,
                text_attention_mask=tm,
                lyric_hidden_states=le,
                lyric_attention_mask=lm,
                refer_audio_acoustic_hidden_states_packed=refer,
                refer_audio_order_mask=order,
            )
            codes = fixed_codes(math.ceil(FRAMES / 5))
            q = model.tokenizer.quantizer
            idx = torch.from_numpy(codes).long()[None, :, None]
            quantized = q.get_output_from_indices(idx)
            hints = model.detokenizer(quantized)[:, :FRAMES, :]
            src = sil[:, :FRAMES, :]
            chunk = torch.ones(1, FRAMES, 64)
            ctx_sil = torch.cat([src, chunk], dim=-1)
            ctx_hint = torch.cat([hints, chunk], dim=-1)
            null = model.null_condition_emb.detach().clone()
            # detokenizer odd-size check: 12 codes -> 60 frames
            q2 = q.get_output_from_indices(torch.from_numpy(codes[:12]).long()[None, :, None])
            h2 = model.detokenizer(q2)
        save(
            name,
            {
                "text_projected": text_proj.numpy(),
                "lyric_encoded": lyric_out.numpy(),
                "timbre_encoded": timbre_out.numpy(),
                "timbre_mask": timbre_mask.numpy().astype(np.int32),
                "encoder_hidden_states": ehs.numpy(),
                "encoder_mask": emask.numpy().astype(np.int32),
                "codes": codes,
                "quantized": quantized.numpy(),
                "lm_hints": hints.numpy(),
                "context_silence": ctx_sil.numpy(),
                "context_hints": ctx_hint.numpy(),
                "null_condition_emb": null.numpy(),
                "quantized_12": q2.numpy(),
                "hints_12": h2.numpy(),
            },
        )
        del model


# ----------------------------------------------------------------------------------------------------------------
# DiT in MLX with the shared dtype contract
# ----------------------------------------------------------------------------------------------------------------
def rope_tables(seq_len, head_dim=128, base=1_000_000.0):
    inv = 1.0 / np.power(np.float64(base), np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    inv = inv.astype(np.float32)  # rounded once, as the Swift host code does
    freqs = np.arange(seq_len, dtype=np.float64)[:, None].astype(np.float32) * inv[None, :]
    freqs = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def sliding_mask(seq_len, window=128):
    i = np.arange(seq_len)
    return np.where(np.abs(i[:, None] - i[None, :]) <= window, 0.0, -1e9).astype(np.float32)


def build_decoder(variant, weight_dtype="bf16"):
    """MLXDiTDecoder from the acestep package with weights read straight from the shards."""
    import mlx.core as mx
    from acestep.models.mlx.dit_model import MLXDiTDecoder

    d = snap(VARIANTS[variant])
    cfg = json.load(open(os.path.join(d, "config.json")))
    dec = MLXDiTDecoder(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        rms_norm_eps=cfg["rms_norm_eps"],
        attention_bias=cfg["attention_bias"],
        in_channels=cfg["in_channels"],
        audio_acoustic_hidden_dim=cfg["audio_acoustic_hidden_dim"],
        patch_size=cfg["patch_size"],
        sliding_window=cfg["sliding_window"],
        layer_types=cfg["layer_types"],
        rope_theta=cfg["rope_theta"],
        max_position_embeddings=cfg["max_position_embeddings"],
        encoder_hidden_size=cfg["encoder_hidden_size"],
    )
    weights = []
    null = None
    for shard in sorted(glob.glob(os.path.join(d, "model-*.safetensors"))):
        for k, v in mx.load(shard).items():
            if k == "null_condition_emb":
                null = v
                continue
            if not k.startswith("decoder."):
                continue
            k = k[len("decoder.") :]
            if k.startswith("proj_in.1."):
                k = k.replace("proj_in.1.", "proj_in.")
                if k.endswith(".weight"):
                    v = v.swapaxes(1, 2)
            elif k.startswith("proj_out.1."):
                k = k.replace("proj_out.1.", "proj_out.")
                if k.endswith(".weight"):
                    v = v.transpose(1, 2, 0)
            if weight_dtype == "bf16" and not k.startswith("time_embed"):
                v = v.astype(mx.bfloat16)
            elif weight_dtype == "bf16rounded32":  # the shipping MLX-py path: every weight rounded through bf16
                v = v.astype(mx.bfloat16).astype(mx.float32)
            elif weight_dtype == "engine32":  # the engine's fp32-compute mode: bf16 weights, timestep embedders in fp32
                v = v if k.startswith("time_embed") else v.astype(mx.bfloat16).astype(mx.float32)
            weights.append((k, v))
    dec.load_weights(weights)
    mx.eval(dec.parameters())
    return dec, null


def host_sinusoid_freqs(dim=256, max_period=10000):
    half = dim // 2
    return (np.exp(-math.log(max_period) * np.arange(half, dtype=np.float64) / half)).astype(np.float32)


def time_embedding(mod, t):
    """MLXTimestepEmbedding.__call__ with the sinusoid frequencies computed on the host (float64 -> float32)."""
    import mlx.core as mx

    freqs = mx.array(host_sinusoid_freqs(mod.in_channels))
    args = (t * mod.scale)[:, None].astype(mx.float32) * freqs[None, :]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    temb = mod.linear_2(mod.act1(mod.linear_1(emb)))
    proj = mod.time_proj(mod.act2(temb))
    return temb, proj.reshape(proj.shape[0], 6, -1)


def dit_forward(dec, xt, t, enc, ctx, dtype):
    """Reference DiT forward under the shared dtype contract. xt/ctx [B,T,*] fp32, t [B] fp32, enc [B,L,2048] fp32."""
    import mlx.core as mx
    import mlx.nn as nn

    B = xt.shape[0]
    temb_t, proj_t = time_embedding(dec.time_embed, t)
    temb_r, proj_r = time_embedding(dec.time_embed_r, t - t)
    temb = (temb_t + temb_r).astype(dtype)
    proj = (proj_t + proj_r).astype(dtype)
    h = mx.concatenate([ctx.astype(dtype), xt.astype(dtype)], axis=-1)
    T0 = h.shape[1]
    if T0 % 2:
        h = mx.concatenate([h, mx.zeros((B, 1, h.shape[2]), dtype=h.dtype)], axis=1)
    h = dec.proj_in(h)
    e = dec.condition_embedder(enc.astype(dtype))
    L = h.shape[1]
    cos_np, sin_np = rope_tables(L)
    cos, sin = mx.array(cos_np)[None, None], mx.array(sin_np)[None, None]
    smask = mx.array(sliding_mask(L)).astype(dtype)[None, None]
    for layer in dec.layers:
        mod = layer.scale_shift_table.astype(dtype) + proj
        sh, sc, g, csh, csc, cg = mx.split(mod, 6, axis=1)
        n = layer.self_attn_norm(h) * (1 + sc) + sh
        a = layer.self_attn
        q = a.q_norm(a.q_proj(n).reshape(B, L, a.num_heads, a.head_dim)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(n).reshape(B, L, a.num_kv_heads, a.head_dim)).transpose(0, 2, 1, 3)
        v = a.v_proj(n).reshape(B, L, a.num_kv_heads, a.head_dim).transpose(0, 2, 1, 3)
        q32, k32 = q.astype(mx.float32), k.astype(mx.float32)

        def rot(x):
            hh = x.shape[-1] // 2
            return mx.concatenate([-x[..., hh:], x[..., :hh]], axis=-1)

        q = (q32 * cos + rot(q32) * sin).astype(dtype)
        k = (k32 * cos + rot(k32) * sin).astype(dtype)
        k = a._repeat_kv(k, a.n_rep)
        v = a._repeat_kv(v, a.n_rep)
        m = smask if layer.layer_type == "sliding_attention" else None
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask=m)
        o = a.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))
        h = h + o * g
        n = layer.cross_attn_norm(h)
        c = layer.cross_attn
        EL = e.shape[1]
        q = c.q_norm(c.q_proj(n).reshape(B, L, c.num_heads, c.head_dim)).transpose(0, 2, 1, 3)
        k = c.k_norm(c.k_proj(e).reshape(B, EL, c.num_kv_heads, c.head_dim)).transpose(0, 2, 1, 3)
        v = c.v_proj(e).reshape(B, EL, c.num_kv_heads, c.head_dim).transpose(0, 2, 1, 3)
        k = c._repeat_kv(k, c.n_rep)
        v = c._repeat_kv(v, c.n_rep)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=c.scale, mask=None)
        h = h + c.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))
        n = layer.mlp_norm(h) * (1 + csc) + csh
        h = h + layer.mlp(n) * cg
    sh, sc = mx.split(dec.scale_shift_table.astype(dtype) + mx.expand_dims(temb, 1), 2, axis=1)
    h = dec.norm_out(h) * (1 + sc) + sh
    h = dec.proj_out(h)
    return h[:, :T0, :].astype(mx.float32)


def stage_dit(force, variants):
    import mlx.core as mx

    for v in variants:
        name = f"dit-{v}.safetensors"
        if done(name, force):
            continue
        enc = load(f"enc-{v}.safetensors")
        dec, null = build_decoder(v)
        rs = np.random.RandomState(11)
        ehs = mx.array(enc["encoder_hidden_states"])
        null_e = mx.broadcast_to(mx.array(enc["null_condition_emb"]), ehs.shape)
        ctx_h = mx.array(enc["context_hints"])
        ctx_s = mx.array(enc["context_silence"])
        x = mx.array(rs.standard_normal((1, FRAMES, 64)).astype(np.float32))
        t = mx.array([0.75], dtype=mx.float32)
        out = {"x": np.array(x), "t": np.array(t)}
        t0 = time.time()
        for tag, c, e in (("silence_cond", ctx_s, ehs), ("silence_uncond", ctx_s, null_e), ("hints_cond", ctx_h, ehs)):
            y = dit_forward(dec, x, t, e, c, mx.bfloat16)
            mx.eval(y)
            out["v_" + tag] = np.array(y)
        print("dit forwards", time.time() - t0)
        # fp32-compute twins (the parity contract: bf16 is chaotic, see PORT-NOTES) for every case below
        dec32, _ = build_decoder(v, "engine32")
        for tag, c, e in (("silence_cond", ctx_s, ehs), ("silence_uncond", ctx_s, null_e), ("hints_cond", ctx_h, ehs)):
            y = dit_forward(dec32, x, t, e, c, mx.float32)
            mx.eval(y)
            out["v32_" + tag] = np.array(y)
        y = dit_forward(dec32, mx.concatenate([x, x]), mx.concatenate([t, t]), mx.concatenate([ehs, null_e]), mx.concatenate([ctx_s, ctx_s]), mx.float32)
        mx.eval(y)
        out["v32_batch2"] = np.array(y)
        # batch-2 (CFG layout) equals the two singles?
        yb = dit_forward(dec, mx.concatenate([x, x]), mx.concatenate([t, t]), mx.concatenate([ehs, null_e]), mx.concatenate([ctx_s, ctx_s]), mx.bfloat16)
        mx.eval(yb)
        out["v_batch2"] = np.array(yb)
        # odd length
        xo = mx.array(rs.standard_normal((1, ODD_FRAMES, 64)).astype(np.float32))
        eo = mx.array(rs.standard_normal((1, 40, 2048)).astype(np.float32) * 0.5)
        co = mx.array(rs.standard_normal((1, ODD_FRAMES, 128)).astype(np.float32) * 0.5)
        to = mx.array([0.3], dtype=mx.float32)
        yo = dit_forward(dec, xo, to, eo, co, mx.bfloat16)
        mx.eval(yo)
        out.update({"odd_x": np.array(xo), "odd_enc": np.array(eo), "odd_ctx": np.array(co), "odd_t": np.array(to), "odd_v": np.array(yo)})
        yo32 = dit_forward(dec32, xo, to, eo, co, mx.float32)
        mx.eval(yo32)
        out["odd_v32"] = np.array(yo32)
        # fp32-compute twin on bf16 weights (same weights, activations fp32): the dtype error floor
        y32 = dit_forward(dec32, x, t, ehs, ctx_s, mx.float32)
        mx.eval(y32)
        out["v_silence_cond_fp32"] = np.array(y32)
        # library path (acestep's own MLXDiTDecoder.__call__, fp32 weights) agrees with the rewritten forward in fp32
        yl, _ = dec32(x, mx.full((1,), 0.75), mx.full((1,), 0.75), ehs, ctx_s, cache=None, use_cache=False)
        mx.eval(yl)
        out["v_silence_cond_lib_fp32"] = np.array(yl)
        print("rewrite-vs-library fp32 relL2", rel_l2(out["v_silence_cond_fp32"], out["v_silence_cond_lib_fp32"]))
        print("bf16 vs fp32 compute relL2", rel_l2(out["v_silence_cond"], out["v_silence_cond_fp32"]))
        save(name, out)
        del dec, dec32
        mx.clear_cache()


def stage_dit_torch(force, variants):
    """torch fp32 DiT vs the MLX goldens: dtype floor, sliding-window mask equivalence at T>257 tokens."""
    import torch

    report = {}
    for v in variants:
        enc = load(f"enc-{v}.safetensors")
        g = load(f"dit-{v}.safetensors")
        model = torch_model(v)
        dec = model.decoder
        with torch.no_grad():
            x = torch.from_numpy(g["x"])
            t = torch.from_numpy(g["t"])
            ehs = torch.from_numpy(enc["encoder_hidden_states"])
            ctx = torch.from_numpy(enc["context_silence"])
            y, _ = dec(
                hidden_states=x, timestep=t, timestep_r=t, attention_mask=None, encoder_hidden_states=ehs,
                encoder_attention_mask=None, context_latents=ctx, use_cache=False,
            )
        y_orig = y.numpy()
        # same weights as the engine (bf16-rounded, timestep embedders left in fp32), torch fp32 compute and torch's own
        # create_4d_mask / SDPA path: isolates the architecture (sliding window, GQA, RoPE, AdaLN) from weight rounding
        with torch.no_grad():
            for n, prm in dec.named_parameters():
                if not n.startswith("time_embed"):
                    prm.data = prm.data.bfloat16().float()
            y, _ = dec(
                hidden_states=x, timestep=t, timestep_r=t, attention_mask=None, encoder_hidden_states=ehs,
                encoder_attention_mask=None, context_latents=ctx, use_cache=False,
            )
        y = y.numpy()
        r = {
            "torch_fp32_origweights_vs_mlx_fp32_engineweights_relL2": rel_l2(g["v32_silence_cond"], y_orig),
            "torch_fp32_bf16weights_vs_mlx_fp32_engineweights_relL2": rel_l2(g["v32_silence_cond"], y),
            "torch_fp32_bf16weights_vs_mlx_fp32_engineweights_maxabs": max_abs(g["v32_silence_cond"], y),
            "torch_fp32_vs_mlx_bf16_relL2": rel_l2(g["v_silence_cond"], y_orig),
            "tokens": FRAMES // 2,
        }
        report[v] = r
        print(v, r)
        del model
    # sliding mask: torch create_4d_mask (bidirectional, window 128) vs MLX -1e9 additive mask
    from acestep.models.xl_sft.modeling_acestep_v15_xl_base import create_4d_mask

    ok = True
    for L in (31, 129, 130, 257, 258, 375):
        tm = create_4d_mask(L, torch.float32, torch.device("cpu"), None, 128, True, False)[0, 0]
        mm = sliding_mask(L)
        visible_t = (tm == 0).numpy()
        visible_m = mm == 0
        same = bool((visible_t == visible_m).all())
        ok = ok and same
        print("sliding mask L", L, "identical visibility:", same)
    report["sliding_mask_identical_L31_129_130_257_258_375"] = ok
    json.dump(report, open(path("dit-torch-report.json"), "w"), indent=2)


# ----------------------------------------------------------------------------------------------------------------
# sampler
# ----------------------------------------------------------------------------------------------------------------
def schedule(steps, shift):
    raw = [1.0 - i / steps for i in range(steps)]
    if shift != 1.0:
        raw = [shift * t / (1.0 + (shift - 1.0) * t) for t in raw]
    return raw


def noise_array(frames, seed):
    import mlx.core as mx

    return np.array(mx.random.normal((1, frames, 64), key=mx.random.key(seed)))


def haar_dcw(xn, den, t, scaler=0.05, high=0.02):
    low_s, high_s = t * scaler, (1.0 - t) * high
    T = xn.shape[1]

    def dwt(x):
        if x.shape[1] % 2:
            x = np.concatenate([x, np.zeros_like(x[:, :1])], axis=1)
        e, o = x[:, 0::2], x[:, 1::2]
        return (e + o) / np.float32(math.sqrt(2)), (e - o) / np.float32(math.sqrt(2))

    xl, xh = dwt(xn)
    yl, yh = dwt(den)
    if low_s != 0:
        xl = xl + np.float32(low_s) * (xl - yl)
    if high_s != 0:
        xh = xh + np.float32(high_s) * (xh - yh)
    ev, od = (xl + xh) / np.float32(math.sqrt(2)), (xl - xh) / np.float32(math.sqrt(2))
    return np.stack([ev, od], axis=2).reshape(xn.shape[0], -1, xn.shape[2])[:, :T]


def torch_apg(cond, uncond, scale, buf):
    import torch
    from acestep.models.xl_sft.apg_guidance import apg_forward

    out = apg_forward(torch.from_numpy(cond), torch.from_numpy(uncond), scale, momentum_buffer=buf, dims=[1])
    return out.numpy()


def stage_solve(force, variants):
    import mlx.core as mx
    import torch
    from acestep.models.xl_sft.apg_guidance import MomentumBuffer

    for v in variants:
        name = f"solve-{v}.safetensors"
        if done(name, force):
            continue
        enc = load(f"enc-{v}.safetensors")
        dec, _ = build_decoder(v, "engine32")
        dtype = mx.float32
        steps = STEPS_TURBO if v == "turbo" else STEPS_SFT
        cfg = v == "sft"
        sched = schedule(steps, SHIFT)
        noise = noise_array(FRAMES, SEED_NOISE)
        ehs = mx.array(enc["encoder_hidden_states"])
        ctx = mx.array(enc["context_silence"])
        null_e = mx.broadcast_to(mx.array(enc["null_condition_emb"]), ehs.shape)
        xt = noise.copy()
        buf = MomentumBuffer()
        rec = {"noise": noise, "schedule": np.array(sched, dtype=np.float32)}
        t0 = time.time()
        for i, t in enumerate(sched):
            tt = mx.full((2 if cfg else 1,), t, dtype=mx.float32)
            xb = mx.array(np.concatenate([xt, xt]) if cfg else xt)
            if cfg:
                y = dit_forward(dec, xb, tt, mx.concatenate([ehs, null_e]), mx.concatenate([ctx, ctx]), dtype)
            else:
                y = dit_forward(dec, xb, tt, ehs, ctx, dtype)
            mx.eval(y)
            y = np.array(y)
            if cfg:
                cond, unc = y[:1], y[1:]
                vt = torch_apg(cond, unc, GUIDANCE_SFT, buf)
                rec[f"pred_cond_{i:02d}"] = cond
                rec[f"pred_uncond_{i:02d}"] = unc
            else:
                vt = y
            rec[f"vt_{i:02d}"] = vt
            before = xt
            if i == steps - 1:
                xt = before - vt * np.float32(t)
            else:
                xt = before - vt * np.float32(t - sched[i + 1])
            if v == "turbo":
                den = before - vt * np.float32(t)
                xt = haar_dcw(xt, den, t).astype(np.float32)
            xt = xt.astype(np.float32)
            rec[f"xt_{i:02d}"] = xt
            print(f"{v} step {i + 1}/{steps} {time.time() - t0:.1f}s", flush=True)
        rec["final"] = xt
        # the same solve with bf16 compute (the engine's default dtype): its distance to the fp32 solve is the floor
        decb, _ = build_decoder(v)
        xb16 = noise.copy()
        buf2 = MomentumBuffer()
        for i, t in enumerate(sched):
            tt = mx.full((2 if cfg else 1,), t, dtype=mx.float32)
            xb = mx.array(np.concatenate([xb16, xb16]) if cfg else xb16)
            y = dit_forward(decb, xb, tt, mx.concatenate([ehs, null_e]) if cfg else ehs, mx.concatenate([ctx, ctx]) if cfg else ctx, mx.bfloat16)
            mx.eval(y)
            y = np.array(y)
            vt = torch_apg(y[:1], y[1:], GUIDANCE_SFT, buf2) if cfg else y
            before = xb16
            xb16 = before - vt * np.float32(t if i == steps - 1 else t - sched[i + 1])
            if v == "turbo":
                xb16 = haar_dcw(xb16, before - vt * np.float32(t), t).astype(np.float32)
            xb16 = xb16.astype(np.float32)
        rec["final_bf16_python"] = xb16
        print(v, "python bf16-vs-fp32 final latents relL2", rel_l2(xb16, xt))
        save(name, rec, {"variant": v, "steps": steps, "shift": SHIFT, "guidance": GUIDANCE_SFT if cfg else 1.0})
        del dec
        mx.clear_cache()


# ----------------------------------------------------------------------------------------------------------------
# VAE
# ----------------------------------------------------------------------------------------------------------------
def build_vae():
    import mlx.core as mx
    from acestep.models.mlx.vae_model import MLXAutoEncoderOobleck
    from acestep.models.mlx.vae_convert import convert_vae_weights
    import torch
    from diffusers import AutoencoderOobleck

    d = os.path.join(snap(BUNDLE), "vae")
    pt = AutoencoderOobleck.from_pretrained(d, torch_dtype=torch.float32).eval()
    mv = MLXAutoEncoderOobleck.from_pytorch_config(pt)
    mv.load_weights(convert_vae_weights(pt))
    mx.eval(mv.parameters())
    return pt, mv


def tiled_decode(mv, z):
    """acestep core/generation/handler/mlx_vae_decode_native._mlx_decode_single, fp32."""
    import mlx.core as mx

    frames = z.shape[1]
    chunk, ov = 512, 64
    if frames <= chunk:
        return mv.decode(z)
    stride = chunk - 2 * ov
    n = math.ceil(frames / stride)
    parts, up = [], None
    for i in range(n):
        cs = i * stride
        ce = min(cs + stride, frames)
        ws = max(0, cs - ov)
        we = min(frames, ce + ov)
        a = mv.decode(z[:, ws:we, :])
        mx.eval(a)
        if up is None:
            up = a.shape[1] / (we - ws)
        ts = int(round((cs - ws) * up))
        te = int(round((we - ce) * up))
        end = a.shape[1] - te if te > 0 else a.shape[1]
        parts.append(a[:, ts:end, :])
    return mx.concatenate(parts, axis=1)


def stage_vae(force):
    import mlx.core as mx
    import torch

    if done("vae.safetensors", force):
        return
    pt, mv = build_vae()
    out = {}
    for v in VARIANTS:
        z = load(f"solve-{v}.safetensors")["final"]
        zm = mx.array(z)
        a = tiled_decode(mv, zm)
        mx.eval(a)
        out[f"audio_{v}"] = np.array(a)  # [1, N, 2]
        out[f"latents_{v}"] = z
    # short single-chunk decode + a >512-frame multi-chunk decode of random latents
    rs = np.random.RandomState(5)
    zs = rs.standard_normal((1, 40, 64)).astype(np.float32)
    a = mv.decode(mx.array(zs))
    mx.eval(a)
    out["short_latents"] = zs
    out["short_audio"] = np.array(a)
    # torch fp32 check of the full-graph decode on turbo latents (first 200 frames)
    with torch.no_grad():
        z = torch.from_numpy(out["latents_turbo"][:, :200, :]).transpose(1, 2)
        ya = pt.decode(z).sample.numpy()  # [1,2,N]
    ym = np.array(mv.decode(mx.array(out["latents_turbo"][:, :200, :]))).transpose(0, 2, 1)
    print("torch-vs-mlx VAE (200 frames) relL2", rel_l2(ym, ya), "maxabs", max_abs(ym, ya))
    save("vae.safetensors", out)
    json.dump({"vae_torch_vs_mlx_relL2_200frames": rel_l2(ym, ya), "maxabs": max_abs(ym, ya)}, open(path("vae-torch-report.json"), "w"))


# ----------------------------------------------------------------------------------------------------------------
# reference WAVs (the Python path as it ships)
# ----------------------------------------------------------------------------------------------------------------
def stage_reference(force, variants):
    import mlx.core as mx
    import soundfile as sf
    import acestep.models.mlx.dit_generate as dg

    def apg_fixed(pred_cond, pred_uncond, guidance_scale, momentum_state=None, norm_threshold=2.5):
        diff = pred_cond - pred_uncond
        if momentum_state is not None:
            diff = diff + (-0.75) * momentum_state.get("running", 0)
            momentum_state["running"] = diff
        if norm_threshold > 0:
            norm = mx.sqrt((diff * diff).sum(axis=1, keepdims=True))
            diff = diff * mx.minimum(mx.ones_like(norm), norm_threshold / norm)
        v1 = pred_cond / mx.sqrt((pred_cond * pred_cond).sum(axis=1, keepdims=True))
        orth = diff - (diff * v1).sum(axis=1, keepdims=True) * v1
        return pred_cond + (guidance_scale - 1) * orth

    dg._mlx_apg_forward = apg_fixed  # QMC's acestep_patches.mlx_apg_forward, verbatim semantics
    _, mv = build_vae()
    for v in variants:
        name = f"reference-{v}.safetensors"
        if done(name, force):
            continue
        enc = load(f"enc-{v}.safetensors")
        dec, null = build_decoder(v, "bf16rounded32")  # shipping path: bf16-origin weights, fp32 compute
        steps = STEPS_TURBO if v == "turbo" else STEPS_SFT
        cfg = v == "sft"
        t0 = time.time()
        res = dg.mlx_generate_diffusion(
            dec,
            encoder_hidden_states_np=enc["encoder_hidden_states"],
            context_latents_np=enc["context_silence"],
            src_latents_shape=(1, FRAMES, 64),
            seed=SEED_NOISE,
            infer_method="ode",
            shift=SHIFT,
            infer_steps=steps,
            guidance_scale=GUIDANCE_SFT if cfg else 1.0,
            null_condition_emb_np=enc["null_condition_emb"],
            dcw_enabled=(v == "turbo"),
            disable_tqdm=True,
        )
        lat = res["target_latents"]
        print(f"reference {v}: DiT {time.time() - t0:.1f}s")
        a = tiled_decode(mv, mx.array(lat))
        mx.eval(a)
        audio = np.array(a)[0]  # [N,2]
        sf.write(path(f"reference-{v}.wav"), audio, 48000, subtype="PCM_16")
        sf.write(path(f"reference-{v}.f32.wav"), audio, 48000, subtype="FLOAT")  # band levels are compared unquantized
        save(name, {"latents": lat, "audio": audio[None]})
        # same noise as the dumped golden noise? (mx.random key semantics, used by noise_array)
        del dec
        mx.clear_cache()


def stage_reference_f32():
    """Float32 WAVs of the reference renders (the PCM_16 files sit at the 16-bit noise floor above ~10 kHz)."""
    import soundfile as sf

    for v in VARIANTS:
        a = load(f"reference-{v}.safetensors")["audio"][0]
        sf.write(path(f"reference-{v}.f32.wav"), a, 48000, subtype="FLOAT")
        print("wrote", path(f"reference-{v}.f32.wav"))


# ---------------------------------------------------------------------------------------------------------------
# P1b: the 5 Hz planner (acestep-5Hz-lm-4B) -- prompts, FSM allowed sets, teacher-forced logits, sampler, YAML CoT.
# ---------------------------------------------------------------------------------------------------------------

PLANNER_REPO = "models--ACE-Step--acestep-5Hz-lm-4B"
TRACK = os.environ["QMC_GOLDEN_TRACK"]  # a track.json holding {"request": {"prompt", "lyrics"}}
PLANNER_DURATION = 30
LM_TEMPERATURE, LM_TOP_P, LM_CFG = 0.85, 0.9, 2.0


def planner_inputs():
    """Caption + French lyrics of the track.json named by QMC_GOLDEN_TRACK (read-only)."""
    d = json.load(open(TRACK))
    return d["request"]["prompt"], d["request"]["lyrics"]


def build_planner_handler():
    """The pinned LLMHandler wired to the mlx-lm backend exactly as `initialize` does, minus the checkpoint-dir lookup."""
    import mlx.core as mx
    from mlx_lm.utils import load as mlx_load
    from transformers import AutoTokenizer
    from acestep.constrained_logits_processor import MetadataConstrainedLogitsProcessor
    from acestep.gpu_config import get_global_gpu_config
    from acestep.llm_inference import LLMHandler

    model_dir = snap(PLANNER_REPO)
    h = LLMHandler()
    h.llm_tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    h._mlx_model, _ = mlx_load(model_dir)
    mx.eval(h._mlx_model.parameters())
    h._mlx_model_path = model_dir
    h.llm_backend, h.llm_initialized = "mlx", True
    maxd = get_global_gpu_config().max_duration_with_lm
    h.constrained_processor = MetadataConstrainedLogitsProcessor(tokenizer=h.llm_tokenizer, enabled=True, debug=False, max_duration=maxd)
    return h, maxd


class FSMRecorder:
    """Patches the processor class: per call records the state, the raw top-1, the language choice and the allowed set."""

    def __init__(self):
        from acestep.constrained_logits_processor import MetadataConstrainedLogitsProcessor as P

        self.P, self.rec, self.on = P, [], False
        self.sets, self.set_index = [], {}
        self.orig_call, self.orig_update = P.__call__, P.update_state
        rec = self

        def call(proc, input_ids, scores):
            if not rec.on or proc.generation_phase != "cot":
                return rec.orig_call(proc, input_ids, scores)
            import torch

            s0 = scores.clone()
            top1 = int(torch.argmax(s0[0]).item())
            cands = list(proc.language_prefix_tree.get((), []))
            lang = int(cands[int(torch.argmax(s0[0, torch.tensor(cands)]).item())]) if cands else -1
            st = proc.state.name
            out = rec.orig_call(proc, input_ids, scores)
            allowed = np.nonzero(out[0].numpy() > -np.inf)[0].astype(np.int32)
            key = allowed.tobytes()
            if key not in rec.set_index:
                rec.set_index[key] = len(rec.sets)
                rec.sets.append(allowed)
            rec.rec.append({"state": st, "top1": top1, "lang": lang, "set": rec.set_index[key], "tok": None})
            return out

        def update(proc, tok):
            if rec.on and proc.generation_phase == "cot" and rec.rec and rec.rec[-1]["tok"] is None:
                rec.rec[-1]["tok"] = int(tok)
            return rec.orig_update(proc, tok)

        P.__call__, P.update_state = call, update

    def begin(self):
        self.rec, self.on = [], True

    def end(self):
        self.on = False
        return self.rec


def stage_planner(force):
    import mlx.core as mx

    if done("planner-fsm.safetensors", force) and done("planner.json", force):
        return
    caption, lyrics = planner_inputs()
    h, maxd = build_planner_handler()
    tok = h.llm_tokenizer
    recorder = FSMRecorder()
    scenarios = {
        "free": dict(user={}, skip_caption=False, skip_language=False, skip_genres=True),
        "forced": dict(user={"bpm": 115, "keyscale": "C major", "duration": 30, "language": "fr", "timesignature": "4"}, skip_caption=False, skip_language=False, skip_genres=True),
        "genres": dict(user={"bpm": 90}, skip_caption=False, skip_language=False, skip_genres=False),
        "qmc": dict(user={"bpm": 115, "keyscale": "C major", "duration": 30}, skip_caption=False, skip_language=False, skip_genres=True),
    }
    out = {"caption": caption, "lyrics": lyrics, "max_duration": maxd, "scenarios": {}}
    arrays = {}
    for name, sc in scenarios.items():
        prompt = h.build_formatted_prompt(caption, lyrics, generation_phase="cot")
        mx.random.seed(1234)
        recorder.begin()
        cfg = dict(temperature=LM_TEMPERATURE, cfg_scale=1.0, negative_prompt="NO USER INPUT", top_k=None, top_p=LM_TOP_P,
                   repetition_penalty=1.0, target_duration=None, user_metadata=sc["user"] or None, skip_caption=sc["skip_caption"],
                   skip_language=sc["skip_language"], skip_genres=sc["skip_genres"], generation_phase="cot", caption=caption, lyrics=lyrics)
        text, status = h.generate_from_formatted_prompt(prompt, cfg=cfg, use_constrained_decoding=True, stop_at_reasoning=True)
        rec = recorder.end()
        print(name, status, repr(text[:300]), len(rec))
        arrays[f"{name}_tokens"] = np.array([r["tok"] if r["tok"] is not None else -1 for r in rec], dtype=np.int32)
        arrays[f"{name}_top1"] = np.array([r["top1"] for r in rec], dtype=np.int32)
        arrays[f"{name}_lang"] = np.array([r["lang"] for r in rec], dtype=np.int32)
        arrays[f"{name}_set"] = np.array([r["set"] for r in rec], dtype=np.int32)
        metadata, _ = h.parse_lm_output(text)
        out["scenarios"][name] = dict(cfg={k: v for k, v in sc.items()}, text=text, metadata=metadata, states=[r["state"] for r in rec])
    flat = np.concatenate(recorder.sets).astype(np.int32)
    arrays["sets_flat"] = flat
    arrays["sets_off"] = np.cumsum([0] + [len(s) for s in recorder.sets]).astype(np.int32)
    out["audio_code_ids"] = [int(min(h.constrained_processor.audio_code_token_ids)), int(max(h.constrained_processor.audio_code_token_ids)), len(h.constrained_processor.audio_code_token_ids)]
    out["newline"], out["eos"] = int(h.constrained_processor.newline_token), int(tok.eos_token_id)

    # Main flow = what QMC does (generate_with_stop_condition, llm_dit): phase 1 then phase 2 with LM-side CFG.
    mx.random.seed(1234)
    res = h.generate_with_stop_condition(
        caption=caption, lyrics=lyrics, infer_type="llm_dit", temperature=LM_TEMPERATURE, cfg_scale=LM_CFG, negative_prompt="NO USER INPUT",
        top_k=None, top_p=LM_TOP_P, target_duration=float(PLANNER_DURATION), user_metadata={"bpm": 115, "keyscale": "C major", "duration": PLANNER_DURATION})
    assert res["success"], res
    import re

    codes = [int(c) for c in re.findall(r"<\|audio_code_(\d+)\|>", res["audio_codes"])]
    meta = res["metadata"]
    cot_text = h._format_metadata_as_cot(meta)
    p1c = h.build_formatted_prompt(caption, lyrics, generation_phase="cot")
    p1u = h._build_unconditional_prompt(caption, lyrics, "", "NO USER INPUT", "cot")
    p2c = h.build_formatted_prompt_with_cot(caption, lyrics, cot_text)
    p2u = h._build_unconditional_prompt(caption, lyrics, cot_text, "NO USER INPUT", "codes")
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    out["main"] = dict(metadata=meta, cot_text=cot_text, n_codes=len(codes), codes=codes, prompts={"p1_cond": p1c, "p1_uncond": p1u, "p2_cond": p2c, "p2_uncond": p2u},
                       ids={k: enc(v) for k, v in {"p1_cond": p1c, "p1_uncond": p1u, "p2_cond": p2c, "p2_uncond": p2u}.items()})
    # CoT as the model generated it in phase 1 of the main flow (needed for the phase-1 teacher-forced sequence)
    out["main"]["phase1_tokens"] = arrays["qmc_tokens"].tolist()
    # tokenizer facts the Swift port checks
    out["tok"] = {"eos": int(tok.eos_token_id), "pad": int(tok.pad_token_id), "len": len(tok),
                  "audio_code_0": int(tok.convert_tokens_to_ids("<|audio_code_0|>")), "audio_code_63999": int(tok.convert_tokens_to_ids("<|audio_code_63999|>"))}
    json.dump(out, open(path("planner.json"), "w"), ensure_ascii=False, indent=1)
    save("planner-fsm.safetensors", arrays)
    print("main metadata", meta, "codes", len(codes), "cot", repr(cot_text))


EDGE_SCRIPTS = {
    # numeric extremes (bpm 300 walks the prefix [3,0,0]; duration 600; multi-token language and a sharp keyscale)
    "edge_max": dict(values={"BPM_VALUE": " 300\n", "CAPTION_VALUE": " A test.\n  Second line.\nduration:", "DURATION_VALUE": " 600\n",
                             "KEYSCALE_VALUE": " F# minor\n", "LANGUAGE_VALUE": " yue\n", "TIMESIG_VALUE": " 6\n"}, skip_genres=True),
    # numeric minima, genres enabled (character trie), a flat keyscale
    "edge_min": dict(values={"BPM_VALUE": " 30\n", "CAPTION_VALUE": " Short.\nduration:", "DURATION_VALUE": " 10\n", "GENRES_VALUE": "pop\n",
                             "KEYSCALE_VALUE": " Bb major\n", "LANGUAGE_VALUE": " en\n", "TIMESIG_VALUE": " 2\n"}, skip_genres=False),
}


def stage_planner_edge(force):
    """FSM driven by a scripted token sequence (no model): the walk through the numeric / keyscale / language / genres edges.
    Field names are the tokens the FSM itself offers; the values are forced; scores are flat except 5.0 on the scripted token."""
    import torch
    from transformers import AutoTokenizer
    from acestep.constrained_logits_processor import MetadataConstrainedLogitsProcessor

    if done("planner-fsm-edge.safetensors", force):
        return
    tok = AutoTokenizer.from_pretrained(snap(PLANNER_REPO), use_fast=True)
    proc = MetadataConstrainedLogitsProcessor(tokenizer=tok, enabled=True, debug=False, max_duration=600)
    arrays, meta, sets, index = {}, {}, [], {}
    V = len(tok)
    for name, sc in EDGE_SCRIPTS.items():
        proc.reset()
        proc.enabled = True
        proc.set_target_duration(None)
        proc.set_user_metadata(None)
        proc.set_stop_at_reasoning(True)
        proc.set_skip_genres(sc["skip_genres"])
        proc.set_skip_caption(False)
        proc.set_skip_language(False)
        proc.set_generation_phase("cot")
        top1, lang, setidx, toks, states = [], [], [], [], []
        pending = {}
        for _ in range(400):
            st = proc.state
            if st.name == "COMPLETED":
                break
            if st.name == "THINK_END_TAG":
                t = tok.eos_token_id
            elif st in proc.fixed_strings:
                t = proc._get_allowed_tokens_for_fixed_string(proc.fixed_strings[st])[0]
            else:
                if st.name not in pending:
                    pending[st.name] = list(tok.encode(sc["values"][st.name], add_special_tokens=False))
                t = pending[st.name].pop(0)
            scores = torch.zeros(1, V)
            scores[0, t] = 5.0
            s0 = scores.clone()
            states.append(st.name)
            cands = list(proc.language_prefix_tree.get((), []))
            lang.append(int(cands[int(torch.argmax(s0[0, torch.tensor(cands)]).item())]) if cands else -1)
            top1.append(int(torch.argmax(s0[0]).item()))
            out = proc(torch.tensor([[0]]), scores)
            allowed = np.nonzero(out[0].numpy() > -np.inf)[0].astype(np.int32)
            assert out[0, t].item() > -np.inf, (name, len(toks), tok.decode([t]), states[-1])
            key = allowed.tobytes()
            if key not in index:
                index[key] = len(sets)
                sets.append(allowed)
            setidx.append(index[key])
            toks.append(t)
            proc.update_state(t)
        arrays[f"{name}_tokens"] = np.array(toks, dtype=np.int32)
        arrays[f"{name}_top1"] = np.array(top1, dtype=np.int32)
        arrays[f"{name}_lang"] = np.array(lang, dtype=np.int32)
        arrays[f"{name}_set"] = np.array(setidx, dtype=np.int32)
        meta[name] = dict(skip_genres=sc["skip_genres"], text=tok.decode(toks), states=states, final_state=proc.state.name)
    arrays["sets_flat"] = np.concatenate(sets).astype(np.int32)
    arrays["sets_off"] = np.cumsum([0] + [len(x) for x in sets]).astype(np.int32)
    json.dump(meta, open(path("planner-fsm-edge.json"), "w"), indent=1)
    save("planner-fsm-edge.safetensors", arrays)
    print({k: (v["final_state"], len(v["states"]), v["text"]) for k, v in meta.items()})


def stage_planner_logits(force):
    """Teacher-forced logits: torch fp32 CPU (reference) and mlx-lm bf16 (the shipping dtype, yardstick)."""
    import mlx.core as mx

    if done("planner-logits.safetensors", force):
        return
    d = json.load(open(path("planner.json")))
    m = d["main"]
    plen1 = len(m["ids"]["p1_cond"])
    cot = [t for t in m["phase1_tokens"] if t >= 0]
    seqs = {
        "p1": m["ids"]["p1_cond"] + cot,
        "p2c": m["ids"]["p2_cond"] + [_code_id(c) for c in m["codes"][:64]],
        "p2u": m["ids"]["p2_uncond"] + [_code_id(c) for c in m["codes"][:64]],
    }
    plens = {"p1": plen1, "p2c": len(m["ids"]["p2_cond"]), "p2u": len(m["ids"]["p2_uncond"])}
    out = {}
    import torch
    from transformers import AutoModelForCausalLM

    model_dir = snap(PLANNER_REPO)
    tm = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    mlxm = None
    for k, ids in seqs.items():
        with torch.no_grad():
            lg = tm(torch.tensor([ids])).logits[0].float().numpy()
        heads = {"head": lg[:64], "gen": lg[plens[k] - 1 : plens[k] - 1 + 64]}
        for hk, v in heads.items():
            if k == "p2u" and hk == "head":
                continue
            out[f"{k}_{hk}_f32"] = v
        out[f"{k}_ids"] = np.array(ids, dtype=np.int32)
        out[f"{k}_plen"] = np.array([plens[k]], dtype=np.int32)
    del tm
    import gc

    gc.collect()
    from mlx_lm.utils import load as mlx_load

    mlxm, _ = mlx_load(model_dir)
    for k, ids in seqs.items():
        lg = np.array(mlxm(mx.array([ids])).astype(mx.float32))[0]
        out[f"{k}_gen_bf16"] = lg[plens[k] - 1 : plens[k] - 1 + 64]
        if not (k == "p2u"):
            out[f"{k}_head_bf16"] = lg[:64]
    save("planner-logits.safetensors", out)


def _code_id(c):
    from transformers import AutoTokenizer

    global _TOK
    try:
        _TOK
    except NameError:
        _TOK = AutoTokenizer.from_pretrained(snap(PLANNER_REPO), use_fast=True)
    return int(_TOK.convert_tokens_to_ids(f"<|audio_code_{c}|>"))


def stage_planner_misc(force):
    """MLX sampler draws on fixed logits (mlx-lm make_sampler as the pinned code builds it) and the YAML CoT."""
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    if done("planner-misc.json", force):
        return
    V = 217204
    draws = []
    sampler = make_sampler(temp=LM_TEMPERATURE, top_p=LM_TOP_P, top_k=0)
    mx.random.seed(777)
    for i in range(24):
        logits = mx.random.normal([1, V], key=mx.random.key(100 + i)) * 3.0
        lp = logits - mx.logsumexp(logits, keepdims=True)
        t = sampler(lp)
        mx.eval(t)
        draws.append(int(t.item()))
    # top-p only (deterministic part): the kept-set size for the same logits
    kept = []
    from mlx_lm.sample_utils import apply_top_p

    for i in range(4):
        logits = mx.random.normal([1, V], key=mx.random.key(100 + i)) * 3.0
        lp = logits - mx.logsumexp(logits, keepdims=True)
        f = apply_top_p(lp, LM_TOP_P)
        kept.append(int(mx.sum(f > -mx.inf).item()))
    # repetition penalty (the pinned loop's formula) on a small vector
    lg = np.array([2.0, -1.0, 0.5, 3.0, -2.0, 1.0], dtype=np.float32)
    rep_ids = [0, 1, 3, 3]
    sel = lg[rep_ids]
    mod = np.where(sel > 0, sel / 1.3, sel * 1.3)
    lg2 = lg.copy()
    lg2[rep_ids] = mod
    # YAML CoT formatting
    import yaml

    from acestep.llm_inference import LLMHandler

    h = LLMHandler()
    caps = [
        "Happy French nursery rhyme for toddlers, catchy kids dance song, playful female vocals, cheerful children's choir.",
        "A calm piano melody: slow, tender; with strings. And more words to force folding of the long plain scalar over the eighty column limit for sure, indeed.",
        " leading space", "trailing space ", "- starts with dash", "ends with colon:", "has # hash", "a #hash after space", "yes", "No", "null", "123", "1.5e3",
        "quote ' inside", "double \" inside", "tab\tinside", "unicode: café — naïve 日本語", "[bracket] start", "{brace} start", "*star", "&amp", "!bang", "%percent", "@at", "`tick",
        "2026-11-30", "", "x" * 200, ("word " * 40).strip(), "multi\nline", "Emotional ballad, 'quoted' and: colons, #tags.",
    ]
    cases = []
    for c in caps:
        md = {"bpm": 115, "caption": c, "duration": 30, "keyscale": "C major", "language": "fr", "timesignature": "4"}
        cases.append({"metadata": md, "cot": h._format_metadata_as_cot(md)})
    for lang in ["no", "en", "yes", "on", "off", "n", "y", "true", "null", "~", "ja"]:
        md = {"bpm": 90, "duration": 120, "keyscale": "A# minor", "language": lang, "timesignature": "3/4"}
        cases.append({"metadata": md, "cot": h._format_metadata_as_cot(md)})
    cases.append({"metadata": {"bpm": 100, "keyscale": "C major", "timesignature": "4", "duration": 30}, "cot": h._format_metadata_as_cot({"bpm": 100, "keyscale": "C major", "timesignature": "4", "duration": 30})})
    cases.append({"metadata": {}, "cot": h._format_metadata_as_cot({})})
    json.dump({"draws": draws, "kept": kept, "rep_in": lg.tolist(), "rep_ids": rep_ids, "rep_out": lg2.tolist(), "yaml": cases, "V": V}, open(path("planner-misc.json"), "w"), ensure_ascii=False, indent=1)
    print("draws", draws, "kept", kept)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["inputs", "text", "encoder", "dit", "dit-torch", "solve", "vae", "reference", "reference-f32", "planner", "planner-logits", "planner-misc", "planner-edge", "all"])
    p.add_argument("--force", action="store_true")
    p.add_argument("--variant", choices=["turbo", "sft"], action="append")
    a = p.parse_args()
    variants = a.variant or ["turbo", "sft"]
    s = a.stage
    if s in ("inputs", "all"):
        stage_inputs(a.force)
    if s in ("text", "all"):
        stage_text(a.force)
    if s in ("encoder", "all"):
        stage_encoder(a.force, variants)
    if s in ("dit", "all"):
        stage_dit(a.force, variants)
    if s in ("dit-torch", "all"):
        stage_dit_torch(a.force, variants)
    if s in ("solve", "all"):
        stage_solve(a.force, variants)
    if s in ("vae", "all"):
        stage_vae(a.force)
    if s in ("reference", "all"):
        stage_reference(a.force, variants)
    if s == "reference-f32":
        stage_reference_f32()
    if s == "planner":
        stage_planner(a.force)
    if s == "planner-logits":
        stage_planner_logits(a.force)
    if s == "planner-misc":
        stage_planner_misc(a.force)
    if s == "planner-edge":
        stage_planner_edge(a.force)


if __name__ == "__main__":
    sys.exit(main())

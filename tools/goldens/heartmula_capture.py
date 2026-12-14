"""HeartMuLa 3B (happy-new-year) + HeartCodec goldens for the MLX Swift engine.

Reference: HeartMuLa/heartlib @ 5858ca8 (build/heart-ref/heartlib, venv build/goldens-venv-heart), torch fp32 on CPU.
Writes $QUANTUM_DEV_DATA/QMC/goldens/heartmula/ (override: QMC_HEART_GOLDENS):

  python heartmula_capture.py tokenizer   prompt ids (tags + lyrics, QMC 0.3 format)            -> tokenizer.json
  python heartmula_capture.py lm          one sampled short generation, fully recorded           -> lm.safetensors, lm_meta.json
                                          (guided logits, raw cond/uncond logits, q draws, codes)
  python heartmula_capture.py lm-bf16     the same codes teacher-forced through the bf16 model   -> lm_bf16.safetensors
                                          (the reference's own bf16 distance, the yardstick)
  python heartmula_capture.py lm-eos      a run whose frame 5 carries an end token               -> lm_eos.safetensors
  python heartmula_capture.py codec       fixed codes (600 frames: two windows): RVQ, estimator, windows, SQ decoder, audio
                                                                                                 -> codec.safetensors, codec_meta.json

Everything stochastic is recorded: the exponential draws of `_multinomial_sample_one_no_sync` and the noise of every codec window.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file


def dev_data(subtree, override=None):
    """`override` (an environment variable's value) or $QUANTUM_DEV_DATA/<subtree>; no default location."""
    if override:
        return override
    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("set QUANTUM_DEV_DATA to the folder that holds the developer data (this script needs %s)" % subtree)
    return os.path.join(root, subtree)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = dev_data("QMC/goldens/heartmula", os.environ.get("QMC_HEART_GOLDENS"))
HUB = dev_data("QMC/hf", os.environ.get("HF_HOME")) + "/hub"

MULA = "HeartMuLa--HeartMuLa-oss-3B-happy-new-year"
CODEC = "HeartMuLa--HeartCodec-oss-20260123"
GEN = "HeartMuLa--HeartMuLaGen"


def snap(repo: str) -> str:
    d = f"{HUB}/models--{repo}/snapshots"
    return os.path.join(d, sorted(os.listdir(d))[0])


PROMPTS = {
    "p1": {"tags": "piano,happy,wedding,synthesizer,romantic",
           "lyrics": "[Intro]\n\n[Verse]\nThe sun creeps in across the floor\nI hear the traffic outside the door\n\n[Chorus]\nEvery day the light returns\n"},
    "p2": {"tags": "Synthwave, Nostalgic,Driving", "lyrics": "[Verse]\nMarche dans la nuit, Chérie ☀ 你好 мир\nLINE TWO With CAPS and  double  spaces\n[Outro]"},
    "p3": {"tags": "ambient,instrumental", "lyrics": "[Intro]\n\n[Interlude]\n\n[Interlude]\n\n[Outro]"},
    "p4": {"tags": "<tag>rock,guitar</tag>", "lyrics": "[Chorus]\nla la la"},
}
# the generation prompt: short, so a CPU reference finishes in minutes
GEN_PROMPT = {"tags": "piano,happy,wedding,synthesizer,romantic",
              "lyrics": "[Verse]\nThe sun creeps in across the floor\n[Chorus]\nEvery day the light returns\n"}
FRAMES = 24
SEED = 1234
CFG, TOPK, TEMP = 3.0, 50, 1.0


def np32(t: torch.Tensor) -> torch.Tensor:
    # always a copy: `.to(float32)` / `.cpu()` / `.contiguous()` return the same storage for a fp32 CPU tensor, and the reference mutates
    # its buffers in place (the window audio is overwritten by the crossfade: the first capture recorded the blended samples)
    return t.detach().to(torch.float32).clone().contiguous().cpu()


def make_pipe(tokenizer_dir: str, mula=None, dtype=torch.float32):
    from heartlib.pipelines import music_generation as pg
    from tokenizers import Tokenizer

    pipe = pg.HeartMuLaGenPipeline(
        heartmula_path="", heartcodec_path="", heartmula_device=torch.device("cpu"), heartcodec_device=torch.device("cpu"),
        heartmula_dtype=dtype, heartcodec_dtype=torch.float32, lazy_load=True, muq_mulan=None,
        text_tokenizer=Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json")),
        config=pg.HeartMuLaGenConfig.from_file(os.path.join(tokenizer_dir, "gen_config.json")))
    pipe.lazy_load = False  # `_forward` must not drop the model
    if mula is not None:
        pipe._mula = mula
    return pipe


def tokenizer() -> None:
    pipe = make_pipe(snap(GEN))
    out = {}
    for name, p in PROMPTS.items():
        m = pipe.preprocess(p, cfg_scale=CFG)
        out[name] = {"tags": p["tags"], "lyrics": p["lyrics"], "tokens": m["tokens"][0, :, -1].tolist(), "muq_idx": m["muq_idx"][0],
                     "length": int(m["tokens"].shape[1])}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/tokenizer.json", "w"), indent=1, ensure_ascii=False)
    print({k: v["length"] for k, v in out.items()})


class Recorder:
    """Hooks around `HeartMuLa.generate_frame`: logits, hiddens, draws and tokens of every sampled position."""

    def __init__(self, mula, forced: list[int] | None = None, eos_at: tuple[int, int, int] | None = None):
        import heartlib.heartmula.modeling_heartmula as mm

        self.mm = mm
        self.mula = mula
        self.forced = forced
        self.eos_at = eos_at  # (call index, token)
        self.calls = 0
        self.guided, self.q, self.tok = [], [], []
        self.c0_raw, self.last_h, self.dec_h = [], [], []
        self.orig_sample, self.orig_msample = mm.sample_topk, mm._multinomial_sample_one_no_sync
        mm.sample_topk = self.sample_topk
        mm._multinomial_sample_one_no_sync = self.msample
        def head_hook(m, i, o):  # a hook must return None (a tuple would replace the output)
            self.c0_raw.append(np32(o))
            self.last_h.append(np32(i[0]))

        def dec_hook(m, i, o):
            self.dec_h.append(np32(o[:, -1, :]))

        self.hooks = [mula.codebook0_head.register_forward_hook(head_hook), mula.decoder.register_forward_hook(dec_hook)]

    def sample_topk(self, logits, topk, temperature):
        self.guided.append(np32(logits))
        self.cur = self.calls
        self.calls += 1
        return self.orig_sample(logits, topk, temperature)

    def msample(self, probs):
        if self.forced is not None or self.eos_at is not None:
            tok = self.forced[self.cur] if self.forced is not None else None
            if self.eos_at is not None and self.cur == self.eos_at[0]:
                tok = self.eos_at[1]
            if tok is not None:
                self.q.append(torch.zeros_like(probs))
                self.tok.append(tok)
                return torch.full((probs.shape[0], 1), tok, dtype=torch.int)
        q = torch.empty_like(probs).exponential_(1)
        t = torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.int)
        self.q.append(np32(q))
        self.tok.append(int(t[0, 0]))
        return t

    def close(self):
        self.mm.sample_topk, self.mm._multinomial_sample_one_no_sync = self.orig_sample, self.orig_msample
        for h in self.hooks:
            h.remove()

    def tensors(self) -> dict[str, torch.Tensor]:
        n = len(self.tok) // 8
        d = {
            "guided": torch.stack(self.guided).reshape(n, 8, -1),            # [F, 8, V] CFG-combined logits that were sampled from
            "q": torch.stack(self.q).reshape(n, 8, -1),                       # [F, 8, V] exponential draws (zeros when forced)
            "codes": torch.tensor(self.tok, dtype=torch.int32).reshape(n, 8),  # [F, 8]
            "c0_raw": torch.stack(self.c0_raw),                               # [F, 2, V] backbone head, cond row, uncond row
            "last_h": torch.stack(self.last_h),                               # [F, 2, 3072]
        }
        dh = torch.stack(self.dec_h)  # [F*(7+... )]: the decoder runs once per codebook 1..7: [F*7, 2, 3072]
        ah = self.mula.audio_head.detach().to(torch.float32)
        d["dec_h"] = dh.reshape(n, 7, 2, -1)
        d["ci_raw"] = torch.stack([torch.stack([dh.reshape(n, 7, 2, -1)[f, i - 1] @ ah[i - 1] for i in range(1, 8)]) for f in range(n)])  # [F, 7, 2, V]
        return d


def run_lm(dtype, forced=None, eos_at=None, frames=FRAMES, seed=SEED):
    from heartlib.heartmula.modeling_heartmula import HeartMuLa

    mula = HeartMuLa.from_pretrained(snap(MULA), device_map="cpu", dtype=dtype)
    pipe = make_pipe(snap(GEN), mula=mula, dtype=dtype)
    rec = Recorder(mula, forced=forced, eos_at=eos_at)
    inputs = pipe.preprocess(GEN_PROMPT, cfg_scale=CFG)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = pipe._forward(inputs, max_audio_length_ms=(frames - 1) * 80, temperature=TEMP, topk=TOPK, cfg_scale=CFG)
    rec.close()
    return rec, out["frames"], inputs, mula


def lm() -> None:
    rec, frames, inputs, _ = run_lm(torch.float32)
    t = rec.tensors()
    t["frames"] = frames.to(torch.int32).contiguous()  # [8, F]
    t["prompt_tokens"] = inputs["tokens"][0].to(torch.int32).contiguous()
    os.makedirs(OUT, exist_ok=True)
    save_file(t, f"{OUT}/lm.safetensors")
    json.dump({"tags": GEN_PROMPT["tags"], "lyrics": GEN_PROMPT["lyrics"], "cfg": CFG, "topk": TOPK, "temperature": TEMP, "seed": SEED,
               "frames": int(frames.shape[1]), "muq_idx": inputs["muq_idx"][0], "prompt_len": int(inputs["tokens"].shape[1])},
              open(f"{OUT}/lm_meta.json", "w"), indent=1)
    print({k: tuple(v.shape) for k, v in t.items()})


def lm_bf16() -> None:
    ref = __import__("safetensors.torch", fromlist=["load_file"]).load_file(f"{OUT}/lm.safetensors")
    forced = ref["codes"].reshape(-1).tolist()
    rec, frames, _, _ = run_lm(torch.bfloat16, forced=forced)
    t = rec.tensors()
    save_file(t, f"{OUT}/lm_bf16.safetensors")
    print({k: tuple(v.shape) for k, v in t.items()})


def lm_eos() -> None:
    ref = __import__("safetensors.torch", fromlist=["load_file"]).load_file(f"{OUT}/lm.safetensors")
    forced = ref["codes"].reshape(-1)[: 8 * 6].tolist()  # frames 0..5 follow the recorded sequence
    # frame 5, codebook 3 carries an end token (8195 >= audio_eos_id 8193); the reference then keeps frames 0..4
    rec, frames, _, _ = run_lm(torch.float32, forced=forced + [0] * 8 * 20, eos_at=(5 * 8 + 3, 8195), frames=12)
    t = {"forced": torch.tensor(forced[: 5 * 8 + 3] + [8195], dtype=torch.int32), "frames": frames.to(torch.int32).contiguous()}
    save_file(t, f"{OUT}/lm_eos.safetensors")
    print("eos run: frames", tuple(frames.shape), "sampled calls", len(rec.tok))


def codec() -> None:
    from heartlib.heartcodec.modeling_heartcodec import HeartCodec
    from heartlib.heartcodec.models import flow_matching as fm_mod

    torch.manual_seed(7)
    model = HeartCodec.from_pretrained(snap(CODEC), device_map="cpu", dtype=torch.float32).eval()
    # the same patch QMC 0.3 applies (MPS rejects `.type(timesteps.type())`; on CPU both are identical)
    g = torch.Generator().manual_seed(11)
    codes = torch.randint(0, 8192, (8, 600), generator=g)
    rec: dict[str, torch.Tensor] = {}
    fm = model.flow_matching

    # --- RVQ dequantisation + cond projection
    with torch.no_grad():
        q = fm.vq_embed.get_output_from_indices(codes[None, :, :60].transpose(1, 2))
        rec["rvq.codes"] = codes[:, :60].to(torch.int32).contiguous()
        rec["rvq.out"] = np32(q)
        rec["rvq.cond"] = np32(fm.cond_feature_emb(q))

    # --- record: noise draws per inference_codes call, estimator calls (steps 1 and 6), SQ decoder calls
    state = {"in_fm": False, "noise": [], "w": -1, "est": 0}
    orig_randn = torch.randn

    def randn(*a, **k):
        t = orig_randn(*a, **k)
        if state["in_fm"]:
            state["noise"].append(t.clone())
        return t

    torch.randn = randn
    orig_inf = fm.inference_codes

    def inference_codes(codes_, true_latents, latent_length, incontext_length, **kw):
        state["w"] += 1
        state["est"] = 0
        w = state["w"]
        rec[f"w{w}.codes"] = np32(codes_[0]).to(torch.int32)
        rec[f"w{w}.true_latents"] = np32(true_latents)
        rec[f"w{w}.incontext_length"] = torch.tensor([incontext_length], dtype=torch.int32)
        state["in_fm"] = True
        out = orig_inf(codes_, true_latents, latent_length, incontext_length, **kw)
        state["in_fm"] = False
        rec[f"w{w}.noise"] = np32(state["noise"][-1])
        rec[f"w{w}.latents"] = np32(out)
        return out

    fm.inference_codes = inference_codes
    est = fm.estimator
    orig_fwd = est.forward

    def est_forward(hidden_states, timestep=None):
        out = orig_fwd(hidden_states, timestep=timestep)
        state["est"] += 1
        if state["est"] in (1, 6):
            w = state["w"]
            rec[f"w{w}.est{state['est']}.in"] = np32(hidden_states)
            rec[f"w{w}.est{state['est']}.t"] = np32(timestep)
            rec[f"w{w}.est{state['est']}.out"] = np32(out)
        return out

    est.forward = est_forward
    sq = model.scalar_model
    orig_dec = sq.decode
    sqrec = []

    def decode(x):
        y = orig_dec(x)
        sqrec.append((np32(x), np32(y)))
        return y

    sq.decode = decode
    with torch.inference_mode():
        wav = model.detokenize(codes)
    torch.randn = orig_randn
    for i, (x, y) in enumerate(sqrec):
        rec[f"sq{i}.in"] = x      # [2, 128, 744]  (channel halves as batch, channels first)
        rec[f"sq{i}.out"] = y     # [2, 1, 1, T]
    rec["codes"] = codes.to(torch.int32).contiguous()
    rec["audio"] = np32(wav)
    save_file({k: v.contiguous() for k, v in rec.items()}, f"{OUT}/codec.safetensors")
    json.dump({"frames": 600, "windows": state["w"] + 1, "steps": 10, "guidance": 1.25, "samples": int(wav.shape[-1])},
              open(f"{OUT}/codec_meta.json", "w"))
    print({k: tuple(v.shape) for k, v in rec.items()})


def codec_bf16() -> None:
    """The reference's own bf16 distance for the codec: the recorded estimator inputs and SQ latents through the codec loaded in bf16
    (heartlib's README says bf16 degrades the codec) and, for the solve, window 0 / 1 with the recorded noise and true latents."""
    from heartlib.heartcodec.modeling_heartcodec import HeartCodec
    from safetensors.torch import load_file

    g = load_file(f"{OUT}/codec.safetensors")
    out: dict[str, torch.Tensor] = {}
    dtypes = [d for d in (("bf16", torch.bfloat16), ("fp16", torch.float16)) if d[0] in os.environ.get("QMC_CODEC_DTYPES", "bf16,fp16").split(",")]
    for name, dt in dtypes:
        model = HeartCodec.from_pretrained(snap(CODEC), device_map="cpu", dtype=dt).eval()
        fm = model.flow_matching
        with torch.inference_mode():
            for w in (0, 1):
                for s in (1, 6):
                    o = fm.estimator(g[f"w{w}.est{s}.in"].to(dt), timestep=g[f"w{w}.est{s}.t"].to(dt))
                    out[f"{name}.w{w}.est{s}.out"] = np32(o)
            for w in (0, 1):
                codes = g[f"w{w}.codes"].to(torch.long)
                L = int(g[f"w{w}.incontext_length"][0])
                torch.manual_seed(5)
                import torch as T

                orig = T.randn
                T.randn = lambda *a, **k: g[f"w{w}.noise"].to(dt)
                try:
                    lat = fm.inference_codes([codes], g[f"w{w}.true_latents"].to(dt), 744, L, guidance_scale=1.25, num_steps=10, disable_progress=True, scenario="other_seg")
                finally:
                    T.randn = orig
                out[f"{name}.w{w}.latents"] = np32(lat)
            if os.environ.get("QMC_CODEC_SKIP_SQ") != "1":  # the CPU convolutions in half precision take tens of minutes
                x = g["sq0.in"].to(dt)
                out[f"{name}.sq0.out"] = np32(model.scalar_model.decode(x))
        del model
    save_file({k: v.contiguous() for k, v in out.items()}, f"{OUT}/codec_lowprec{os.environ.get('QMC_CODEC_SUFFIX', '')}.safetensors")
    print({k: tuple(v.shape) for k, v in out.items()})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"tokenizer": tokenizer, "lm": lm, "lm-bf16": lm_bf16, "lm-eos": lm_eos, "codec": codec, "codec-bf16": codec_bf16}[sys.argv[1]]()

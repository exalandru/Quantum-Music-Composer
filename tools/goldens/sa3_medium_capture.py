"""Golden capture for the SA3 Medium port (reference: official stable-audio-3 PyTorch path, fp32, CPU).

Run in build/goldens-venv-sa3:   python tools/goldens/sa3_medium_capture.py [cases...]

Writes $QUANTUM_DEV_DATA/QMC/goldens/sa3-medium/ (outside the repo):
  tokenizer.json            ids / masks for a handful of prompts (and the T5 ids the model sees)
  <case>.safetensors        tensors of one full generate() call: conditioning, every DiT call (x, t, output), the schedule,
                            every random draw (init noise, ping-pong noise per step, SAME-decoder noises), final latents,
                            per-chunk decoder inputs/outputs, final audio (with the reference's own decoder noise) and the
                            same decode with the noise draws zeroed (the reference is stochastic there, see PORT-NOTES)
  <case>.json               scalar facts (sizes, valid lengths, sigmas)
Nothing here is shipped. The HF token is not needed: the weights are read from the local cache (HF_HUB_OFFLINE=1).
"""

import json
import os
import sys
import time


def dev_data(subtree, override=None):
    """`override` (an environment variable's value) or $QUANTUM_DEV_DATA/<subtree>; no default location."""
    if override:
        return override
    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("set QUANTUM_DEV_DATA to the folder that holds the developer data (this script needs %s)" % subtree)
    return os.path.join(root, subtree)


if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = dev_data("QMC/hf")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # the sliding-window flex path only logs failures, then falls back

import numpy as np
import torch
from safetensors.numpy import save_file

import stable_audio_3.inference.sampling as sampling
from stable_audio_3.model import StableAudioModel


OUT = dev_data("QMC/goldens/sa3-medium", os.environ.get("QMC_SA3_GOLDENS"))
os.makedirs(OUT, exist_ok=True)

CASES = {
    # 8 s: latent 152 >= 128, so the reference decodes in two overlapping chunks; padding mask has 1 padded token
    "a": dict(prompt="Warm analog synthwave instrumental for a night drive: pulsing bassline, gated-reverb drums, soaring lead, 118 BPM, A minor",
              duration=8.0, steps=8, seed=1234),
    # 3 s: latent 98 < 128, unchunked decode; 1 padded token as well
    "b": dict(prompt="solo upright bass, slow jazz ballad", duration=3.0, steps=8, seed=7),
}

TOKENIZER_PROMPTS = [
    "A beautiful piano arpeggio grows into a grand cinematic climax",
    "",
    "lofi house loop, 85 BPM — «café» 音楽 🎹",
    "word " * 300,
    "  leading and trailing spaces  ",
]


def np32(t):
    return t.detach().to(torch.float32).cpu().numpy().copy()


def bf16_pass(names):
    """The reference's own bf16 distance (the yardstick for the Swift bf16 compute): the DiT in bf16 (torch, CPU) fed the recorded fp32
    inputs, and a whole solve in bf16 with the recorded noise replayed. Written to <case>.bf16.safetensors."""
    from safetensors.numpy import load_file
    m = StableAudioModel.from_pretrained("medium", device="cpu", model_half=False)
    for name in names:
        c = CASES[name]
        g = load_file(f"{OUT}/{name}.safetensors")
        tl = g["noise.init"].shape[-1]
        valid = g["padding_mask"].astype(bool)
        dit = m.model.model
        dit.to(torch.bfloat16)
        rec = {}
        cross = torch.from_numpy(g["cross_attn_cond"]).to(torch.bfloat16)
        glob = torch.from_numpy(g["global_cond"]).to(torch.bfloat16)
        local = torch.zeros(1, 257, tl, dtype=torch.bfloat16)
        pm = torch.from_numpy(valid)
        with torch.no_grad():
            for i in range(c["steps"]):
                x = torch.from_numpy(g[f"dit.step{i}.x"]).to(torch.bfloat16)
                t = torch.from_numpy(g[f"dit.step{i}.t"])
                out = dit(x, t, cross_attn_cond=cross, global_cond=glob, local_add_cond=local, padding_mask=pm)
                rec[f"dit.step{i}.out"] = np32(out)
        # a whole solve, replaying the recorded draws in order (init noise, then one per step)
        order = [g["noise.init"]] + [g[f"noise.step{i}"] for i in range(c["steps"])]
        state = {"i": 0}
        orig_randn, orig_randn_like = torch.randn, torch.randn_like

        def replay(*a, **k):
            r = torch.from_numpy(order[state["i"]])
            state["i"] += 1
            return r

        torch.randn, torch.randn_like = replay, lambda x, *a, **k: replay()
        try:
            lat = m.generate(prompt=c["prompt"], duration=c["duration"], steps=c["steps"], seed=c["seed"], return_latents=True,
                             sample_size=SA3_SAMPLE_SIZE)
        finally:
            torch.randn, torch.randn_like = orig_randn, orig_randn_like
        rec["latents"] = np32(lat)
        save_file({k: np.ascontiguousarray(v) for k, v in rec.items()}, f"{OUT}/{name}.bf16.safetensors")
        print("bf16", name, "latents rel to fp32:", float(np.linalg.norm(rec["latents"] - g["latents"]) / np.linalg.norm(g["latents"])), flush=True)
        dit.to(torch.float32)  # not exact (weights were rounded), reload for the next case
        m = StableAudioModel.from_pretrained("medium", device="cpu", model_half=False)


SA3_SAMPLE_SIZE = 16777216


def t5fp32_pass(names):
    """The whole reference run again with the T5Gemma encoder upcast to fp32 (the reference loads it in bf16) and the recorded random
    draws replayed: the distance between the two reference runs is the reference's own T5-dtype sensitivity, and this run is what the Swift
    fp32 pipeline is held to end to end. Written to <case>.t5fp32.safetensors."""
    from safetensors.numpy import load_file
    m = StableAudioModel.from_pretrained("medium", device="cpu", model_half=False)
    m.model.conditioner.conditioners["prompt"].model.float()
    for name in names:
        c = CASES[name]
        g = load_file(f"{OUT}/{name}.safetensors")
        order = [g["noise.init"]] + [g[f"noise.step{i}"] for i in range(c["steps"])]
        j = 0
        while f"noise.chunk{j}.bottleneck" in g:
            order += [g[f"noise.chunk{j}.bottleneck"], g[f"noise.chunk{j}.tokens"]]
            j += 1
        rec = {}
        for label, n_draws, kw in (("latents", 1 + c["steps"], dict(return_latents=True)), ("audio", len(order), {})):
            state = {"i": 0}
            orig_randn, orig_randn_like = torch.randn, torch.randn_like

            def replay(*a, **k):
                r = torch.from_numpy(order[state["i"]])
                state["i"] += 1
                return r

            torch.randn, torch.randn_like = replay, lambda x, *a, **k: replay()
            try:
                out = m.generate(prompt=c["prompt"], duration=c["duration"], steps=c["steps"], seed=c["seed"], sample_size=SA3_SAMPLE_SIZE, **kw)
            finally:
                torch.randn, torch.randn_like = orig_randn, orig_randn_like
            rec[label] = np32(out)
        save_file({k: np.ascontiguousarray(v) for k, v in rec.items()}, f"{OUT}/{name}.t5fp32.safetensors")
        rl = float(np.linalg.norm(rec["latents"] - g["latents"]) / np.linalg.norm(g["latents"]))
        ra = float(np.linalg.norm(rec["audio"] - g["audio"]) / np.linalg.norm(g["audio"]))
        print("t5fp32", name, "latents rel to the bf16-T5 reference:", rl, "audio:", ra, flush=True)


def main():
    only_t5 = sys.argv[1:] == ["t5"]
    if sys.argv[1:2] == ["bf16"]:
        return bf16_pass(sys.argv[2:] or list(CASES))
    if sys.argv[1:2] == ["t5fp32"]:
        return t5fp32_pass(sys.argv[2:] or list(CASES))
    wanted = [] if only_t5 else (sys.argv[1:] or list(CASES))
    t0 = time.time()
    m = StableAudioModel.from_pretrained("medium", device="cpu", model_half=False)
    print("loaded", time.time() - t0, flush=True)
    cond = m.model.conditioner.conditioners["prompt"]
    print("T5 dtype", next(cond.model.parameters()).dtype, "DiT dtype", next(m.model.model.parameters()).dtype, flush=True)
    tok = cond.tokenizer

    # ---- tokenizer + T5 ------------------------------------------------------------------------------------------
    tj = []
    with torch.no_grad():
        for p in TOKENIZER_PROMPTS:
            enc = tok([p], truncation=True, max_length=cond.max_length, padding="max_length", return_tensors="pt")
            tj.append(dict(prompt=p, ids=enc["input_ids"][0].tolist(), mask=enc["attention_mask"][0].tolist()))
    json.dump(tj, open(f"{OUT}/tokenizer.json", "w"))
    print("tokenizer cases", len(tj), flush=True)

    for name in wanted:
        c = CASES[name]
        print("case", name, c, flush=True)
        rec = {}
        draws = []  # (phase, kind, tensor)
        state = {"phase": "init", "step": 0, "chunk": 0}
        orig_randn, orig_randn_like = torch.randn, torch.randn_like

        def randn(*a, **k):
            r = orig_randn(*a, **k)
            draws.append((state["phase"], "randn", r.clone()))
            return r

        def randn_like(x, *a, **k):
            r = orig_randn_like(x, *a, **k)
            draws.append((state["phase"], "randn_like", r.clone()))
            return r

        # DiT calls
        dit = m.model.model
        orig_dit_forward = dit.forward
        calls = []

        def dit_forward(x, t, **kw):
            i = len(calls)
            state["phase"] = f"step{i}"
            if i == 0:
                info_out, info = orig_dit_forward(x, t, **kw, return_info=True)
                for li in (0, 1, 11, 23):
                    rec[f"layer{li}"] = np32(info["hidden_states"][li])
            out = orig_dit_forward(x, t, **kw)
            calls.append(dict(x=np32(x), t=np32(t), out=np32(out)))
            if i == 0:
                rec["cross_attn_cond"] = np32(kw["cross_attn_cond"])
                rec["global_cond"] = np32(kw["global_cond"])
                rec["local_add_cond_absmax"] = np.array([kw["local_add_cond"].abs().max().item()], dtype=np.float32)
                pm = kw.get("padding_mask")
                rec["padding_mask"] = pm.to(torch.float32).cpu().numpy().copy() if pm is not None else np.zeros(1, np.float32)
            return out

        # decoder chunks
        ae = m.same.model
        orig_decode = ae.decode
        chunks = []

        def decode(latents, *a, **k):
            j = len(chunks)
            state["phase"] = f"chunk{j}"
            out = orig_decode(latents, *a, **k)
            chunks.append(dict(inp=np32(latents), out=np32(out)))
            return out

        orig_build = sampling.build_schedule

        def build_schedule(*a, **k):
            r = orig_build(*a, **k)
            rec["sigmas"] = np32(r)
            kk = dict(k)
            rec["effective_seq_len"] = np.array([float(kk["effective_seq_len"].flatten()[0]) if kk.get("effective_seq_len") is not None else -1], dtype=np.float32)
            return r

        torch.randn, torch.randn_like = randn, randn_like
        dit.forward = dit_forward
        ae.decode = decode
        sampling.build_schedule = build_schedule
        try:
            t1 = time.time()
            audio = m.generate(prompt=c["prompt"], duration=c["duration"], steps=c["steps"], seed=c["seed"])
            print("generate", time.time() - t1, audio.shape, flush=True)
            latents_audio = audio
        finally:
            torch.randn, torch.randn_like = orig_randn, orig_randn_like
            dit.forward = orig_dit_forward
            ae.decode = orig_decode
            sampling.build_schedule = orig_build

        # noise draws, by phase
        for ph, kind, t in draws:
            n = np32(t)
            if ph == "init":
                rec["noise.init"] = n
            elif ph.startswith("step"):
                rec[f"noise.{ph}"] = n
            else:
                idx = sum(1 for k in rec if k.startswith(f"noise.{ph}."))
                rec[f"noise.{ph}.{'bottleneck' if idx == 0 else 'tokens'}"] = n
        for i, cl in enumerate(calls):
            for k, v in cl.items():
                rec[f"dit.step{i}.{k}"] = v
        for j, ch in enumerate(chunks):
            rec[f"chunk{j}.in"] = ch["inp"]
            rec[f"chunk{j}.out"] = ch["out"]
        rec["audio"] = np32(audio)

        # the final latents: the last step's output of the sampler is x after the last update
        # (re-derived here from the recorded calls so the golden does not rely on a second generate())
        sig = rec["sigmas"].reshape(-1, c["steps"] + 1)[0]
        x = rec["noise.init"]
        for i in range(c["steps"]):
            tcur, tnext = float(sig[i]), float(sig[i + 1])
            den = x - np.float32(tcur) * rec[f"dit.step{i}.out"]
            x = (np.float32(1 - tnext) * den + np.float32(tnext) * rec[f"noise.step{i}"]).astype(np.float32)
        rec["latents"] = x.astype(np.float32)

        # decode again with every random draw of the decoder zeroed: how much the reference's own noise matters
        torch.randn_like = lambda x, *a, **k: torch.zeros_like(x)
        try:
            lat = torch.from_numpy(rec["latents"])
            with torch.no_grad():
                a0 = m.same.decode(lat)
            rec["audio_decoder_noise_off"] = np32(a0)
        finally:
            torch.randn_like = orig_randn_like
        # and the unchunked decode of the same latents with the recorded noise of chunk 0 is not meaningful; skip.

        meta = dict(case=c, latent_len=int(rec["noise.init"].shape[-1]), audio_len=int(audio.shape[-1]),
                    padded_valid=int(rec["padding_mask"].sum()) if rec["padding_mask"].ndim > 1 else -1,
                    chunks=len(chunks), draws=[(p, k, list(t.shape)) for p, k, t in draws])
        json.dump(meta, open(f"{OUT}/{name}.json", "w"), indent=1)
        save_file({k: np.ascontiguousarray(v) for k, v in rec.items()}, f"{OUT}/{name}.safetensors")
        print("saved", name, {k: v.shape for k, v in list(rec.items())[:6]}, flush=True)

    # T5 raw hidden for the tokenizer prompt 0 (before padding)
    with torch.no_grad():
        enc = tok([TOKENIZER_PROMPTS[0], TOKENIZER_PROMPTS[1]], truncation=True, max_length=cond.max_length, padding="max_length", return_tensors="pt")
        h = cond.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"].bool())["last_hidden_state"]
        emb, mask = cond(["A beautiful piano arpeggio grows into a grand cinematic climax", ""], "cpu")
        sec = m.model.conditioner.conditioners["seconds_total"]([8.0, 0.0, 384.0, 400.0, 59.5], "cpu")[0]
    # The reference loads T5Gemma in bf16 (transformers 5 keeps the checkpoint dtype); the same weights upcast to fp32 give the
    # fp32-compute golden the Swift fp32 path is held to tightly.
    cond.model.float()
    with torch.no_grad():
        h32 = cond.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"].bool())["last_hidden_state"]
    save_file({"t5.hidden_fp32": np32(h32)}, f"{OUT}/t5_fp32.safetensors")
    save_file({
        "t5.hidden": np32(h), "t5.ids": enc["input_ids"].numpy().astype(np.int32), "t5.mask": enc["attention_mask"].numpy().astype(np.int32),
        "t5.padded": np32(emb), "t5.padding_embedding": np32(cond.padding_embedding),
        "seconds.embed": np32(sec),
    }, f"{OUT}/t5.safetensors")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()

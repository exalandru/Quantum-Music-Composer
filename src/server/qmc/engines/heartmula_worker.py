"""One HeartMuLa generation, in a process of its own: `python -I heartmula_worker.py JOB.json`.

This file runs under the *HeartMuLa runtime's* interpreter, not the server's: heartlib pins torch, numpy and
transformers to versions that ACE-Step's stack cannot share, so the two live in separate virtual environments. It
therefore imports nothing from `qmc` and uses only the standard library plus what heartlib brings. It is started with
`-I` so that the directory it sits in (which holds `base.py`, `acestep.py`...) does not shadow anything.

Protocol: one JSON object per line on stdout (`stage`, `step`+`total`, `done`); everything else is log noise that the
server forwards to its log. The job file carries every input, so nothing depends on argv parsing.

Three things heartlib does not do on Apple Silicon are done here rather than in a fork of it:

* `torch.compile` fails on Metal (`device_assert_async`), so TorchDynamo is off. The environment variable is set by
  the server; it is repeated here because a worker run by hand should behave the same.
* HeartCodec's `timestep_embedding` builds its frequencies with `.type(timesteps.type())`, which MPS tensors reject.
* The pipeline saves with torchaudio, which needs torchcodec (and ffmpeg libraries); soundfile writes the same file.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

#: The length of what was written, for the `done` line (a one-slot box: the patched method cannot return it).
_SECONDS = [0.0]

#: One progress line per this many frames (80 ms of audio each): about once a second, not once per token.
STEP_EVERY = 12


def emit(**fields) -> None:
    print(json.dumps(fields), flush=True)


def _die_with_parent(parent: int) -> None:
    """If the server goes away, so does the generation: nobody is left to receive it, and it holds the GPU."""

    def watch() -> None:
        while True:
            time.sleep(2)
            if os.getppid() != parent:
                os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _patch(torch, soundfile, fmt: str) -> None:
    from heartlib.heartcodec.models import transformer as codec_transformer
    from heartlib.pipelines import music_generation as pipeline

    def timestep_embedding(self, timesteps, max_period=10000, scale=1000):
        half = self.flow_t_size // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, device=timesteps.device) / half
        ).to(timesteps.dtype)
        args = timesteps[:, None] * freqs[None] * scale
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.flow_t_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    codec_transformer.PixArtAlphaCombinedFlowEmbeddings.timestep_embedding = timestep_embedding

    def progress(iterable):
        total = len(iterable)
        emit(stage="Composing")
        for index, item in enumerate(iterable):
            if index % STEP_EVERY == 0:
                emit(step=index, total=total)
            yield item

    pipeline.tqdm = progress

    seconds = _SECONDS

    def postprocess(self, model_outputs, save_path):
        emit(stage="Decoding the audio")
        wav = self.codec.detokenize(model_outputs["frames"].to(self.codec_device))
        self._unload()
        seconds[0] = wav.shape[-1] / 48000
        subtype = "PCM_24"
        soundfile.write(save_path, wav.to(torch.float32).cpu().numpy().T, 48000, format=fmt.upper(), subtype=subtype)

    pipeline.HeartMuLaGenPipeline.postprocess = postprocess


def main(job_path: str) -> int:
    with open(job_path, encoding="utf-8") as fp:
        job = json.load(fp)
    _die_with_parent(int(job["parent"]))

    emit(stage="Loading HeartMuLa")
    import soundfile
    import torch
    from heartlib.pipelines import music_generation as pipeline
    from tokenizers import Tokenizer

    _patch(torch, soundfile, job["format"])

    ckpt = job["ckpt"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pipe = pipeline.HeartMuLaGenPipeline(
        heartmula_path=job["mula"],
        heartcodec_path=os.path.join(ckpt, "HeartCodec-oss"),
        heartmula_device=device,
        heartcodec_device=device,
        heartmula_dtype=torch.bfloat16,
        # bf16 degrades HeartCodec audibly (heartlib's own README); it is small enough to stay in fp32.
        heartcodec_dtype=torch.float32,
        # Weights are loaded when first used and dropped after: HeartMuLa and the codec never need to coexist.
        lazy_load=True,
        muq_mulan=None,
        text_tokenizer=Tokenizer.from_file(os.path.join(ckpt, "tokenizer.json")),
        config=pipeline.HeartMuLaGenConfig.from_file(os.path.join(ckpt, "gen_config.json")),
    )

    torch.manual_seed(int(job["seed"]))
    with torch.no_grad():
        pipe(
            {"tags": job["tags"], "lyrics": job["lyrics"]},
            max_audio_length_ms=int(job["duration_ms"]),
            save_path=job["out"],
            topk=int(job["topk"]),
            temperature=float(job["temperature"]),
            cfg_scale=float(job["cfg_scale"]),
        )
    emit(done=job["out"], seconds=round(_SECONDS[0], 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))

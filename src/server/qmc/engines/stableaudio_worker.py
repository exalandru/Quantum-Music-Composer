"""One Stable Audio 3 generation, in a process of its own: `python -I stableaudio_worker.py JOB.json`.

Runs under the Stable Audio runtime's interpreter, not the server's (see `isolated.py` for the protocol and for why).
It imports nothing from `qmc`. The server has already put the weights in a Hugging Face cache and points `HF_HOME` at
it with `HF_HUB_OFFLINE=1`: the library resolves its model by repository name, so this is how it finds the pinned
copy, and how a song can never depend on the network or on a token.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time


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


def main(job_path: str) -> int:
    with open(job_path, encoding="utf-8") as fp:
        job = json.load(fp)
    _die_with_parent(int(job["parent"]))

    emit(stage="Loading Stable Audio")
    import soundfile
    import torch
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.inference import sampling

    def progress(iterable, *args, **kwargs):
        try:
            total = len(iterable)
        except TypeError:
            total = int(job["steps"])
        for index, item in enumerate(iterable):
            emit(step=index, total=total)
            yield item

    # The default sampler (pingpong) counts with `trange`, the others with `tqdm`.
    sampling.tqdm = progress
    sampling.trange = lambda count, *args, **kwargs: progress(range(count))

    device = job["device"]
    model = StableAudioModel.from_pretrained(job["model"], device=device)

    emit(stage="Composing")
    audio = model.generate(
        prompt=job["prompt"], duration=float(job["duration"]),
        steps=int(job["steps"]), cfg_scale=float(job["cfg_scale"]), apg_scale=float(job["apg_scale"]),
        seed=int(job["seed"]),
    )
    emit(stage="Writing the audio")
    wave = audio[0].to(torch.float32).cpu()
    peak = float(wave.abs().max())
    if peak > 1.0:  # a hard clip is a click; a gain change is not
        wave = wave / peak
    sample_rate = int(model.model.sample_rate)
    soundfile.write(job["out"], wave.numpy().T, sample_rate, format=job["format"].upper(), subtype="PCM_24")
    emit(done=job["out"], seconds=round(wave.shape[-1] / sample_rate, 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))

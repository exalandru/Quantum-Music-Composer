"""The waveform the player draws: 200 loudness values for a track, computed once and kept beside it.

Computed when a song finishes, so that the page never decodes audio itself (a six-minute FLAC is tens of megabytes
before it is a picture). Tracks made before this existed get theirs the first time they are asked for.

Loudness is the RMS of each slice, scaled so the loudest is 1: the shape of the song (the intro, the drop, the
breakdown) rather than the sample peaks, which sit at full scale all through a mastered track.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BUCKETS = 200
FILE = "peaks.json"


def compute(audio: Path, buckets: int = BUCKETS) -> dict[str, Any]:
    """`{"peaks": [...], "duration": seconds}`. Raises when the file is not audio the library can read."""
    import numpy as np
    import soundfile

    with soundfile.SoundFile(audio) as f:
        frames, rate = f.frames, f.samplerate
        if frames <= 0 or rate <= 0:
            raise ValueError(f"{audio.name} holds no audio")
        buckets = min(buckets, frames)
        edges = np.linspace(0, frames, buckets + 1).astype(int)
        loudness = np.zeros(buckets)
        for i, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            f.seek(int(start))
            block = f.read(int(end - start), dtype="float32", always_2d=True)
            if block.size:
                loudness[i] = float(np.sqrt(np.mean(np.square(block))))
    top = loudness.max()
    peaks = (loudness / top if top > 0 else loudness).round(3)
    return {"peaks": peaks.tolist(), "duration": round(frames / rate, 3)}


def load_or_compute(folder: Path, audio_name: str) -> dict[str, Any]:
    """The cached waveform of a track, computing and caching it when there is none yet."""
    cache = folder / FILE
    if cache.is_file():
        try:
            return json.loads(cache.read_text())
        except json.JSONDecodeError:
            logger.warning("%s is damaged: computing it again", cache)
    result = compute(folder / audio_name)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(cache)
    return result

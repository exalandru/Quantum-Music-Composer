#!/usr/bin/env python3
"""Reference peaks of a 16-bit PCM WAV with the standard library only: 200 bins, RMS (0.3 peaks.py) or max-abs.

Usage: peaks_ref.py <file.wav> <rms|maxabs> [buckets]
"""
import json
import math
import struct
import sys
import wave

path, mode = sys.argv[1], sys.argv[2]
buckets = int(sys.argv[3]) if len(sys.argv) > 3 else 200
with wave.open(path) as w:
    channels, width, frames = w.getnchannels(), w.getsampwidth(), w.getnframes()
    assert width == 2, "16-bit only"
    raw = w.readframes(frames)
samples = struct.unpack("<%dh" % (frames * channels), raw)
buckets = min(buckets, frames)
edges = [int(i * frames / buckets) for i in range(buckets + 1)]
values = []
for a, b in zip(edges[:-1], edges[1:]):
    block = [s / 32768.0 for s in samples[a * channels:b * channels]]
    if not block:
        values.append(0.0)
    elif mode == "rms":
        values.append(math.sqrt(sum(x * x for x in block) / len(block)))
    else:
        values.append(max(abs(x) for x in block))
top = max(values)
print(json.dumps({"peaks": [round(v / top if top else v, 3) for v in values]}))

"""Spectral band levels of WAVs (mean dB per band), for comparing the Swift engine with the Python reference.

    build/goldens-venv/bin/python tools/goldens/band_levels.py <swift.wav> <reference.wav> [label]

Mean power per band per STFT frame (n_fft 2048, hann, hop 512, mid channel), in dB, averaged over frames louder
than -90 dB overall. No sample correlation: the two renders use different rounding paths and are not expected to match.
"""
import sys

import numpy as np
import soundfile as sf

BANDS = [("<1k", 0, 1000), ("1-4k", 1000, 4000), ("4-10k", 4000, 10000), ("10-16k", 10000, 16000), (">16k", 16000, 24000)]


def levels(path):
    x, sr = sf.read(path, dtype="float32")
    mid = x.mean(axis=1) if x.ndim == 2 else x
    n, hop = 2048, 512
    win = np.hanning(n).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(mid, n)[::hop]
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2 / (win**2).sum()
    freqs = np.fft.rfftfreq(n, 1 / sr)
    total = 10 * np.log10(spec.sum(axis=1) + 1e-20)
    keep = total > -90
    out = {}
    for name, lo, hi in BANDS:
        sel = (freqs >= lo) & (freqs < hi)
        p = spec[keep][:, sel].mean(axis=1)
        out[name] = float((10 * np.log10(p + 1e-20)).mean())
    return out, sr, len(mid) / sr


if __name__ == "__main__":
    a, sa, da = levels(sys.argv[1])
    b, sb, db = levels(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else ""
    print(f"{label} swift: {sys.argv[1]} ({sa} Hz, {da:.2f}s)   reference: {sys.argv[2]} ({sb} Hz, {db:.2f}s)")
    print(f"{'band':8s}{'swift dB':>10s}{'ref dB':>10s}{'delta':>8s}")
    for name, _, _ in BANDS:
        print(f"{name:8s}{a[name]:10.1f}{b[name]:10.1f}{a[name] - b[name]:8.1f}")

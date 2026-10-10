"""MiniMax Music 3 (MiniMax), natively: `minimaxmusic.cpp`, a ggml port with a Metal backend.

The model writes a whole song from a *structured caption* and lyrics: an 8B language model plans the song (50 ms a
frame), a 2.4B flow-matching transformer renders it in windows of eight seconds, a VAE decodes it. 44.1 kHz stereo, up
to six minutes. One static executable (`make mm`) that the app carries; one process per song; the weights are GGUF
conversions that download without an account. There is no Python and no environment.

**It is slow here**: about 5.7x real time on an M3 Ultra (340 s for one minute: 75 s of planning, 236 s of
diffusion, 24 s of decoding), with a peak of 14 GB. That is the cost of the best quality we have measured, and the
reason progress is reported per phase.

The prompt is a description, ideally in the trained format ("Global Metadata", bpm, key, scale, emotional progression,
"Vocal Details", "Arrangement": the model card recommends it and `tools/webui/example/` in the port holds 61 official
ones), though plain prose works. Lyrics carry section tags (`[Verse]`, `[Chorus]`, `[Instrumental]`); a song without
words is asked for with tags alone. Tempo and key are appended to the caption in the format the model was trained on.
There is no language control: the model follows the lyrics.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
from pathlib import Path

from qmc import settings
from qmc.engines import isolated
from qmc.engines.base import ModelInfo, ParamSpec, Request, Result, Run
from qmc.engines.isolated import GB, Component, tree_size

logger = logging.getLogger(__name__)

#: Pinned, like every engine here: the weights at a revision, the code by `scripts/build-mm.sh`.
REPO = ("Serveurperso/MiniMax-Music3-GGUF", "d4f7a6402a4ca10c8b3ca2f648c8a46c103558bc")
#: The Q8 set: the quality the spike was judged on. (The port also ships Q6/Q5/Q4 for the language model and the DiT.)
FILES = (
    "MiniMax-Music3-language_model-Q8_0.gguf",
    "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf",
    "MiniMax-Music3-transformer-Q8_0.gguf",
    "MiniMax-Music3-condition_encoder-F32.gguf",
    "MiniMax-Music3-vocoder-F32.gguf",
)
MAX_SECONDS = 360
DEFAULT_SECONDS = 120
FIELDS = ("lyrics", "instrumental", "bpm", "key", "duration")
#: What a song without words is asked for with: the structure, and nothing to sing.
INSTRUMENTAL_LYRICS = "[Intro]\n\n[Verse]\n\n[Pre-Chorus]\n\n[Chorus]\n\n[Bridge]\n\n[Chorus]\n\n[Outro]"

_FRAME = re.compile(r"^\[AR\] Frame (\d+)/(\d+)")
_WINDOW = re.compile(r"^\[DiT\] Window (\d+)/(\d+)")
_DECODE = re.compile(r"^\[VAE\] Graph")
_PLANNED = re.compile(r"^\[AR\] Song \d+: (\d+) frames")

COMPONENTS = (
    Component("minimax-music-3", "MiniMax Music 3", "generator",
              "Complete songs up to six minutes, from a structured description and lyrics. The best quality we have "
              "measured, and slow: about six times real time. Q8 weights. No account needed.",
              ("models",), int(12.83 * GB)),
)
BY_ID = {c.id: c for c in COMPONENTS}


def caption_with_hints(prompt: str, bpm: int | None, key: str, instrumental: bool) -> str:
    """Tempo and key in the form the model was trained on (`bpm is 100. key is D, and scale is minor.`)."""
    parts = [prompt.strip()]
    if instrumental:
        parts.append("Instrumental, no vocals.")
    # A structured caption states its own tempo and key. The fields are for plain prose: appended to a caption that
    # already says otherwise they would contradict it, and the model would be told two tempos.
    if bpm and not re.search(r"\bbpm\b", prompt, re.I):
        parts.append(f"bpm is {bpm}.")
    if key and not re.search(r"\bkey\b", prompt, re.I):
        tonic, _, scale = key.partition(" ")
        parts.append(f"key is {tonic}, and scale is {scale or 'major'}.")
    hints = parts[1:]
    if not hints:
        return parts[0]
    # In a structured caption they belong where the model looks for them (the "Basic Attributes" line); in prose, last.
    attributes = re.search(r"^(Basic Attributes:[^\n]*)$", parts[0], re.M)
    if attributes:
        return parts[0].replace(attributes.group(1), attributes.group(1).rstrip() + " " + " ".join(hints), 1)
    return ("\n" if "\n" in parts[0] else " ").join(parts)


class MiniMaxMusic:
    id = "minimax-music-3"
    label = "MiniMax Music 3"
    fields = FIELDS
    prompt_label = "Description"
    prompt_placeholder = (
        "Global Metadata\nBasic Attributes: bpm is 100. key is D, and scale is minor. Synthwave, instrumental.\n"
        "Global Emotional Progression: …\nArrangement\nPrimary: …"
    )
    prompt_help = (
        "A description of the song, 1000 characters at most. The trained format is a structured caption (Global "
        "Metadata, Vocal Details, Arrangement): the wand writes one from a few words. Tempo and key come from their "
        "fields. Lyrics take section tags like [Verse] and [Chorus]. About six times real time on this Mac: a minute "
        "of music takes about six."
    )
    params = (
        ParamSpec("model", "Model", "choice", "music-3", choices=("music-3",),
                  labels={"music-3": "Music 3 (Q8)"},
                  descriptions={"music-3": "the best quality we have measured, and the slowest"}),
        ParamSpec("steps", "Diffusion steps", "int", 30, "Per eight-second window. Fewer is faster and rougher.",
                  4, 60, 1),
        ParamSpec("lm_cfg", "Planner guidance", "float", 1.5, "How strictly the planner follows the description.",
                  1, 4, 0.1),
        ParamSpec("dit_cfg", "Synthesis guidance", "float", 1.7, "How strictly the sound follows the description.",
                  1, 4, 0.1),
        ParamSpec("lm_top_k", "Planner top-k", "int", 50, "Sampling pool of the planner: lower is safer.", 1, 200, 1),
        ParamSpec("format", "Output format", "choice", "wav", choices=("wav", "flac")),
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def _models(self) -> Path:
        return settings.engine_dir(self.id) / "models"

    # ── Availability and catalogue ─────────────────────────────────────────

    def availability(self) -> str | None:
        return None

    def _installed(self, component: Component) -> bool:
        return all((self._models / name).is_file() for name in FILES)

    def models(self) -> list[ModelInfo]:
        out = []
        for c in COMPONENTS:
            installed = self._installed(c)
            out.append(ModelInfo(
                id=c.id, label=c.label, kind=c.kind, description=c.description,  # type: ignore[arg-type]
                installed=installed, size_bytes=self.disk_usage(c.id) if installed else 0,
                expected_bytes=c.expected_bytes, removable=installed, loaded=False,
            ))
        return out

    def disk_usage(self, model_id: str) -> int:
        return tree_size(self._models)

    def remove(self, model_id: str) -> None:
        with self._lock:  # a song in progress is reading it
            shutil.rmtree(self._models, ignore_errors=True)

    def install(self, model_id: str) -> None:
        from huggingface_hub import hf_hub_download

        repo, revision = REPO
        for name in FILES:
            hf_hub_download(repo, name, revision=revision, local_dir=self._models)

    def _ensure(self, run: Run) -> None:
        if not self._installed(COMPONENTS[0]):
            run.stage("Downloading MiniMax Music 3 (about 13 GB)")
            self.install("minimax-music-3")
            run.check()

    # ── Memory: nothing stays resident ─────────────────────────────────────

    def loaded(self) -> str | None:
        return None

    def unload(self) -> None:
        pass

    # ── Generation ─────────────────────────────────────────────────────────

    def generate(self, request: Request, out_dir: Path, run: Run) -> Result:
        import json

        p = request.params
        fmt = str(p.get("format", "wav"))
        if fmt not in ("wav", "flac"):
            raise ValueError(f"unsupported output format {fmt!r}")
        instrumental = request.instrumental or not request.lyrics.strip()
        caption = caption_with_hints(request.prompt, request.bpm, request.key, instrumental)
        if not caption:
            raise ValueError("MiniMax Music 3 needs a description")
        seconds = min(float(request.duration or DEFAULT_SECONDS), MAX_SECONDS)

        with self._lock:
            self._ensure(run)
            binary = isolated.native_binary("QMC_MM", "MiniMax Music 3 (mm-synth)", "mm")
            wav = out_dir / "song.wav"
            job = out_dir / "minimax-request.json"
            job.write_text(json.dumps({
                "caption": caption, "lyrics": INSTRUMENTAL_LYRICS if instrumental else request.lyrics,
                "duration": seconds, "steps": int(p.get("steps", 30)),
                # One seed for both stages: the planner (structure, melody) and the sound (noise) are replayed together.
                "seed": request.seed, "lm_seed": request.seed,
                "lm_cfg": float(p.get("lm_cfg", 1.5)), "dit_cfg": float(p.get("dit_cfg", 1.7)),
                "lm_top_k": int(p.get("lm_top_k", 50)), "output_format": "wav24",
            }))
            state = _Progress(run)
            try:
                isolated.run_process(
                    [str(binary), "--models", str(self._models), "--request", str(job), "--out", str(wav)],
                    run, state.line,
                )
            finally:
                job.unlink(missing_ok=True)
                # The replay request (with the sampled codes) the executable writes beside every track: not ours.
                wav.with_suffix(".json").unlink(missing_ok=True)
            if not wav.is_file():
                raise RuntimeError("MiniMax Music 3 finished without writing audio")
            length = _length(wav)  # before the conversion: the standard library reads WAV only
            if fmt == "flac":
                wav = _to_flac(wav)
        return Result(audio=wav, meta={"caption": caption, "duration": length})


class _Progress:
    """The executable's log, as progress: planning (frames), synthesis (windows), decoding."""

    def __init__(self, run: Run) -> None:
        self.run = run
        self.stage = ""

    def line(self, line: str) -> bool:
        if match := _FRAME.match(line):
            self._enter("Planning the song")
            self.run.step(int(match.group(1)), int(match.group(2)))
        elif match := _WINDOW.match(line):
            self._enter("Synthesizing")
            self.run.step(int(match.group(1)) - 1, int(match.group(2)))
        elif _DECODE.match(line):
            self._enter("Decoding the audio")
        else:
            return bool(_PLANNED.match(line))
        return True

    def _enter(self, stage: str) -> None:
        if stage != self.stage:
            self.stage = stage
            self.run.stage(stage)


def _length(path: Path) -> float | None:
    import wave

    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except (OSError, EOFError, wave.Error):
        return None


def _to_flac(wav: Path) -> Path:
    """The same 24-bit samples, losslessly smaller."""
    import soundfile

    flac = wav.with_suffix(".flac")
    data, rate = soundfile.read(wav, dtype="int32")
    soundfile.write(flac, data, rate, subtype="PCM_24")
    wav.unlink()
    return flac

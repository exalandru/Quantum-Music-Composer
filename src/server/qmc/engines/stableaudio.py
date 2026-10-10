"""Stable Audio 3 (Stability AI): Medium natively, Small-Music through PyTorch.

Music only, instrumental, in seconds. Conditioned on a *description*: the catalogue-style paragraph that its training
metadata (Freesound, AudioSparx) looks like, so a long, specific prompt is what works. No lyrics, no tempo or key
control and no language; tempo and key are put in the prompt as text, which the model reads as hints.

**Medium** (1.4B, up to 6 minutes) needs CUDA and Flash Attention 2 in Stability's own library, so it runs through
`sa3.cpp`: a ggml port with a Metal backend, built as one static executable (`make sa3`) that the app carries. Its
weights are GGUF conversions that download without an account. One process per song, no Python.

**Small-Music** and its **base** run through Stability's PyTorch library, in an environment of their own
(`isolated.py`: the package pins torch 2.7.1 and transformers 5). Their weights are *gated* on Hugging Face: they
download only for an account that has accepted Stability's community licence on the model page, so the install says
so when it is refused instead of failing with a bare 403.

There is no negative prompt, deliberately: with the base model any non-empty one (even a single word) turns the output
into loud, bright noise (RMS 0.8 against 0.18, on MPS and on CPU alike), so the library's control is not safe to expose.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path

from qmc import settings
from qmc.engines import isolated
from qmc.engines.base import ModelInfo, ParamSpec, Request, Result, Run
from qmc.engines.isolated import GB, Component, tree_size

logger = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("stableaudio_worker.py")

#: Pinned, like every engine here: a resolution must never move the model code under saved seeds.
STABLE_AUDIO = "git+https://github.com/Stability-AI/stable-audio-3.git@3a82c807b69cf4b7c5c05270011a5d5e47abac18"
REQUIREMENTS = (f"stable-audio-3 @ {STABLE_AUDIO}",)

#: The model's own ceiling.
MAX_SECONDS = {"medium": 380, "small-music": 120, "small-music-base": 120}
DEFAULT_SECONDS = 60
MODELS = tuple(MAX_SECONDS)

#: The GGUF set `sa3-generate --model medium` resolves by name in one directory: (repository, revision, file).
_MEDIUM = ("thepatch/stable-audio-3-medium-GGUF", "380a7b25ba6b3b12563b01193227580a9ae7dac0")
_T5 = ("thepatch/t5gemma-b-b-ul2-GGUF", "26caadf5cb1b6523370caff61f6a32337f46625e")
MEDIUM_FILES = (
    (*_MEDIUM, "stable-audio-3-medium-dit-1.5B-v1.0-F16.gguf"),
    # The autoencoder stays F32: it is the last net the audio crosses, and the cheap one to keep exact.
    (*_MEDIUM, "stable-audio-3-medium-same-l-v1.0-F32.gguf"),
    (*_MEDIUM, "stable-audio-3-medium-conditioner-v1.0-F32.gguf"),
    (*_T5, "t5gemma-b-b-ul2-encoder-0.3B-v1.0-F16.gguf"),
    (*_T5, "t5gemma-b-b-ul2-v1.0-vocab.gguf"),
)
#: `sa3-generate`'s last line: `wrote song.wav  (audio 60.00s, elapsed 15.65s, seed 1)`.
_WROTE = re.compile(r"^wrote .*\(audio ([0-9.]+)s")
FIELDS = ("bpm", "key", "duration")

def _cache_dir(repo: str) -> str:
    """Where Hugging Face's cache keeps a repository, under the engine directory."""
    return "hf/hub/models--" + repo.replace("/", "--")


COMPONENTS = (
    Component("core", "Stable Audio runtime", "core",
              "The Python environment Stable Audio 3 runs in (PyTorch). Required.",
              ("runtime",), int(0.6 * GB), False),
    Component("medium", "Stable Audio 3 Medium", "generator",
              "The largest open Stable Audio: the best quality, up to six minutes, in about fifteen seconds for one. "
              "Runs natively (sa3.cpp, Metal). No account needed.",
              ("medium",), int(6.9 * GB)),
    Component("small-music", "Stable Audio 3 Small-Music", "generator",
              "Post-trained: instrumental music up to two minutes, in eight steps. Fast, and the least varied. "
              "Gated: accept Stability AI's licence on Hugging Face first.",
              (_cache_dir("stabilityai/stable-audio-3-small-music"),), int(3.49 * GB),
              repo=("stabilityai/stable-audio-3-small-music", "8bdfb53c6b0fbc62113cd571fd37373efe15fa14")),
    Component("small-music-base", "Stable Audio 3 Small-Music (base)", "generator",
              "The model before post-training: about fifty steps, with guidance and APG. Slower, "
              "and more varied. Same licence as the other.",
              (_cache_dir("stabilityai/stable-audio-3-small-music-base"),), int(4.76 * GB),
              repo=("stabilityai/stable-audio-3-small-music-base", "4249e9179cd64a03fc016919c88d0e6f2c5617f3")),
)
BY_ID = {c.id: c for c in COMPONENTS}


def with_hints(prompt: str, bpm: int | None, key: str) -> str:
    """Tempo and key, as the model can read them: words in the prompt."""
    parts = [prompt.strip().rstrip(",")]
    if bpm:
        parts.append(f"{bpm} BPM")
    if key:
        parts.append(key)
    return ", ".join(p for p in parts if p)


class StableAudio:
    id = "stable-audio-3"
    label = "Stable Audio 3"
    fields = FIELDS
    prompt_label = "Prompt"
    prompt_placeholder = (
        "A nostalgic synthwave instrumental for a night drive: warm analog pads, a pulsing bassline, "
        "gated-reverb drums and a soaring lead."
    )
    prompt_help = (
        "Describe the track like a catalogue entry: genre, instruments, mood, energy. Longer and more specific "
        "works better. Instrumental only (no lyrics). BPM and key are added to the prompt as text: hints, not "
        "controls."
    )
    params = (
        ParamSpec("model", "Model", "choice", "medium", choices=MODELS,
                  help="Medium: the best quality, up to 6 minutes (about 7 GB). Small-Music: 2 minutes, smaller and "
                       "faster. Base: Small before post-training, with guidance. The first use downloads the model."),
        ParamSpec("steps", "Diffusion steps", "int", 8,
                  "Post-trained models are distilled for 8, more rarely helps. Base: around 50.", 1, 100, 1,
                  by_model={"medium": 8, "small-music": 8, "small-music-base": 50}),
        ParamSpec("cfg_scale", "Guidance (CFG)", "float", 7.0, "How strictly the prompt is followed.", 1, 15, 0.5,
                  only_models=("small-music-base",)),
        ParamSpec("apg_scale", "APG scale", "float", 1.0,
                  "Adaptive projected guidance: 1 is full APG, 0 is plain CFG.", 0, 1, 0.1,
                  only_models=("small-music-base",)),
        ParamSpec("format", "Output format", "choice", "wav", choices=("wav", "flac")),
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def _root(self) -> Path:
        return settings.engine_dir(self.id)

    @property
    def _runtime(self) -> Path:
        return self._root / "runtime"

    @property
    def _hf_home(self) -> Path:
        return self._root / "hf"

    def _cache(self, component: Component) -> Path:
        """The repository's folder in the Hugging Face cache: `snapshots/<revision>` and `refs/main` live in it."""
        return self._root / component.dirs[0]

    # ── Availability and catalogue ─────────────────────────────────────────

    def availability(self) -> str | None:
        return None

    def _installed(self, component: Component) -> bool:
        if component.id == "core":
            return isolated.runtime_ready(self._runtime, REQUIREMENTS)
        if component.id == "medium":
            return all((self._root / "medium" / name).is_file() for *_, name in MEDIUM_FILES)
        assert component.repo is not None
        snapshot = self._cache(component) / "snapshots" / component.repo[1]
        return all((snapshot / name).is_file() for name in ("model.safetensors", "model_config.json")) and (
            snapshot / "t5gemma-b-b-ul2" / "model.safetensors"
        ).is_file()

    def models(self) -> list[ModelInfo]:
        out = []
        for c in COMPONENTS:
            installed = self._installed(c)
            out.append(ModelInfo(
                id=c.id, label=c.label, kind=c.kind, description=c.description,  # type: ignore[arg-type]
                installed=installed, size_bytes=self.disk_usage(c.id) if installed else 0,
                expected_bytes=c.expected_bytes, removable=c.removable and installed, loaded=False,
            ))
        return out

    def disk_usage(self, model_id: str) -> int:
        return sum(tree_size(self._root / name) for name in BY_ID[model_id].dirs)

    def remove(self, model_id: str) -> None:
        component = BY_ID[model_id]
        if not component.removable:
            raise ValueError(f"{component.label} is required and cannot be removed")
        with self._lock:  # a song in progress is reading it
            for name in component.dirs:
                shutil.rmtree(self._root / name, ignore_errors=True)

    # ── Install ────────────────────────────────────────────────────────────

    def install(self, model_id: str) -> None:
        component = BY_ID[model_id]
        if component.id == "core":
            isolated.build_runtime(self._runtime, REQUIREMENTS)
        elif component.id == "medium":
            self._download_medium()
        else:
            self._download(component)

    def _download_medium(self) -> None:
        from huggingface_hub import hf_hub_download

        for repo, revision, name in MEDIUM_FILES:
            hf_hub_download(repo, name, revision=revision, local_dir=self._root / "medium")

    def _download(self, component: Component) -> None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        assert component.repo is not None
        repo, revision = component.repo
        try:
            snapshot_download(repo, revision=revision, cache_dir=self._hf_home / "hub")
        except (GatedRepoError, RepositoryNotFoundError) as exc:
            raise RuntimeError(
                f"Stable Audio 3 is gated: accept the licence at https://huggingface.co/{repo} with the Hugging Face "
                "account this Mac is signed in to (`hf auth login`), then install again."
            ) from exc
        # The library asks for `main`; the cache only knows the pinned revision. Point one at the other, so that
        # an offline worker loads the copy this build was tested with.
        refs = self._cache(component) / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(revision)

    def _ensure(self, model: str, run: Run) -> None:
        needed = (BY_ID[model],) if model == "medium" else (BY_ID["core"], BY_ID[model])
        for component in needed:
            if not self._installed(component):
                run.stage(f"Downloading {component.label}")
                self.install(component.id)
                run.check()

    # ── Memory: nothing stays resident ─────────────────────────────────────

    def loaded(self) -> str | None:
        return None

    def unload(self) -> None:
        pass

    # ── Generation ─────────────────────────────────────────────────────────

    def generate(self, request: Request, out_dir: Path, run: Run) -> Result:
        p = request.params
        model = str(p.get("model", "medium"))
        if model not in MODELS:
            raise ValueError(f"unknown Stable Audio model {model!r}")
        fmt = str(p.get("format", "wav"))
        if fmt not in ("wav", "flac"):
            raise ValueError(f"unsupported output format {fmt!r}")
        prompt = with_hints(request.prompt, request.bpm, request.key)
        if not prompt:
            raise ValueError("Stable Audio needs a prompt")
        seconds = min(float(request.duration or DEFAULT_SECONDS), MAX_SECONDS[model])
        steps = int(p.get("steps", 50 if model == "small-music-base" else 8))

        with self._lock:
            self._ensure(model, run)
            if model == "medium":
                out, length = self._generate_medium(prompt, seconds, steps, request.seed, fmt, out_dir, run)
            else:
                out, length = self._generate_small(model, prompt, seconds, steps, request, fmt, out_dir, run)
        if not out.is_file():
            raise RuntimeError("Stable Audio finished without writing audio")
        return Result(audio=out, meta={"caption": prompt, "duration": length})

    def _generate_medium(
        self, prompt: str, seconds: float, steps: int, seed: int, fmt: str, out_dir: Path, run: Run
    ) -> tuple[Path, float | None]:
        binary = native_binary()
        wav = out_dir / "song.wav"
        length: list[float] = []

        def on_line(line: str) -> bool:
            if match := _WROTE.match(line):
                length.append(float(match.group(1)))
                return True
            return False

        # One stage, not two: the executable's stdout is a pipe, so it is block-buffered and everything it prints
        # (the result line included) arrives when it exits. Nothing tells loading from composing while it runs.
        run.stage("Composing")
        isolated.run_process(
            [str(binary), "--model", "medium", "--models-dir", str(self._root / "medium"), "--prompt", prompt,
             "--duration", f"{seconds:g}", "--steps", str(steps), "--seed", str(seed), "--out", str(wav)],
            run, on_line,
        )
        if fmt == "flac":
            wav = _to_flac(wav)
        return wav, length[0] if length else None

    def _generate_small(
        self, model: str, prompt: str, seconds: float, steps: int, request: Request, fmt: str, out_dir: Path, run: Run
    ) -> tuple[Path, float | None]:
        p = request.params
        base = model == "small-music-base"
        out = out_dir / f"song.{fmt}"
        job = out_dir / "stableaudio-job.json"
        job.write_text(json.dumps({
            "parent": os.getpid(), "model": model, "prompt": prompt, "duration": seconds, "seed": request.seed,
            "steps": steps, "format": fmt, "out": str(out), "device": "mps",
            # Post-trained checkpoints ignore both: guidance is baked in. Send the neutral values.
            "cfg_scale": float(p.get("cfg_scale", 7.0)) if base else 1.0,
            "apg_scale": float(p.get("apg_scale", 1.0)) if base else 1.0,
        }))
        try:
            done = isolated.run_worker(
                isolated.python_of(self._runtime), WORKER, job, run,
                env={
                    "HF_HOME": str(self._hf_home), "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                    "PYTORCH_ENABLE_MPS_FALLBACK": "1",
                },
            )
        finally:
            job.unlink(missing_ok=True)
        return out, done.get("seconds")


def native_binary() -> Path:
    """`sa3-generate`: the app carries it, a checkout builds it (`make sa3`); either way the server is told where."""
    path = os.environ.get("QMC_SA3")
    if not path or not os.access(path, os.X_OK):
        raise RuntimeError(
            "The Stable Audio Medium runtime (sa3-generate) was not found. The app carries it; from a checkout, "
            "run `make sa3` and start the server with `make dev-server`."
        )
    return Path(path)


def _to_flac(wav: Path) -> Path:
    """The same samples, losslessly smaller: sa3-generate writes 16-bit WAV only."""
    import soundfile

    flac = wav.with_suffix(".flac")
    data, rate = soundfile.read(wav, dtype="int16")
    soundfile.write(flac, data, rate, subtype="PCM_16")
    wav.unlink()
    return flac

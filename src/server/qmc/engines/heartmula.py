"""HeartMuLa 3B (heartlib) on Apple Silicon, through PyTorch MPS.

Unlike ACE-Step, HeartMuLa does not run in the server's interpreter. heartlib pins torch, numpy, transformers and
torchao to versions that ACE-Step's stack cannot share, so it gets a virtual environment of its own, created by the
"core" install, and every song is made by a short-lived worker process in it (`heartmula_worker.py`). That costs a
model load per song and buys three things: no dependency conflict, a cancellation that is a real `kill` (nothing in
HeartMuLa's loop can be interrupted from outside, but its process can), and no memory held between songs, so there is
nothing for `unload` to do.

What HeartMuLa understands is narrower than ACE-Step's. It is conditioned on *tags* and lyrics, and nothing else: no
tempo, key, time signature or language. The page hides those controls for it (`fields`). Its tags are a short
vocabulary (genre, instrument, mood), not a description: `synthwave,synthesizer,nostalgic`, not a paragraph.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
from pathlib import Path

from qmc import settings
from qmc.engines import isolated
from qmc.engines.base import ModelInfo, ParamSpec, Request, Result, Run
from qmc.engines.isolated import GB, Component, tree_size, weights_complete

logger = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("heartmula_worker.py")

#: Everything is pinned, as ACE-Step is: a resolution must never move the model code or the weights under saved seeds.
HEARTLIB = "git+https://github.com/HeartMuLa/heartlib.git@5858ca8f1ffe58d62be7c007ea55f1033c5ca456"
#: heartlib's `datasets` (via torchtune) breaks on pyarrow 21+.
REQUIREMENTS = (f"heartlib @ {HEARTLIB}", "pyarrow<21")
GEN_REPO = ("HeartMuLa/HeartMuLaGen", "2e18e01702011f4f7dc8642b6260967df62417ea")
CODEC_REPO = ("HeartMuLa/HeartCodec-oss-20260123", "f889dab0532cfa4bf459f2a3367eb6d346b8eeda")

#: The param value the page offers, and the component that holds its weights.
MODELS = {"3B": "mula", "3B-RL": "mula-rl"}
#: HeartMuLa ends a song when it decides to, and never past this.
MAX_SECONDS = 360
DEFAULT_SECONDS = 120
#: What the engine takes from the common request. The page hides every other control.
FIELDS = ("lyrics", "instrumental", "duration")
INSTRUMENTAL_LYRICS = "[Intro]\n\n[Interlude]\n\n[Interlude]\n\n[Outro]"


COMPONENTS = (
    Component("core", "HeartMuLa runtime and codec", "core",
               "The Python environment HeartMuLa runs in, its tokenizer, and the HeartCodec audio decoder. Required.",
               ("runtime", "ckpt/HeartCodec-oss"), int(7.6 * GB), False),
    Component("mula", "HeartMuLa 3B", "generator",
               "The song model: best lyrics control and music quality of the open HeartMuLa releases.",
               ("ckpt/HeartMuLa-oss-3B-happy-new-year",), int(15.75 * GB),
               repo=("HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "41f6fc68490e11dc43fdabaa6b5767946408c903")),
    Component("mula-rl", "HeartMuLa 3B (RL)", "generator",
               "Refined with reinforcement learning for closer adherence to styles and tags.",
               ("ckpt/HeartMuLa-RL-oss-3B-20260123",), int(15.75 * GB),
               repo=("HeartMuLa/HeartMuLa-RL-oss-3B-20260123", "fc0eff19a204ce3d77f999c494e3a53a98033cd3")),
)
BY_ID = {c.id: c for c in COMPONENTS}


def normalize_tags(prompt: str, instrumental: bool) -> str:
    """HeartMuLa's tag format: comma-separated, no empty entries. A newline separates tags too."""
    tags = [t.strip() for t in prompt.replace("\n", ",").split(",")]
    tags = [t for t in tags if t]
    if instrumental and "instrumental" not in (t.lower() for t in tags):
        tags.append("instrumental")
    return ",".join(tags)


class HeartMuLa:
    id = "heartmula-3b"
    label = "HeartMuLa 3B"
    fields = FIELDS
    prompt_label = "Tags"
    prompt_placeholder = "synthwave, synthesizer, nostalgic, driving"
    prompt_help = (
        "Comma-separated tags (genre, instruments, mood), not a description. HeartMuLa has no tempo, key or "
        "language control, and it is trained on sung songs: instrumental is a request, not a guarantee."
    )
    params = (
        ParamSpec("model", "Model", "choice", "3B", choices=tuple(MODELS),
                  help="The first use of either downloads about 16 GB.",
                  labels={"3B": "3B", "3B-RL": "3B RL"},
                  descriptions={"3B": "best lyrics control and quality",
                                "3B-RL": "follows styles and tags more closely"}),
        ParamSpec("temperature", "Temperature", "float", 1.0, "Variety of the composition.", 0.1, 2, 0.05),
        ParamSpec("topk", "Top-k", "int", 50, "Sampling pool at each step: lower is safer, higher is stranger.",
                  1, 200, 1),
        ParamSpec("cfg_scale", "Guidance (CFG)", "float", 3.0, "How strictly the tags and lyrics are followed.",
                  1, 10, 0.5),
        ParamSpec("format", "Output format", "choice", "wav", choices=("wav", "flac")),
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()

    # ── Paths ──────────────────────────────────────────────────────────────

    @property
    def _root(self) -> Path:
        return settings.engine_dir(self.id)

    @property
    def _ckpt(self) -> Path:
        return self._root / "ckpt"

    @property
    def _runtime(self) -> Path:
        return self._root / "runtime"

    def _python(self) -> Path:
        return isolated.python_of(self._runtime)

    # ── Availability and catalogue ─────────────────────────────────────────

    def availability(self) -> str | None:
        if sys.platform != "darwin":
            return "HeartMuLa is set up for Apple Silicon (PyTorch MPS) only"
        return None

    def _installed(self, component: Component) -> bool:
        if component.id == "core":
            return (
                isolated.runtime_ready(self._runtime, REQUIREMENTS) and self._python().is_file()
                and weights_complete(self._ckpt / "HeartCodec-oss")
                and all((self._ckpt / f).is_file() for f in ("tokenizer.json", "gen_config.json", "config.json"))
            )
        return weights_complete(self._root / component.dirs[0])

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
        with self._lock:  # a song in progress holds it: its weights are being read
            for name in component.dirs:
                shutil.rmtree(self._root / name, ignore_errors=True)

    # ── Install ────────────────────────────────────────────────────────────

    def install(self, model_id: str) -> None:
        from huggingface_hub import snapshot_download

        component = BY_ID[model_id]
        if component.repo:
            repo, revision = component.repo
            snapshot_download(repo, revision=revision, local_dir=self._root / component.dirs[0])
            return
        isolated.build_runtime(self._runtime, REQUIREMENTS)
        snapshot_download(GEN_REPO[0], revision=GEN_REPO[1], local_dir=self._ckpt, allow_patterns=["*.json"])
        snapshot_download(CODEC_REPO[0], revision=CODEC_REPO[1], local_dir=self._ckpt / "HeartCodec-oss")

    def _ensure(self, component_id: str, run: Run) -> None:
        for needed in ("core", component_id):
            component = BY_ID[needed]
            if not self._installed(component):
                run.stage(f"Downloading {component.label} (the first run needs several GB)")
                self.install(needed)
                run.check()

    # ── Memory: nothing stays resident ─────────────────────────────────────

    def loaded(self) -> str | None:
        return None

    def unload(self) -> None:
        pass

    # ── Generation ─────────────────────────────────────────────────────────

    def generate(self, request: Request, out_dir: Path, run: Run) -> Result:
        p = request.params
        model = str(p.get("model", "3B"))
        if model not in MODELS:
            raise ValueError(f"unknown HeartMuLa model {model!r}")
        fmt = str(p.get("format", "wav"))
        if fmt not in ("wav", "flac"):
            raise ValueError(f"unsupported output format {fmt!r}")
        component = BY_ID[MODELS[model]]

        instrumental = request.instrumental or not request.lyrics.strip()
        tags = normalize_tags(request.prompt, instrumental)
        if not tags:
            raise ValueError("HeartMuLa needs tags: give a few, separated by commas")
        lyrics = INSTRUMENTAL_LYRICS if instrumental else request.lyrics
        seconds = min(float(request.duration or DEFAULT_SECONDS), MAX_SECONDS)

        with self._lock:
            self._ensure(component.id, run)
            out = out_dir / f"song.{fmt}"
            job = out_dir / "heartmula-job.json"
            job.write_text(json.dumps({
                "parent": os.getpid(), "ckpt": str(self._ckpt), "mula": str(self._root / component.dirs[0]),
                "tags": tags, "lyrics": lyrics, "duration_ms": int(seconds * 1000), "seed": request.seed,
                "topk": int(p.get("topk", 50)), "temperature": float(p.get("temperature", 1.0)),
                "cfg_scale": float(p.get("cfg_scale", 3.0)), "format": fmt, "out": str(out),
            }))
            try:
                done = isolated.run_worker(
                    self._python(), WORKER, job, run,
                    env={"TORCHDYNAMO_DISABLE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1",
                         "TOKENIZERS_PARALLELISM": "false"},
                )
            finally:
                job.unlink(missing_ok=True)
        if not out.is_file():
            raise RuntimeError("HeartMuLa finished without writing audio")
        return Result(audio=out, meta={"caption": tags, "duration": done.get("seconds")})

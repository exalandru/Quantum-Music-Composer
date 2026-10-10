"""The contract every music engine fulfils.

A request carries the parts of a song every engine understands (prompt,
lyrics, tempo, key, seed, length). Everything an engine alone understands goes
in `params`, declared by the engine as `ParamSpec`s so the page can render
the controls without knowing the engine.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

ParamKind = Literal["int", "float", "bool", "choice", "text"]

#: The controls of a request that an engine may or may not use. `prompt` and `seed` are not here: all engines have them.
COMMON_FIELDS = ("lyrics", "instrumental", "bpm", "key", "duration", "language")


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    kind: ParamKind
    default: Any
    help: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    # Variant-dependent behaviour. An engine with several checkpoints names one
    # param "model"; `by_model` overrides `default` for a given model, and
    # `only_models` hides the control (and drops its value) for the others.
    by_model: dict[str, Any] = field(default_factory=dict)
    only_models: tuple[str, ...] = ()
    #: For a choice: how each is shown (`{"sft": "XL SFT"}`) and a line about it. A choice without a label is shown
    #: as it is; the page's model picker is built from the "model" param's.
    labels: dict[str, str] = field(default_factory=dict)
    descriptions: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key, "label": self.label, "kind": self.kind, "default": self.default,
            "help": self.help, "min": self.min, "max": self.max, "step": self.step,
            "choices": list(self.choices), "by_model": self.by_model, "only_models": list(self.only_models),
            "labels": self.labels, "descriptions": self.descriptions,
        }


@dataclass(frozen=True)
class Request:
    prompt: str
    lyrics: str
    instrumental: bool
    bpm: int | None          # None = let the engine decide
    key: str                 # "" = let the engine decide, else "F# minor"
    time_signature: str      # "" = engine decides, else "4"
    duration: float | None   # seconds; None = engine decides
    language: str
    seed: int                # always concrete: the server draws it, so it is recorded
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Result:
    audio: Path
    meta: dict[str, Any]     # what the engine actually used (bpm, key, duration, ...)


class Cancelled(BaseException):
    """Unwinds a cancelled run from inside an engine.

    A `BaseException` on purpose: ACE-Step's MLX path wraps the diffusion loop in `except Exception` and, on any
    failure, silently re-runs the whole thing on PyTorch. A cancellation that derived from `Exception` would start
    the song over instead of stopping it.
    """


class Run:
    """What an engine is told about the run it is performing, and how the server reaches back into it."""

    def __init__(self, on_stage: Callable[[str], None], on_step: Callable[[int, int], None]) -> None:
        self._on_stage = on_stage
        self._on_step = on_step
        self._cancel = threading.Event()

    def stage(self, text: str) -> None:
        self._on_stage(text)

    def step(self, index: int, total: int) -> None:
        self._on_step(index, total)

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def check(self) -> None:
        """Called by an engine at every point where stopping is safe."""
        if self._cancel.is_set():
            raise Cancelled


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str
    kind: Literal["core", "diffusion", "language", "generator", "assistant"]
    description: str
    installed: bool
    size_bytes: int          # on disk now (0 when absent)
    expected_bytes: int      # download size, for a progress readout
    removable: bool
    loaded: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id, "label": self.label, "kind": self.kind, "description": self.description,
            "installed": self.installed, "sizeBytes": self.size_bytes, "expectedBytes": self.expected_bytes,
            "removable": self.removable, "loaded": self.loaded,
        }


class Engine(Protocol):
    id: str
    label: str
    params: tuple[ParamSpec, ...]
    #: Which of the common controls this engine understands, out of `COMMON_FIELDS`; the page hides the others.
    fields: tuple[str, ...]
    #: How the page presents the prompt box: an engine conditioned on tags is not asked for "a style prompt".
    prompt_label: str
    prompt_placeholder: str
    prompt_help: str

    def availability(self) -> str | None:
        """None when usable, else a one-line reason."""

    def generate(self, request: Request, out_dir: Path, run: Run) -> Result: ...

    def models(self) -> list[ModelInfo]:
        """Everything this engine can use, installed or not."""

    def install(self, model_id: str) -> None:
        """Download one model. Blocking, and run in a child process so that it can be cancelled."""

    def disk_usage(self, model_id: str) -> int:
        """Bytes of this model on disk now, including a download in progress."""

    def remove(self, model_id: str) -> None: ...

    def loaded(self) -> str | None:
        """A label for what is resident in memory, or None."""

    def unload(self) -> None: ...

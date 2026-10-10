"""Registry. Adding an engine = one module and one line here."""

from __future__ import annotations

from qmc.engines.acestep import AceStep
from qmc.engines.base import Engine
from qmc.engines.heartmula import HeartMuLa
from qmc.engines.minimax import MiniMaxMusic
from qmc.engines.stableaudio import StableAudio

_ENGINES: dict[str, Engine] = {e.id: e for e in (AceStep(), HeartMuLa(), StableAudio(), MiniMaxMusic())}


def all_engines() -> list[Engine]:
    return list(_ENGINES.values())


def get(engine_id: str) -> Engine:
    try:
        return _ENGINES[engine_id]
    except KeyError:
        raise KeyError(f"unknown engine {engine_id!r}") from None

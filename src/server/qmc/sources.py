"""Everything that has weights to list, download and remove: the engines, and the prompt enhancer beside them."""

from __future__ import annotations

from typing import Any

from qmc import engines
from qmc.enhance import PromptEnhancer

ENHANCER = PromptEnhancer()


def all_sources() -> list[Any]:
    return [*engines.all_engines(), ENHANCER]


def get(source_id: str) -> Any:
    if source_id == ENHANCER.id:
        return ENHANCER
    return engines.get(source_id)

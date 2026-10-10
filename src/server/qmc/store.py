"""Tracks on disk: one folder per track, `track.json` beside the audio."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

from qmc import settings


class Store:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or settings.tracks_dir()
        self._lock = threading.Lock()

    def folder(self, track_id: str) -> Path:
        return self.root / track_id

    def save(self, track: dict[str, Any]) -> None:
        d = self.folder(track["id"])
        d.mkdir(parents=True, exist_ok=True)
        with self._lock:
            tmp = d / "track.json.tmp"
            tmp.write_text(json.dumps(track, indent=2, ensure_ascii=False))
            tmp.replace(d / "track.json")

    def get(self, track_id: str) -> dict[str, Any] | None:
        f = self.folder(track_id) / "track.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def list(self) -> list[dict[str, Any]]:
        out = []
        for f in self.root.glob("*/track.json"):
            try:
                out.append(json.loads(f.read_text()))
            except json.JSONDecodeError:
                continue
        return sorted(out, key=lambda t: t["created_at"], reverse=True)

    def delete(self, track_id: str) -> bool:
        d = self.folder(track_id)
        if not (d / "track.json").is_file():
            return False
        shutil.rmtree(d)
        return True

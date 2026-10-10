"""Projects: named containers for tracks, kept in `projects.json` beside them.

A track belongs to exactly one project (`project_id` in its `track.json`). Deleting a project deletes its tracks with
their audio, the way Quantum Diffusion Server does; the page asks first, naming how many.

The first start after this existed finds tracks that belong to nothing and puts them all in one new project, so that
nothing is hidden. A server with no project at all makes an empty one when it is asked for the list, so that there is
always somewhere to compose.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Any

from qmc.store import Store

logger = logging.getLogger(__name__)

FILE = "projects.json"
UNTITLED = "Untitled project"
LEGACY = "Earlier tracks"
MAX_TITLE = 80
ACTIVE = ("queued", "running")


class ProjectError(ValueError):
    """The request cannot be honoured: the message says why, for the page."""


class NoSuchProject(KeyError):
    pass


class Projects:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._adopt_orphans()

    # ── Storage ─────────────────────────────────────────────────────────────

    @property
    def _path(self):
        return self.store.root / FILE

    def _read(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self._path.read_text())
        except FileNotFoundError:
            return []
        except json.JSONDecodeError:
            logger.error("%s is damaged: starting from an empty list", self._path)
            return []

    def _write(self, projects: list[dict[str, Any]]) -> None:
        self.store.root.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(projects, indent=2, ensure_ascii=False))
        tmp.replace(self._path)

    def _adopt_orphans(self) -> None:
        """Tracks that predate projects, or whose project is gone, go into one project of their own."""
        with self._lock:
            projects = self._read()
            known = {p["id"] for p in projects}
            orphans = [t for t in self.store.list() if t.get("project_id") not in known]
            if not orphans:
                return
            project = self._new(LEGACY, created=min(t["created_at"] for t in orphans))
            projects.append(project)
            self._write(projects)
            for track in orphans:
                track["project_id"] = project["id"]
                self.store.save(track)
            logger.info("%d tracks without a project went into %r", len(orphans), LEGACY)

    @staticmethod
    def _new(title: str, created: float | None = None) -> dict[str, Any]:
        return {"id": uuid.uuid4().hex[:12], "title": title, "created_at": created or time.time()}

    @staticmethod
    def _clean(title: str) -> str:
        title = " ".join(str(title).split())
        if not title:
            raise ProjectError("A project needs a name")
        if len(title) > MAX_TITLE:
            raise ProjectError(f"A project name is {MAX_TITLE} characters at most")
        return title

    # ── Reading ─────────────────────────────────────────────────────────────

    def list(self) -> list[dict[str, Any]]:
        """Newest activity first, each with what the rail draws: a count and the cover's seed."""
        with self._lock:
            projects = self._read()
            if not projects:
                projects = [self._new(UNTITLED)]
                self._write(projects)
        by_project: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p in projects}
        for track in self.store.list():  # newest first
            by_project.get(track.get("project_id"), []).append(track)
        out = []
        for p in projects:
            tracks = by_project[p["id"]]
            out.append({
                **p, "count": len(tracks),
                "updated_at": tracks[0]["created_at"] if tracks else p["created_at"],
                "cover_seed": tracks[0]["request"]["seed"] if tracks else None,
            })
        return sorted(out, key=lambda p: p["updated_at"], reverse=True)

    def get(self, project_id: str) -> dict[str, Any]:
        for p in self.list():
            if p["id"] == project_id:
                return p
        raise NoSuchProject(project_id)

    def default(self) -> str:
        """Where a song goes when it is not told: the project most recently worked in."""
        return self.list()[0]["id"]

    # ── Changing ────────────────────────────────────────────────────────────

    def create(self, title: str) -> dict[str, Any]:
        with self._lock:
            projects = self._read()
            project = self._new(self._clean(title))
            self._write([*projects, project])
        return self.get(project["id"])

    def rename(self, project_id: str, title: str) -> dict[str, Any]:
        title = self._clean(title)
        with self._lock:
            projects = self._read()
            for p in projects:
                if p["id"] == project_id:
                    p["title"] = title
                    self._write(projects)
                    return self.get(project_id)
        raise NoSuchProject(project_id)

    def delete(self, project_id: str) -> int:
        """Remove the project and its tracks; returns how many tracks went with it."""
        with self._lock:
            projects = self._read()
            if all(p["id"] != project_id for p in projects):
                raise NoSuchProject(project_id)
            tracks = [t for t in self.store.list() if t.get("project_id") == project_id]
            if any(t["status"] in ACTIVE for t in tracks):
                raise ProjectError("A song is being made in this project: wait for it, or cancel it")
            for track in tracks:
                self.store.delete(track["id"])
            self._write([p for p in projects if p["id"] != project_id])
        return len(tracks)

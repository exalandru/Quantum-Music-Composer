"""One worker, one song at a time: the models own the GPU.

The worker also owns the *idle* policy, because it is the only thing that knows when nothing is happening: after
`idle_unload_s` with an empty queue it asks every engine to give its memory back.
"""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from typing import Any

from qmc import engines, peaks
from qmc.engines.base import Cancelled, Request, Run
from qmc.logs import SERVER_LOGGER
from qmc.store import Store

logger = logging.getLogger(f"{SERVER_LOGGER}.jobs")

SEED_MAX = 2**31 - 1
ACTIVE = ("queued", "running")


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def draw_seed() -> int:
    return random.randint(0, SEED_MAX)


class NothingToCancel(RuntimeError):
    pass


class Busy(RuntimeError):
    pass


class Jobs:
    def __init__(self, store: Store, idle_unload_s: int = 0) -> None:
        self.store = store
        self.idle_unload_s = idle_unload_s
        self._q: queue.Queue[str] = queue.Queue()
        self._requests: dict[str, Request] = {}
        self._tracks: dict[str, dict[str, Any]] = {}
        self._mu = threading.Lock()
        self._run: Run | None = None
        self._running_id: str | None = None
        self._step: tuple[int, int] = (0, 0)
        self._started_at = 0.0
        self._reap_interrupted()
        threading.Thread(target=self._work, name="qmc-worker", daemon=True).start()

    def _reap_interrupted(self) -> None:
        """Tracks that were queued or running when the last server stopped will never finish: say so.

        Their state lives on disk, and nothing else would ever rewrite it, so the page would show them generating
        forever. The request is kept, so "Reuse settings" still works.
        """
        for track in self.store.list():
            if track["status"] in ACTIVE:
                reason = "Interrupted: the server stopped before it finished."
                track.update(status="failed", progress="Failed", error=reason)
                self.store.save(track)
                logger.warning("track %s was interrupted by a restart", track["id"])

    # ── Submitting and reading ──────────────────────────────────────────────

    def submit(self, engine_id: str, request: Request, project_id: str | None = None) -> dict[str, Any]:
        engines.get(engine_id)  # KeyError for an unknown engine, before anything is queued
        track = {
            "id": new_id(), "engine": engine_id, "status": "queued", "progress": "Waiting",
            "created_at": time.time(), "request": asdict(request), "audio": None, "meta": {}, "error": None,
            "favorite": False, "project_id": project_id,
        }
        with self._mu:
            self._tracks[track["id"]] = track
            self._requests[track["id"]] = request
        self.store.save(track)
        self._q.put(track["id"])
        return track

    def get(self, track_id: str) -> dict[str, Any] | None:
        with self._mu:
            live = self._tracks.get(track_id)
            if live:
                return dict(live)
        return self.store.get(track_id)

    def set_favorite(self, track_id: str, value: bool) -> dict[str, Any] | None:
        """Mark or unmark a track. None when there is no such track."""
        with self._mu:
            live = self._tracks.get(track_id)
            if live is not None:
                live["favorite"] = value
                snapshot = dict(live)
        if live is not None:
            self.store.save(snapshot)
            return snapshot
        track = self.store.get(track_id)
        if track is None:
            return None
        track["favorite"] = value
        self.store.save(track)
        return track

    def status(self) -> dict[str, Any]:
        """The server's answer to "what are you doing?", for the dashboard and the menubar app."""
        with self._mu:
            running = self._running_id
            track = self._tracks.get(running) if running else None
            queued = sum(1 for t in self._tracks.values() if t["status"] == "queued")
            step, total = self._step
            started = self._started_at
        params = track["request"]["params"] if track else {}
        return {
            "state": "running" if track else "idle",
            "trackId": running,
            "engine": track["engine"] if track else None,
            "model": params.get("model"),
            "seed": track["request"]["seed"] if track else None,
            "stage": track["progress"] if track else None,
            "step": step if track else 0,
            "total": total if track else 0,
            "elapsedS": round(time.monotonic() - started, 1) if track else None,
            "queued": queued,
            "loaded": self.loaded(),
        }

    def loaded(self) -> str | None:
        labels = [f"{e.label}: {label}" for e in engines.all_engines() if (label := e.loaded())]
        return "; ".join(labels) or None

    # ── Control ─────────────────────────────────────────────────────────────

    def cancel(self, track_id: str | None = None) -> dict[str, Any]:
        """Cancel one track (the running one by default). Raises `NothingToCancel` when there is none."""
        with self._mu:
            target = track_id or self._running_id
            track = self._tracks.get(target) if target else None
            if track is None:
                raise NothingToCancel("no generation is running or queued")
            run = None
            snapshot = None
            if track["status"] == "queued":
                track["status"] = "cancelled"
                track["progress"] = "Cancelled"
                snapshot = dict(track)
            else:
                run = self._run
        if snapshot is not None:
            self.store.save(snapshot)
            return snapshot
        if run is not None:
            # Takes effect at the next diffusion step: MLX cannot be interrupted from outside, and the planner has no
            # steps to stop between.
            run.cancel()
        return dict(track)

    def free_memory(self) -> str | None:
        """Unload every engine. Refused while a song is being made: its models are in use."""
        with self._mu:
            if self._running_id:
                raise Busy("a generation is running")
        freed = self.loaded()
        for engine in engines.all_engines():
            engine.unload()
        logger.info("memory freed (%s)", freed or "nothing was loaded")
        return freed

    # ── Worker ──────────────────────────────────────────────────────────────

    def _update(self, track_id: str, **changes: Any) -> None:
        with self._mu:
            self._tracks[track_id].update(changes)
            snapshot = dict(self._tracks[track_id])
        self.store.save(snapshot)

    def _work(self) -> None:
        idle_since = time.monotonic()
        while True:
            try:
                track_id = self._q.get(timeout=5.0)
            except queue.Empty:
                if self.idle_unload_s and time.monotonic() - idle_since >= self.idle_unload_s and self.loaded():
                    logger.info("idle for %ds: releasing the loaded models", self.idle_unload_s)
                    self.free_memory()
                continue
            self._perform(track_id)
            idle_since = time.monotonic()

    def _perform(self, track_id: str) -> None:
        with self._mu:
            track, request = self._tracks[track_id], self._requests[track_id]
            if track["status"] == "cancelled":  # cancelled while it waited
                self._tracks.pop(track_id, None)
                self._requests.pop(track_id, None)
                return

        def on_stage(text: str) -> None:
            self._update(track_id, progress=text)

        def on_step(index: int, total: int) -> None:
            with self._mu:
                self._step = (index, total)
            self._update(track_id, progress=f"Composing · step {index + 1}/{total}")

        run = Run(on_stage, on_step)
        with self._mu:
            self._run, self._running_id, self._step = run, track_id, (0, 0)
            self._started_at = time.monotonic()
        engine = engines.get(track["engine"])
        self._update(track_id, status="running", progress="Starting")
        try:
            result = engine.generate(request, self.store.folder(track_id), run)
            try:
                peaks.load_or_compute(self.store.folder(track_id), result.audio.name)
            except Exception:  # a song without a picture is still a song: the page draws a flat one
                logger.warning("no waveform for track %s", track_id, exc_info=True)
            self._update(track_id, status="done", progress="Done", audio=result.audio.name, meta=result.meta)
        except Cancelled:
            logger.info("track %s cancelled", track_id)
            self._update(track_id, status="cancelled", progress="Cancelled")
        except Exception as exc:  # the worker must outlive any one song
            traceback.print_exc()
            logger.error("track %s failed: %s", track_id, exc)
            self._update(track_id, status="failed", progress="Failed", error=str(exc))
        finally:
            with self._mu:
                self._tracks.pop(track_id, None)
                self._requests.pop(track_id, None)
                self._run = self._running_id = None

"""Model downloads, one at a time, as child processes.

Same shape as QDS's job manager and for the same reasons: a download is a child of this process (so it dies with it),
it is the only thing in flight (two would fight over the disk and the link), and cancelling it reaches the whole process
group rather than asking a thread to stop.

Progress is bytes on disk against the repository's known size. Hugging Face gives no callback, but it writes into the
target directory as it goes, so measuring the directory is both honest and cheap.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from qmc import engines
from qmc.logs import SERVER_LOGGER

logger = logging.getLogger(f"{SERVER_LOGGER}.downloads")


class JobBusy(RuntimeError):
    pass


class NoJobRunning(RuntimeError):
    pass


class Downloads:
    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._state: dict[str, Any] = {"state": "idle"}
        self._cancelled = False

    def status(self) -> dict[str, Any]:
        with self._mu:
            state = dict(self._state)
        if state["state"] == "running":
            engine = engines.get(state["engine"])
            state["bytes"] = engine.disk_usage(state["model"])
            state["elapsedS"] = round(time.monotonic() - state.pop("_t0"), 1)
        state.pop("_t0", None)
        return state

    def start(self, engine_id: str, model_id: str) -> dict[str, Any]:
        engine = engines.get(engine_id)
        info = next((m for m in engine.models() if m.id == model_id), None)
        if info is None:
            raise KeyError(f"unknown model {model_id!r}")
        with self._mu:
            if self._proc is not None:
                raise JobBusy(f"{self._state['label']} is still downloading")
            self._cancelled = False
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "qmc.fetch", engine_id, model_id],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            self._state = {
                "state": "running", "engine": engine_id, "model": model_id, "label": info.label,
                "expectedBytes": info.expected_bytes, "error": None, "_t0": time.monotonic(),
            }
            proc = self._proc
        logger.info("downloading %s (%s)", info.label, model_id)
        threading.Thread(target=self._pump, args=(proc, info.label), name="qmc-download", daemon=True).start()
        return self.status()

    def _pump(self, proc: subprocess.Popen[str], label: str) -> None:
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line.strip():
                logger.info("[download] %s", line)
                tail = (tail + [line])[-5:]
        code = proc.wait()
        with self._mu:
            self._proc = None
            previous = self._state
            if self._cancelled:
                outcome = {"state": "cancelled", "error": None}
            elif code == 0:
                outcome = {"state": "done", "error": None}
            else:
                outcome = {"state": "failed", "error": tail[-1] if tail else f"exited with status {code}"}
            self._state = {
                "engine": previous["engine"], "model": previous["model"], "label": label,
                "expectedBytes": previous["expectedBytes"], **outcome,
            }
        logger.info("download of %s: %s", label, outcome["state"])

    def cancel(self) -> dict[str, Any]:
        with self._mu:
            proc = self._proc
            if proc is None:
                raise NoJobRunning("nothing is downloading")
            self._cancelled = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:  # pragma: no cover - finished between the check and the signal
            pass
        return self.status()

    def stop(self) -> None:
        """Server shutdown: leave no orphan holding the disk."""
        with self._mu:
            proc = self._proc
            self._cancelled = True
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

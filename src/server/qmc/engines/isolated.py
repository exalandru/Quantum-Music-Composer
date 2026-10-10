"""What engines that run in a process of their own have in common.

ACE-Step runs inside the server. HeartMuLa and Stable Audio 3 cannot: their packages pin torch, numpy and transformers
to versions that nothing else here can share, and no two of them agree. So each gets a virtual environment under its
engine directory, created by its "core" install, and each song is made by a short-lived worker process in it.

That costs a model load per song and buys: no dependency conflict, a cancellation that is a real `kill`, and no memory
held between songs (nothing for `unload` to do).

A child need not be Python: Stable Audio Medium is a native executable, run through `run_process` with its own line
handler.

**Worker protocol** (for the Python ones). The server writes a job file and starts `python -I worker.py JOB.json` with
the environment's interpreter. The worker prints one JSON object per line on stdout: `{"stage": text}`,
`{"step": i, "total": n}`, and
last `{"done": path, ...}`. Anything else it prints (library chatter, a traceback) is noise that is logged, and the last
few lines of it are the error message when the worker fails. A worker imports nothing from `qmc`: it runs in an
interpreter that has not got it.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from qmc.engines.base import Cancelled, Run

logger = logging.getLogger(__name__)

GB = 1_000_000_000


@dataclass(frozen=True)
class Component:
    """One installable piece of an engine, as the dashboard's Models tab lists it."""

    id: str
    label: str
    kind: str
    description: str
    #: Paths under the engine directory that hold it: what is measured, and what removing it deletes.
    dirs: tuple[str, ...]
    expected_bytes: int
    removable: bool = True
    #: (Hugging Face repository, pinned revision) for a component that is a plain download.
    repo: tuple[str, str] | None = None


def tree_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            if os.path.islink(full):  # a Hugging Face cache lists each file twice: the blob, and a link to it
                continue
            try:
                total += os.path.getsize(full)
            except OSError:
                continue
    return total


def weights_complete(directory: Path) -> bool:
    """Every shard the index names is present. Hugging Face renames a file into place only when it is whole."""
    index = directory / "model.safetensors.index.json"
    try:
        shards = set(json.loads(index.read_text())["weight_map"].values())
    except (OSError, ValueError, KeyError):
        return False
    return bool(shards) and all((directory / name).is_file() for name in shards)


# ── The environment ─────────────────────────────────────────────────────────


def python_of(runtime: Path) -> Path:
    return runtime / "venv" / "bin" / "python"


def runtime_ready(runtime: Path, requirements: tuple[str, ...]) -> bool:
    """Built, and built from exactly these requirements: a bumped pin makes the old environment stale."""
    try:
        built = json.loads((runtime / "installed.json").read_text()).get("requirements")
    except (OSError, ValueError):
        return False
    return built == list(requirements) and python_of(runtime).is_file()


def build_runtime(runtime: Path, requirements: tuple[str, ...]) -> None:
    uv = os.environ.get("QMC_UV") or shutil.which("uv")
    if not uv:
        raise RuntimeError("uv was not found: this engine's environment is created with it (set QMC_UV)")
    env = {**os.environ, "UV_LINK_MODE": "copy"}
    marker = runtime / "installed.json"
    marker.unlink(missing_ok=True)
    shutil.rmtree(runtime / "venv", ignore_errors=True)  # a previous attempt that did not finish
    runtime.mkdir(parents=True, exist_ok=True)
    # The server's own interpreter: it is one this project already requires, so no second Python is downloaded.
    subprocess.run([uv, "venv", "--python", sys.executable, str(runtime / "venv")], check=True, env=env)
    subprocess.run([uv, "pip", "install", "--python", str(python_of(runtime)), *requirements], check=True, env=env)
    marker.write_text(json.dumps({"requirements": list(requirements)}))


def native_binary(variable: str, name: str, make_target: str) -> Path:
    """A native runtime: the app carries it, a checkout builds it (`make <target>`); the server is told where."""
    path = os.environ.get(variable)
    if not path or not os.access(path, os.X_OK):
        raise RuntimeError(
            f"The {name} runtime was not found. The app carries it; from a checkout, run `make {make_target}` "
            "and start the server with `make dev-server`."
        )
    return Path(path)


# ── Processes ───────────────────────────────────────────────────────────────


def run_process(argv: list[str], run: Run, on_line, env: dict[str, str] | None = None) -> None:
    """Run a child to the end, handing each line of its output to `on_line`.

    `on_line(line)` returns True for a line it understood (progress, a result) and anything else for noise. Noise is
    logged, and the last few lines of it are the error message when the child fails: a traceback or a crash report
    comes last, so that is the part worth keeping.

    Cancelling kills the process group. Raising for any other reason (an error in `on_line`) does too, so a child
    never outlives the song it was making.
    """
    child_env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    child_env.update(env or {})
    proc = subprocess.Popen(
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=child_env,
        start_new_session=True,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    noise: deque[str] = deque(maxlen=25)
    try:
        while True:
            if run.cancelled:
                raise Cancelled
            try:
                line = lines.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                break
            if on_line(line) is not True and line.strip():
                noise.append(line.strip())
                logger.debug("child: %s", line)
    except BaseException:
        _kill(proc)
        raise
    if proc.wait() != 0:
        raise RuntimeError("failed: " + (" | ".join(list(noise)[-4:]) or f"exit code {proc.returncode}"))


def run_worker(python: Path, worker: Path, job: Path, run: Run, env: dict[str, str] | None = None) -> dict:
    """Run a Python worker (see the protocol above) to the end. Returns its `done` event."""
    done: dict = {}

    def on_line(line: str) -> bool:
        try:
            event = json.loads(line)
        except ValueError:
            return False
        if not isinstance(event, dict):
            return False
        if "stage" in event:
            run.stage(str(event["stage"]))
        elif "step" in event:
            run.step(int(event["step"]), int(event["total"]))
        elif "done" in event:
            done.update(event)
        return True

    # `-I`: the worker's own directory must not end up on sys.path, where `base.py` and `acestep.py` would shadow
    # nothing today and something tomorrow.
    run_process([str(python), "-I", str(worker), str(job)], run, on_line, env)
    return done


def _kill(proc: subprocess.Popen) -> None:
    """The whole process group: a worker that has children (a compiler, a downloader) must not leave them."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 5
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()

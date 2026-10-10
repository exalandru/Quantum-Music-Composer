"""Logging configuration.

Two namespaces: `"qmc"` is ours, `"acestep"` is the engine library's (it logs through loguru, which `capture_loguru`
forwards here so the dashboard's Logs view and the log file see one stream).
"""

from __future__ import annotations

import io
import json
import logging
import sys
import time
from pathlib import Path

SERVER_LOGGER = "qmc"
LIBRARY_LOGGER = "acestep"

logger = logging.getLogger(SERVER_LOGGER)


class JsonFormatter(logging.Formatter):
    """One line, one JSON object, for a supervisor reading stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO", log_file: str | Path | None = None, json_lines: bool = False) -> None:
    console = logging.StreamHandler(sys.stdout if json_lines else sys.stderr)
    console.setFormatter(
        JsonFormatter() if json_lines else logging.Formatter("[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    )
    handlers: list[logging.Handler] = [console]
    if log_file:
        path = Path(log_file).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s %(name)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        handlers.append(file_handler)
    for name in (SERVER_LOGGER, LIBRARY_LOGGER):
        target = logging.getLogger(name)
        for handler in list(target.handlers):
            target.removeHandler(handler)
        for handler in handlers:
            target.addHandler(handler)
        target.setLevel(level)
        target.propagate = False


def capture_loguru() -> None:
    """Forward the engine's loguru records to the `acestep` logger.

    loguru's default stderr sink stays (the terminal keeps its own view); this adds a second one that feeds the log
    buffer. DEBUG is dropped on purpose: the engine is chatty at that level and the Logs view is for people.
    """
    try:
        from loguru import logger as loguru_logger
    except ImportError:  # pragma: no cover - the engine's own dependency
        return
    target = logging.getLogger(LIBRARY_LOGGER)

    def sink(message) -> None:
        record = message.record
        target.log(record["level"].no if record["level"].no >= 10 else 20, "%s", record["message"])

    loguru_logger.add(sink, level="INFO", format="{message}")


class LoggerWriter(io.TextIOBase):
    """File-like object that re-emits each complete line to a logger (for a child's output)."""

    def __init__(self, target: logging.Logger, level: int = logging.INFO):
        self._logger = target
        self._level = level
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._logger.log(self._level, line.rstrip())
        return len(text)

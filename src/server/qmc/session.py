"""Logged-in browsers, and the local process that does not log in.

**Sessions** are for the dashboard: a password is redeemed once for an opaque token held in an `HttpOnly` cookie.

**The local token** is for the menubar app and the CLI. They run as the same user on the same machine and cannot be
asked for a password; they read a file only that user can read. The boundary claimed is "something already able to
read the configuration directory", which could already take the server over by editing the config and restarting it.

The store is in memory, so every restart ends every session: a signing key persisted to disk would be a second secret
at rest, and would make `DELETE /admin/session` unenforceable across a restart.
"""

from __future__ import annotations

import logging
import os
import secrets
import time
from pathlib import Path

from qmc.logs import SERVER_LOGGER
from qmc.settings import config_path

logger = logging.getLogger(f"{SERVER_LOGGER}.session")

COOKIE = "qmc_admin"
#: The composer's own, in its own store: signing out of one does not sign out of the other.
COMPOSER_COOKIE = "qmc_composer"
LOCAL_TOKEN_HEADER = "X-QMC-Admin-Token"

ABSOLUTE_LIFETIME_S = 12 * 3600
IDLE_TIMEOUT_S = 2 * 3600
MAX_SESSIONS = 64


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, tuple[float, float]] = {}

    def create(self) -> str:
        self._purge()
        if len(self._sessions) >= MAX_SESSIONS:
            oldest = min(self._sessions, key=lambda token: self._sessions[token][1])
            del self._sessions[oldest]
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        self._sessions[token] = (now, now)
        return token

    def validate(self, token: str | None) -> bool:
        """Whether this token is live, refreshing its idle clock if so."""
        if not token:
            return False
        self._purge()
        entry = self._sessions.get(token)
        if entry is None:
            return False
        self._sessions[token] = (entry[0], time.monotonic())
        return True

    def revoke(self, token: str | None) -> None:
        if token:
            self._sessions.pop(token, None)

    def revoke_all(self) -> None:
        self._sessions.clear()

    def _purge(self) -> None:
        now = time.monotonic()
        expired = [
            t for t, (created, seen) in self._sessions.items()
            if now - created > ABSOLUTE_LIFETIME_S or now - seen > IDLE_TIMEOUT_S
        ]
        for token in expired:
            del self._sessions[token]


def token_path(path: Path | None = None) -> Path:
    return (path or config_path()).parent / "admin-token"


def issue_local_token(path: Path | None = None) -> str | None:
    """Write a fresh token for local clients, and return it. Rewritten at every start."""
    target = token_path(path)
    token = secrets.token_urlsafe(32)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(token + "\n")
    except OSError as exc:
        logger.warning("could not write %s: %s - local clients cannot authenticate", target, exc)
        return None
    return token


def discard_local_token(path: Path | None = None) -> None:
    try:
        token_path(path).unlink(missing_ok=True)
    except OSError:  # pragma: no cover - best effort
        pass

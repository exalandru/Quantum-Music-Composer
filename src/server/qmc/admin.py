"""The control plane: everything the dashboard needs that is not composing.

* **The server owns its configuration.** `PUT /admin/config` is the only writer, and it validates before replacing.
  The menubar app reads the file to learn a port and never writes it.
* **The server owns its downloads.** A download is a child of this process, and `POST /admin/jobs/cancel` reaches it
  through its process group.
* **The server does not own its own lifetime.** `POST /admin/restart` is a re-exec in place, which is why it works
  identically under the menubar app and under a bare `qmc serve`.

**Browsers make authentication insufficient on its own.** A default install has no password on loopback, which was
safe while the only client was a native app and is not once a web page can issue requests. Two checks close the two
ways a hostile page reaches 127.0.0.1: a Host allowlist (a rebound DNS name arrives with its own Host header) and an
Origin check (a cross-site request carries an Origin the browser sets and the page cannot forge). The Origin check
covers reads as well as writes: this plane returns file paths and the whole log buffer.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, Cookie, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from qmc import access as access_module
from qmc import configfile, credential, hosts, sources
from qmc import session as session_module
from qmc.access import Access
from qmc.downloads import Downloads, JobBusy, NoJobRunning
from qmc.jobs import Busy, Jobs, NothingToCancel
from qmc.logbuffer import LogBuffer
from qmc.logs import SERVER_LOGGER
from qmc.session import SessionStore
from qmc.settings import ConfigError, Settings, config_path

logger = logging.getLogger(f"{SERVER_LOGGER}.admin")


def refusal(message: str, status: int, code: str) -> HTTPException:
    """One error shape for the whole control plane: `{"error": {"message", "code"}}`."""
    return HTTPException(status_code=status, detail={"message": message, "code": code})


# ── Cross-origin protection ────────────────────────────────────────────────


def origin_matches(origin: str, *, scheme: str, host: str) -> bool:
    """Whether `Origin` names the server reachable at `scheme`://`host`.

    Parsed, not pattern-matched: a suffix test on `//<host>` reads `http://evil.example//127.0.0.1:8870` as
    same-origin, and ignores the scheme entirely.
    """
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.scheme != scheme:
        return False
    host = (host or "").lower()
    if not host:
        return False
    authority = parsed.netloc.lower()
    default_port = "443" if parsed.scheme == "https" else "80"
    return host in {authority, f"{authority}:{default_port}"} or authority == f"{host}:{default_port}"


async def deny_cross_site(request: Request) -> None:
    """Refuse a request a browser marked as coming from another origin.

    Only when `Origin` is present: a browser sets it on exactly the requests that matter, and curl, the menubar app and
    the CLI send none.
    """
    origin = request.headers.get("origin")
    if origin is None:
        return
    if not origin_matches(origin, scheme=request.url.scheme, host=request.headers.get("host") or ""):
        raise refusal("Cross-site requests are not accepted here.", 403, "cross_site_denied")


class HostGuard:
    """ASGI middleware: answer only to the names this server is reachable at (closes DNS rebinding)."""

    def __init__(self, app, allowlist: set[str], port: int) -> None:
        self.app = app
        self.allowlist = allowlist
        self.port = port

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] in {"http", "websocket"}:
            host = dict(scope["headers"]).get(b"host", b"").decode("latin-1") or None
            if not hosts.allows(host, self.allowlist, self.port):
                message = f"Host {host!r} is not accepted by this server."
                response = JSONResponse({"error": {"message": message, "code": "host_not_allowed"}}, status_code=421)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


# ── Logging in ─────────────────────────────────────────────────────────────


class LoginRequest(BaseModel):
    password: str


class PasswordRequest(BaseModel):
    new: str
    #: Required once a password exists, so a hijacked session cannot change the credential it rode in on.
    current: str | None = None


class ComposerPasswordRequest(BaseModel):
    new: str


class InstallRequest(BaseModel):
    engine: str
    model: str


class LoginThrottle:
    """A bound on guessing, on top of the one hashing already imposes: five a minute, then a doubling lockout.

    Keyed globally rather than per address: this is a single-user server, and per-IP keying is defeated by changing
    address.
    """

    WINDOW_S = 60.0
    ALLOWED = 5
    MAX_LOCKOUT_S = 900.0

    def __init__(self) -> None:
        self._failures: list[float] = []
        self._locked_until = 0.0
        self._lockout = self.WINDOW_S

    def retry_after(self) -> float:
        return max(0.0, self._locked_until - time.monotonic())

    def record_failure(self) -> None:
        now = time.monotonic()
        self._failures = [at for at in self._failures if now - at < self.WINDOW_S]
        self._failures.append(now)
        if len(self._failures) >= self.ALLOWED:
            self._locked_until = now + self._lockout
            self._lockout = min(self.MAX_LOCKOUT_S, self._lockout * 2)
            self._failures.clear()

    def record_success(self) -> None:
        self._failures.clear()
        self._locked_until = 0.0
        self._lockout = self.WINDOW_S


class PendingChanges:
    """Whether the running process is now behind its own configuration."""

    def __init__(self) -> None:
        self.restart_required = False


def build_session_router(*, sessions: SessionStore, throttle: LoginThrottle) -> APIRouter:
    """Logging in, which by definition cannot require being logged in (but keeps the cross-site check)."""
    router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(deny_cross_site)])

    @router.get("/session")
    async def session_status(qmc_admin: Annotated[str | None, Cookie()] = None) -> dict[str, Any]:
        return {"passwordSet": credential.ADMIN.is_set(), "authenticated": sessions.validate(qmc_admin)}

    @router.post("/session", status_code=204)
    async def log_in(body: LoginRequest, response: Response) -> None:
        wait = throttle.retry_after()
        if wait > 0:
            raise refusal(f"Too many attempts. Try again in {wait:.0f} seconds.", 429, "too_many_attempts")
        if not credential.ADMIN.is_set():
            raise refusal("No admin password is set on this server.", 409, "no_password_set")
        if not credential.ADMIN.verify(body.password):
            throttle.record_failure()
            logger.warning("admin login failed")  # WARNING so it lands in the Logs view
            raise refusal("Incorrect password.", 401, "invalid_password")
        throttle.record_success()
        response.set_cookie(
            session_module.COOKIE, sessions.create(), httponly=True, samesite="strict", path="/"
        )
        logger.info("admin logged in")

    @router.delete("/session", status_code=204)
    async def log_out(response: Response, qmc_admin: Annotated[str | None, Cookie()] = None) -> None:
        sessions.revoke(qmc_admin)
        response.delete_cookie(session_module.COOKIE, path="/")

    return router


def build_router(
    *,
    settings: Settings,
    jobs: Jobs,
    downloads: Downloads,
    log_buffer: LogBuffer,
    sessions: SessionStore,
    access: Access,
    version: str,
    request_restart: Any,
    pending: PendingChanges,
) -> APIRouter:
    async def require_admin(
        qmc_admin: Annotated[str | None, Cookie()] = None,
        x_qmc_admin_token: Annotated[str | None, Header()] = None,
    ) -> None:
        if access.is_admin(qmc_admin, x_qmc_admin_token):
            return
        # No password set is the first-run state, and it opens the control plane so the dashboard can *set* one. That is
        # safe only because the server listens beyond loopback only once a password exists (`access.effective_host`).
        if not credential.ADMIN.is_set():
            return
        raise refusal("This server's control plane requires the admin password.", 401, "admin_login_required")

    router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin), Depends(deny_cross_site)])

    @router.get("/overview")
    async def overview() -> dict[str, Any]:
        return {
            "version": version,
            "configPath": str(config_path()),
            "dataDir": str(config_path().parent),
            "modelsDir": str(settings.models_root),
            "tracksDir": str(settings.tracks_root),
            "restartRequired": pending.restart_required,
            "adminPasswordSet": credential.ADMIN.is_set(),
            "composerPasswordSet": credential.COMPOSER.is_set(),
            "server": {"host": settings.server.host, "port": settings.server.port},
            # Where it really listens, which differs from `server.host` while the credentials that exposure needs are
            # missing; and what is wrong, for the screen that repairs it.
            "effectiveHost": access.host,
            "exposed": access.exposed,
            "addresses": access_module.lan_addresses() if access.exposed else [],
            "issues": [
                {"code": i.code, "field": i.field, "message": i.message} for i in access_module.issues(settings)
            ],
        }

    # ── Configuration ──────────────────────────────────────────────────────

    @router.get("/config")
    async def read_config() -> Any:
        """The document, or, when it will not parse, its text and the reason (the repair screen's input)."""
        try:
            return configfile.read()
        except configfile.ConfigWriteError as exc:
            return JSONResponse({"unparsed": True, "reason": str(exc), "text": configfile.read_text()})

    @router.put("/config")
    async def write_config(document: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
        """Validate against the same `Settings` model the server starts with, then replace."""
        try:
            candidate = Settings.model_validate(document)
        except ValueError as exc:
            raise refusal(f"This configuration would not load: {exc}", 400, "invalid_config") from exc
        # A configuration that exposes the server without the passwords that make it safe is refused here rather than
        # accepted and ignored at the next start: the dashboard would say "saved" about something that did not happen.
        blocking = [i for i in access_module.issues(candidate) if i.blocks_exposure]
        if blocking:
            raise refusal(blocking[0].message, 400, blocking[0].code)
        try:
            configfile.write(document)
        except configfile.ConfigWriteError as exc:
            raise refusal(str(exc), 500, "config_unwritable") from exc
        pending.restart_required = True
        logger.info("configuration replaced through the admin API")
        # Nothing is applied to the running process: it reads its settings once, at start.
        return {"ok": True, "restartRequired": True}

    @router.post("/password")
    async def set_password(body: PasswordRequest) -> dict[str, Any]:
        if credential.ADMIN.is_set() and not (body.current and credential.ADMIN.verify(body.current)):
            raise refusal("The current password is incorrect.", 401, "invalid_password")
        try:
            credential.ADMIN.set_password(body.new)
        except credential.WeakPassword as exc:
            raise refusal(str(exc), 400, "weak_password") from exc
        sessions.revoke_all()  # every session was minted against the old password
        logger.info("admin password changed; all sessions ended")
        return {"ok": True, "loggedOut": True}

    @router.delete("/password")
    async def clear_password() -> dict[str, Any]:
        if access.admin_gate_binds:
            raise refusal(
                "The admin password is required while this server is reachable from the network, or while it is set "
                "to be asked for on this machine too. Change that setting first.", 409, "password_required",
            )
        credential.ADMIN.clear()
        sessions.revoke_all()
        logger.info("admin password removed")
        return {"ok": True}

    @router.post("/composer/password")
    async def set_composer_password(body: ComposerPasswordRequest) -> dict[str, Any]:
        """No `current`: the admin is the stronger credential, and this is how a forgotten password is replaced."""
        try:
            credential.COMPOSER.set_password(body.new)
        except credential.WeakPassword as exc:
            raise refusal(str(exc), 400, "weak_password") from exc
        access.composer_sessions.revoke_all()  # every session was minted against the old password
        logger.info("composer password changed; its sessions ended")
        return {"ok": True}

    @router.delete("/composer/password")
    async def clear_composer_password() -> dict[str, Any]:
        if access.composer_gate_binds:
            raise refusal(
                "The composer password is required while this server is reachable from the network, or while it is "
                "set to be asked for on this machine too. Change that setting first.", 409, "password_required",
            )
        credential.COMPOSER.clear()
        access.composer_sessions.revoke_all()
        logger.info("composer password removed")
        return {"ok": True}

    # ── Models ─────────────────────────────────────────────────────────────

    @router.get("/models")
    async def models() -> dict[str, Any]:
        return {
            "engines": [
                {
                    "id": e.id, "label": e.label, "unavailable": e.availability(),
                    "models": [m.to_json() for m in e.models()],
                }
                for e in sources.all_sources()
            ]
        }

    @router.delete("/models/{engine_id}/{model_id}")
    async def remove_model(engine_id: str, model_id: str) -> dict[str, Any]:
        try:
            engine = sources.get(engine_id)
            engine.remove(model_id)
        except (KeyError, ValueError, RuntimeError) as exc:
            raise refusal(str(exc), 409 if isinstance(exc, RuntimeError) else 404, "cannot_remove") from exc
        logger.info("removed %s/%s", engine_id, model_id)
        return {"ok": True}

    @router.get("/jobs")
    async def job_status() -> dict[str, Any]:
        return downloads.status()

    @router.post("/jobs/install", status_code=202)
    async def start_install(body: InstallRequest) -> dict[str, Any]:
        try:
            return downloads.start(body.engine, body.model)
        except KeyError as exc:
            raise refusal(str(exc), 404, "unknown_model") from exc
        except JobBusy as exc:
            raise refusal(str(exc), 409, "job_busy") from exc

    @router.post("/jobs/cancel")
    async def cancel_job() -> dict[str, Any]:
        try:
            return downloads.cancel()
        except NoJobRunning as exc:
            raise refusal(str(exc), 409, "no_job_running") from exc

    # ── Running state ──────────────────────────────────────────────────────

    @router.post("/cancel-generation")
    async def cancel_generation() -> dict[str, Any]:
        try:
            jobs.cancel()
        except NothingToCancel as exc:
            raise refusal(str(exc), 409, "nothing_to_cancel") from exc
        return {"ok": True}

    @router.post("/free-memory")
    async def free_memory() -> dict[str, Any]:
        try:
            freed = jobs.free_memory()
        except Busy as exc:
            raise refusal(str(exc), 409, "busy") from exc
        return {"ok": True, "freed": freed}

    # ── Logs and restart ───────────────────────────────────────────────────

    @router.get("/logs")
    async def logs(
        after: Annotated[int, Query(ge=0)] = 0, limit: Annotated[int, Query(ge=1, le=2000)] = 500
    ) -> dict[str, Any]:
        return log_buffer.after(after, limit)

    @router.post("/restart", status_code=202)
    async def restart() -> dict[str, Any]:
        """Ask the process to re-exec itself once this response is out (same pid, so no supervisor is needed)."""
        request_restart()
        return {"ok": True, "restarting": True}

    return router


__all__ = ["ConfigError", "HostGuard", "LoginThrottle", "PendingChanges", "build_router", "build_session_router"]

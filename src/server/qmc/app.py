"""HTTP surface: the composer page at `/`, its JSON API under `/api`, the control plane under `/admin`, and the
dashboard at `/dashboard`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from qmc import __version__, composer_auth, engines, hosts, peaks, sources
from qmc import settings as settings_module
from qmc.access import Access
from qmc.admin import (
    HostGuard,
    LoginThrottle,
    PendingChanges,
    build_router,
    build_session_router,
    deny_cross_site,
)
from qmc.downloads import Downloads
from qmc.engines.base import Request as EngineRequest
from qmc.enhance import Failed, NotInstalled, context_for
from qmc.enhance.prompt import LIMIT as PROMPT_LIMIT
from qmc.jobs import SEED_MAX, Jobs, NothingToCancel, draw_seed
from qmc.logbuffer import LogBuffer
from qmc.logs import SERVER_LOGGER
from qmc.projects import NoSuchProject, ProjectError, Projects
from qmc.session import SessionStore
from qmc.settings import Settings
from qmc.store import Store

logger = logging.getLogger(f"{SERVER_LOGGER}.app")

#: Built dashboard assets, put here by `make build-dashboard` and shipped inside the wheel.
DASHBOARD_DIR = Path(__file__).resolve().parent / "_dashboard"
KEYS = [f"{n} {m}" for n in ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
        for m in ("major", "minor")]

#: Sent on every response. Both pages load their script and style as separate files, so `'self'` is the whole
#: allowance; inline styles are needed for the dashboard's progress bars only.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
    "media-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)


class GenerateBody(BaseModel):
    engine: str = "acestep-1.5"
    #: Where the song goes; the project most recently worked in when it is not given.
    project_id: str | None = None
    prompt: str = Field("", max_length=PROMPT_LIMIT)
    lyrics: str = Field("", max_length=4096)
    instrumental: bool = False
    bpm: int | None = Field(None, ge=30, le=300)
    key: str = ""
    time_signature: str = ""
    duration: float | None = Field(None, ge=10, le=600)
    language: str = "unknown"
    seed: int | None = Field(None, ge=0, le=SEED_MAX)  # None = random
    params: dict[str, Any] = {}


class ProjectBody(BaseModel):
    title: str = Field(max_length=200)


class FavoriteBody(BaseModel):
    favorite: bool


class EnhanceBody(BaseModel):
    engine: str
    prompt: str = Field(max_length=PROMPT_LIMIT)
    instrumental: bool = False
    #: Whether there are lyrics, not the lyrics: the description is not about them, only about whether the piece sings.
    has_lyrics: bool = False
    language: str = "unknown"


def _install_error_shape(app: FastAPI) -> None:
    """One error body for every route: `{"error": {"message", "code"}, "detail": message}`.

    `detail` stays because the composer page reads it; `error` is what the dashboard reads.
    """

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        error = detail if isinstance(detail, dict) else {"message": str(detail), "code": "error"}
        return JSONResponse({"error": error, "detail": error["message"]}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ())[1:])
        message = f"{where}: {first.get('msg', 'invalid request')}" if where else "invalid request"
        body = {"error": {"message": message, "code": "invalid_request"}, "detail": message}
        return JSONResponse(body, status_code=422)


def install_security_headers(app: FastAPI) -> None:
    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response


def _built(name: str, media_type: str) -> Response:
    """A file of the web build, or a 503 naming the fix: the composer is a page of the same build as the dashboard."""
    path = DASHBOARD_DIR / name
    if path.is_file():
        return FileResponse(path, media_type=media_type)
    message = "The web interface was not built into this installation. Run `make build-dashboard` and reinstall."
    return JSONResponse({"error": {"message": message, "code": "dashboard_not_built"}}, status_code=503)


def mount_dashboard(app: FastAPI) -> None:
    """Serve the dashboard at `/dashboard`; a missing build is a 503 naming the fix, not a 404."""
    if (DASHBOARD_DIR / "index.html").is_file():
        app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
        return

    @app.get("/dashboard", include_in_schema=False)
    @app.get("/dashboard/{path:path}", include_in_schema=False)
    async def dashboard_missing(path: str = "") -> JSONResponse:
        message = "The dashboard was not built into this installation. Run `make build-dashboard` and reinstall."
        return JSONResponse({"error": {"message": message, "code": "dashboard_not_built"}}, status_code=503)


def create_app(
    settings: Settings | None = None,
    *,
    store: Store | None = None,
    jobs: Jobs | None = None,
    downloads: Downloads | None = None,
    local_token: str | None = None,
    request_restart=None,
    log_buffer: LogBuffer | None = None,
) -> FastAPI:
    settings = settings or settings_module.current()
    store = store or Store(settings.tracks_root)
    jobs = jobs or Jobs(store, settings.server.idle_unload_s)
    projects = Projects(store)
    downloads = downloads or Downloads()
    log_buffer = log_buffer or LogBuffer()
    sessions = SessionStore()
    composer_sessions = SessionStore()
    access = Access(settings, admin_sessions=sessions, composer_sessions=composer_sessions, local_token=local_token)
    pending = PendingChanges()

    app = FastAPI(title="Quantum Music Composer", version=__version__, docs_url=None, redoc_url=None)
    _install_error_shape(app)

    # ── Control plane ──────────────────────────────────────────────────────
    app.include_router(build_session_router(sessions=sessions, throttle=LoginThrottle()))
    app.include_router(
        build_router(
            settings=settings, jobs=jobs, downloads=downloads, log_buffer=log_buffer, sessions=sessions,
            access=access, version=__version__, pending=pending,
            request_restart=request_restart or _restart_unavailable,
        )
    )

    # ── Liveness, for the menubar app and the dashboard ────────────────────
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok", "version": __version__, "loaded": jobs.loaded(),
            "idleUnloadS": settings.server.idle_unload_s, "memory": memory(),
        }

    # ── Composer API ───────────────────────────────────────────────────────
    app.include_router(composer_auth.build_session_router(access, LoginThrottle()))
    api = APIRouter(
        prefix="/api", dependencies=[Depends(deny_cross_site), Depends(composer_auth.build_dependency(access))]
    )

    @api.get("/engines")
    def list_engines() -> list[dict[str, Any]]:
        return [
            {
                "id": e.id, "label": e.label, "unavailable": e.availability(), "fields": list(e.fields),
                "params": [p.to_json() for p in e.params],
                "prompt": {"label": e.prompt_label, "placeholder": e.prompt_placeholder, "help": e.prompt_help},
            }
            for e in engines.all_engines()
        ]

    @api.post("/enhance")
    def enhance(body: EnhanceBody) -> dict[str, Any]:
        if not body.prompt.strip():
            raise HTTPException(422, "Write a few words first: there is nothing to build on")
        try:
            engine = engines.get(body.engine)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        ctx = context_for(engine, instrumental=body.instrumental, has_lyrics=body.has_lyrics, language=body.language)
        try:
            result = sources.ENHANCER.enhance(body.prompt, ctx)
        except NotInstalled as exc:
            raise HTTPException(409, str(exc)) from None
        except Failed as exc:
            raise HTTPException(502, str(exc)) from None
        return {"prompt": result.prompt, "changed": result.changed, "note": result.note}

    @api.get("/keys")
    def list_keys() -> list[str]:
        return KEYS

    @api.get("/status")
    def status() -> dict[str, Any]:
        return jobs.status()

    @api.post("/generations", status_code=202)
    def generate(body: GenerateBody) -> dict[str, Any]:
        if not (body.prompt.strip() or body.lyrics.strip()):
            raise HTTPException(422, "Give a prompt or lyrics")
        if body.key and body.key not in KEYS:
            raise HTTPException(422, f"Unknown key {body.key!r}")
        try:
            engine = engines.get(body.engine)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        if (why := engine.availability()) is not None:
            raise HTTPException(503, why)
        request = EngineRequest(
            prompt=body.prompt.strip(), lyrics=body.lyrics, instrumental=body.instrumental, bpm=body.bpm,
            key=body.key, time_signature=body.time_signature, duration=body.duration, language=body.language,
            seed=draw_seed() if body.seed is None else body.seed, params=body.params,
        )
        try:
            project_id = body.project_id or projects.default()
            projects.get(project_id)
        except NoSuchProject:
            raise HTTPException(404, "No such project") from None
        return jobs.submit(body.engine, request, project_id)

    @api.get("/generations")
    def list_generations(project: str | None = None) -> list[dict[str, Any]]:
        tracks = store.list()
        return tracks if project is None else [t for t in tracks if t.get("project_id") == project]

    @api.get("/projects")
    def list_projects() -> list[dict[str, Any]]:
        return projects.list()

    @api.post("/projects", status_code=201)
    def create_project(body: ProjectBody) -> dict[str, Any]:
        try:
            return projects.create(body.title)
        except ProjectError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.patch("/projects/{project_id}")
    def rename_project(project_id: str, body: ProjectBody) -> dict[str, Any]:
        try:
            return projects.rename(project_id, body.title)
        except ProjectError as exc:
            raise HTTPException(422, str(exc)) from None
        except NoSuchProject:
            raise HTTPException(404, "No such project") from None

    @api.delete("/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, int]:
        try:
            return {"deleted": projects.delete(project_id)}
        except ProjectError as exc:
            raise HTTPException(409, str(exc)) from None
        except NoSuchProject:
            raise HTTPException(404, "No such project") from None

    @api.get("/generations/{track_id}")
    def get_generation(track_id: str) -> dict[str, Any]:
        track = jobs.get(track_id)
        if track is None:
            raise HTTPException(404, "No such track")
        return track

    @api.post("/generations/{track_id}/cancel")
    def cancel_generation(track_id: str) -> dict[str, Any]:
        try:
            return jobs.cancel(track_id)
        except NothingToCancel:
            raise HTTPException(409, "That track is not generating") from None

    @api.put("/generations/{track_id}/favorite")
    def set_favorite(track_id: str, body: FavoriteBody) -> dict[str, Any]:
        track = jobs.set_favorite(track_id, body.favorite)
        if track is None:
            raise HTTPException(404, "No such track")
        return track

    @api.get("/generations/{track_id}/peaks")
    def get_peaks(track_id: str) -> dict[str, Any]:
        track = store.get(track_id)
        if not track or not track.get("audio"):
            raise HTTPException(404, "No audio")
        try:
            return peaks.load_or_compute(store.folder(track_id), track["audio"])
        except Exception as exc:  # unreadable audio: the page falls back to a flat waveform
            raise HTTPException(404, f"No waveform: {exc}") from None

    @api.get("/generations/{track_id}/audio")
    def get_audio(track_id: str) -> FileResponse:
        track = store.get(track_id)
        if not track or not track.get("audio"):
            raise HTTPException(404, "No audio")
        path = store.folder(track_id) / track["audio"]
        return FileResponse(path, filename=f"{track_id}{path.suffix}")

    @api.delete("/generations/{track_id}", status_code=204)
    def delete_generation(track_id: str) -> None:
        live = jobs.get(track_id)
        if live and live["status"] in ("queued", "running"):
            raise HTTPException(409, "Still generating")
        if not store.delete(track_id):
            raise HTTPException(404, "No such track")

    app.include_router(api)

    # ── Pages ──────────────────────────────────────────────────────────────
    # The composer is the dashboard build's second page: one build, one set of assets, served under /dashboard.
    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return _built("icon.png", "image/png")

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        return _built("composer.html", "text/html")

    mount_dashboard(app)
    install_security_headers(app)

    # Outermost: a request for a name this server is not reachable at is refused before anything else sees it.
    allowlist = hosts.build_allowlist(access.host, settings.server.port, settings.server.allowed_hosts)
    app.add_middleware(HostGuard, allowlist=allowlist, port=settings.server.port)
    return app


def _restart_unavailable() -> None:
    message = "This server was not started in a way that can restart itself."
    raise HTTPException(409, detail={"message": message, "code": "restart_unavailable"})


def memory() -> dict[str, float]:
    """MLX's own accounting, in GB. Empty when MLX is not importable (tests, a stripped install)."""
    try:
        import mlx.core as mx
    except ImportError:  # pragma: no cover
        return {}
    gb = 1e9
    return {
        "activeGb": round(mx.get_active_memory() / gb, 2),
        "peakGb": round(mx.get_peak_memory() / gb, 2),
        "cacheGb": round(mx.get_cache_memory() / gb, 2),
    }

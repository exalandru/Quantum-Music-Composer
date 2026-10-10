import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qmc import engines, settings
from qmc.app import create_app
from qmc.engines.base import Cancelled, ParamSpec, Result
from qmc.jobs import Jobs
from qmc.settings import Settings
from qmc.store import Store

BASE = "http://127.0.0.1:8870"


class Slow:
    """Counts steps until cancelled, like a diffusion loop that calls `run.check()` between steps."""

    id = "slow"
    label = "Slow"
    params = (ParamSpec("steps", "Steps", "int", 8),)
    started = threading.Event()
    release = threading.Event()

    def availability(self):
        return None

    def models(self):
        return []

    def loaded(self):
        return None

    def unload(self):
        pass

    def generate(self, request, out_dir: Path, run):
        Slow.started.set()
        for i in range(1000):
            run.check()
            run.step(i, 1000)
            if Slow.release.is_set():
                break
            time.sleep(0.01)
        out = out_dir / "s.wav"
        out.write_bytes(b"RIFF")
        return Result(audio=out, meta={})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(engines._ENGINES, "slow", Slow())
    Slow.started.clear()
    Slow.release.clear()
    settings.activate(Settings())
    app = create_app(Settings(), store=Store(tmp_path / "tracks"), local_token="tok-123")
    return TestClient(app, base_url=BASE)


# ── Authentication ─────────────────────────────────────────────────────────


def test_first_run_is_open_then_a_password_closes_it(client):
    assert client.get("/admin/overview").status_code == 200
    assert client.post("/admin/password", json={"new": "correct horse"}).status_code == 200
    denied = client.get("/admin/overview")
    assert denied.status_code == 401 and denied.json()["error"]["code"] == "admin_login_required"


def test_login_sets_a_session_and_logout_ends_it(client):
    client.post("/admin/password", json={"new": "correct horse"})
    assert client.post("/admin/session", json={"password": "wrong"}).status_code == 401
    assert client.post("/admin/session", json={"password": "correct horse"}).status_code == 204
    assert client.get("/admin/overview").status_code == 200
    client.delete("/admin/session")
    assert client.get("/admin/overview").status_code == 401


def test_the_local_token_opens_the_plane_without_a_session(client):
    client.post("/admin/password", json={"new": "correct horse"})
    assert client.get("/admin/overview", headers={"X-QMC-Admin-Token": "tok-123"}).status_code == 200
    assert client.get("/admin/overview", headers={"X-QMC-Admin-Token": "nope"}).status_code == 401


def test_changing_the_password_needs_the_current_one(client):
    client.post("/admin/password", json={"new": "correct horse"})
    client.post("/admin/session", json={"password": "correct horse"})
    assert client.post("/admin/password", json={"new": "another one"}).status_code == 401
    ok = client.post("/admin/password", json={"new": "another one", "current": "correct horse"})
    assert ok.status_code == 200


def test_login_is_throttled(client):
    client.post("/admin/password", json={"new": "correct horse"})
    codes = [client.post("/admin/session", json={"password": "x"}).status_code for _ in range(6)]
    assert codes[:5] == [401] * 5 and codes[5] == 429


# ── Browsers ───────────────────────────────────────────────────────────────


def test_a_cross_site_origin_is_refused_on_reads_too(client):
    assert client.get("/admin/overview", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/status", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/admin/overview", headers={"Origin": BASE}).status_code == 200


def test_a_rebound_host_name_is_refused(client):
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 421


# ── Configuration ──────────────────────────────────────────────────────────


def test_config_is_validated_before_it_is_written(client):
    assert client.put("/admin/config", json={"server": {"port": 80}}).status_code == 400
    assert client.put("/admin/config", json={"server": {"host": "0.0.0.0"}}).status_code == 400
    ok = client.put("/admin/config", json={"server": {"port": 9001}})
    assert ok.status_code == 200 and ok.json()["restartRequired"] is True
    assert client.get("/admin/config").json() == {"server": {"port": 9001}}
    assert client.get("/admin/overview").json()["restartRequired"] is True


# ── Cancelling ─────────────────────────────────────────────────────────────


def body():
    return {"engine": "slow", "prompt": "x"}


def wait_for(client, tid, status, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        t = client.get(f"/api/generations/{tid}").json()
        if t["status"] == status:
            return t
        time.sleep(0.02)
    raise AssertionError(f"never reached {status}: {t}")


def test_a_running_generation_is_cancelled_between_steps(client):
    tid = client.post("/api/generations", json=body()).json()["id"]
    assert Slow.started.wait(2)
    live = client.get("/api/status").json()
    assert live["state"] == "running" and live["total"] == 1000
    assert client.post("/admin/cancel-generation").status_code == 200
    assert wait_for(client, tid, "cancelled")["progress"] == "Cancelled"
    assert client.get("/api/status").json()["state"] == "idle"


def test_a_queued_generation_is_cancelled_without_ever_running(client):
    first = client.post("/api/generations", json=body()).json()["id"]
    assert Slow.started.wait(2)
    second = client.post("/api/generations", json=body()).json()["id"]
    assert client.post(f"/api/generations/{second}/cancel").status_code == 200
    Slow.release.set()
    wait_for(client, first, "done")
    assert client.get(f"/api/generations/{second}").json()["status"] == "cancelled"


def test_nothing_to_cancel_is_a_conflict_not_a_success(client):
    assert client.post("/admin/cancel-generation").status_code == 409


def test_memory_cannot_be_freed_mid_song(client):
    client.post("/api/generations", json=body())
    assert Slow.started.wait(2)
    assert client.post("/admin/free-memory").status_code == 409
    client.post("/admin/cancel-generation")


def test_cancelled_survives_an_except_exception_in_the_engine():
    """ACE-Step's MLX path re-runs on PyTorch when its loop raises an Exception; a cancel must not look like one."""
    assert not issubclass(Cancelled, Exception)
    try:
        try:
            raise Cancelled
        except Exception:  # what the library does
            pytest.fail("Cancelled was swallowed by `except Exception`")
    except Cancelled:
        pass


def test_tracks_left_running_by_a_previous_server_are_marked_interrupted(tmp_path):
    store = Store(tmp_path / "tracks")
    for status in ("running", "queued", "done"):
        store.save({"id": status, "status": status, "progress": "x", "created_at": 1.0, "request": {}, "error": None})
    Jobs(store)
    assert store.get("running")["status"] == "failed" and "Interrupted" in store.get("running")["error"]
    assert store.get("queued")["status"] == "failed"
    assert store.get("done")["status"] == "done"

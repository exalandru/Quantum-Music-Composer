import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qmc import engines, settings
from qmc.app import create_app
from qmc.engines.base import ParamSpec, Result
from qmc.settings import Settings
from qmc.store import Store


class Fake:
    id = "fake"
    label = "Fake"
    params = (ParamSpec("steps", "Steps", "int", 8),)
    fields = ("lyrics", "bpm")
    prompt_label = "Prompt"
    prompt_placeholder = ""
    prompt_help = ""
    seen = None

    def availability(self):
        return None

    def models(self):
        return []

    def loaded(self):
        return None

    def unload(self):
        pass

    def generate(self, request, out_dir: Path, run):
        Fake.seen = request
        run.stage("working")
        out = out_dir / "song.wav"
        out.write_bytes(b"RIFF")
        return Result(audio=out, meta={"bpm": request.bpm or 100})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(engines._ENGINES, "fake", Fake())
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    return TestClient(create_app(Settings(), store=Store(tmp_path)), base_url="http://127.0.0.1:8870")


def wait(client, tid):
    for _ in range(100):
        t = client.get(f"/api/generations/{tid}").json()
        if t["status"] in ("done", "failed"):
            return t
        time.sleep(0.05)
    raise AssertionError("timeout")


def body(**kw):
    return {"engine": "fake", "prompt": "lofi", **kw}


def test_roundtrip_with_explicit_seed(client):
    tid = client.post("/api/generations", json=body(seed=42, bpm=90, key="F# minor")).json()["id"]
    t = wait(client, tid)
    assert t["status"] == "done" and Fake.seen.seed == 42 and Fake.seen.bpm == 90 and Fake.seen.key == "F# minor"
    assert client.get(f"/api/generations/{tid}/audio").content == b"RIFF"


def test_seed_defaults_to_a_recorded_random_value(client):
    a = client.post("/api/generations", json=body()).json()
    b = client.post("/api/generations", json=body()).json()
    assert isinstance(a["request"]["seed"], int) and a["request"]["seed"] != b["request"]["seed"]


def test_a_long_structured_prompt_is_accepted_whole(client):
    long = "Global Metadata\n" + "Arrangement: layered analog synths, gated drums. " * 19  # ~950 characters
    tid = client.post("/api/generations", json=body(prompt=long)).json()["id"]
    assert wait(client, tid)["status"] == "done" and Fake.seen.prompt == long.strip()


def test_validation(client):
    assert client.post("/api/generations", json=body(prompt="")).status_code == 422
    assert client.post("/api/generations", json=body(bpm=5)).status_code == 422
    assert client.post("/api/generations", json=body(key="H sharp")).status_code == 422
    assert client.post("/api/generations", json=body(engine="nope")).status_code == 404


def test_delete(client):
    tid = client.post("/api/generations", json=body()).json()["id"]
    wait(client, tid)
    assert client.delete(f"/api/generations/{tid}").status_code == 204
    assert client.get(f"/api/generations/{tid}").status_code == 404


def test_engine_catalog_exposes_params(client):
    ace = next(e for e in client.get("/api/engines").json() if e["id"] == "acestep-1.5")
    assert {p["key"] for p in ace["params"]} >= {"steps", "shift", "thinking"}


def test_the_composer_and_its_icon_are_pages_of_the_web_build(client, monkeypatch, tmp_path):
    import qmc.app

    built = tmp_path / "built"
    built.mkdir()
    (built / "composer.html").write_text("<!doctype html><title>composer</title>")
    (built / "icon.png").write_bytes(b"\x89PNG")
    monkeypatch.setattr(qmc.app, "DASHBOARD_DIR", built)
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html") and "composer" in page.text
    icon = client.get("/favicon.ico")
    assert icon.status_code == 200 and icon.headers["content-type"] == "image/png"


def test_a_missing_web_build_is_a_503_that_names_the_fix(client, monkeypatch, tmp_path):
    import qmc.app

    monkeypatch.setattr(qmc.app, "DASHBOARD_DIR", tmp_path / "nothing")
    for path in ("/", "/favicon.ico"):
        reply = client.get(path)
        assert reply.status_code == 503
        assert reply.json()["error"]["code"] == "dashboard_not_built"

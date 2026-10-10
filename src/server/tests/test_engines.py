"""What the page's model picker is built from: every engine names its models."""

import pytest
from fastapi.testclient import TestClient

from qmc import engines, settings
from qmc.app import create_app
from qmc.settings import Settings
from qmc.store import Store
from tests.test_api import Fake, wait


@pytest.mark.parametrize("engine", engines.all_engines(), ids=lambda e: e.id)
def test_every_engine_has_a_model_the_picker_can_name(engine):
    model = next((p for p in engine.params if p.key == "model"), None)
    assert model is not None, f"{engine.id} has no model param: the picker would have nothing to list"
    assert model.default in model.choices
    for choice in model.choices:
        assert model.labels.get(choice), f"{engine.id}/{choice} has no label"
        assert model.descriptions.get(choice), f"{engine.id}/{choice} has no description"


def test_ace_step_shows_xl_everywhere():
    model = next(p for p in engines.get("acestep-1.5").params if p.key == "model")
    assert model.labels == {"turbo": "XL Turbo", "sft": "XL SFT", "base": "XL Base"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(engines._ENGINES, "fake", Fake())
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    return TestClient(create_app(Settings(), store=Store(tmp_path)), base_url="http://127.0.0.1:8870")


def test_the_page_receives_the_labels(client):
    params = next(e for e in client.get("/api/engines").json() if e["id"] == "acestep-1.5")["params"]
    model = next(p for p in params if p["key"] == "model")
    assert model["labels"]["sft"] == "XL SFT" and "descriptions" in model


def test_a_track_can_be_starred_and_unstarred_and_it_stays_so(client):
    tid = client.post("/api/generations", json={"engine": "fake", "prompt": "x"}).json()["id"]
    assert wait(client, tid)["favorite"] is False
    r = client.put(f"/api/generations/{tid}/favorite", json={"favorite": True})
    assert r.status_code == 200 and r.json()["favorite"] is True
    assert client.get(f"/api/generations/{tid}").json()["favorite"] is True
    assert [t["favorite"] for t in client.get("/api/generations").json()] == [True], "it is in the list too"
    assert client.put(f"/api/generations/{tid}/favorite", json={"favorite": False}).json()["favorite"] is False
    assert client.put("/api/generations/nope/favorite", json={"favorite": True}).status_code == 404
    assert client.put(f"/api/generations/{tid}/favorite", json={}).status_code == 422

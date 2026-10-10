"""Projects: containers for tracks, and what happens to the tracks when one is renamed, emptied or deleted."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from qmc import engines, projects, settings
from qmc.app import create_app
from qmc.projects import LEGACY, UNTITLED, NoSuchProject, ProjectError, Projects
from qmc.settings import Settings
from qmc.store import Store
from tests.test_api import Fake, wait


def track(store, tid, project_id=None, status="done", created=None, seed=1):
    store.save({
        "id": tid, "engine": "fake", "status": status, "progress": "", "created_at": created or time.time(),
        "audio": "song.wav", "meta": {}, "error": None, "favorite": False, "project_id": project_id,
        "request": {"prompt": "p", "lyrics": "", "instrumental": True, "seed": seed, "params": {}},
    })
    (store.folder(tid) / "song.wav").write_bytes(b"x")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def test_tracks_that_predate_projects_all_go_into_one_new_project(store):
    track(store, "a", created=100)
    track(store, "b", created=200)
    p = Projects(store)
    [only] = p.list()
    assert only["title"] == LEGACY and only["count"] == 2
    assert {t["project_id"] for t in store.list()} == {only["id"]}
    assert Projects(store).list()[0]["id"] == only["id"], "adopted once, not again at the next start"


def test_a_server_with_nothing_has_somewhere_to_compose(store):
    [only] = Projects(store).list()
    assert only["title"] == UNTITLED and only["count"] == 0 and only["cover_seed"] is None


def test_projects_are_listed_by_latest_activity_with_a_count_and_a_cover(store):
    p = Projects(store)
    old, new = p.create("Old")["id"], p.create("New")["id"]
    track(store, "t1", old, created=time.time() + 100, seed=11)
    track(store, "t2", old, created=time.time() + 200, seed=22)
    listing = {x["id"]: x for x in p.list()}
    assert (listing[old]["count"], listing[old]["cover_seed"]) == (2, 22), "the cover is the latest track's seed"
    assert p.list()[0]["id"] == old, "the one worked in last comes first"
    assert listing[new]["count"] == 0


def test_names_are_trimmed_and_bounded(store):
    p = Projects(store)
    assert p.create("  Night   drive ")["title"] == "Night drive"
    for bad in ("", "   ", "x" * 81):
        with pytest.raises(ProjectError):
            p.create(bad)


def test_rename(store):
    p = Projects(store)
    pid = p.create("Before")["id"]
    assert p.rename(pid, "After")["title"] == "After"
    with pytest.raises(NoSuchProject):
        p.rename("nope", "x")


def test_deleting_a_project_deletes_its_tracks_and_only_its_tracks(store):
    p = Projects(store)
    keep, drop = p.create("Keep")["id"], p.create("Drop")["id"]
    track(store, "k", keep)
    track(store, "d1", drop)
    track(store, "d2", drop)
    assert p.delete(drop) == 2
    assert [t["id"] for t in store.list()] == ["k"]
    assert not (store.folder("d1")).exists(), "the audio goes with it"
    assert [x["id"] for x in p.list() if x["id"] == drop] == []
    with pytest.raises(NoSuchProject):
        p.delete(drop)


def test_a_project_with_a_song_in_the_making_is_not_deleted(store):
    p = Projects(store)
    pid = p.create("Busy")["id"]
    track(store, "t", pid, status="running")
    with pytest.raises(ProjectError, match="being made"):
        p.delete(pid)
    assert len(store.list()) == 1


def test_a_damaged_file_does_not_stop_the_server(store):
    (store.root / projects.FILE).write_text("{not json")
    assert len(Projects(store).list()) == 1


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(engines._ENGINES, "fake", Fake())
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    return TestClient(create_app(Settings(), store=Store(tmp_path)), base_url="http://127.0.0.1:8870")


def test_the_api_creates_renames_and_deletes(client):
    made = client.post("/api/projects", json={"title": "Album"})
    assert made.status_code == 201 and made.json()["count"] == 0
    pid = made.json()["id"]
    assert client.patch(f"/api/projects/{pid}", json={"title": "Album 2"}).json()["title"] == "Album 2"
    assert client.post("/api/projects", json={"title": " "}).status_code == 422
    assert client.patch("/api/projects/nope", json={"title": "x"}).status_code == 404
    assert client.delete(f"/api/projects/{pid}").json() == {"deleted": 0}
    assert client.delete(f"/api/projects/{pid}").status_code == 404


def test_a_song_is_made_in_the_project_it_is_given_and_listed_there(client):
    a = client.post("/api/projects", json={"title": "A"}).json()["id"]
    b = client.post("/api/projects", json={"title": "B"}).json()["id"]
    tid = client.post("/api/generations", json={"engine": "fake", "prompt": "x", "project_id": a}).json()["id"]
    assert wait(client, tid)["project_id"] == a
    assert [t["id"] for t in client.get(f"/api/generations?project={a}").json()] == [tid]
    assert client.get(f"/api/generations?project={b}").json() == []
    assert len(client.get("/api/generations").json()) == 1, "without a project, everything"
    ghost = {"engine": "fake", "prompt": "x", "project_id": "nope"}
    assert client.post("/api/generations", json=ghost).status_code == 404
    listing = {p["id"]: p for p in client.get("/api/projects").json()}
    assert listing[a]["count"] == 1 and listing[b]["count"] == 0


def test_a_song_without_a_project_goes_to_the_one_worked_in_last(client):
    a = client.post("/api/projects", json={"title": "A"}).json()["id"]
    tid = client.post("/api/generations", json={"engine": "fake", "prompt": "x"}).json()["id"]
    assert wait(client, tid)["project_id"] == a


def test_deleting_a_project_through_the_api_removes_its_tracks(client, tmp_path):
    pid = client.post("/api/projects", json={"title": "A"}).json()["id"]
    tid = client.post("/api/generations", json={"engine": "fake", "prompt": "x", "project_id": pid}).json()["id"]
    wait(client, tid)
    assert client.delete(f"/api/projects/{pid}").json() == {"deleted": 1}
    assert client.get(f"/api/generations/{tid}").status_code == 404
    assert not (tmp_path / tid).exists()
    assert json.loads((tmp_path / projects.FILE).read_text()) is not None

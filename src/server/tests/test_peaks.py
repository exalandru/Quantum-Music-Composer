"""The waveform: its shape, its cache, and that a track never depends on having one."""

import json
import math
import struct
import wave

import pytest
from fastapi.testclient import TestClient

from qmc import engines, peaks, settings
from qmc.app import create_app
from qmc.settings import Settings
from qmc.store import Store
from tests.test_api import Fake, wait


def tone(path, seconds, rate=8000, loud=lambda t: 1.0, channels=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(int(seconds * rate)):
            v = int(12000 * loud(i / rate) * math.sin(2 * math.pi * 220 * i / rate))
            frames += struct.pack("<h", v) * channels
        w.writeframes(bytes(frames))


def test_the_shape_follows_the_loudness_of_the_song(tmp_path):
    tone(tmp_path / "a.wav", 10, loud=lambda t: 0.1 if t < 5 else 1.0)
    result = peaks.compute(tmp_path / "a.wav")
    p = result["peaks"]
    assert len(p) == peaks.BUCKETS and result["duration"] == 10.0
    assert max(p) == 1.0 and all(0 <= v <= 1 for v in p)
    assert sum(p[:90]) / 90 == pytest.approx(0.1, abs=0.03) and sum(p[110:]) / 90 == pytest.approx(1.0, abs=0.03)


def test_stereo_and_very_short_files_are_fine(tmp_path):
    tone(tmp_path / "s.wav", 0.5, channels=2)
    assert len(peaks.compute(tmp_path / "s.wav")["peaks"]) == peaks.BUCKETS
    tone(tmp_path / "tiny.wav", 0.01, rate=8000)  # 80 frames: fewer slices than buckets
    assert len(peaks.compute(tmp_path / "tiny.wav")["peaks"]) == 80


def test_silence_is_flat_not_a_division_by_zero(tmp_path):
    tone(tmp_path / "z.wav", 1, loud=lambda t: 0.0)
    assert set(peaks.compute(tmp_path / "z.wav")["peaks"]) == {0.0}


def test_what_is_not_audio_raises(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"RIFF")
    with pytest.raises(Exception):  # noqa: B017 - whatever soundfile says; the callers treat all of it alike
        peaks.compute(tmp_path / "x.wav")


def test_it_is_computed_once_and_kept_beside_the_track(tmp_path, monkeypatch):
    tone(tmp_path / "a.wav", 2)
    first = peaks.load_or_compute(tmp_path, "a.wav")
    assert json.loads((tmp_path / "peaks.json").read_text()) == first
    monkeypatch.setattr(peaks, "compute", lambda *a, **k: pytest.fail("computed again"))
    assert peaks.load_or_compute(tmp_path, "a.wav") == first
    (tmp_path / "peaks.json").write_text("{not json")  # a damaged cache is recomputed, not fatal
    monkeypatch.undo()
    assert peaks.load_or_compute(tmp_path, "a.wav") == first


@pytest.fixture
def client(tmp_path, monkeypatch):
    class Real(Fake):
        def generate(self, request, out_dir, run):
            result = super().generate(request, out_dir, run)
            tone(result.audio, 3)
            return result

    monkeypatch.setitem(engines._ENGINES, "fake", Real())
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    return TestClient(create_app(Settings(), store=Store(tmp_path)), base_url="http://127.0.0.1:8870"), tmp_path


def test_a_finished_song_comes_with_its_waveform(client):
    c, root = client
    tid = c.post("/api/generations", json={"engine": "fake", "prompt": "x"}).json()["id"]
    assert wait(c, tid)["status"] == "done"
    assert (root / tid / "peaks.json").is_file(), "computed when the song finished, not when first asked for"
    body = c.get(f"/api/generations/{tid}/peaks").json()
    assert len(body["peaks"]) == peaks.BUCKETS and body["duration"] == 3.0


def test_an_older_track_gets_its_waveform_on_first_request(client):
    c, root = client
    tid = c.post("/api/generations", json={"engine": "fake", "prompt": "x"}).json()["id"]
    wait(c, tid)
    (root / tid / "peaks.json").unlink()
    assert len(c.get(f"/api/generations/{tid}/peaks").json()["peaks"]) == peaks.BUCKETS
    assert (root / tid / "peaks.json").is_file()


def test_a_track_whose_audio_cannot_be_read_is_still_done(tmp_path, monkeypatch):
    monkeypatch.setitem(engines._ENGINES, "fake", Fake())  # writes b"RIFF": not audio
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    c = TestClient(create_app(Settings(), store=Store(tmp_path)), base_url="http://127.0.0.1:8870")
    tid = c.post("/api/generations", json={"engine": "fake", "prompt": "x"}).json()["id"]
    assert wait(c, tid)["status"] == "done"
    r = c.get(f"/api/generations/{tid}/peaks")
    assert r.status_code == 404 and "No waveform" in r.text
    assert c.get("/api/generations/nope/peaks").status_code == 404

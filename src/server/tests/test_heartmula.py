"""The HeartMuLa engine, with a stub in place of the worker.

The real worker needs the heartlib environment and 22 GB of weights; what is the engine's own job (how a request
becomes a job file, how worker lines become progress, how a cancel becomes a kill, how a failure becomes a message,
what counts as installed) does not.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from qmc import settings
from qmc.engines import heartmula
from qmc.engines.base import Cancelled, Request, Run
from qmc.engines.heartmula import HeartMuLa, normalize_tags
from qmc.settings import Settings

STUB = '''
import json, os, sys, time
job = json.load(open(sys.argv[1]))
mode = os.environ.get("STUB_MODE", "ok")
open(os.environ["STUB_PID"], "w").write(str(os.getpid()))
print(json.dumps({"stage": "Loading HeartMuLa"}), flush=True)
if mode == "hang":
    print(json.dumps({"stage": "Composing"}), flush=True)
    time.sleep(60)
if mode == "fail":
    print("Traceback (most recent call last):", flush=True)
    print("RuntimeError: out of memory", flush=True)
    sys.exit(3)
print("some library chatter", flush=True)
for i in (0, 12, 24):
    print(json.dumps({"step": i, "total": 36}), flush=True)
open(job["out"], "wb").write(b"audio")
json.dump(job, open(job["out"] + ".job", "w"))
print(json.dumps({"done": job["out"], "seconds": 2.5}), flush=True)
'''


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(heartmula, "WORKER", stub)
    monkeypatch.setattr(HeartMuLa, "_python", lambda self: Path(sys.executable))
    monkeypatch.setattr(HeartMuLa, "_installed", lambda self, component: True)
    monkeypatch.setenv("STUB_PID", str(tmp_path / "pid"))
    return HeartMuLa()


def request(**over):
    base = dict(prompt="synthwave, synthesizer", lyrics="", instrumental=False, bpm=None, key="", time_signature="",
                duration=40.0, language="unknown", seed=7, params={})
    return Request(**{**base, **over})


class Recorder:
    def __init__(self):
        self.stages, self.steps = [], []
        self.run = Run(self.stages.append, lambda i, n: self.steps.append((i, n)))


def test_tags_are_comma_separated_without_empties():
    assert normalize_tags(" synthwave , ,synthesizer\nnostalgic ", False) == "synthwave,synthesizer,nostalgic"
    assert normalize_tags("acoustic guitar,calm", False) == "acoustic guitar,calm"


def test_instrumental_adds_its_tag_once():
    assert normalize_tags("jazz", True) == "jazz,instrumental"
    assert normalize_tags("jazz, Instrumental", True) == "jazz,Instrumental"


def test_a_song_becomes_a_job_and_worker_lines_become_progress(engine, tmp_path):
    rec = Recorder()
    out = tmp_path / "track"
    out.mkdir()
    result = engine.generate(request(seed=123, params={"topk": 30, "temperature": 0.9}), out, rec.run)

    job = json.loads((out / "song.wav.job").read_text())
    assert job["tags"] == "synthwave,synthesizer,instrumental"  # no lyrics: it is asked for as instrumental
    assert job["lyrics"] == heartmula.INSTRUMENTAL_LYRICS
    assert (job["seed"], job["topk"], job["temperature"], job["cfg_scale"]) == (123, 30, 0.9, 3.0)
    assert job["duration_ms"] == 40_000 and job["format"] == "wav"
    assert job["parent"] == os.getpid()
    assert job["mula"].endswith("ckpt/HeartMuLa-oss-3B-happy-new-year")

    assert rec.stages == ["Loading HeartMuLa"]
    assert rec.steps == [(0, 36), (12, 36), (24, 36)]
    assert result.audio == out / "song.wav" and result.meta["duration"] == 2.5
    assert not (out / "heartmula-job.json").exists(), "the job file is not part of the track"


def test_typed_lyrics_are_sent_as_they_are(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    engine.generate(request(lyrics="[Verse]\nhello", params={"model": "3B-RL", "format": "flac"}), out, Recorder().run)
    job = json.loads((out / "song.flac.job").read_text())
    assert job["lyrics"] == "[Verse]\nhello" and job["tags"] == "synthwave,synthesizer"
    assert job["mula"].endswith("HeartMuLa-RL-oss-3B-20260123") and job["format"] == "flac"


def test_the_length_is_capped(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    engine.generate(request(duration=900.0), out, Recorder().run)
    assert json.loads((out / "song.wav.job").read_text())["duration_ms"] == heartmula.MAX_SECONDS * 1000


def test_a_worker_failure_says_why(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "fail")
    out = tmp_path / "track"
    out.mkdir()
    with pytest.raises(RuntimeError, match="out of memory"):
        engine.generate(request(), out, Recorder().run)


def test_cancelling_kills_the_worker(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "hang")
    rec = Recorder()
    out = tmp_path / "track"
    out.mkdir()
    threading.Timer(1.0, rec.run.cancel).start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        engine.generate(request(), out, rec.run)
    assert time.monotonic() - started < 10
    pid = int((tmp_path / "pid").read_text())
    for _ in range(50):  # the kill is reaped, not necessarily instantaneous
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the worker outlived its cancellation")


def test_unknown_model_and_format_are_refused(engine, tmp_path):
    with pytest.raises(ValueError, match="unknown HeartMuLa model"):
        engine.generate(request(params={"model": "7B"}), tmp_path, Recorder().run)
    with pytest.raises(ValueError, match="unsupported output format"):
        engine.generate(request(params={"format": "mp3"}), tmp_path, Recorder().run)


def test_the_page_is_told_what_this_engine_does_not_understand():
    assert set(HeartMuLa.fields) == {"lyrics", "instrumental", "duration"}  # no bpm, key, language


def test_installed_means_every_shard_is_present(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    engine = HeartMuLa()
    mula = engine._root / "ckpt" / "HeartMuLa-oss-3B-happy-new-year"
    mula.mkdir(parents=True)
    (mula / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "s1", "b": "s2"}}))
    (mula / "s1").write_bytes(b"x")
    by_id = {m.id: m for m in engine.models()}
    assert not by_id["mula"].installed, "one of two shards is not a model"
    (mula / "s2").write_bytes(b"x")
    assert {m.id: m for m in engine.models()}["mula"].installed
    assert not by_id["core"].installed and not by_id["core"].removable

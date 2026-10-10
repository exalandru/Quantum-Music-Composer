"""The MiniMax Music 3 engine, with a stub in place of the native executable (see test_stableaudio.py)."""

import json
import os
import stat
import sys
import threading
import time

import pytest

from qmc import settings
from qmc.engines import minimax
from qmc.engines.base import Cancelled, Request, Run
from qmc.engines.minimax import MiniMaxMusic, caption_with_hints
from qmc.settings import Settings

STUB = """#!{python}
import json, os, sys, time, wave
args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1]
open(os.environ["STUB_PID"], "w").write(str(os.getpid()))
job = json.load(open(flag("--request")))
open(os.environ["STUB_JOB"], "w").write(json.dumps({{"job": job, "args": args}}))
mode = os.environ.get("STUB_MODE", "ok")
print("[Store] Load LM: 4001 ms", file=sys.stderr, flush=True)
if mode == "fail":
    print("ggml_metal: out of memory", file=sys.stderr, flush=True)
    sys.exit(2)
print("[AR] Prefill 980 ms", flush=True)
for i in (0, 100, 200):
    print(f"[AR] Frame {{i}}/300", flush=True)
if mode == "hang":
    time.sleep(60)
print("[AR] Song 0: 300 frames (12.0s of music)", flush=True)
for i in (1, 2):
    print(f"[DiT] Window {{i}}/2: T=689, 30 steps, 100 ms", flush=True)
print("[VAE] Graph: 398 nodes", flush=True)
out = flag("--out")
with wave.open(out, "wb") as w:
    w.setnchannels(2); w.setsampwidth(3); w.setframerate(44100); w.writeframes(b"\\x01\\x02\\x03" * 2 * 44100)
open(out[:-4] + ".json", "w").write("{{}}")
print("[WAV] Wrote " + out, flush=True)
"""


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    binary = tmp_path / "mm-synth"
    binary.write_text(STUB.format(python=sys.executable))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("QMC_MM", str(binary))
    monkeypatch.setenv("STUB_PID", str(tmp_path / "pid"))
    monkeypatch.setenv("STUB_JOB", str(tmp_path / "job"))
    monkeypatch.setattr(MiniMaxMusic, "_installed", lambda self, component: True)
    return MiniMaxMusic()


def request(**over):
    base = dict(prompt="Global Metadata\nBasic Attributes: synthwave", lyrics="", instrumental=False, bpm=None, key="",
                time_signature="", duration=60.0, language="unknown", seed=11, params={})
    return Request(**{**base, **over})


class Recorder:
    def __init__(self):
        self.stages, self.steps = [], []
        self.run = Run(self.stages.append, lambda i, n: self.steps.append((i, n)))


def test_tempo_and_key_are_appended_in_the_trained_form():
    expected = "Synthwave bpm is 100. key is D, and scale is minor."
    assert caption_with_hints("Synthwave", 100, "D minor", False) == expected
    assert caption_with_hints("Global Metadata\nx", None, "F# major", True) == (
        "Global Metadata\nx\nInstrumental, no vocals.\nkey is F#, and scale is major.")


def test_a_caption_that_states_its_tempo_and_key_is_not_contradicted():
    caption = "Global Metadata\nBasic Attributes: bpm is 104. key is A, and scale is minor. Synthwave."
    assert caption_with_hints(caption, 108, "D minor", False) == caption
    assert caption_with_hints(caption, None, "D minor", False) == caption  # either one alone, too
    # Only what it leaves unsaid is added.
    assert caption_with_hints("Global Metadata\nSynthwave, bpm is 104.", 108, "D minor", False).endswith(
        "key is D, and scale is minor.")


def test_a_song_becomes_a_request_and_log_lines_become_progress(engine, tmp_path):
    rec = Recorder()
    out = tmp_path / "track"
    out.mkdir()
    params = {"steps": 12, "dit_cfg": 2.0}
    result = engine.generate(request(bpm=100, key="D minor", seed=5, params=params), out, rec.run)

    sent = json.loads((tmp_path / "job").read_text())
    job = sent["job"]
    assert job["caption"] == (
        "Global Metadata\nBasic Attributes: synthwave Instrumental, no vocals. bpm is 100. key is D, and scale is "
        "minor."
    )
    assert job["lyrics"] == minimax.INSTRUMENTAL_LYRICS
    assert (job["seed"], job["lm_seed"], job["steps"], job["dit_cfg"], job["lm_cfg"]) == (5, 5, 12, 2.0, 1.5)
    assert (job["duration"], job["output_format"]) == (60.0, "wav24")
    assert sent["args"][sent["args"].index("--models") + 1].endswith("minimax-music-3/models")

    assert rec.stages == ["Planning the song", "Synthesizing", "Decoding the audio"]
    assert rec.steps == [(0, 300), (100, 300), (200, 300), (0, 2), (1, 2)]
    assert result.audio == out / "song.wav" and result.meta["duration"] == 1.0
    assert sorted(p.name for p in out.iterdir()) == ["song.wav"], "request and replay files are not part of the track"


def test_typed_lyrics_are_sent_as_they_are(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    engine.generate(request(lyrics="[Verse]\nhello"), out, Recorder().run)
    job = json.loads((tmp_path / "job").read_text())["job"]
    assert job["lyrics"] == "[Verse]\nhello" and "no vocals" not in job["caption"]


def test_flac_keeps_24_bits(engine, tmp_path):
    import soundfile

    out = tmp_path / "track"
    out.mkdir()
    result = engine.generate(request(params={"format": "flac"}), out, Recorder().run)
    assert result.audio == out / "song.flac" and soundfile.info(result.audio).subtype == "PCM_24"
    assert result.meta["duration"] == 1.0, "the length must survive the conversion"
    assert not (out / "song.wav").exists()


def test_the_length_is_capped(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    engine.generate(request(duration=900.0), out, Recorder().run)
    assert json.loads((tmp_path / "job").read_text())["job"]["duration"] == minimax.MAX_SECONDS


def test_a_failure_says_why(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "fail")
    out = tmp_path / "track"
    out.mkdir()
    with pytest.raises(RuntimeError, match="out of memory"):
        engine.generate(request(), out, Recorder().run)
    assert not (out / "minimax-request.json").exists()


def test_cancelling_kills_the_process(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "hang")
    rec = Recorder()
    out = tmp_path / "track"
    out.mkdir()
    threading.Timer(1.0, rec.run.cancel).start()
    with pytest.raises(Cancelled):
        engine.generate(request(), out, rec.run)
    pid = int((tmp_path / "pid").read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the process outlived its cancellation")


def test_a_missing_runtime_says_how_to_get_it(engine, tmp_path, monkeypatch):
    monkeypatch.delenv("QMC_MM")
    with pytest.raises(RuntimeError, match="make mm"):
        engine.generate(request(), tmp_path, Recorder().run)


def test_it_does_not_offer_what_the_model_does_not_understand():
    assert set(MiniMaxMusic.fields) == {"lyrics", "instrumental", "bpm", "key", "duration"}  # no language


def test_installed_needs_all_five_files_and_downloads_them_pinned(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    engine = MiniMaxMusic()
    engine._models.mkdir(parents=True)
    for name in minimax.FILES[:-1]:
        (engine._models / name).write_bytes(b"x")
    assert not engine.models()[0].installed, "four of five files is not a model"
    (engine._models / minimax.FILES[-1]).write_bytes(b"x")
    assert engine.models()[0].installed

    calls = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name, **kw: calls.append((name, kw)))
    engine.install("minimax-music-3")
    assert [c[0] for c in calls] == list(minimax.FILES)
    assert all(len(c[1]["revision"]) == 40 and c[1]["local_dir"] == engine._models for c in calls), "unpinned"

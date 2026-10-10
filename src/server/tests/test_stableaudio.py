"""The Stable Audio 3 engine, with a stub in place of the worker (see `test_heartmula.py` for the approach)."""

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from qmc import settings
from qmc.engines import stableaudio
from qmc.engines.base import Request, Run
from qmc.engines.stableaudio import StableAudio, with_hints
from qmc.settings import Settings

STUB = '''
import json, os, sys
job = json.load(open(sys.argv[1]))
print(json.dumps({"stage": "Loading Stable Audio"}), flush=True)
for i in range(3):
    print(json.dumps({"step": i, "total": 3}), flush=True)
open(job["out"], "wb").write(b"audio")
json.dump({**job, "env": {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE")}}, open(job["out"] + ".job", "w"))
print(json.dumps({"done": job["out"], "seconds": 12.0}), flush=True)
'''


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(stableaudio, "WORKER", stub)
    monkeypatch.setattr(stableaudio.isolated, "python_of", lambda runtime: Path(sys.executable))
    monkeypatch.setattr(StableAudio, "_installed", lambda self, component: True)
    return StableAudio()


def request(**over):
    base = dict(prompt="A nostalgic synthwave instrumental", lyrics="", instrumental=False, bpm=None, key="",
                time_signature="", duration=30.0, language="unknown", seed=9, params={})
    merged = {**base, **over}
    merged["params"] = {"model": "small-music", **merged["params"]}  # these tests are about Small; Medium has its own
    return Request(**merged)


def test_tempo_and_key_become_words_in_the_prompt():
    assert with_hints("Warm pads,", 100, "D minor") == "Warm pads, 100 BPM, D minor"
    assert with_hints("Warm pads", None, "") == "Warm pads"


def test_a_song_becomes_a_job_that_cannot_reach_the_network(engine, tmp_path):
    stages, steps = [], []
    out = tmp_path / "track"
    out.mkdir()
    run = Run(stages.append, lambda i, n: steps.append((i, n)))
    result = engine.generate(request(bpm=100, key="D minor", seed=42, params={"steps": 6}), out, run)
    job = json.loads((out / "song.wav.job").read_text())
    assert job["prompt"] == "A nostalgic synthwave instrumental, 100 BPM, D minor"
    assert (job["seed"], job["steps"], job["duration"], job["model"]) == (42, 6, 30.0, "small-music")
    assert (job["cfg_scale"], job["apg_scale"]) == (1.0, 1.0)  # neutral: post-trained
    assert job["parent"] == os.getpid()
    # Weights come from the pinned local cache; a generation never depends on the network or on a token.
    assert job["env"]["HF_HUB_OFFLINE"] == "1" and job["env"]["HF_HOME"].endswith("stable-audio-3/hf")
    assert steps == [(0, 3), (1, 3), (2, 3)] and stages == ["Loading Stable Audio"]
    assert result.meta["duration"] == 12.0 and result.audio == out / "song.wav"
    assert not (out / "stableaudio-job.json").exists()


def test_the_length_is_capped_and_defaulted(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    engine.generate(request(duration=999.0), out, Run(lambda s: None, lambda i, n: None))
    assert json.loads((out / "song.wav.job").read_text())["duration"] == stableaudio.MAX_SECONDS["small-music"]
    out2 = tmp_path / "track2"
    out2.mkdir()
    engine.generate(request(duration=None), out2, Run(lambda s: None, lambda i, n: None))
    assert json.loads((out2 / "song.wav.job").read_text())["duration"] == stableaudio.DEFAULT_SECONDS


def test_it_understands_tempo_key_and_length_only():
    assert set(StableAudio.fields) == {"bpm", "key", "duration"}  # no lyrics, no language: music only


def test_a_gated_model_says_how_to_get_access(tmp_path, monkeypatch):
    from huggingface_hub.errors import GatedRepoError

    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())

    def refuse(*args, **kwargs):
        raise GatedRepoError("403")

    monkeypatch.setattr("huggingface_hub.snapshot_download", refuse)
    with pytest.raises(RuntimeError, match="accept the licence at https://huggingface.co/stabilityai/stable-audio-3-small"):
        StableAudio().install("small-music")


def test_installed_means_the_pinned_snapshot_is_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    engine = StableAudio()
    component = stableaudio.BY_ID["small-music"]
    snapshot = engine._cache(component) / "snapshots" / component.repo[1]
    (snapshot / "t5gemma-b-b-ul2").mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"x")
    (snapshot / "model_config.json").write_bytes(b"{}")
    assert not {m.id: m for m in engine.models()}["small-music"].installed, "the text encoder is part of the model"
    (snapshot / "t5gemma-b-b-ul2" / "model.safetensors").write_bytes(b"x")
    assert {m.id: m for m in engine.models()}["small-music"].installed


def test_the_base_model_takes_guidance(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    params = {"model": "small-music-base", "cfg_scale": 5.0, "apg_scale": 0.5}
    engine.generate(request(params=params), out, Run(lambda s: None, lambda i, n: None))
    job = json.loads((out / "song.wav.job").read_text())
    assert (job["model"], job["steps"], job["cfg_scale"], job["apg_scale"]) == ("small-music-base", 50, 5.0, 0.5)
    assert "negative_prompt" not in job, "a negative prompt wrecks the base model's output"


def test_post_trained_ignores_base_only_values(engine, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    run = Run(lambda s: None, lambda i, n: None)
    engine.generate(request(params={"cfg_scale": 9.0, "apg_scale": 0.2}), out, run)
    job = json.loads((out / "song.wav.job").read_text())
    assert (job["cfg_scale"], job["apg_scale"]) == (1.0, 1.0)


def test_an_unknown_model_is_refused(engine, tmp_path):
    with pytest.raises(ValueError, match="unknown Stable Audio model"):
        engine.generate(request(params={"model": "large"}), tmp_path, Run(lambda s: None, lambda i, n: None))


def test_each_model_is_cached_apart_so_they_are_measured_and_removed_apart(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    a, b = (stableaudio.BY_ID[m] for m in ("small-music", "small-music-base"))
    assert a.dirs != b.dirs


# ── Medium: a native executable, with a stub in its place ──────────────────

NATIVE_STUB = """#!{python}
import json, os, sys, time, wave
args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1]
open(os.environ["STUB_PID"], "w").write(str(os.getpid()))
open(os.environ["STUB_ARGS"], "w").write(json.dumps(args))
print("ggml_metal_init: found device: Apple M3 Ultra", flush=True)
mode = os.environ.get("STUB_MODE", "ok")
if mode == "fail":
    print("ggml_metal: out of memory", flush=True)
    sys.exit(2)
print('prompt: "' + flag("--prompt")[:20] + '"', flush=True)
if mode == "hang":
    time.sleep(60)
with wave.open(flag("--out"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(44100); w.writeframes(b"\\x01\\x00" * 2 * 44100)
print("wrote " + flag("--out") + "  (audio 1.00s, elapsed 3.20s, seed " + flag("--seed") + ")", flush=True)
"""


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    binary = tmp_path / "sa3-generate"
    binary.write_text(NATIVE_STUB.format(python=sys.executable))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("QMC_SA3", str(binary))
    monkeypatch.setenv("STUB_PID", str(tmp_path / "pid"))
    monkeypatch.setenv("STUB_ARGS", str(tmp_path / "args"))
    monkeypatch.setattr(StableAudio, "_installed", lambda self, component: True)
    return StableAudio()


def medium(**over):
    return request(**{**over, "params": {"model": "medium", **over.get("params", {})}})


def noop_run():
    stages = []
    return stages, Run(stages.append, lambda i, n: None)


def test_medium_is_the_default_model():
    assert {p.key: p.default for p in StableAudio.params}["model"] == "medium"


def test_medium_is_run_as_one_native_process(native, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    stages, run = noop_run()
    result = native.generate(medium(bpm=100, key="D minor", seed=77, duration=45.0), out, run)

    args = json.loads((tmp_path / "args").read_text())
    flag = lambda name: args[args.index(name) + 1]  # noqa: E731
    assert flag("--model") == "medium" and flag("--seed") == "77" and flag("--duration") == "45"
    assert flag("--prompt") == "A nostalgic synthwave instrumental, 100 BPM, D minor"
    assert flag("--steps") == "8" and flag("--models-dir").endswith("stable-audio-3/medium")
    assert stages == ["Composing"]
    assert result.audio == out / "song.wav" and result.meta["duration"] == 1.0


def test_medium_can_be_asked_for_flac(native, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    result = native.generate(medium(params={"format": "flac"}), out, noop_run()[1])
    assert result.audio == out / "song.flac" and result.audio.read_bytes()[:4] == b"fLaC"
    assert not (out / "song.wav").exists(), "the intermediate WAV is not part of the track"


def test_medium_goes_up_to_six_minutes(native, tmp_path):
    out = tmp_path / "track"
    out.mkdir()
    native.generate(medium(duration=900.0), out, noop_run()[1])
    args = json.loads((tmp_path / "args").read_text())
    assert args[args.index("--duration") + 1] == "380"


def test_medium_failure_says_why(native, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "fail")
    out = tmp_path / "track"
    out.mkdir()
    with pytest.raises(RuntimeError, match="out of memory"):
        native.generate(medium(), out, noop_run()[1])


def test_cancelling_medium_kills_the_process(native, tmp_path, monkeypatch):
    from qmc.engines.base import Cancelled

    monkeypatch.setenv("STUB_MODE", "hang")
    out = tmp_path / "track"
    out.mkdir()
    _, run = noop_run()
    threading.Timer(1.0, run.cancel).start()
    with pytest.raises(Cancelled):
        native.generate(medium(), out, run)
    pid = int((tmp_path / "pid").read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the process outlived its cancellation")


def test_a_missing_runtime_says_how_to_get_it(native, monkeypatch, tmp_path):
    monkeypatch.delenv("QMC_SA3")
    with pytest.raises(RuntimeError, match="make sa3"):
        native.generate(medium(), tmp_path, noop_run()[1])


def test_medium_needs_all_five_files_and_downloads_them_pinned(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    engine = StableAudio()
    folder = engine._root / "medium"
    folder.mkdir(parents=True)
    names = [name for *_, name in stableaudio.MEDIUM_FILES]
    assert len(names) == 5
    for name in names[:-1]:
        (folder / name).write_bytes(b"x")
    assert not {m.id: m for m in engine.models()}["medium"].installed, "four of five files is not a model"
    (folder / names[-1]).write_bytes(b"x")
    assert {m.id: m for m in engine.models()}["medium"].installed

    calls = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name, **kw: calls.append((repo, name, kw)))
    engine.install("medium")
    assert [c[1] for c in calls] == names
    assert all(len(c[2]["revision"]) == 40 and c[2]["local_dir"] == folder for c in calls), "unpinned download"

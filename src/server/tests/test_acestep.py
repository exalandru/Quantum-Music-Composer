"""The ACE-Step catalogue: XL models and one planner, nothing else is offered."""

import pytest

from qmc import settings
from qmc.engines import acestep
from qmc.engines.acestep import COMPONENTS, DIT_MODELS, AceStep
from qmc.settings import Settings


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    return AceStep()


def test_only_the_xl_models_and_the_4b_planner_are_offered():
    assert set(DIT_MODELS.values()) == {"acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-v15-xl-base"}
    assert [c.id for c in COMPONENTS] == ["core", "turbo", "sft", "base"]
    every_dir = {d for c in COMPONENTS for d in c.dirs}
    assert "acestep-5Hz-lm-4B" in every_dir
    assert not {d for d in every_dir if d.startswith("acestep-v15-") and "-xl-" not in d}
    assert not {d for d in every_dir if "lm-0.6B" in d or "lm-1.7B" in d}


def test_there_is_no_planner_to_choose_and_the_defaults_are_acesteps_own(engine):
    params = {p.key: p for p in engine.params}
    assert "lm" not in params
    assert params["model"].default == acestep.DEFAULT_MODEL == "sft"
    assert (params["shift"].default, params["shift"].by_model) == (3.0, {})
    assert params["steps"].by_model == {"turbo": 8, "sft": 32, "base": 50}


def test_core_is_what_the_app_fetches_at_install_and_cannot_be_removed(engine):
    core = acestep.BY_ID["core"]
    assert not core.removable and 9.5e9 < core.expected_bytes < 10.5e9, "still about 10 GB, as the app says"
    with pytest.raises(ValueError, match="required"):
        engine.remove("core")


def test_installing_core_fetches_the_vae_and_the_encoder_by_pattern_and_the_planner_alone(engine, monkeypatch):
    calls, subs = [], []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo, **kw: calls.append((repo, kw)))
    monkeypatch.setattr("acestep.model_downloader.download_submodel",
                        lambda name, **kw: subs.append(name) or (True, "ok"))
    engine.install("core")
    repo, kw = calls[0]
    assert repo == "ACE-Step/Ace-Step1.5" and len(kw["revision"]) == 40
    assert sorted(kw["allow_patterns"]) == ["*.md", "Qwen3-Embedding-0.6B/*", "config.json", "vae/*"]
    assert subs == ["acestep-5Hz-lm-4B"], "the 2B model and the 1.7B planner in that repository are not fetched"
    engine.install("sft")
    assert subs[-1] == "acestep-v15-xl-sft"


def test_a_failed_download_says_so(engine, monkeypatch):
    monkeypatch.setattr("acestep.model_downloader.download_submodel", lambda name, **kw: (False, "no network"))
    with pytest.raises(RuntimeError, match="no network"):
        engine.install("turbo")


def test_wav_is_the_default_output_for_every_engine():
    from qmc import engines

    for engine in engines.all_engines():
        fmt = next(p for p in engine.params if p.key == "format")
        assert fmt.default == "wav" and fmt.choices[0] == "wav", engine.id


def test_the_form_and_the_engine_agree_on_each_models_defaults():
    """The page shows `by_model`; a request that leaves a number out gets the engine's. Two lists, one truth."""
    params = {p.key: p for p in acestep.AceStep().params}
    for model in acestep.DIT_MODELS:
        assert params["steps"].by_model[model] == acestep.DEFAULTS_STEPS[model]
        if model != "turbo":
            assert params["guidance"].by_model[model] == acestep.DEFAULTS_GUIDANCE[model]

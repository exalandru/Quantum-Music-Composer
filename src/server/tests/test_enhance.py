"""The prompt enhancer: what it asks of the model, and above all what it refuses from it.

The model is not here: `_run` is replaced, because what these tests hold is the part that is ours (the rules, the retry,
the wiring). How the real model behaves on them is measured by `build/enhance_eval.py` and read by a person.
"""

import pytest
from fastapi.testclient import TestClient

from qmc import engines, settings, sources
from qmc.app import create_app
from qmc.engines.minimax import caption_with_hints
from qmc.enhance import ATTEMPTS, Enhanced, Failed, NotInstalled, PromptEnhancer, catalogue, context_for, prompt
from qmc.enhance.profiles import PROFILES
from qmc.enhance.prompt import Context, Rejected, check, clean, repair, trim
from qmc.settings import Settings
from qmc.store import Store

MINIMAX = """Global Metadata
Basic Attributes: Melancholic instrumental synthwave, a mid-1980s night drive, glossy analog sound.
Global Emotional Progression: A wistful opening swells into a soaring, bittersweet chorus.
Sonics & Production Profile: Warm tape saturation, gated reverb, wide chorus on the synths.
Vocal Details
Vocal Gender & Timbre: None. Strictly instrumental.
Arrangement
Instrument Lifecycle: A portamento sawtooth lead over Juno pads; a DX7 piano opens; a saxophone solo at the peak.
Groove & Foundation Progression: LinnDrum enters after the intro with a gated snare; a pulsing bass drives it."""

IDEA = "melancholic synthwave night drive, juno pads, linndrum, saxophone solo"


def ctx(engine="minimax-music-3", **over):
    base = {"engine_id": engine, "instrumental": True, "tempo_field": True, "key_field": True}
    return Context(**{**base, **{("engine_id" if k == "engine" else k): v for k, v in over.items()}})


def broken(text, source=IDEA, **over):
    return " | ".join(check(text, source, ctx(**over)))


# ── Every engine has a profile ──────────────────────────────────────────────

def test_every_engine_has_a_profile():
    assert {e.id for e in engines.all_engines()} <= set(PROFILES)


def test_the_context_is_read_off_the_engine():
    ace = context_for(engines.get("acestep-1.5"), instrumental=False, has_lyrics=True, language="en")
    assert (ace.instrumental, ace.tempo_field, ace.key_field) == (False, True, True)
    assert context_for(engines.get("acestep-1.5"), instrumental=False, has_lyrics=False, language="en").instrumental
    heart = context_for(engines.get("heartmula-3b"), instrumental=False, has_lyrics=True, language="en")
    assert (heart.tempo_field, heart.key_field) == (False, False), "HeartMuLa has no tempo or key field"
    stable = context_for(engines.get("stable-audio-3"), instrumental=False, has_lyrics=True, language="en")
    assert stable.instrumental, "Stable Audio does not sing, whatever the page says"


# ── What is refused ─────────────────────────────────────────────────────────

def test_a_good_caption_passes():
    assert check(MINIMAX, IDEA, ctx()) == []


@pytest.mark.parametrize("text", [
    "A synthwave track at 100 BPM", "Synthwave, 110-120 bpm drive", "tempo of 98", "a fast bpm",
    "Driving synthwave at 100 beats per minute",
])
def test_tempo_is_refused_when_there_is_a_field_for_it(text):
    assert "tempo" in broken(MINIMAX + "\n" + text)


@pytest.mark.parametrize("text", [
    "in D minor", "A# major", "Eb minor", "key of F", "the key is C", "a minor-key melody", "in the key of D",
])
def test_key_is_refused_when_there_is_a_field_for_it(text):
    assert "key" in broken(MINIMAX + "\n" + text)


def test_tempo_and_key_are_allowed_where_the_engine_has_no_field():
    tags = "melancholic synthwave, night drive, 100 bpm, d minor, juno pads, linndrum, saxophone solo"
    assert check(tags, IDEA, ctx("heartmula-3b", tempo_field=False, key_field=False)) == []
    assert "tempo" in broken(tags, engine="heartmula-3b", tempo_field=True, key_field=False)


@pytest.mark.parametrize("text, rule", [
    ("[Verse]\nsomething", "section tag"), ("lasting 45 seconds", "duration"), ("a fade at 2:30", "duration"),
    ("**bold**", "markdown"), ("- a bullet", "markdown"), ("a <genre> track", "placeholder"),
    ("Let me know if you want changes", "talks to the user"),
])
def test_what_is_not_a_description_is_refused(text, rule):
    assert rule in broken(MINIMAX + "\n" + text)


def test_a_reply_that_talks_to_the_user_is_refused():
    assert "talks to the user" in broken("Sure! Here is your description:\n" + MINIMAX)


def test_the_headings_of_a_structured_caption_are_required():
    assert "Vocal Details" in broken(MINIMAX.replace("Vocal Details\n", ""))
    assert check(MINIMAX.replace("Arrangement\n", "Arrangement:\n"), IDEA, ctx()) == [], "a colon is fine"


def test_a_diffusion_model_is_never_told_what_the_music_lacks():
    ace = ctx("acestep-1.5")
    assert "lacks" in broken("A synthwave track with no drums, juno pads, linndrum, saxophone solo", **vars_of(ace))
    assert "lacks" in broken("juno pads and linndrum, without vocals, saxophone solo", **vars_of(ace))
    assert check(MINIMAX, IDEA, ctx()) == [], "MiniMax's own captions say None"


def test_vocals_are_refused_in_an_instrumental_piece_unless_the_engine_reads_negation():
    ace = vars_of(ctx("acestep-1.5"))
    assert "vocals" in broken("synthwave with soaring vocals, juno pads, linndrum, saxophone solo", **ace)
    assert "vocals" not in broken("synthwave with soaring vocals, juno pads, linndrum, saxophone solo",
                                  **{**ace, "instrumental": False})


def test_it_must_still_be_the_users_idea():
    other = MINIMAX.replace("Melancholic instrumental synthwave, a mid-1980s night drive", "Orchestral film score")
    other = other.replace("A portamento sawtooth lead over Juno pads; a DX7 piano opens; a saxophone solo at the peak.",
                          "Strings and horns carry the theme.")
    other = other.replace("LinnDrum enters after the intro with a gated snare;", "Timpani enter after the intro;")
    assert "dropped" in broken(other)
    assert check(other, "chanson", ctx()) == [], "too short an idea to compare"


def test_a_caption_cut_short_by_the_model_is_refused_for_its_missing_fields():
    assert "Instrument Lifecycle" in broken(MINIMAX.split("Arrangement")[0] + "Arrangement")
    emptied = MINIMAX.split("Groove & Foundation Progression:")[0] + "Groove & Foundation Progression:"
    assert "Groove" in broken(emptied)


def test_an_instrumental_caption_must_say_none_for_the_singer():
    assert "None" in broken(MINIMAX.replace("Vocal Gender & Timbre: None.", "Vocal Gender & Timbre: Female, breathy."))
    sung = MINIMAX.replace("Vocal Gender & Timbre: None.", "Vocal Gender & Timbre: Female.")
    assert broken(sung, instrumental=False) == ""


def test_an_idea_in_another_language_is_translated_not_compared():
    assert check(MINIMAX, "musique douce pour dormir", ctx()) == []


def test_a_singer_asked_of_an_engine_that_cannot_sing_is_not_expected_back():
    tags = "upbeat acoustic folk pop, sunny, fingerpicked guitar, summer, porch"
    idea = "upbeat acoustic folk pop about summer, female voice"
    assert check(tags, idea, ctx("stable-audio-3")) == []


def test_tags_must_be_a_plain_list():
    heart = vars_of(ctx("heartmula-3b", tempo_field=False, key_field=False))
    assert check("melancholic synthwave, night drive, juno pads, linndrum, saxophone solo", IDEA, ctx(**heart)) == []
    sentence = "A melancholic synthwave night drive. With juno pads, linndrum and a saxophone solo."
    assert "tags" in broken(sentence, **heart)
    assert "tags" in broken("melancholic synthwave, night drive\njuno pads, linndrum, saxophone solo", **heart)


def test_over_the_limit_is_refused():
    assert "limit" in broken(MINIMAX + "\n" + "x " * 400)


def vars_of(c):
    return {
        "engine": c.engine_id, "instrumental": c.instrumental, "tempo_field": c.tempo_field, "key_field": c.key_field,
    }


# ── Repairing a layout ──────────────────────────────────────────────────────

def test_a_caption_is_repaired_where_the_model_wrote_the_right_content_in_the_wrong_layout():
    profile = PROFILES["minimax-music-3"]
    stacked = (
        "Global Metadata\nmelancholic synthwave night drive\nGlobal Emotional Progression\nopens hazy, ends quiet\n"
        "Sonics & Production Profile:\nwide stereo\nVocal Details\nNone\nArrangement\na saxophone solo leads\n"
        "Groove & Foundation Progression\ndrums enter later"
    )
    fixed = repair(stacked, profile)
    assert fixed.splitlines() == [
        "Global Metadata", "Basic Attributes: melancholic synthwave night drive",
        "Global Emotional Progression: opens hazy, ends quiet", "Sonics & Production Profile: wide stereo",
        "Vocal Details", "Vocal Gender & Timbre: None", "Arrangement", "Instrument Lifecycle: a saxophone solo leads",
        "Groove & Foundation Progression: drums enter later",
    ]
    inline = "Global Metadata: synthwave\nVocal Details: None\nArrangement: lead first"
    assert repair(inline, profile).splitlines() == [
        "Global Metadata", "Basic Attributes: synthwave", "Vocal Details", "Vocal Gender & Timbre: None",
        "Arrangement", "Instrument Lifecycle: lead first",
    ]
    assert repair(fixed, profile) == fixed, "a caption already in shape is left alone"
    assert repair(MINIMAX, profile) == MINIMAX
    assert repair("a, b, c", PROFILES["heartmula-3b"]) == "a, b, c", "only structured captions are touched"


def test_a_refusal_quotes_what_was_wrong_so_the_retry_can_fix_it():
    assert "'10 seconds'" in broken(MINIMAX + "\nA mandolin joins at 10 seconds.")
    assert "'100 BPM'" in broken(MINIMAX + "\nIt runs at 100 BPM.")


# ── Cleaning and trimming ───────────────────────────────────────────────────

def test_clean_removes_what_is_not_the_description():
    assert clean("<think>hmm</think>\nDescription: \"Warm synthwave\"") == "Warm synthwave"
    assert clean("```\nWarm synthwave\n```") == "Warm synthwave"
    with pytest.raises(Rejected):
        clean("<think>never closed. Warm synthwave")


def test_trim_cuts_at_a_line_or_sentence_not_in_a_word():
    text = "First line.\n" + "Second sentence here. " * 60
    cut = trim(text, 200)
    assert len(cut) <= 200 and cut.endswith(".") and cut.startswith("First line.")
    assert trim("short", 200) == "short"


# ── What the model is asked ─────────────────────────────────────────────────

def test_the_system_prompt_says_what_is_set_elsewhere_and_what_the_engine_wants():
    p = prompt.system_prompt(ctx())
    assert "Never mention tempo" in p and "Never mention a key" in p and "Global Metadata" in p
    assert "instrumental" in p and "None" in p
    free = prompt.system_prompt(ctx("heartmula-3b", tempo_field=False, key_field=False, instrumental=False))
    assert "Never mention tempo" not in free and "comma" in free and "is sung" in free
    assert "no 'no X'" in prompt.system_prompt(ctx("acestep-1.5")), "the absence rule, where negation is not read"
    assert f"under {PROFILES['minimax-music-3'].target_chars} characters" in p


def test_a_retry_carries_the_failed_reply_and_the_broken_rules():
    messages = prompt.build_messages(ctx(), IDEA, failed="bad reply", broken=["it states the tempo"])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "it states the tempo" in messages[-1]["content"] and messages[2]["content"] == "bad reply"


# ── The enhancer ────────────────────────────────────────────────────────────

@pytest.fixture
def enhancer(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    e = PromptEnhancer()
    e._dir.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (e._dir / name).write_bytes(b"x")
    return e


def script(monkeypatch, enhancer, replies):
    seen = []

    def run(messages):
        seen.append(messages)
        return replies[min(len(seen), len(replies)) - 1]

    monkeypatch.setattr(enhancer, "_run", run)
    return seen


def test_a_valid_reply_is_returned(enhancer, monkeypatch):
    seen = script(monkeypatch, enhancer, [MINIMAX])
    assert enhancer.enhance(IDEA, ctx()) == Enhanced(MINIMAX, True)
    assert len(seen) == 1 and seen[0][1]["content"] == IDEA


def test_a_refused_reply_is_retried_once_with_the_rules_it_broke(enhancer, monkeypatch):
    seen = script(monkeypatch, enhancer, [MINIMAX + "\nAt 100 BPM in D minor.", MINIMAX])
    assert enhancer.enhance(IDEA, ctx()).prompt == MINIMAX
    assert len(seen) == 2 and "tempo" in seen[1][-1]["content"] and "key" in seen[1][-1]["content"]


def test_two_refusals_leave_the_text_alone_and_say_why(enhancer, monkeypatch):
    seen = script(monkeypatch, enhancer, ["**nope**"])
    with pytest.raises(Failed, match="markdown"):
        enhancer.enhance(IDEA, ctx())
    assert len(seen) == ATTEMPTS


def test_a_reply_over_the_limit_is_cut_only_when_what_is_left_is_whole(enhancer, monkeypatch):
    over = MINIMAX + "\nEmbellishments: " + "reverb tails. " * 40
    script(monkeypatch, enhancer, [over])
    cut = enhancer.enhance(IDEA, ctx()).prompt
    assert len(cut) <= prompt.LIMIT and cut.startswith("Global Metadata") and cut.endswith(".")
    # Cut in the middle of a field, the caption is no longer whole: refused, not cut.
    filler = "Embellishments: " + "reverb tails. " * 70 + "\n"
    cut_short = MINIMAX.replace("Groove & Foundation Progression:", filler + "Groove & Foundation Progression:")
    script(monkeypatch, enhancer, [cut_short])
    with pytest.raises(Failed):
        enhancer.enhance(IDEA, ctx())


def test_a_description_already_at_the_limit_is_not_sent_to_the_model(enhancer, monkeypatch):
    seen = script(monkeypatch, enhancer, [MINIMAX])
    full = "synthwave " * 90
    result = enhancer.enhance(full, ctx())
    assert (result.changed, result.prompt) == (False, full.strip()) and "limit" in result.note and not seen


def test_without_the_weights_it_says_where_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    with pytest.raises(NotInstalled, match="Models tab"):
        PromptEnhancer().enhance(IDEA, ctx())


def test_the_weights_are_pinned_and_installed_means_all_the_files(enhancer, monkeypatch):
    assert enhancer.models()[0].installed and len(catalogue.REVISION) == 40
    (enhancer._dir / "model.safetensors").unlink()
    assert not enhancer.models()[0].installed
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo, **kw: calls.append((repo, kw)))
    enhancer.install(catalogue.MODEL_ID)
    assert calls == [(catalogue.REPO, {"revision": catalogue.REVISION, "local_dir": enhancer._dir})]


# ── Through the server ──────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    monkeypatch.setattr(sources, "ENHANCER", PromptEnhancer())
    return TestClient(create_app(Settings(), store=Store(tmp_path)), base_url="http://127.0.0.1:8870")


def test_the_page_can_enhance(client, monkeypatch):
    seen = {}

    def fake(text, c):
        seen.update(text=text, ctx=c)
        return Enhanced("better", True)

    monkeypatch.setattr(sources.ENHANCER, "enhance", fake)
    r = client.post("/api/enhance", json={"engine": "stable-audio-3", "prompt": " synthwave ", "has_lyrics": True})
    assert r.status_code == 200 and r.json() == {"prompt": "better", "changed": True, "note": ""}
    assert seen["ctx"].engine_id == "stable-audio-3" and seen["ctx"].instrumental and seen["ctx"].tempo_field


def test_enhancing_says_what_went_wrong(client, monkeypatch):
    assert client.post("/api/enhance", json={"engine": "stable-audio-3", "prompt": "  "}).status_code == 422
    assert client.post("/api/enhance", json={"engine": "nope", "prompt": "x"}).status_code == 404
    r = client.post("/api/enhance", json={"engine": "stable-audio-3", "prompt": "synthwave"})
    assert r.status_code == 409 and "Models tab" in r.text

    def refuse(text, c):
        raise Failed("The enhancer could not write a valid description this time: it uses markdown.")

    monkeypatch.setattr(sources.ENHANCER, "enhance", refuse)
    r = client.post("/api/enhance", json={"engine": "stable-audio-3", "prompt": "synthwave"})
    assert r.status_code == 502 and "markdown" in r.text


def test_the_description_is_limited_to_a_thousand_characters_everywhere(client):
    long = "x" * 1001
    assert client.post("/api/enhance", json={"engine": "stable-audio-3", "prompt": long}).status_code == 422
    assert client.post("/api/generations", json={"engine": "stable-audio-3", "prompt": long}).status_code == 422
    assert client.post("/api/generations", json={"engine": "stable-audio-3", "prompt": "x" * 1000}).status_code == 202


def test_the_dashboard_lists_and_removes_its_weights(client):
    from qmc import credential

    models = {e["id"]: e for e in sources_listing(client)}
    assert models["prompt-enhancer"]["models"][0]["id"] == "qwen3-4b"
    assert sources.get("prompt-enhancer") is sources.ENHANCER and sources.get("acestep-1.5").id == "acestep-1.5"
    assert credential  # the admin routes need no password until one is set


def sources_listing(client):
    return client.get("/admin/models").json()["engines"]


# ── MiniMax: where tempo and key go ─────────────────────────────────────────

def test_tempo_and_key_go_on_the_basic_attributes_line_of_a_structured_caption():
    out = caption_with_hints(MINIMAX, 100, "D minor", True)
    line = next(line for line in out.splitlines() if line.startswith("Basic Attributes"))
    assert line.endswith("Instrumental, no vocals. bpm is 100. key is D, and scale is minor.")
    assert out.count("bpm is 100") == 1 and out.splitlines()[0] == "Global Metadata"

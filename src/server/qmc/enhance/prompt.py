"""Building the rewriter's input, and refusing what it gets wrong.

Pure functions over strings: no mlx, no weights. What a rewrite is *allowed to be* is decided here and tested without a
model (`tests/test_enhance.py`), the way Quantum Diffusion Server's `rewrite/prompt.py` is.

A rule that must hold is enforced in Python, not asked of the model. The system prompt asks for it, because a model
that is told does better than one that is not; `check` is what makes it true, and a reply that breaks one is sent back
once with the broken rules named, then refused. A refusal never loses the user's text: the page keeps what was typed.

Four things the rewriter must not do, and why each is a rule rather than a taste:

* **Tempo and key.** The page has fields for them. A description that also states them is two sources for one fact, and
  when they disagree (it did, with a hand-written caption: 104 BPM against the field's 108) the model is told two
  tempos. Only for engines that have the field: HeartMuLa has none, so its description is all it has.
* **Lyrics, sections, timings.** Lyrics and `[Verse]` tags belong to the user; MiniMax's planner builds the structure
  from them and from the description's emotional arc. A description that adds a section list or "the chorus at 0:45"
  is a second plan competing with the model's own.
* **Negation, where the engine cannot read it.** A diffusion model has no negation operator: "no vocals" is read as
  "vocals". It is fine for MiniMax, whose captions say "None. Strictly instrumental".
* **Dropping what the user said.** The description is theirs; the rewriter adds to it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from qmc.enhance.profiles import PROFILES, Profile

#: The page's limit for a description, for every engine (Suno's, too).
LIMIT = 1000
#: Above this a description is already as full as the limit allows, and there is nothing to add: the model is not
#: called. Enforced here rather than asked of the model, which obeyed "leave long prompts alone" 8 times in 18 on a
#: comparable task.
FULL = 850


class Rejected(ValueError):
    """The reply is not a usable description."""


@dataclass(frozen=True)
class Context:
    engine_id: str
    #: The song has no sung words (the toggle, or no lyrics on an engine that sings).
    instrumental: bool
    #: The engine has a field for tempo / key, so the description must not state them.
    tempo_field: bool
    key_field: bool
    language: str = "unknown"

    @property
    def profile(self) -> Profile:
        return PROFILES[self.engine_id]


# ── Input ──────────────────────────────────────────────────────────────────

COMMON = (
    "You write the text description that a music-generation model is conditioned on. The user gives a rough idea; "
    "you return the improved description and nothing else: no preface, no quotation marks, no markdown, no "
    "explanation, no notes.\n"
    "Keep every musical fact the user stated (genre, instruments, mood, era, scene) and never contradict it. Fill "
    "what the idea leaves open with specific choices that suit it: genre and era, which instruments lead and which "
    "support, how the energy and the arrangement unfold, how it is produced. Prefer concrete musical terms to "
    "adjectives, and never say the same thing twice. When the idea names a genre, stay inside that genre's own "
    "conventions (the era, instruments and production it is known for): do not invent another era or blend in "
    "another style.\n"
    "Write in English, whatever the language of the idea.\n"
    "Never write lyrics, a list of song sections, or section tags in square brackets, and never give durations, bar "
    "counts or timestamps: the song's structure is decided elsewhere. Order things with words (first, then, later, in "
    "the end), never with times."
)

NO_TEMPO = "Never mention tempo, BPM or speed in numbers: it is set separately."
NO_KEY = "Never mention a key, a scale, or major or minor: it is set separately."
NO_VOICE = (
    "The piece has no singer: write nothing about vocals, voices, singing, lyrics or choirs. Say what the music has, "
    "never what it lacks: no 'no X' and no 'without X'."
)
VOICE = "The piece is sung: describe the voice (gender, timbre, delivery) where the format has room for it."
NO_NEGATION = "Say what the music has, never what it lacks: no 'no X' and no 'without X'."


def system_prompt(ctx: Context) -> str:
    parts = [COMMON]
    if ctx.tempo_field:
        parts.append(NO_TEMPO)
    if ctx.key_field:
        parts.append(NO_KEY)
    profile = ctx.profile
    if ctx.instrumental:
        parts.append(
            "The piece is strictly instrumental: its vocal field says None and no voice is described."
            if profile.understands_negation else NO_VOICE
        )
    else:
        parts.append(VOICE)
        if not profile.understands_negation:
            parts.append(NO_NEGATION)
    parts.append(profile.format)
    parts.append(f"Stay under {profile.target_chars} characters in total.")
    return "\n".join(parts)


def build_messages(ctx: Context, prompt: str, *, failed: str | None = None, broken: list[str] | None = None):
    """Zero-shot: the system prompt and the idea. A retry adds the failed reply and what was wrong with it."""
    messages = [{"role": "system", "content": system_prompt(ctx)}, {"role": "user", "content": prompt.strip()}]
    if failed is not None:
        messages += [
            {"role": "assistant", "content": failed},
            {
                "role": "user",
                "content": "That reply breaks these rules: " + "; ".join(broken or []) + ". Write the description "
                "again, fixing them, and return only the description.",
            },
        ]
    return messages


# ── Output ─────────────────────────────────────────────────────────────────

_THINK = re.compile(r"<think>.*?</think>", re.S)
_LABEL = re.compile(
    r"^\s*(?:here(?:'s| is)[^:\n]*|enhanced (?:prompt|description)|description|prompt|caption)\s*:\s*", re.I
)


def clean(raw: str) -> str:
    """The reply as the description it is: a reasoning block, a code fence or a label in front are not part of it.

    A complete `<think>` block is removed; an unterminated one raises, because half-cleaned reasoning is worse than no
    rewrite.
    """
    text = _THINK.sub("", raw)
    if "<think>" in text or "</think>" in text:
        raise Rejected("the reply contains an unterminated reasoning block")
    text = re.sub(r"^```\w*\n?|\n?```$", "", text.strip()).strip()
    text = _LABEL.sub("", text, count=1).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    # Markdown's two trailing spaces and its blank lines between fields are characters of a limit that is counted.
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def repair(text: str, profile: Profile) -> str:
    """Put a structured caption back in the shape the model was asked for, where the fix is not a guess.

    The 4B model writes the right content in the wrong layout in three ways, all seen: a field's label alone on its line
    with the content under it, content straight under a heading with the field's label left out, and the heading
    written as a field with its content after a colon. Each has exactly
    one correct reading, so it is repaired here rather than refused and asked again.
    """
    if not profile.fields:
        return text
    fields = "|".join(re.escape(f) for f in profile.fields)
    anything = "|".join(re.escape(label) for label in (*profile.fields, *profile.headings))
    headings = "|".join(re.escape(h) for h in profile.headings)
    first = dict(profile.section_first)
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        following = lines[i + 1].strip() if i + 1 < len(lines) else ""
        content = bool(following) and not re.match(rf"(?:{anything})\b", following)
        alone = re.fullmatch(rf"({fields})\s*:?", line)
        inline = re.fullmatch(rf"({headings})\s*:\s*(\S.*)", line)
        heading = line.rstrip(":").strip() if line.rstrip(":").strip() in profile.headings else None
        if alone and content:
            out.append(f"{alone.group(1)}: {following}")
            i += 2
        elif inline and inline.group(1) in first:
            out += [inline.group(1), f"{first[inline.group(1)]}: {inline.group(2)}"]
            i += 1
        elif heading and content and heading in first:
            out += [heading, f"{first[heading]}: {following}"]
            i += 2
        else:
            out.append(heading or lines[i].rstrip())
            i += 1
    return "\n".join(out)


def trim(text: str, limit: int = LIMIT) -> str:
    """Cut an over-long reply back to its last complete line or sentence under `limit`."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for mark in ("\n", ". ", "! ", "? "):
        at = cut.rfind(mark)
        if at > limit // 2:
            return cut[: at + (0 if mark == "\n" else 1)].rstrip()
    return cut.rsplit(" ", 1)[0].rstrip(" ,;:")


_TEMPO = re.compile(
    r"\b\d{2,3}(?:\s?[-–]\s?\d{2,3})?\s*(?:bpm|beats per minute)\b|\bbpm\b|\btempo (?:of|is|at)\s*\d", re.I
)
_KEY = re.compile(
    r"\b(?-i:[A-G])(?:#|b|♯|♭|[ -]?sharp|[ -]?flat)?[ -]+(?:major|minor)\b|\bkey (?:of|is)\b|\bin the key\b"
    r"|\b(?:major|minor)[ -]key\b|\bscale is\b",
    re.I,
)
_VOICE = re.compile(
    r"\b(?:vocals?|vocalists?|singers?|singing|sung|sings|lyrics?|choirs?|choral|rapper|rapping|a cappella|"
    r"voices?|spoken|spoken-word)\b",
    re.I,
)
_TIMING = re.compile(r"\b\d+(?:\.\d+)?\s*(?:seconds?|secs?|minutes?|mins?|bars?|measures?)\b|\b\d{1,2}:\d{2}\b", re.I)
_TAG = re.compile(r"\[[^\]\n]{1,40}\]")
_PLACEHOLDER = re.compile(r"<[^>\n]{1,80}>")
_MARKUP = re.compile(r"\*\*|`|^\s*#{1,6}\s|^\s*(?:[-*•]|\d+[.)])\s", re.M)
_CHATTY = re.compile(
    r"^\s*(?:sure|certainly|of course|okay|ok|here(?:'s| is| are)|i(?:'m| am| can|'ll| will)|as an? |sorry"
    r"|unfortunately)\b"
    r"|\blet me know\b|\bI hope\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:no|without|never|none|lacking|absence of)\b", re.I)
_WORD = re.compile(r"[a-z]{4,}")
#: Words that carry no musical fact, so that dropping them is not dropping the user's request.
_STOP = frozenset(
    "that this with from have been were will would could should about into over under some very more most "
    "like make made song music track piece sound sounds want need please give using used feel feeling "
    "style type kind sort something anything also just than then them they their there what when where which "
    "while your yours".split()
)
#: Function words of the languages people write ideas in besides English: a description in one of them is translated,
#: not dropped from, so comparing words says nothing. The check is skipped: that only makes it weaker, never wrong.
_FOREIGN = frozenset(
    "pour avec une des les sur dans sans musique para con una los las und mit der die das ein eine per che uma "
    "dei delle con della nel voor het een van met".split()
)
_SINGER = re.compile(r"\b(?:female|male|woman|women|man|men|girl|boy|voice|voices|vocal|vocals|singer|sung|choir)\b")
#: Below this share of the idea's words left in the description, it was rewritten into something else.
KEEP = 0.6


def _stem(word: str) -> str:
    return word[:5]


def dropped(source: str, text: str, *, sings: bool = True) -> list[str]:
    """The idea's content words that the description lost, when it lost too many to be the same idea.

    With `sings` false the words about a singer are not expected back: an engine that cannot sing was asked for a
    female voice, and leaving it out is the right answer.
    """
    lowered = source.lower()
    if not source.isascii() or _FOREIGN & set(re.findall(r"[a-zà-ÿ]+", lowered)):
        return []  # a translation keeps the idea but not the words; there is nothing to compare
    if not sings:
        lowered = _SINGER.sub(" ", lowered)
    words = sorted({w for w in _WORD.findall(lowered) if w not in _STOP})
    if len(words) < 3:
        return []
    have = {_stem(w) for w in _WORD.findall(text.lower())}
    lost = [w for w in words if _stem(w) not in have]
    return lost if len(words) - len(lost) < KEEP * len(words) else []


def check(text: str, source: str, ctx: Context) -> list[str]:
    """Everything wrong with `text` as the description of `source`, or an empty list."""
    profile = ctx.profile
    broken: list[str] = []
    if not text.strip():
        return ["it is empty"]
    if len(text) > LIMIT:
        broken.append(f"it is {len(text)} characters, over the {LIMIT} limit")
    if _CHATTY.search(text):
        broken.append("it talks to the user instead of being the description")
    if _MARKUP.search(text):
        broken.append("it uses markdown (bold, bullets, numbering, headers or backticks)")
    if _PLACEHOLDER.search(text):
        broken.append("it still contains a <placeholder> from the format")
    if _TAG.search(text):
        broken.append("it contains a [section tag]; sections are not part of the description")
    if found := _TIMING.search(text):
        broken.append(
            f"it gives a duration, a bar count or a timestamp ({found.group(0)!r}): say first, then, later, finally"
        )
    if ctx.tempo_field and (found := _TEMPO.search(text)):
        broken.append(f"it states the tempo or BPM ({found.group(0)!r}), which is set separately")
    if ctx.key_field and (found := _KEY.search(text)):
        broken.append(f"it states a key or scale ({found.group(0)!r}), which is set separately")
    if ctx.instrumental and not profile.understands_negation and (found := _VOICE.search(text)):
        broken.append(f"it mentions vocals ({found.group(0)!r}), but the piece is instrumental")
    if not profile.understands_negation and (found := _NEGATION.search(text)):
        broken.append(f"it says what the music lacks ({found.group(0)!r}); say what it has")
    missing = [h for h in profile.headings if not re.search(rf"^\s*{re.escape(h)}\s*:?\s*$", text, re.M)]
    if missing:
        broken.append("it lacks the heading " + ", ".join(repr(h) for h in missing))
    if profile.tags:
        tags = [t.strip() for t in text.split(",")]
        if "\n" in text or "." in text or not 3 <= len(tags) <= 16 or any(not t or len(t.split()) > 4 for t in tags):
            broken.append("it is not a plain comma-separated list of short tags")
    for label in profile.fields:
        if not re.search(rf"^\s*{re.escape(label)}\s*:\s*\S", text, re.M):
            broken.append(f"the field {label!r} is missing or empty")
    if ctx.instrumental and profile.understands_negation and profile.fields and not re.search(
        r"^\s*Vocal Gender & Timbre\s*:\s*None\b", text, re.M
    ):
        broken.append("the piece is instrumental, so 'Vocal Gender & Timbre' must say None")
    if lost := dropped(source, text, sings=not ctx.instrumental or profile.understands_negation):
        broken.append("it dropped what the user asked for (" + ", ".join(lost[:6]) + ")")
    return broken

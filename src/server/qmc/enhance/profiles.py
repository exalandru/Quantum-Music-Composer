"""What each engine wants its description to look like.

Plain data, so that it is one place to read and one place to be wrong. Each profile is what the engine's own
documentation recommends, cut to fit the page's 1000-character limit; `tests/test_enhance.py` holds every engine to
having one.

The rules shared by all of them (no tempo or key, no lyrics, no sections, no timings) live in `prompt.py`, because they
come from the page and the engine contract rather than from the model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    #: How to write, in the words the rewriter is given.
    format: str
    #: Lines a valid description must contain, for engines whose format has fixed headings.
    headings: tuple[str, ...] = ()
    #: The labelled fields of such a format, each of which must be present and filled in. A reply cut short by the
    #: model's own length has its headings but not its content.
    fields: tuple[str, ...] = ()
    #: For each heading, the field that opens its section. The small model sometimes writes the content straight under
    #: the heading ("Vocal Details" then "None"); the field that content belongs to is known.
    section_first: tuple[tuple[str, str], ...] = ()
    #: Whether "no vocals" is a thing the engine understands. A diffusion model reads "no X" as "X"; a language model
    #: that was trained on captions saying "None. Instrumental." does not.
    understands_negation: bool = False
    #: A comma-separated list of tags, not prose.
    tags: bool = False
    #: Characters asked of the rewriter. The page's limit is 1000; the engine adds tempo and key after this.
    target_chars: int = 850


PROFILES: dict[str, Profile] = {
    "minimax-music-3": Profile(
        format=(
            "The model is MiniMax Music 3, trained on structured captions. Write one in exactly this shape, every "
            "heading on its own line, each field ONE dense sentence of at most 18 words, written on the same line "
            "after its label and a colon, and nothing before or after it:\n"
            "Global Metadata\n"
            "Basic Attributes: <genre and sub-genre, the sound in one phrase>.\n"
            "Global Emotional Progression: <how mood and energy move from the opening to the end>.\n"
            "Sonics & Production Profile: <mix, space, texture, dynamics>.\n"
            "Vocal Details\n"
            "Vocal Gender & Timbre: <the singer, or the word None for an instrumental piece>.\n"
            "Arrangement\n"
            "Instrument Lifecycle: <the lead, then the supporting instruments, and where each one enters>.\n"
            "Groove & Foundation Progression: <drums, bass and rhythm: how they start, build, drop and return>.\n"
            "Replace every <...> with real content, and never print the angle brackets. A caption this short must be "
            "dense: name instruments and techniques, not feelings alone."
        ),
        headings=("Global Metadata", "Vocal Details", "Arrangement"),
        fields=(
            "Basic Attributes", "Global Emotional Progression", "Sonics & Production Profile",
            "Vocal Gender & Timbre", "Instrument Lifecycle", "Groove & Foundation Progression",
        ),
        section_first=(
            ("Global Metadata", "Basic Attributes"), ("Vocal Details", "Vocal Gender & Timbre"),
            ("Arrangement", "Instrument Lifecycle"),
        ),
        understands_negation=True,
        target_chars=750,
    ),
    "acestep-1.5": Profile(
        format=(
            "The model is ACE-Step, conditioned on a caption. Write one dense paragraph, no headings: genre and "
            "sub-genre, mood, the lead and supporting instruments, the production and texture, the era. Commas and "
            "short phrases, like a producer's brief, about 50 to 90 words."
        ),
    ),
    "stable-audio-3": Profile(
        format=(
            "The model is Stable Audio 3, trained on the metadata of stock-music libraries. Write it the way such a "
            "library describes a track: genre, mood, the instruments and what each does, the space and production, "
            "the energy and how it develops. Two or three rich sentences, about 50 to 80 words."
        ),
    ),
    "heartmula-3b": Profile(
        format=(
            "The model is HeartMuLa, conditioned on tags. Write only a list of 6 to 12 short lowercase tags "
            "separated by commas, each one to three words: genre, mood, instruments, timbre, scene. No sentences, "
            "no full stops, no line breaks."
        ),
        tags=True,
    ),
}

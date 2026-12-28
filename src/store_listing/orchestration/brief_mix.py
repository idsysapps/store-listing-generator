"""The seasonal/evergreen mix of a batch of design briefs.

The brief pool is fed by a calendar of holidays, so a batch can end up being
all seasonal without anybody noticing. The mix is a property of the briefs and
the seeds they were built from, so it is computed here with pure functions:
no database, no LLM, easy to test.

The theme of a seed is guessed from its query. Once `active_seeds.theme`
exists (see issue #198) the database answer is used instead; the guess is the
fallback for seeds that were never tagged.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from store_listing.orchestration.context_seeds import SEASONAL_EVENT_THEME, SEASONAL_SEED_RULES

__all__ = [
    "BriefMix",
    "MixableBrief",
    "StyleableBrief",
    "classify_brief_mix",
    "classify_themes",
    "enforce_brief_mix",
    "enforce_devotion_cap",
    "enforce_style_mix",
    "event_theme_for_query",
    "is_devotion_seed",
    "is_devotion_text",
    "known_event_names",
    "seed_themes_for_queries",
    "theme_of_queries",
]

# How many briefs of one batch may be tied to the same event.
DEFAULT_MAX_BRIEFS_PER_THEME: Final[int] = 2
# How many briefs of one batch have to be evergreen.
DEFAULT_MIN_EVERGREEN_BRIEFS: Final[int] = 4
# Whether a batch that misses the evergreen minimum is asked for once more.
DEFAULT_BRIEF_MIX_REGENERATE_ONCE: Final[bool] = True
# How many briefs of one batch may be drawn in the same look. Eight looks in
# a batch of twenty, so at least six of them show up (issue #227).
DEFAULT_MAX_BRIEFS_PER_PRESET: Final[int] = 3
# How many briefs of one batch may be written in the same voice.
DEFAULT_MAX_BRIEFS_PER_VOICE: Final[int] = 8


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


MAX_BRIEFS_PER_THEME: Final[int] = _env_int(
    "LLM_MAX_BRIEFS_PER_THEME", DEFAULT_MAX_BRIEFS_PER_THEME, minimum=1
)
MIN_EVERGREEN_BRIEFS: Final[int] = _env_int(
    "LLM_MIN_EVERGREEN_BRIEFS", DEFAULT_MIN_EVERGREEN_BRIEFS, minimum=0
)
BRIEF_MIX_REGENERATE_ONCE: Final[bool] = _env_bool(
    "LLM_BRIEF_MIX_REGENERATE_ONCE", DEFAULT_BRIEF_MIX_REGENERATE_ONCE
)
MAX_BRIEFS_PER_PRESET: Final[int] = _env_int(
    "LLM_MAX_BRIEFS_PER_PRESET", DEFAULT_MAX_BRIEFS_PER_PRESET, minimum=1
)
MAX_BRIEFS_PER_VOICE: Final[int] = _env_int(
    "LLM_MAX_BRIEFS_PER_VOICE", DEFAULT_MAX_BRIEFS_PER_VOICE, minimum=1
)
# How many briefs of one batch may name a saint, a sacrament, or a prayer.
DEFAULT_MAX_DEVOTIONAL_BRIEFS: Final[int] = 1
# Whether a batch that names the faith too often is asked for once more.
DEFAULT_DEVOTION_CAP_REGENERATE_ONCE: Final[bool] = True

MAX_DEVOTIONAL_BRIEFS: Final[int] = _env_int(
    "LLM_MAX_DEVOTIONAL_BRIEFS", DEFAULT_MAX_DEVOTIONAL_BRIEFS, minimum=0
)
DEVOTION_CAP_REGENERATE_ONCE: Final[bool] = _env_bool(
    "LLM_DEVOTION_CAP_REGENERATE_ONCE", DEFAULT_DEVOTION_CAP_REGENERATE_ONCE
)


class MixableBrief(Protocol):
    """What the mix needs to know about a brief."""

    @property
    def concept(self) -> str: ...

    @property
    def confidence(self) -> int: ...
    @property
    def source_seed_ids(self) -> list[int]: ...


class StyleableBrief(Protocol):
    """What the style mix needs to know about a brief."""

    @property
    def concept(self) -> str: ...

    @property
    def confidence(self) -> int: ...

    @property
    def voice(self) -> str: ...

    @property
    def style_preset(self) -> str | None: ...


@dataclass(frozen=True)
class BriefMix:
    """How many briefs of a batch are seasonal and how many are evergreen."""

    total: int
    seasonal: int
    evergreen: int
    by_theme: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"total={self.total} seasonal={self.seasonal} evergreen={self.evergreen} "
            f"themes={self.by_theme}"
        )


# Words that only make sense inside a calendar event. A bare "gift" or "mom"
# is deliberately absent: those words show up in evergreen seeds too.
_EVENT_TOKENS: Final[dict[str, tuple[str, ...]]] = {
    "halloween": ("halloween", "spooky", "pumpkin", "witch", "skeleton", "trick or treat"),
    "christmas": (
        "christmas",
        "xmas",
        "santa",
        "reindeer",
        "elf",
        "stocking",
        "ugly sweater",
        "nativity",
    ),
    "valentines_day": ("valentine", "galentine", "couples matching"),
    "mothers_day": ("mother's day", "mothers day", "mama bear", "plant mom", "best mom"),
    "fathers_day": ("father's day", "fathers day", "dad humor", "dad bod", "best dad", "grill dad"),
    "back_to_school": ("teacher", "back to school", "first day of school", "school bus"),
    "super_bowl": ("super bowl", "game day", "football", "tailgate"),
    "ash_wednesday": ("ash wednesday", "lent", "memento mori"),
    "easter": ("easter", "he is risen", "resurrection"),
    "thanksgiving": ("thanksgiving",),
    "independence_day": ("fourth of july", "independence day", "fireworks"),
    "graduation": ("graduation", "graduate"),
    "all_saints": ("all saints", "patron saint"),
    "guadalupe": ("guadalupe",),
    "new_years_eve": ("new years eve", "new year", "happy new year"),
}

# The starter seeds are evergreen by definition, so they never carry a theme
# even when a calendar rule contains a seed that starts the same way.
_EVERGEN_QUERIES: Final[frozenset[str]] = frozenset(
    {
        "funny t-shirt",
        "hoodie",
        "gift",
        "socks",
        "leggings",
        "custom mugs",
        "room decor",
        "wall art",
        "mom humor",
        "dad jokes",
        "gym fitness",
        "running",
        "quirky gifts",
        "novelty socks",
        "personalized gifts",
    }
)


def known_event_names() -> set[str]:
    """Every event the calendar knows about."""
    return set(SEASONAL_SEED_RULES) | {SEASONAL_EVENT_THEME}


def _rule_seed_match(query: str) -> str | None:
    """The event whose seed list the query belongs to."""
    for name, rule in SEASONAL_SEED_RULES.items():
        for seed in rule.seeds:
            normalized_seed = seed.lower()
            if query == normalized_seed:
                return name
            if query.startswith(normalized_seed + " ") or normalized_seed.startswith(query + " "):
                return name
    return None


def _token_match(query: str) -> str | None:
    """The event a distinctive word of the query points at."""
    for name, tokens in _EVENT_TOKENS.items():
        for token in tokens:
            if token in query:
                return name
    return None


def event_theme_for_query(query: str) -> str | None:
    """The calendar event a seed query belongs to, or None when it is evergreen."""
    normalized = query.strip().lower()
    if not normalized or normalized in _EVERGEN_QUERIES:
        return None
    return _rule_seed_match(normalized) or _token_match(normalized)


def seed_themes_for_queries(
    seeds: Iterable[tuple[int, str]],
) -> dict[int, str | None]:
    """Map seed ids to the event they belong to."""
    return {seed_id: event_theme_for_query(query) for seed_id, query in seeds}


def _brief_theme(
    brief: MixableBrief,
    seed_themes: Mapping[int, str | None],
    seasonal_themes: Collection[str],
) -> str | None:
    for seed_id in brief.source_seed_ids:
        theme = seed_themes.get(seed_id)
        if theme is not None and theme in seasonal_themes:
            return theme
    return None


def classify_brief_mix(
    briefs: Iterable[MixableBrief],
    seed_themes: Mapping[int, str | None],
    seasonal_themes: Collection[str] | None = None,
) -> BriefMix:
    """Count the seasonal and evergreen briefs of a batch.

    A brief is seasonal when at least one of the seeds it was built from
    belongs to a calendar event.
    """
    themes = set(seasonal_themes) if seasonal_themes is not None else known_event_names()

    return classify_themes(
        (_brief_theme(brief, seed_themes, themes) for brief in briefs),
        seasonal_themes=themes,
    )


def classify_themes(
    themes: Iterable[str | None],
    seasonal_themes: Collection[str] | None = None,
) -> BriefMix:
    """Count the briefs of a batch by the theme they belong to.

    A brief whose theme is None is evergreen. A theme that is not a calendar
    event (an evergreen category) is evergreen as well.
    """
    seasonal_names = set(seasonal_themes) if seasonal_themes is not None else known_event_names()

    total = 0
    seasonal = 0
    by_theme: dict[str, int] = {}

    for theme in themes:
        total += 1
        if theme is None or theme not in seasonal_names:
            continue
        seasonal += 1
        by_theme[theme] = by_theme.get(theme, 0) + 1

    return BriefMix(
        total=total,
        seasonal=seasonal,
        evergreen=total - seasonal,
        by_theme=by_theme,
    )


def theme_of_queries(queries: Iterable[str]) -> str | None:
    """The event a brief's seed queries point at, or None when it is evergreen."""
    for query in queries:
        theme = event_theme_for_query(query)
        if theme is not None:
            return theme
    return None


def enforce_brief_mix[T: MixableBrief](
    briefs: Sequence[T],
    seed_themes: Mapping[int, str | None],
    seasonal_themes: Collection[str] | None = None,
    max_per_theme: int = MAX_BRIEFS_PER_THEME,
) -> tuple[list[T], list[T]]:
    """Split a batch into the briefs to keep and the briefs to drop.

    A brief tied to an event is kept until that event has its share of the
    batch; the briefs past the share are dropped, the best first. Evergreen
    briefs are never dropped for being evergreen (issue #200).
    """
    themes = set(seasonal_themes) if seasonal_themes is not None else known_event_names()

    ordered = sorted(briefs, key=lambda brief: (-_confidence(brief), _concept(brief)))

    kept: list[T] = []
    dropped: list[T] = []
    per_theme: dict[str, int] = {}

    for brief in ordered:
        theme = _brief_theme(brief, seed_themes, themes)
        if theme is None:
            kept.append(brief)
            continue
        if per_theme.get(theme, 0) >= max_per_theme:
            dropped.append(brief)
            continue
        per_theme[theme] = per_theme.get(theme, 0) + 1
        kept.append(brief)

    return kept, dropped


def _confidence(brief: object) -> int:
    value = getattr(brief, "confidence", 0)
    return value if isinstance(value, int) else 0


def _concept(brief: object) -> str:
    value = getattr(brief, "concept", "")
    return value if isinstance(value, str) else ""


def enforce_style_mix[T: StyleableBrief](
    briefs: Sequence[T],
    max_per_preset: int = MAX_BRIEFS_PER_PRESET,
    max_per_voice: int = MAX_BRIEFS_PER_VOICE,
) -> tuple[list[T], list[T]]:
    """Split a batch into the briefs to keep and the briefs to drop.

    The shop sells eight looks and three voices. A batch that came back with
    the same look three times over and the others not at all looks like one
    design repeated, so a look and a voice have a share of the batch and the
    briefs past the share are dropped, the best first (issue #227).
    """
    ordered = sorted(briefs, key=lambda brief: (-_confidence(brief), _concept(brief)))

    kept: list[T] = []
    dropped: list[T] = []
    per_preset: dict[str, int] = {}
    per_voice: dict[str, int] = {}

    for brief in ordered:
        preset = brief.style_preset
        if preset and per_preset.get(preset, 0) >= max_per_preset:
            dropped.append(brief)
            continue
        voice = brief.voice
        if voice and per_voice.get(voice, 0) >= max_per_voice:
            dropped.append(brief)
            continue
        if preset:
            per_preset[preset] = per_preset.get(preset, 0) + 1
        if voice:
            per_voice[voice] = per_voice.get(voice, 0) + 1
        kept.append(brief)

    return kept, dropped


def evergreen_count(
    briefs: Iterable[MixableBrief],
    seed_themes: Mapping[int, str | None],
    seasonal_themes: Collection[str] | None = None,
) -> int:
    """How many briefs of a batch are not tied to an event."""
    themes = set(seasonal_themes) if seasonal_themes is not None else known_event_names()
    return sum(1 for brief in briefs if _brief_theme(brief, seed_themes, themes) is None)


# A devotion is a saint, a sacrament, or a prayer. A Christmas family shirt,
# Santa, and an Easter lily are a season, not a devotion. Longer phrases come
# first so "all saints" is the phrase it names.
_DEVOTION_THEMES: Final[frozenset[str]] = frozenset(
    {"faith", "guadalupe", "all_saints", "ash_wednesday"}
)
_DEVOTION_PHRASES: Final[tuple[str, ...]] = (
    "communion of saints",
    "midnight mass",
    "sacred heart",
    "bread of life",
    "memento mori",
    "ash wednesday",
    "first communion",
    "he is risen",
    "patron saint",
    "our lady",
    "all saints",
    "resurrection",
    "confirmation",
    "guadalupe",
    "nativity",
    "catholic",
    "christian",
    "sacrament",
    "scripture",
    "baptism",
    "communion",
    "rosary",
    "prayer",
    "parish",
    "advent",
    "church",
    "bible",
    "saints",
    "saint",
    "faith",
    "holy",
    "lent",
    "mass",
    "lord",
)
_DEVOTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(?<!\w)(?:{'|'.join(re.escape(phrase) for phrase in _DEVOTION_PHRASES)})(?!\w)",
    re.IGNORECASE,
)
_DEVOTION_FIELDS: Final[tuple[str, ...]] = (
    "concept",
    "headline_text",
    "tagline_text",
    "kicker_text",
    "scene_description",
    "subtitle_text",
    "footer_text",
    "visual_style",
)


def is_devotion_text(text: str | None) -> bool:
    """Whether the words name a saint, a sacrament, or a prayer."""
    if not text or not text.strip():
        return False
    return _DEVOTION_PATTERN.search(text) is not None


def is_devotion_seed(query: str, theme: str | None = None) -> bool:
    """Whether a seed is a devotion, by its theme or by the words of the query."""
    if theme in _DEVOTION_THEMES:
        return True
    return is_devotion_text(query)


def _brief_is_devotion(brief: object) -> bool:
    for name in _DEVOTION_FIELDS:
        value = getattr(brief, name, None)
        if isinstance(value, str) and is_devotion_text(value):
            return True
    return False


def enforce_devotion_cap[T](
    briefs: Sequence[T],
    max_devotional: int = MAX_DEVOTIONAL_BRIEFS,
    seed_themes: Mapping[int, str | None] | None = None,
) -> tuple[list[T], list[T]]:
    """Keep at most a few devotions and drop the rest, the best first.

    An ordinary brief is never dropped for leaving the faith unnamed. The
    event tag does not decide this: a family seed that came back as a prayer
    is still a devotion. A devotion rewritten from a non-devotion seed (food,
    hobby, pet, trade) is dropped even under the cap (issue #396).
    """
    ordered = sorted(briefs, key=lambda brief: (-_confidence(brief), _concept(brief)))
    themes = seed_themes or {}

    kept: list[T] = []
    dropped: list[T] = []
    devotion = 0

    for brief in ordered:
        if _brief_is_devotion(brief):
            seed_ids = getattr(brief, "source_seed_ids", None) or ()
            known_ids = [seed_id for seed_id in seed_ids if seed_id in themes]
            # Only drop when every linked seed has an explicit non-devotion
            # theme (food, hobby, …). A missing theme is unknown and still
            # uses the ordinary devotion cap (issue #396).
            if known_ids and all(
                (theme := themes.get(seed_id)) is not None and theme not in _DEVOTION_THEMES
                for seed_id in known_ids
            ):
                dropped.append(brief)
                continue
            if devotion >= max_devotional:
                dropped.append(brief)
                continue
            devotion += 1
        kept.append(brief)

    return kept, dropped

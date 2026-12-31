"""Live popular phrases that guide designs without replacing the harvest trigger.

A guiding trend is a short merch-relevant phrase that is showing up on the
social platforms and search sources we crawl. Rank follows current heat: a
fresh hit raises or holds it, a missed harvest decays it, and briefs only see
the phrases that are still near the top (issue #411).
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Protocol

from store_listing.orchestration.brand_guard import licensed_brand
from store_listing.orchestration.content_scope import excluded_theme
from store_listing.orchestration.holiday_match import out_of_season_patterns
from store_listing.orchestration.source_heat import guiding_hit_score

TOP_GUIDING_TRENDS: Final[int] = 8
DECAY_PER_DAY: Final[float] = 0.8
RETIRE_FLOOR: Final[int] = 500
QUIET_DAYS: Final[int] = 14
MAX_ALIASES: Final[int] = 10
# A recognized meme is evidence wherever it sits in a result list.
KNOWN_PHRASE_FLOOR: Final[int] = 3000
# Bump when scoring or matching changes, so the stored table is rebuilt once.
SCORING_VERSION: Final[str] = "2"

_SIX_SEVEN: Final[str] = "six seven"
_HASHTAG_RE: Final[re.Pattern[str]] = re.compile(r"^#+")
_SIX_SEVEN_RE: Final[re.Pattern[str]] = re.compile(r"\bsix[\s-]?seven\b")
# "6 7" inside a run of numbers, a size, or an age range is not the meme.
_NUMERIC_SIX_SEVEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w./])(?<!\d[ ,/-])(?<!\d, )(?<!size )(?<!sizes )(?<!ages )(?<!age )"
    r"6[ -]7(?![\w/])(?![.,]\d)(?![ ,/-]+\d{1,2}\b)(?! ?(?:years?|yrs?|t\b))"
)
_BARE_67_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w./-])67[ -](?:(?:meme|viral|trend|trending)s?\b"
    r"|(?:t-?shirt|shirt|tee|hoodie|sweatshirt)s?\b)"
)
_MEME_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:meme|viral|trend|trending)s?\b",
)
_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_NOISE_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(how to|what|when|where|why|who|tutorial|diy|recipe|review|unboxing)\b",
)
_NOISE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:near me|for sale|nursery rhymes?|lyrics|full episode|svg|png)\b| - "
)
_PHRASE_RE: Final[re.Pattern[str]] = re.compile(
    r"[a-z0-9]+(?:[-&]?[a-z0-9]+)*(?: (?:&|[a-z0-9-]+))*"
)
_FILLER_WORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "and",
        "design",
        "for",
        "gift",
        "hoodie",
        "idea",
        "kid",
        "men",
        "of",
        "shirt",
        "sweatshirt",
        "tee",
        "the",
        "toddler",
        "tshirt",
        "with",
        "women",
    }
)


@dataclass(frozen=True)
class GuidingTrend:
    query: str
    rank_score: int
    last_seen_at: datetime
    retired: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class HarvestSignal:
    query: str
    source_seed: str
    source: str
    query_type: str
    score: int
    delta: int
    seen_at: datetime
    rejected: bool = False


@dataclass(frozen=True)
class GuidingHit:
    query: str
    hit_score: int
    first_seen_at: datetime
    seen_at: datetime
    aliases: tuple[str, ...] = ()


class GuidingTrendStore(Protocol):
    def list_historic_harvest_signals(self, since: datetime) -> list[HarvestSignal]: ...

    def replace_guiding_trends(self, hits: list[GuidingHit], version: str) -> None: ...

    def guiding_trends_version(self) -> str | None: ...

    def count_guiding_trends(self) -> int: ...


def _clean(text: str) -> str:
    cleaned = _HASHTAG_RE.sub("", html.unescape(text).strip().lower())
    cleaned = cleaned.replace("'", "").replace("’", "")
    return _SPACE_RE.sub(" ", cleaned).strip()


def _blocked(text: str) -> bool:
    return licensed_brand(text) is not None or excluded_theme(text) is not None


def _noisy_phrase(text: str) -> bool:
    if not _PHRASE_RE.fullmatch(text):
        return True
    return bool(_NOISE_PREFIX_RE.search(text) or _NOISE_RE.search(text))


def _is_six_seven(cleaned: str, context: str) -> bool:
    if _SIX_SEVEN_RE.search(cleaned) or _NUMERIC_SIX_SEVEN_RE.search(cleaned):
        return True
    if _BARE_67_RE.search(cleaned):
        return True
    if cleaned == "67":
        around = _clean(context)
        return bool(_SIX_SEVEN_RE.search(around) or _MEME_CONTEXT_RE.search(around))
    return False


def canonical_guiding_phrase(
    query: str,
    *,
    source: str = "",
    context: str = "",
) -> str | None:
    """The live phrase a harvested query should count as, or None to skip it."""
    cleaned = _clean(query)
    if not cleaned or _blocked(cleaned) or _blocked(context):
        return None

    if _is_six_seven(cleaned, context):
        return _SIX_SEVEN

    head = cleaned.split(":", 1)[0].strip()
    words = head.split()
    if 2 <= len(words) <= 5 and len(head) <= 40 and not _noisy_phrase(head):
        return head
    return None


def is_known_phrase(phrase: str) -> bool:
    """Whether the phrase is a recognized meme pulled out of longer text."""
    return phrase == _SIX_SEVEN


def signal_heat(phrase: str, source: str, query_type: str, score: int, delta: int) -> int:
    """The rank one sighting gives a phrase, or 0 when it is too weak to keep."""
    hit = guiding_hit_score(source, query_type, score, delta)
    if hit > 0 and is_known_phrase(phrase):
        hit = max(hit, KNOWN_PHRASE_FLOOR)
    return hit if hit >= RETIRE_FLOOR else 0


def decay_guiding_trend(
    rank_score: int,
    last_seen: datetime | None,
    now: datetime,
) -> int:
    """The rank after the days since the phrase was last seen."""
    if last_seen is None or rank_score <= 0:
        return max(0, rank_score)
    elapsed = max(0.0, (now - last_seen).total_seconds() / 86400)
    return max(0, int(rank_score * (DECAY_PER_DAY**elapsed)))


def rank_after_hit(
    previous: int,
    hit: int,
    last_seen: datetime | None,
    now: datetime,
) -> int:
    """Hold or raise the rank when the phrase is seen again."""
    held = decay_guiding_trend(previous, last_seen, now) if previous else 0
    return min(10000, max(held, hit))


def should_retire(
    rank_score: int,
    last_seen: datetime | None,
    now: datetime,
) -> bool:
    """Whether a phrase has cooled enough to leave the guiding list."""
    if last_seen is not None and now - last_seen >= timedelta(days=QUIET_DAYS):
        return True
    return decay_guiding_trend(rank_score, last_seen, now) < RETIRE_FLOOR


def _core_words(phrase: str) -> frozenset[str]:
    words = [word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", phrase.lower())]
    core = frozenset(word for word in words if word not in _FILLER_WORDS and len(word) > 1)
    return core or frozenset(words)


def _is_variant(words: frozenset[str], other: frozenset[str]) -> bool:
    return words <= other or other <= words


def _live_guiding_trends(
    trends: Sequence[GuidingTrend],
    *,
    now: datetime,
) -> list[GuidingTrend]:
    """Live phrases after decay, retirement, and the holiday window."""
    out_of_season = out_of_season_patterns(now.date())
    live: list[GuidingTrend] = []
    for trend in trends:
        if trend.retired or should_retire(trend.rank_score, trend.last_seen_at, now):
            continue
        if any(words.search(trend.query) for words in out_of_season):
            continue
        live.append(
            GuidingTrend(
                query=trend.query,
                rank_score=decay_guiding_trend(trend.rank_score, trend.last_seen_at, now),
                last_seen_at=trend.last_seen_at,
                aliases=trend.aliases,
            )
        )
    live.sort(key=lambda trend: (-trend.rank_score, trend.query))
    return live


def top_guiding_trends(
    trends: Sequence[GuidingTrend],
    *,
    now: datetime | None = None,
    limit: int = TOP_GUIDING_TRENDS,
) -> list[GuidingTrend]:
    """The hottest live phrases after decay, highest rank first.

    A rewording of a phrase already chosen is skipped, so one topic cannot
    fill the list.
    """
    moment = now or datetime.now(tz=UTC)
    live = _live_guiding_trends(trends, now=moment)

    chosen: list[GuidingTrend] = []
    taken: list[frozenset[str]] = []
    for trend in live:
        if len(chosen) >= limit:
            break
        words = _core_words(trend.query)
        if any(_is_variant(words, other) for other in taken):
            continue
        chosen.append(trend)
        taken.append(words)
    return chosen


def _trigger_words(text: str) -> frozenset[str]:
    return _core_words(text.replace("_", " ").replace("-", " "))


def _phrase_words(trend: GuidingTrend) -> frozenset[str]:
    words = set(_trigger_words(trend.query))
    for alias in trend.aliases:
        words.update(_trigger_words(alias))
    return frozenset(words)


def _words_overlap(trigger: frozenset[str], phrase: frozenset[str]) -> bool:
    shared = trigger & phrase
    if not shared:
        return False
    if any(word.isdigit() and len(word) == 4 for word in shared):
        return True
    if len(shared) >= 2:
        return True
    return any(len(word) >= 4 for word in shared)


def _phrase_payload(trend: GuidingTrend) -> dict[str, Any]:
    payload: dict[str, Any] = {"query": trend.query, "rank_score": trend.rank_score}
    if trend.aliases:
        payload["aliases"] = list(trend.aliases)
    return payload


def related_guiding_phrases(
    trends: Sequence[GuidingTrend],
    triggers: Sequence[str],
    *,
    now: datetime | None = None,
    seasonal: bool = False,
    top_limit: int = TOP_GUIDING_TRENDS,
) -> list[dict[str, Any]]:
    """Top live phrases, plus phrases related to the brief triggers.

    A related phrase shares distinctive words with a seed, event, or custom
    request, in the phrase itself or in one of its harvested aliases. A
    still-live known meme is also kept for a seasonal or custom brief, even
    when the year-change pun shares no tokens with the meme name.
    """
    moment = now or datetime.now(tz=UTC)
    live = _live_guiding_trends(trends, now=moment)
    chosen = top_guiding_trends(live, now=moment, limit=top_limit)
    seen = {trend.query for trend in chosen}
    trigger_words = [_trigger_words(trigger) for trigger in triggers if trigger.strip()]

    extras: list[GuidingTrend] = []
    for trend in live:
        if trend.query in seen:
            continue
        related = any(_words_overlap(words, _phrase_words(trend)) for words in trigger_words)
        known_for_season = seasonal and is_known_phrase(trend.query)
        if related or known_for_season:
            extras.append(trend)
            seen.add(trend.query)

    return [_phrase_payload(trend) for trend in (*chosen, *extras)]


def trends_from_payloads(
    payloads: Sequence[dict[str, Any]],
    *,
    now: datetime | None = None,
) -> list[GuidingTrend]:
    """Rebuild live trend rows from the payloads briefs already load."""
    moment = now or datetime.now(tz=UTC)
    trends: list[GuidingTrend] = []
    for payload in payloads:
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            continue
        aliases = payload.get("aliases") or ()
        rank = payload.get("rank_score", 0)
        trends.append(
            GuidingTrend(
                query=query,
                rank_score=rank if isinstance(rank, int) else 0,
                last_seen_at=moment,
                aliases=tuple(str(alias) for alias in aliases if alias),
            )
        )
    return trends


def live_guiding_phrase_payloads(
    trends: Sequence[GuidingTrend],
    *,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Every live guiding phrase after decay, with harvested aliases."""
    moment = now or datetime.now(tz=UTC)
    return [_phrase_payload(trend) for trend in _live_guiding_trends(trends, now=moment)]


RELATED_SEED_LIMIT: Final[int] = 6


def related_seed_queries(
    seeds: Sequence[tuple[str, str | None]],
    request: str,
    *,
    limit: int = RELATED_SEED_LIMIT,
) -> list[str]:
    """Active seed queries that share distinctive words with a custom request."""
    request_words = _trigger_words(request)
    if not request_words:
        return []
    matched: list[str] = []
    seen: set[str] = set()
    for query, theme in seeds:
        cleaned = query.strip()
        if not cleaned or cleaned in seen:
            continue
        theme_words = _trigger_words(theme or "")
        query_words = _trigger_words(cleaned)
        query_overlap = request_words & query_words
        theme_related = bool(theme_words and _words_overlap(request_words, theme_words))
        # A shared year or a single generic word is not enough to pull in an
        # unrelated seed. Two shared words, or a theme the request already names,
        # is the related-seed signal.
        if len(query_overlap) >= 2 or theme_related:
            matched.append(cleaned)
            seen.add(cleaned)
        if len(matched) >= limit:
            break
    return matched


def backfill_guiding_trends(
    store: GuidingTrendStore,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Rebuild the guiding list from harvest rows already stored. No live APIs."""
    moment = now or datetime.now(tz=UTC)
    since = moment - timedelta(days=QUIET_DAYS)
    signals = sorted(store.list_historic_harvest_signals(since), key=lambda s: s.seen_at)
    phrases: dict[tuple[str, str], str | None] = {}
    ranked: dict[str, GuidingHit] = {}
    for signal in signals:
        if signal.seen_at <= since:
            continue
        if guiding_hit_score(signal.source, signal.query_type, signal.score, signal.delta) <= 0:
            continue
        key = (signal.query, signal.source_seed)
        if key not in phrases:
            phrases[key] = canonical_guiding_phrase(
                signal.query, source=signal.source, context=signal.source_seed
            )
        phrase = phrases[key]
        if phrase is None or (signal.rejected and not is_known_phrase(phrase)):
            continue
        hit = signal_heat(phrase, signal.source, signal.query_type, signal.score, signal.delta)
        if hit == 0:
            continue

        alias = signal.query.strip().lower()
        current = ranked.get(phrase)
        if current is None:
            ranked[phrase] = GuidingHit(phrase, hit, signal.seen_at, signal.seen_at, (alias,))
            continue
        aliases = current.aliases
        if alias not in aliases and len(aliases) < MAX_ALIASES:
            aliases = (*aliases, alias)
        ranked[phrase] = GuidingHit(
            phrase,
            rank_after_hit(current.hit_score, hit, current.seen_at, signal.seen_at),
            current.first_seen_at,
            signal.seen_at,
            aliases,
        )

    hits = [hit for hit in ranked.values() if not should_retire(hit.hit_score, hit.seen_at, moment)]
    store.replace_guiding_trends(hits, SCORING_VERSION)
    return {
        "status": "success",
        "signals": len(signals),
        "observed": len(hits),
        "retired": len(ranked) - len(hits),
    }


def ensure_guiding_trends_backfilled(store: GuidingTrendStore) -> dict[str, Any] | None:
    """Build the guiding list when it is empty or was built with older scoring."""
    count = store.count_guiding_trends()
    if not isinstance(count, int) or isinstance(count, bool):
        return None
    if count > 0 and store.guiding_trends_version() == SCORING_VERSION:
        return None
    return backfill_guiding_trends(store)

"""Retrieve related trend phrases for a seed or a request."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Final

from store_listing.orchestration.context_seeds import get_upcoming_events
from store_listing.orchestration.guiding_trends import decay_guiding_trend
from store_listing.orchestration.holiday_match import query_out_of_season
from store_listing.orchestration.trend_index import (
    STALE_DAYS,
    Embedder,
    TrendIndex,
    TrendPoint,
    embed_text,
)

DEFAULT_LIMIT: Final[int] = 3
DEFAULT_MIN_SIMILARITY: Final[float] = 0.35
SEARCH_LIMIT: Final[int] = 20
NEAR_DUPLICATE: Final[float] = 0.92
RELEVANCE_WEIGHT: Final[float] = 0.7
HEAT_WEIGHT: Final[float] = 0.3
HEAT_FULL: Final[int] = 8000


@dataclass(frozen=True)
class TrendHit:
    phrase: str
    heat_level: str
    similarity: float
    decayed_heat: int
    score: float


def heat_level(heat: int) -> str:
    if heat >= 3000:
        return "high"
    if heat >= 1000:
        return "medium"
    return "low"


def _core_words(phrase: str) -> frozenset[str]:
    words = [word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", phrase.lower())]
    return frozenset(word for word in words if len(word) > 1)


def phrases_are_near_duplicates(left: str, right: str) -> bool:
    left_words = _core_words(left)
    right_words = _core_words(right)
    if not left_words or not right_words:
        return left.strip().lower() == right.strip().lower()
    return left_words <= right_words or right_words <= left_words


def point_is_eligible(
    point: TrendPoint,
    *,
    now: datetime,
    today: date,
    stale_days: int = STALE_DAYS,
) -> bool:
    if point.last_seen < now - timedelta(days=stale_days):
        return False
    if point.season:
        in_season = {event["name"] for event in get_upcoming_events(today)}
        if point.season not in in_season:
            return False
    elif query_out_of_season(point.phrase, today):
        return False
    return True


def retrieve_trend_context(
    query: str,
    *,
    embedder: Embedder,
    index: TrendIndex,
    now: datetime,
    today: date,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    limit: int = DEFAULT_LIMIT,
) -> list[TrendHit]:
    """A few related phrases, ranked by similarity blended with decayed heat."""
    cleaned = embed_text(query) or query.strip().lower()
    if not cleaned:
        return []
    vectors = embedder.embed([cleaned])
    if not vectors:
        return []
    raw_hits = index.search(
        "trends",
        vectors[0],
        limit=SEARCH_LIMIT,
        now=now,
        today=today,
    )
    ranked: list[TrendHit] = []
    for point, similarity in raw_hits:
        if similarity < min_similarity:
            continue
        if not point_is_eligible(point, now=now, today=today):
            continue
        if phrases_are_near_duplicates(cleaned, point.phrase):
            continue
        decayed = decay_guiding_trend(point.heat, point.heat_at, now)
        blended = (RELEVANCE_WEIGHT * similarity) + (
            HEAT_WEIGHT * (min(decayed, HEAT_FULL) / HEAT_FULL)
        )
        ranked.append(
            TrendHit(
                phrase=point.phrase,
                heat_level=heat_level(decayed),
                similarity=similarity,
                decayed_heat=decayed,
                score=blended,
            )
        )
    ranked.sort(key=lambda hit: hit.score, reverse=True)
    chosen: list[TrendHit] = []
    for hit in ranked:
        if any(phrases_are_near_duplicates(hit.phrase, other.phrase) for other in chosen):
            continue
        chosen.append(hit)
        if len(chosen) >= limit:
            break
    return chosen

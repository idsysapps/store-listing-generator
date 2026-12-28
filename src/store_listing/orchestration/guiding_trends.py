"""Live popular phrases that guide designs without replacing the harvest trigger.

A guiding trend is a short merch-relevant phrase that is showing up on the
social platforms and search sources we crawl. Rank follows current heat: a
fresh hit raises or holds it, a missed harvest decays it, and briefs only see
the phrases that are still near the top (issue #411).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Protocol

from store_listing.orchestration.brand_guard import licensed_brand
from store_listing.orchestration.content_scope import excluded_theme
from store_listing.orchestration.promotion import compute_promotion_score

TOP_GUIDING_TRENDS: Final[int] = 8
DECAY_PER_DAY: Final[float] = 0.8
RETIRE_FLOOR: Final[int] = 500
QUIET_DAYS: Final[int] = 14

_HASHTAG_RE: Final[re.Pattern[str]] = re.compile(r"^#+")
_SIX_SEVEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:six[\s-]?seven|sixseven|\b6[\s-]+7\b)",
    re.IGNORECASE,
)
_BARE_67_RE: Final[re.Pattern[str]] = re.compile(r"(^|[^0-9])67([^0-9]|$)")
_MEME_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:shirt|tee|hoodie|meme|viral|tiktok|instagram|halloween|new year|nye|trend)\b",
    re.IGNORECASE,
)
_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_NOISE_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(how to\b|tutorial\b|diy\b|recipe\b|review\b|unboxing\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuidingTrend:
    query: str
    rank_score: int
    last_seen_at: datetime
    retired: bool = False


@dataclass(frozen=True)
class HarvestSignal:
    query: str
    source_seed: str
    source: str
    query_type: str
    score: int
    delta: int
    seen_at: datetime


class GuidingTrendStore(Protocol):
    def list_historic_harvest_signals(self) -> list[HarvestSignal]: ...

    def observe_guiding_trend(
        self,
        query: str,
        *,
        hit_score: int,
        seen_at: datetime,
        source: str,
        alias: str | None = None,
    ) -> None: ...

    def decay_and_retire_guiding_trends(self, now: datetime | None = None) -> int: ...

    def count_guiding_trends(self) -> int: ...


def _clean(text: str) -> str:
    cleaned = _HASHTAG_RE.sub("", text.strip().lower())
    cleaned = cleaned.replace("'", "")
    return _SPACE_RE.sub(" ", cleaned).strip()


def _blocked(text: str) -> bool:
    return licensed_brand(text) is not None or excluded_theme(text) is not None


def _noisy_phrase(text: str) -> bool:
    if " " not in text or len(text) <= 2 or len(text) > 80:
        return True
    if "&#" in text or "http" in text or "www." in text or "@" in text:
        return True
    return bool(_NOISE_PREFIX_RE.search(text))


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

    blob = f"{cleaned} {context}".strip()
    if _SIX_SEVEN_RE.search(cleaned) or _SIX_SEVEN_RE.search(blob):
        return "six seven"
    if _BARE_67_RE.search(cleaned):
        if _MEME_CONTEXT_RE.search(blob):
            return "six seven"
        return None

    words = cleaned.split()
    if 2 <= len(words) <= 5 and len(cleaned) <= 40 and not _noisy_phrase(cleaned):
        return cleaned

    head = cleaned.split(":", 1)[0].strip()
    if head != cleaned:
        return canonical_guiding_phrase(head, source=source, context=context)
    return None


def guiding_hit_score(source: str, query_type: str, score: int, delta: int) -> int:
    """Normalize a harvest hit into the 0-10000 rank used by guiding trends."""
    value = compute_promotion_score(source, query_type, score, delta)
    if value <= 0:
        value = min(max(score, 1) * 100, 10000)
    return max(1, min(10000, value))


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


def top_guiding_trends(
    trends: Sequence[GuidingTrend],
    *,
    now: datetime | None = None,
    limit: int = TOP_GUIDING_TRENDS,
) -> list[GuidingTrend]:
    """The hottest live phrases after decay, highest rank first."""
    moment = now or datetime.now(tz=UTC)
    live: list[GuidingTrend] = []
    for trend in trends:
        if trend.retired:
            continue
        decayed = decay_guiding_trend(trend.rank_score, trend.last_seen_at, moment)
        if should_retire(trend.rank_score, trend.last_seen_at, moment):
            continue
        live.append(
            GuidingTrend(
                query=trend.query,
                rank_score=decayed,
                last_seen_at=trend.last_seen_at,
            )
        )
    live.sort(key=lambda trend: (-trend.rank_score, trend.query))
    return live[: max(0, limit)]


def guiding_trend_payload(trends: Sequence[Any]) -> list[dict[str, Any]]:
    """The compact list a brief prompt can carry."""
    payload: list[dict[str, Any]] = []
    for trend in trends:
        if isinstance(trend, GuidingTrend):
            payload.append({"query": trend.query, "rank_score": trend.rank_score})
            continue
        if isinstance(trend, dict) and trend.get("query"):
            payload.append(
                {
                    "query": str(trend["query"]),
                    "rank_score": int(trend.get("rank_score") or 0),
                }
            )
    return payload


def backfill_guiding_trends(
    store: GuidingTrendStore,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fill the guiding list from harvest rows already stored. No live APIs."""
    moment = now or datetime.now(tz=UTC)
    signals = sorted(store.list_historic_harvest_signals(), key=lambda signal: signal.seen_at)
    ranked: dict[str, tuple[int, datetime, str, str]] = {}
    for signal in signals:
        phrase = canonical_guiding_phrase(
            signal.query,
            source=signal.source,
            context=signal.source_seed,
        )
        if phrase is None:
            continue
        hit = guiding_hit_score(signal.source, signal.query_type, signal.score, signal.delta)
        current = ranked.get(phrase)
        if current is None:
            ranked[phrase] = (hit, signal.seen_at, signal.source, signal.query)
            continue
        rank, seen_at, _source, _alias = current
        ranked[phrase] = (
            rank_after_hit(rank, hit, seen_at, signal.seen_at),
            max(seen_at, signal.seen_at),
            signal.source,
            signal.query,
        )

    hits = [
        (phrase, rank, seen_at, source, alias)
        for phrase, (rank, seen_at, source, alias) in ranked.items()
    ]
    writer = getattr(store, "observe_guiding_trends", None)
    if callable(writer):
        writer(
            [
                {
                    "query": phrase,
                    "hit_score": rank,
                    "seen_at": seen_at,
                    "source": source,
                    "alias": alias,
                }
                for phrase, rank, seen_at, source, alias in hits
            ]
        )
    else:
        for phrase, rank, seen_at, source, alias in hits:
            store.observe_guiding_trend(
                phrase,
                hit_score=rank,
                seen_at=seen_at,
                source=source,
                alias=alias,
            )
    retired = store.decay_and_retire_guiding_trends(moment)
    return {
        "status": "success",
        "signals": len(signals),
        "observed": len(hits),
        "retired": retired,
    }


def ensure_guiding_trends_backfilled(store: GuidingTrendStore) -> dict[str, Any] | None:
    """Backfill once when the guiding table is still empty."""
    count = store.count_guiding_trends()
    if not isinstance(count, int) or isinstance(count, bool) or count > 0:
        return None
    return backfill_guiding_trends(store)

"""Seed promotion rules and pool sizing (framework-agnostic, TEA-style `update`).

The pool of curated seeds is the raw material the design brief task is made
of, so its size, its reserve and the reuse cooldown are policy, not detail
(issue #192). The limits are configurable per deployment.

The pool also has to stay balanced: a calendar of holidays competes with
standing themes for the same slots, and without a rule the season wins
every time (issue #198). A seed therefore says where it came from
(`origin`) and, for a holiday, which event it belongs to (`theme`).
"""

import os
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Final, Protocol

from store_listing.orchestration.holiday_match import in_season_holiday, query_out_of_season
from store_listing.orchestration.source_heat import promotion_heat_score

DEFAULT_MAX_ACTIVE_SEEDS: Final[int] = 200
DEFAULT_MIN_BRIEFABLE_SEEDS: Final[int] = 30
DEFAULT_BRIEF_SEED_COOLDOWN_DAYS: Final[int] = 14


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """Read an int knob from the environment, falling back to the default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_float(name: str, default: float) -> float:
    """Read a float knob from the environment, falling back to the default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return min(max(value, 0.0), 1.0)


# How many calendar seeds one event may inject per day.
DEFAULT_CALENDAR_SEEDS_PER_EVENT_PER_DAY: Final[int] = 3
# How many evergreen theme seeds are injected per day.
DEFAULT_EVERGREEN_SEEDS_PER_DAY: Final[int] = 4
# How many evergreen seeds the pool always keeps.
DEFAULT_EVERGREEN_RESERVE: Final[int] = 10
# Share of the pool reserved for in-season, evergreen, pivot, and discovery seeds.
DEFAULT_PROTECTED_SEED_SHARE: Final[float] = 0.4
# Mid-range score for calendar, evergreen, and model-suggested event seeds.
DEFAULT_CONTEXT_SEED_SCORE: Final[int] = 4000
# Bump when seed-pool scoring changes, so stored rows are rescored once.
SEED_POOL_SCORING_VERSION: Final[str] = "2"
# How many seeds of each kind the brief task may see in one batch.
DEFAULT_BRIEF_SEED_SEASONAL_QUOTA: Final[int] = 6
DEFAULT_BRIEF_SEED_EVERGREEN_QUOTA: Final[int] = 8
DEFAULT_BRIEF_SEED_TREND_QUOTA: Final[int] = 6
# How many devotion seeds the brief task may see in one batch.
DEFAULT_MAX_DEVOTION_SEEDS: Final[int] = 2

# Where a seed came from.
ORIGIN_TREND: Final[str] = "trend"
ORIGIN_CALENDAR: Final[str] = "calendar"
ORIGIN_EVERGREEN: Final[str] = "evergreen"
ORIGIN_PIVOT: Final[str] = "pivot"
ORIGIN_EVENT: Final[str] = "event"
ORIGIN_DISCOVERY: Final[str] = "discovery"

SEASONAL_ORIGINS: Final[frozenset[str]] = frozenset({ORIGIN_CALENDAR, ORIGIN_EVENT})

# The source of a trend that was found without a seed to start from.
DISCOVERY_SOURCE: Final = "discovery"

# What a discovery is worth on top of the score of its source.
DEFAULT_DISCOVERY_BONUS: Final[int] = 1000
# What is left of the score of a candidate that only repeats its seed.
DEFAULT_ECHO_FACTOR: Final[float] = 0.5

# What a discovery is worth on top of the score of its source.
DISCOVERY_BONUS: Final[int] = _env_int("LLM_DISCOVERY_BONUS", DEFAULT_DISCOVERY_BONUS, minimum=0)
# What is left of the score of a candidate that only repeats its seed.
ECHO_FACTOR: Final[float] = _env_float("LLM_ECHO_FACTOR", DEFAULT_ECHO_FACTOR)


# How many seeds the pool may hold before the curation archives the surplus.
MAX_ACTIVE_SEEDS: Final[int] = _env_int("LLM_MAX_ACTIVE_SEEDS", DEFAULT_MAX_ACTIVE_SEEDS)
# How many briefable seeds the curation must never archive below.
MIN_BRIEFABLE_SEEDS: Final[int] = _env_int("LLM_MIN_BRIEFABLE_SEEDS", DEFAULT_MIN_BRIEFABLE_SEEDS)
# How long a seed stays out of the brief pool after it produced a brief.
BRIEF_SEED_COOLDOWN_DAYS: Final[int] = _env_int(
    "LLM_BRIEF_SEED_COOLDOWN_DAYS", DEFAULT_BRIEF_SEED_COOLDOWN_DAYS, minimum=0
)
# How many calendar seeds one event may inject per day.
CALENDAR_SEEDS_PER_EVENT_PER_DAY: Final[int] = _env_int(
    "LLM_CALENDAR_SEEDS_PER_EVENT_PER_DAY", DEFAULT_CALENDAR_SEEDS_PER_EVENT_PER_DAY
)
# How many evergreen theme seeds are injected per day.
EVERGREEN_SEEDS_PER_DAY: Final[int] = _env_int(
    "LLM_EVERGREEN_SEEDS_PER_DAY", DEFAULT_EVERGREEN_SEEDS_PER_DAY
)
# How many evergreen seeds the pool always keeps.
EVERGREEN_RESERVE: Final[int] = _env_int("LLM_EVERGREEN_RESERVE", DEFAULT_EVERGREEN_RESERVE)
# Share of the pool reserved for in-season, evergreen, pivot, and discovery seeds.
PROTECTED_SEED_SHARE: Final[float] = _env_float(
    "LLM_PROTECTED_SEED_SHARE", DEFAULT_PROTECTED_SEED_SHARE
)
# Mid-range score for calendar, evergreen, and model-suggested event seeds.
CONTEXT_SEED_SCORE: Final[int] = _env_int(
    "LLM_CONTEXT_SEED_SCORE", DEFAULT_CONTEXT_SEED_SCORE, minimum=0
)
# How many seeds of each kind the brief task may see in one batch.
BRIEF_SEED_SEASONAL_QUOTA: Final[int] = _env_int(
    "LLM_BRIEF_SEED_SEASONAL_QUOTA", DEFAULT_BRIEF_SEED_SEASONAL_QUOTA
)
BRIEF_SEED_EVERGREEN_QUOTA: Final[int] = _env_int(
    "LLM_BRIEF_SEED_EVERGREEN_QUOTA", DEFAULT_BRIEF_SEED_EVERGREEN_QUOTA
)
BRIEF_SEED_TREND_QUOTA: Final[int] = _env_int(
    "LLM_BRIEF_SEED_TREND_QUOTA", DEFAULT_BRIEF_SEED_TREND_QUOTA
)
MAX_DEVOTION_SEEDS: Final[int] = _env_int(
    "LLM_MAX_DEVOTION_SEEDS", DEFAULT_MAX_DEVOTION_SEEDS, minimum=0
)

STARTER_SEEDS: Final[list[str]] = [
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
]


@dataclass(frozen=True)
class SeedCandidate:
    id: int
    query: str
    source: str
    query_type: str
    score: int
    delta: int
    promotion_score: int
    status: str = "pending"
    # The seed the harvester expanded. Empty when the candidate was not collected
    # from a parent.
    source_seed: str = ""


@dataclass(frozen=True)
class ActiveSeed:
    id: int
    query: str
    promotion_score: int
    origin: str = ORIGIN_TREND
    theme: str | None = None
    seasonal_window_end: date | None = None

    @property
    def is_seasonal(self) -> bool:
        return self.origin in SEASONAL_ORIGINS

    @property
    def is_evergreen(self) -> bool:
        return self.origin == ORIGIN_EVERGREEN

    def is_expired(self, today: date) -> bool:
        """Whether the window of a seasonal seed has passed."""
        return self.seasonal_window_end is not None and self.seasonal_window_end < today

    def is_unavailable(self, today: date) -> bool:
        """Whether the seed should be skipped for harvest and briefs."""
        return self.is_expired(today) or query_out_of_season(self.query, today)


def compute_promotion_score(source: str, query_type: str, score: int, delta: int) -> int:
    """Score a harvest hit on the calibrated per-source scales.

    The guiding-trend scales put each source on one rank. Discovery searches
    use the Amazon scale, and signals with no heat scale get a modest
    fallback so headlines and Pinterest boards can still be ordered
    (issue #417).
    """
    return max(0, min(10000, promotion_heat_score(source, query_type, score, delta)))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def echoes_seed(query: str, seed: str) -> bool:
    """Whether a candidate only says back what its seed already said.

    A candidate that adds a word is a new idea; a candidate that repeats the
    seed is the pool talking to itself, and it should not push the good
    candidates down (issue #201).
    """
    query_tokens = _tokens(query)
    seed_tokens = _tokens(seed)
    if not query_tokens or not seed_tokens:
        return False
    return query_tokens <= seed_tokens


def compute_novelty_score(
    source: str,
    query_type: str,
    score: int,
    delta: int,
    query: str = "",
    seed: str = "",
) -> int:
    """The promotion score of a candidate, with novelty taken into account.

    A discovery is worth more than the same signal harvested from a seed,
    because it did not come out of the pool. A candidate that only repeats
    its seed is worth less, because it did not come from anywhere.
    """
    value = compute_promotion_score(source, query_type, score, delta)

    if source == DISCOVERY_SOURCE:
        value += DISCOVERY_BONUS
    if seed and echoes_seed(query, seed):
        value = int(value * ECHO_FACTOR)

    return max(0, min(10000, value))


def _is_protected(seed: ActiveSeed, today: date) -> bool:
    """Whether the seed belongs to the reserved share of the pool."""
    if seed.origin in {ORIGIN_EVERGREEN, ORIGIN_PIVOT, ORIGIN_DISCOVERY}:
        return True
    if (
        seed.is_seasonal
        and not seed.is_expired(today)
        and not query_out_of_season(seed.query, today)
    ):
        return True
    return in_season_holiday(seed.query, today) is not None


def enforce_cap(
    active_seeds: list[ActiveSeed],
    incoming: int,
    max_active: int = MAX_ACTIVE_SEEDS,
    briefable_ids: Collection[int] = frozenset(),
    reserve: int = 0,
    evergreen_reserve: int = EVERGREEN_RESERVE,
    today: date | None = None,
    protected_share: float = PROTECTED_SEED_SHARE,
) -> list[str]:
    """Queries to archive (lowest promotion_score first) so the seed pool stays <= max.

    Seeds the brief task cannot use right now - the ones that already produced
    a brief and are still inside their cooldown - are archived first. Fresh
    seeds are only archived down to `reserve`, so the pool is allowed to stay
    above the cap rather than starve the brief task (issue #192).

    Evergreen seeds stay through their cooldown up to `evergreen_reserve`.
    In-season, evergreen, pivot, and discovery seeds share a reserved part of
    the pool, and the surplus is archived from whichever group is over its
    share (issue #198, issue #417).
    """
    excess = len(active_seeds) + incoming - max_active
    if excess <= 0:
        return []

    today = today or datetime.now(tz=UTC).date()
    share = min(max(protected_share, 0.0), 1.0)
    protected_slots = round(max_active * share)
    ordinary_slots = max(0, max_active - protected_slots)

    briefable = {seed.id for seed in active_seeds if seed.id in briefable_ids}
    retired = sorted(
        (seed for seed in active_seeds if seed.id not in briefable and not seed.is_evergreen),
        key=lambda seed: (seed.promotion_score, seed.query),
    )
    fresh = [seed for seed in active_seeds if seed.id in briefable or seed.is_evergreen]
    retired_evergreen = [
        seed for seed in active_seeds if seed.id not in briefable and seed.is_evergreen
    ]

    archives: list[str] = []
    archived_ids: set[int] = set()
    for seed in retired:
        if len(archives) >= excess:
            break
        archives.append(seed.query)
        archived_ids.add(seed.id)

    unavailable = sorted(
        (
            seed
            for seed in active_seeds
            if seed.id not in archived_ids and seed.is_unavailable(today)
        ),
        key=lambda seed: (seed.promotion_score, seed.query),
    )
    for seed in unavailable:
        if len(archives) >= excess:
            break
        archives.append(seed.query)
        archived_ids.add(seed.id)

    remaining = [seed for seed in fresh if seed.id not in archived_ids]
    remaining_briefable = sum(1 for seed in remaining if seed.id in briefable)
    evergreen_left = sum(1 for seed in active_seeds if seed.is_evergreen)

    def protected_count() -> int:
        return sum(
            1 for seed in remaining if seed.id not in archived_ids and _is_protected(seed, today)
        )

    def ordinary_count() -> int:
        return sum(
            1
            for seed in remaining
            if seed.id not in archived_ids and not _is_protected(seed, today)
        )

    def candidates() -> list[ActiveSeed]:
        live = [seed for seed in remaining if seed.id not in archived_ids]
        over_protected = protected_count() > protected_slots
        over_ordinary = ordinary_count() > ordinary_slots
        if over_protected and not over_ordinary:
            pool = [seed for seed in live if _is_protected(seed, today)]
        elif over_ordinary and not over_protected:
            pool = [seed for seed in live if not _is_protected(seed, today)]
        elif over_protected and over_ordinary:
            pool = live
        else:
            pool = live
        return sorted(
            pool,
            key=lambda seed: (
                0 if seed.is_unavailable(today) else 1,
                seed.promotion_score,
                seed.query,
            ),
        )

    # Retired evergreen seeds are considered only after other retired seeds,
    # and only while the evergreen reserve still holds.
    ordered_retired_evergreen = sorted(
        retired_evergreen, key=lambda seed: (seed.promotion_score, seed.query)
    )

    while len(archives) < excess:
        chosen: ActiveSeed | None = None
        for seed in candidates():
            if seed.id in briefable and remaining_briefable - 1 < reserve:
                continue
            if seed.is_evergreen and evergreen_left - 1 < evergreen_reserve:
                continue
            chosen = seed
            break
        if chosen is None:
            for seed in ordered_retired_evergreen:
                if seed.id in archived_ids:
                    continue
                if evergreen_left - 1 < evergreen_reserve:
                    continue
                chosen = seed
                break
        if chosen is None:
            break
        archives.append(chosen.query)
        archived_ids.add(chosen.id)
        if chosen.id in briefable:
            remaining_briefable -= 1
        if chosen.is_evergreen:
            evergreen_left -= 1

    return archives


def _scale_quotas(quotas: dict[str, int], limit: int) -> dict[str, int]:
    """Fit the bucket quotas into the limit, keeping every bucket represented."""
    total = sum(quotas.values())
    if total <= limit or total == 0:
        return dict(quotas)

    scaled = {name: max(1, value * limit // total) for name, value in quotas.items()}
    while sum(scaled.values()) > limit:
        biggest = max(scaled, key=lambda name: (scaled[name], name))
        scaled[biggest] -= 1
    return scaled


# A query that names one of these is a product this shop is not printing.
# Longer phrases come first so "wall art" is the phrase it names.
_OTHER_PRODUCT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:wall art|posters?|prints?|canvas|ornaments?|stickers?|blankets?|pennants?"
    r"|tumblers?|mugs?|cups?|signs?)\b",
    re.IGNORECASE,
)


def _names_another_product(query: str) -> bool:
    """Whether the query names a mug, a print, or another product that is not a shirt."""
    return _OTHER_PRODUCT.search(query) is not None


def _bucket_of(seed: ActiveSeed) -> str:
    if seed.is_seasonal:
        return "seasonal"
    if seed.is_evergreen:
        return "evergreen"
    return "trend"


def select_briefable_seeds(
    seeds: Sequence[ActiveSeed],
    limit: int,
    seasonal_quota: int = BRIEF_SEED_SEASONAL_QUOTA,
    evergreen_quota: int = BRIEF_SEED_EVERGREEN_QUOTA,
    trend_quota: int = BRIEF_SEED_TREND_QUOTA,
    today: date | None = None,
    max_devotion_seeds: int = MAX_DEVOTION_SEEDS,
) -> list[ActiveSeed]:
    """The seeds the brief task may see, as a mix instead of a top list.

    A flat "highest score first" selection hands the whole batch to the
    season whenever a holiday is trending, because holiday queries are
    exactly the ones that score high in season (issue #198). Each kind of
    seed gets a quota and the rest of the slots go to the best of whatever
    is left. A devotion seed fills a slot only until the devotion cap, so a
    feast week cannot take the window from the ordinary shirts.
    """
    if limit <= 0:
        return []

    # Imported here so the brief mix can stay the owner of the devotion words
    # without a cycle through the seed pool.
    from store_listing.orchestration.brief_mix import is_devotion_seed

    today = today or datetime.now(tz=UTC).date()
    live = [seed for seed in seeds if not seed.is_unavailable(today)]

    quotas = _scale_quotas(
        {"seasonal": seasonal_quota, "evergreen": evergreen_quota, "trend": trend_quota},
        limit,
    )

    buckets: dict[str, list[ActiveSeed]] = {"seasonal": [], "evergreen": [], "trend": []}
    for seed in live:
        buckets[_bucket_of(seed)].append(seed)
    for name, bucket in buckets.items():
        if name == "seasonal":
            # A shirt fills a seasonal slot ahead of a higher-scoring mug.
            bucket.sort(
                key=lambda seed: (
                    _names_another_product(seed.query),
                    -seed.promotion_score,
                    seed.query,
                )
            )
        else:
            bucket.sort(key=lambda seed: (-seed.promotion_score, seed.query))

    chosen: list[ActiveSeed] = []
    taken: set[int] = set()
    devotion_left = max_devotion_seeds

    def take(seed: ActiveSeed) -> bool:
        nonlocal devotion_left
        if seed.id in taken:
            return False
        if is_devotion_seed(seed.query, seed.theme):
            if devotion_left <= 0:
                return False
            devotion_left -= 1
        taken.add(seed.id)
        chosen.append(seed)
        return True

    for name in ("seasonal", "evergreen", "trend"):
        ordinary = [seed for seed in buckets[name] if not is_devotion_seed(seed.query, seed.theme)]
        devotion = [seed for seed in buckets[name] if is_devotion_seed(seed.query, seed.theme)]
        filled = 0
        for seed in ordinary + devotion:
            if filled >= quotas[name]:
                break
            if take(seed):
                filled += 1

    if len(chosen) < limit:
        rest = [seed for seed in live if seed.id not in taken]
        rest.sort(key=lambda seed: (-seed.promotion_score, seed.query))
        ordinary_rest = [seed for seed in rest if not is_devotion_seed(seed.query, seed.theme)]
        devotion_rest = [seed for seed in rest if is_devotion_seed(seed.query, seed.theme)]
        for seed in ordinary_rest + devotion_rest:
            if len(chosen) >= limit:
                break
            take(seed)

    chosen.sort(key=lambda seed: (-seed.promotion_score, seed.query))
    return chosen


class SeedPoolRescoreStore(Protocol):
    def seed_pool_scoring_version(self) -> str | None: ...

    def set_seed_pool_scoring_version(self, version: str) -> None: ...

    def list_pending_candidates(self) -> list[SeedCandidate]: ...

    def update_candidate_promotion_score(self, candidate_id: int, promotion_score: int) -> None: ...

    def list_active_seeds_for_rescore(self) -> list[dict[str, Any]]: ...

    def update_active_seed_promotion_score(self, seed_id: int, promotion_score: int) -> None: ...


def _rescored_seed_value(row: dict[str, Any]) -> int:
    """The score a stored active seed should have under the current scales."""
    origin = str(row.get("origin") or ORIGIN_TREND)
    source = row.get("source")
    query_type = row.get("query_type")
    score = row.get("score")
    delta = row.get("delta")
    candidate_score = row.get("candidate_score")
    if origin == ORIGIN_PIVOT and isinstance(candidate_score, int):
        return candidate_score
    if (
        isinstance(source, str)
        and isinstance(query_type, str)
        and isinstance(score, int)
        and isinstance(delta, int)
    ):
        return compute_novelty_score(
            source,
            query_type,
            score,
            delta,
            query=str(row.get("query") or ""),
            seed=str(row.get("source_seed") or ""),
        )
    if origin in {ORIGIN_CALENDAR, ORIGIN_EVERGREEN, ORIGIN_EVENT, ORIGIN_PIVOT}:
        return CONTEXT_SEED_SCORE
    return CONTEXT_SEED_SCORE


def rescore_seed_pool(store: SeedPoolRescoreStore) -> dict[str, Any]:
    """Rewrite pending candidates and active seeds from their stored raw values."""
    candidates = store.list_pending_candidates()
    for candidate in candidates:
        store.update_candidate_promotion_score(
            candidate.id,
            compute_novelty_score(
                candidate.source,
                candidate.query_type,
                candidate.score,
                candidate.delta,
                query=candidate.query,
                seed=candidate.source_seed,
            ),
        )
    seeds = store.list_active_seeds_for_rescore()
    for row in seeds:
        seed_id = row.get("id")
        if not isinstance(seed_id, int):
            continue
        store.update_active_seed_promotion_score(seed_id, _rescored_seed_value(row))
    store.set_seed_pool_scoring_version(SEED_POOL_SCORING_VERSION)
    return {
        "status": "success",
        "candidates": len(candidates),
        "seeds": len(seeds),
        "version": SEED_POOL_SCORING_VERSION,
    }


def ensure_seed_pool_rescored(store: SeedPoolRescoreStore) -> dict[str, Any] | None:
    """Rescore the pool once when the stored scoring version is out of date."""
    if store.seed_pool_scoring_version() == SEED_POOL_SCORING_VERSION:
        return None
    return rescore_seed_pool(store)

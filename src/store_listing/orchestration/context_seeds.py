"""Rule-based calendar and evergreen seed injector for predictable trends.

Runs before harvesters to pre-load active_seeds with holiday/event seeds at
the right lead time, and with standing theme seeds all year round. No LLM
cost — pure date arithmetic.

The calendar used to be the only source of seeds, so a season took the whole
pool with it and the briefs that came out were all seasonal (issue #198).
The evergreen themes are the counterpart: they are always in season.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, Protocol

from store_listing.orchestration.content_scope import excluded_theme
from store_listing.orchestration.holiday_match import query_out_of_season
from store_listing.orchestration.promotion import (
    CALENDAR_SEEDS_PER_EVENT_PER_DAY,
    CONTEXT_SEED_SCORE,
    EVERGREEN_SEEDS_PER_DAY,
    ORIGIN_CALENDAR,
    ORIGIN_EVERGREEN,
    ActiveSeed,
)

logger = logging.getLogger(__name__)

# The theme of an event seed the curation model added: it is seasonal, but the
# event behind it is not named.
SEASONAL_EVENT_THEME: Final[str] = "seasonal_event"


@dataclass(frozen=True)
class SeasonalRule:
    date: tuple[int, int] | None  # (month, day); None when occurrence computes it
    inject_days_before: int
    seeds: list[str]
    occurrence: Callable[[int], date] | None = None
    # A liturgical feast injects one seed. None uses the daily calendar count.
    seeds_per_day: int | None = None
    # Devotions that ride with a family season, one per day, off the main rotation.
    liturgical_seeds: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvergreenRule:
    theme: str
    seeds: list[str]


def easter_sunday(year: int) -> date:
    """Western Easter, Anonymous Gregorian computus."""
    age = year % 19
    century = year // 100
    year_in_century = year % 100
    century_leap = century // 4
    century_remainder = century % 4
    leap_correction = (century + 8) // 25
    century_correction = (century - leap_correction + 1) // 3
    epact = (19 * age + century - century_leap - century_correction + 15) % 30
    year_leap = year_in_century // 4
    year_remainder = year_in_century % 4
    weekday = (32 + 2 * century_remainder + 2 * year_leap - epact - year_remainder) % 7
    offset = (age + 11 * epact + 22 * weekday) // 451
    month = (epact + weekday - 7 * offset + 114) // 31
    day = ((epact + weekday - 7 * offset + 114) % 31) + 1
    return date(year, month, day)


def thanksgiving_date(year: int) -> date:
    """The fourth Thursday of November."""
    first = date(year, 11, 1)
    offset = (3 - first.weekday()) % 7
    return date(year, 11, 1 + offset + 21)


SEASONAL_SEED_RULES: Final[dict[str, SeasonalRule]] = {
    "halloween": SeasonalRule(
        date=(10, 31),
        inject_days_before=75,
        seeds=[
            "halloween costume shirt",
            "skeleton shirt",
            "trick or treat shirt",
            "pumpkin shirt",
            "ghost shirt",
            "halloween family shirt",
            "jack o lantern shirt",
            "halloween gift shirt",
        ],
    ),
    "christmas": SeasonalRule(
        date=(12, 25),
        inject_days_before=75,
        seeds=[
            "christmas family shirt",
            "christmas eve shirt",
            "santa shirt",
            "elf shirt",
            "ugly christmas shirt",
            "christmas gift shirt",
        ],
        liturgical_seeds=("nativity shirt", "midnight mass shirt"),
    ),
    "valentines_day": SeasonalRule(
        date=(2, 14),
        inject_days_before=30,
        seeds=[
            "valentines shirt for him",
            "valentines shirt for her",
            "husband and wife shirt",
            "couples matching shirt",
            "funny valentine shirt",
            "sweetheart shirt",
        ],
    ),
    "mothers_day": SeasonalRule(
        date=(5, 11),
        inject_days_before=30,
        seeds=[
            "mothers day shirt",
            "best mom shirt",
            "mom humor shirt",
            "funny mom shirt",
            "girl mom shirt",
            "grandma shirt",
        ],
    ),
    "fathers_day": SeasonalRule(
        date=(6, 15),
        inject_days_before=30,
        seeds=[
            "fathers day shirt",
            "best dad shirt",
            "dad humor shirt",
            "funny dad shirt",
            "grill dad shirt",
            "fishing dad shirt",
        ],
    ),
    "back_to_school": SeasonalRule(
        date=(8, 1),
        inject_days_before=30,
        seeds=[
            "teacher shirt",
            "first day of school shirt",
            "school bus shirt",
            "teacher appreciation shirt",
            "third grade teacher shirt",
        ],
    ),
    "super_bowl": SeasonalRule(
        date=(2, 9),
        inject_days_before=21,
        seeds=[
            "game day shirt",
            "football party shirt",
            "football sunday shirt",
            "tailgate shirt",
            "football family shirt",
        ],
    ),
    "ash_wednesday": SeasonalRule(
        date=None,
        inject_days_before=30,
        seeds=[
            "ash wednesday shirt",
            "lent shirt",
            "memento mori shirt",
            "prayer and fasting shirt",
        ],
        occurrence=lambda year: easter_sunday(year) - timedelta(days=46),
        seeds_per_day=1,
    ),
    "easter": SeasonalRule(
        date=None,
        inject_days_before=75,
        seeds=[
            "he is risen shirt",
            "easter family shirt",
            "easter sunday shirt",
            "easter lily shirt",
        ],
        occurrence=easter_sunday,
    ),
    "thanksgiving": SeasonalRule(
        date=None,
        inject_days_before=45,
        seeds=[
            "thanksgiving shirt",
            "grateful shirt",
            "thanksgiving family shirt",
            "thanksgiving dinner shirt",
        ],
        occurrence=thanksgiving_date,
    ),
    "independence_day": SeasonalRule(
        date=(7, 4),
        inject_days_before=45,
        seeds=[
            "fourth of july shirt",
            "fireworks shirt",
            "independence day family shirt",
            "backyard cookout shirt",
        ],
    ),
    "graduation": SeasonalRule(
        date=(6, 1),
        inject_days_before=45,
        seeds=[
            "graduation shirt",
            "graduate shirt",
            "proud graduate shirt",
            "graduation gift shirt",
        ],
    ),
    "all_saints": SeasonalRule(
        date=(11, 1),
        inject_days_before=30,
        seeds=[
            "all saints shirt",
            "all saints day shirt",
            "communion of saints shirt",
            "patron saint shirt",
        ],
        seeds_per_day=1,
    ),
    "guadalupe": SeasonalRule(
        date=(12, 12),
        inject_days_before=30,
        seeds=[
            "our lady of guadalupe shirt",
            "guadalupe shirt",
            "virgen de guadalupe shirt",
            "roses of guadalupe shirt",
        ],
        seeds_per_day=1,
    ),
    "new_years_eve": SeasonalRule(
        date=(12, 31),
        inject_days_before=30,
        seeds=[
            "new years eve shirt",
            "happy new year shirt",
            "new year family shirt",
            "new years eve party shirt",
        ],
    ),
}

# Standing themes. They are not tied to a date, so they are always in
# season and they keep the pool from being nothing but a holiday.
# One identity seed and one fun seed are reserved every day. Faith is added
# every fourth day, so a devotion stays available without taking the pick.
IDENTITY_THEMES: Final[frozenset[str]] = frozenset({"family", "hobbies", "trades"})
FUN_THEMES: Final[frozenset[str]] = frozenset(
    {"pets", "careers", "wellness", "food", "outdoors", "sarcasm", "sports", "home"}
)
FAITH_EVERY_N_DAYS: Final[int] = 4

EVERGREEN_SEED_RULES: Final[dict[str, EvergreenRule]] = {
    "faith": EvergreenRule(
        theme="faith",
        seeds=[
            "catholic mom shirt",
            "catholic dad shirt",
            "st joseph shirt",
            "sacred heart shirt",
            "rosary shirt",
            "first communion shirt",
            "confirmation gift shirt",
            "baptism shirt",
        ],
    ),
    "pets": EvergreenRule(
        theme="pets",
        seeds=[
            "dog mom shirt",
            "dog dad shirt",
            "cat lover shirt",
            "puppy parent shirt",
        ],
    ),
    "careers": EvergreenRule(
        theme="careers",
        seeds=[
            "nurse shirt",
            "office humor shirt",
            "work from home shirt",
            "first responder shirt",
        ],
    ),
    "hobbies": EvergreenRule(
        theme="hobbies",
        seeds=[
            "crochet shirt",
            "pickleball shirt",
            "fishing shirt",
            "golf shirt",
        ],
    ),
    "family": EvergreenRule(
        theme="family",
        seeds=[
            "family matching shirt",
            "grandparent shirt",
            "sibling shirt",
            "new dad shirt",
        ],
    ),
    "wellness": EvergreenRule(
        theme="wellness",
        seeds=[
            "yoga shirt",
            "run club shirt",
            "rest day shirt",
            "morning walk shirt",
        ],
    ),
    "food": EvergreenRule(
        theme="food",
        seeds=[
            "coffee lover shirt",
            "baking shirt",
            "sourdough shirt",
            "home cook shirt",
        ],
    ),
    "outdoors": EvergreenRule(
        theme="outdoors",
        seeds=[
            "hiking shirt",
            "camping shirt",
            "national park shirt",
            "trail shirt",
        ],
    ),
    "sarcasm": EvergreenRule(
        theme="sarcasm",
        seeds=[
            "sarcastic shirt",
            "introvert shirt",
            "bookworm shirt",
            "one more cup shirt",
        ],
    ),
    "sports": EvergreenRule(
        theme="sports",
        seeds=[
            "bowling shirt",
            "5k finisher shirt",
            "softball shirt",
            "marathon shirt",
        ],
    ),
    "home": EvergreenRule(
        theme="home",
        seeds=[
            "houseplant shirt",
            "kitchen shirt",
            "cozy home shirt",
            "pantry shirt",
        ],
    ),
    "trades": EvergreenRule(
        theme="trades",
        seeds=[
            "electrician shirt",
            "carpenter shirt",
            "plumber shirt",
            "welder shirt",
        ],
    ),
}


def _event_date(today: date, month: int, day: int) -> date:
    """The date of an event, next year when it has just passed."""
    target = date(today.year, month, day)
    if (target - today).days < -30:
        target = date(today.year + 1, month, day)
    return target


def _occurrence_date(today: date, rule: SeasonalRule) -> date:
    """The next date of a rule, including a movable feast."""
    if rule.occurrence is not None:
        target = rule.occurrence(today.year)
        if (target - today).days < -30:
            target = rule.occurrence(today.year + 1)
        return target
    if rule.date is None:
        raise ValueError("a seasonal rule needs a date or an occurrence")
    return _event_date(today, rule.date[0], rule.date[1])


def _days_until(today: date, rule: SeasonalRule) -> int:
    return (_occurrence_date(today, rule) - today).days


def get_upcoming_events(today: date) -> list[dict[str, Any]]:
    events = []
    for name, rule in SEASONAL_SEED_RULES.items():
        days = _days_until(today, rule)
        if 0 <= days <= rule.inject_days_before:
            events.append(
                {
                    "name": name,
                    "days_until": days,
                    "seeds": rule.seeds,
                    "event_date": _occurrence_date(today, rule).isoformat(),
                }
            )
    return events


def rotate_seeds(seeds: list[str], offset: int, count: int) -> list[str]:
    """A rotating window of a seed list.

    The same event injects a different slice of its seeds every day, so the
    whole list is used over the season instead of all of it on the first day.
    """
    if not seeds or count <= 0:
        return []
    if count >= len(seeds):
        return list(seeds)
    start = offset % len(seeds)
    return [seeds[(start + index) % len(seeds)] for index in range(count)]


def get_seeds_to_inject(
    today: date,
    per_event: int = CALENDAR_SEEDS_PER_EVENT_PER_DAY,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for event in get_upcoming_events(today):
        rule = SEASONAL_SEED_RULES[event["name"]]
        count = per_event if rule.seeds_per_day is None else min(per_event, rule.seeds_per_day)
        for seed in rotate_seeds(event["seeds"], today.toordinal(), count):
            pairs.append((seed, event["name"]))
        for seed in rotate_seeds(list(rule.liturgical_seeds), today.toordinal(), 1):
            pairs.append((seed, event["name"]))
    return pairs


def get_evergreen_seeds_to_inject(
    today: date,
    per_day: int = EVERGREEN_SEEDS_PER_DAY,
) -> list[tuple[str, str, str]]:
    """The standing theme seeds to inject today: (seed, theme, rule name).

    One identity seed and one fun seed are reserved. A faith seed is added
    every fourth day. The remaining slots rotate through the other
    non-devotional themes, so a feast week does not turn the whole pick
    into a devotion.
    """
    faith: list[tuple[str, str, str]] = []
    identity: list[tuple[str, str, str]] = []
    fun: list[tuple[str, str, str]] = []
    for name, rule in EVERGREEN_SEED_RULES.items():
        if rule.theme == "faith":
            bucket = faith
        elif rule.theme in IDENTITY_THEMES:
            bucket = identity
        elif rule.theme in FUN_THEMES:
            bucket = fun
        else:
            bucket = fun
        for seed in rule.seeds:
            bucket.append((seed, rule.theme, name))

    if per_day <= 0:
        return []

    offset = today.toordinal()
    chosen: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def take(pool: list[tuple[str, str, str]]) -> None:
        if not pool or len(chosen) >= per_day:
            return
        pair = pool[offset % len(pool)]
        if pair[0] in seen:
            return
        chosen.append(pair)
        seen.add(pair[0])

    take(identity)
    take(fun)
    if offset % FAITH_EVERY_N_DAYS == 0:
        take(faith)
    filler = [pair for pair in (*identity, *fun) if pair[0] not in seen]
    if filler and len(chosen) < per_day:
        start = offset % len(filler)
        ordered = filler[start:] + filler[:start]
        for pair in ordered:
            if len(chosen) >= per_day:
                break
            if pair[0] in seen:
                continue
            chosen.append(pair)
            seen.add(pair[0])
    return chosen


class CurationDBClient(Protocol):
    def insert_active_seed(
        self,
        query: str,
        promotion_score: int,
        candidate_id: int | None,
        origin: str = ...,
        theme: str | None = ...,
        seasonal_window_end: date | None = ...,
    ) -> int | None: ...

    def insert_curation_log(
        self,
        candidate_id: int | None,
        action: str,
        reasoning: str | None,
        event_context: str | None,
        llm_model: str | None,
    ) -> int: ...

    def list_active_seeds(self) -> list[ActiveSeed]: ...

    def archive_active_seed(self, query: str) -> int: ...


def inject_seasonal_seeds(
    db_client: CurationDBClient,
    today: date | None = None,
    per_event: int = CALENDAR_SEEDS_PER_EVENT_PER_DAY,
) -> dict[str, Any]:
    today = today or datetime.now(tz=UTC).date()
    pairs = get_seeds_to_inject(today, per_event=per_event)
    if not pairs:
        return {"status": "success", "injected": 0, "events": []}

    injected = 0
    events_seen: set[str] = set()
    for seed, event_name in pairs:
        if excluded_theme(seed):
            logger.warning("Skipping calendar seed %r: it is outside the theme library", seed)
            continue
        rule = SEASONAL_SEED_RULES[event_name]
        result = db_client.insert_active_seed(
            query=seed,
            promotion_score=CONTEXT_SEED_SCORE,
            candidate_id=None,
            origin=ORIGIN_CALENDAR,
            theme=event_name,
            seasonal_window_end=_occurrence_date(today, rule),
        )
        if result is not None:
            injected += 1
            db_client.insert_curation_log(
                candidate_id=None,
                action="calendar_inject",
                reasoning=f"Seasonal seed for {event_name}",
                event_context=event_name,
                llm_model=None,
            )
        events_seen.add(event_name)

    logger.info("Injected %d seasonal seeds for events: %s", injected, sorted(events_seen))
    return {
        "status": "success",
        "injected": injected,
        "events": sorted(events_seen),
    }


def inject_evergreen_seeds(
    db_client: CurationDBClient,
    today: date | None = None,
    per_day: int = EVERGREEN_SEEDS_PER_DAY,
) -> dict[str, Any]:
    """Inject the standing theme seeds of the day."""
    today = today or datetime.now(tz=UTC).date()
    pairs = get_evergreen_seeds_to_inject(today, per_day=per_day)
    if not pairs:
        return {"status": "success", "injected": 0, "themes": []}

    injected = 0
    themes_seen: set[str] = set()
    for seed, theme, rule_name in pairs:
        if excluded_theme(seed):
            logger.warning("Skipping evergreen seed %r: it is outside the theme library", seed)
            continue
        result = db_client.insert_active_seed(
            query=seed,
            promotion_score=CONTEXT_SEED_SCORE,
            candidate_id=None,
            origin=ORIGIN_EVERGREEN,
            theme=theme,
        )
        if result is not None:
            injected += 1
            db_client.insert_curation_log(
                candidate_id=None,
                action="evergreen_inject",
                reasoning=f"Evergreen theme seed for {theme}",
                event_context=rule_name,
                llm_model=None,
            )
        themes_seen.add(theme)

    logger.info("Injected %d evergreen seeds for themes: %s", injected, sorted(themes_seen))
    return {
        "status": "success",
        "injected": injected,
        "themes": sorted(themes_seen),
    }


def archive_expired_seeds(db_client: CurationDBClient, today: date) -> int:
    """Archive seasonal seeds whose window has ended or whose holiday is out of season."""
    archived = 0
    for seed in db_client.list_active_seeds():
        expired = seed.seasonal_window_end is not None and seed.seasonal_window_end < today
        if expired or query_out_of_season(seed.query, today):
            db_client.archive_active_seed(seed.query)
            archived += 1
    if archived:
        logger.info("Archived %d expired or out-of-season seeds", archived)
    return archived


def inject_context_seeds(
    db_client: CurationDBClient,
    today: date | None = None,
) -> dict[str, Any]:
    """Inject the calendar seeds and the evergreen theme seeds."""
    today = today or datetime.now(tz=UTC).date()
    archived = archive_expired_seeds(db_client, today)
    seasonal = inject_seasonal_seeds(db_client, today=today)
    evergreen = inject_evergreen_seeds(db_client, today=today)
    return {
        "status": "success",
        "injected": seasonal["injected"] + evergreen["injected"],
        "archived": archived,
        "events": seasonal["events"],
        "themes": evergreen["themes"],
    }

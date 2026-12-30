"""Strict whole-word holiday matching for guiding trends and the seed pool.

The brief-mix tokens include words such as "teacher", "best mom", and
"nativity". Those words show up in evergreen seeds, so they are unsafe for
holding a candidate back or archiving a seed. This matcher uses only names
that identify one calendar event (issue #417).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Final

# Only words that name one holiday; broader words stay evergreen.
HOLIDAY_WORDS: Final[dict[str, re.Pattern[str]]] = {
    "halloween": re.compile(r"\b(?:halloween|spooky)\b"),
    "christmas": re.compile(r"\b(?:christmas|xmas)\b"),
    "thanksgiving": re.compile(r"\bthanksgiving\b"),
    "easter": re.compile(r"\beaster\b"),
    "valentines_day": re.compile(r"\bvalentines?\b"),
    "mothers_day": re.compile(r"\bmothers?'?\s+day\b"),
    "fathers_day": re.compile(r"\bfathers?'?\s+day\b"),
    "back_to_school": re.compile(r"\b(?:back to school|first day of school)\b"),
    "super_bowl": re.compile(r"\bsuper bowl\b"),
    "ash_wednesday": re.compile(r"\bash wednesday\b"),
    "independence_day": re.compile(r"\b(?:fourth of july|independence day)\b"),
    "graduation": re.compile(r"\bgraduation\b"),
    "all_saints": re.compile(r"\ball saints\b"),
    "guadalupe": re.compile(r"\bguadalupe\b"),
    "new_years_eve": re.compile(r"\bnew years?'?\s+eve\b"),
}


def _normalized(query: str) -> str:
    return query.strip().lower().replace("'", "").replace("’", "")


def holiday_theme_for_query(query: str) -> str | None:
    """The calendar event named by the query, or None when the name is not strict."""
    text = _normalized(query)
    if not text:
        return None
    for name, pattern in HOLIDAY_WORDS.items():
        if pattern.search(text):
            return name
    return None


def in_season_holiday(query: str, today: date) -> tuple[str, date] | None:
    """The live event and its end date when the query names an in-season holiday."""
    from store_listing.orchestration.context_seeds import get_upcoming_events

    theme = holiday_theme_for_query(query)
    if theme is None:
        return None
    for event in get_upcoming_events(today):
        if event["name"] != theme:
            continue
        raw_date = event.get("event_date")
        if isinstance(raw_date, str):
            return theme, date.fromisoformat(raw_date)
    return None


def query_out_of_season(query: str, today: date) -> bool:
    """Whether the query names a holiday that is not in its selling window."""
    theme = holiday_theme_for_query(query)
    if theme is None:
        return False
    return in_season_holiday(query, today) is None


def out_of_season_patterns(today: date) -> list[re.Pattern[str]]:
    """Holiday patterns whose events are not in season today."""
    from store_listing.orchestration.context_seeds import get_upcoming_events

    in_season = {event["name"] for event in get_upcoming_events(today)}
    return [pattern for name, pattern in HOLIDAY_WORDS.items() if name not in in_season]

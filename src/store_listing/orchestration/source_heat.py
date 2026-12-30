"""Per-source heat scales shared by guiding trends and seed promotion.

Each harvest source reports on its own range. These scales map a raw hit
onto a common rank so a YouTube tag can compete with an Amazon suggestion
(issue #415, issue #417). Guiding trends leave unscaled signals out; the
seed pool still needs a modest fallback so those candidates can be ordered.
"""

from __future__ import annotations

import math
from typing import Final

# (source, query_type) -> (raw value that earns the full rank, full rank).
# These grow over orders of magnitude, so they are scaled on a log curve.
LOG_SCALES: Final[dict[tuple[str, str], tuple[int, int]]] = {
    ("google", "rising"): (10_000_000, 8000),
    ("youtube", "hashtag"): (2_000, 7000),
    ("youtube", "video"): (100_000_000, 7000),
    ("x", "hashtag"): (1_000_000, 7000),
    ("x", "search"): (1_000_000, 7000),
    ("tiktok", "hashtag"): (100_000_000, 8000),
    ("tiktok", "sound"): (100_000_000, 8000),
    ("instagram", "hashtag"): (10_000_000, 8000),
    ("reddit", "search"): (50_000, 7000),
    ("pinterest", "search"): (5_000, 6000),
}
# (source, query_type) -> rank per raw point, for bounded scales.
LINEAR_SCALES: Final[dict[tuple[str, str], int]] = {
    ("google", "top"): 60,
    ("amazon", "search"): 400,
    ("etsy", "search"): 400,
    ("discovery", "search"): 300,
}

# Discovery searches in the seed pool use the same linear scale as Amazon.
PROMOTION_LINEAR_SCALES: Final[dict[tuple[str, str], int]] = {
    **LINEAR_SCALES,
    ("discovery", "search"): LINEAR_SCALES[("amazon", "search")],
}

# Signals with no heat scale still need an order in the seed pool.
FALLBACK_CAP: Final[int] = 1500
# Discovery headlines arrive as ranks 1-10, not as a heat count.
HEADLINE_RANK_FULL: Final[int] = 10
_UNSCORED: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("google", "interest"),
        ("amazon", "bsr_riser"),
    }
)


def _log_rank(raw: int, full_raw: int, full_rank: int) -> int:
    if raw <= 0:
        return 0
    share = min(1.0, math.log10(raw + 1) / math.log10(full_raw + 1))
    # Squared so that small raw values stay small.
    return int(full_rank * share * share)


def guiding_hit_score(source: str, query_type: str, score: int, delta: int) -> int:
    """Map a harvest hit onto the guiding rank, or 0 when it carries no heat.

    Each source reports on its own scale. A signal with no scale here, such as
    the interest of the seed itself, a news headline, or a personal board
    name, is left out (issue #415).
    """
    key = (source, query_type)
    if key in LINEAR_SCALES:
        return max(0, min(8000, score * LINEAR_SCALES[key]))
    if key not in LOG_SCALES:
        return 0
    # One viral video carries dozens of unrelated tags.
    if key == ("youtube", "hashtag") and delta < 2:
        return 0
    raw = delta if key == ("google", "rising") else score
    full_raw, full_rank = LOG_SCALES[key]
    return _log_rank(raw, full_raw, full_rank)


def promotion_heat_score(source: str, query_type: str, score: int, delta: int) -> int:
    """The seed-pool score for a harvest hit, on the same scales as guiding heat.

    YouTube tags keep a score even when a single video carried them, because
    the pool still has to rank that candidate. Discovery searches use the
    Amazon scale. Signals with no heat scale get a modest fallback.
    """
    key = (source, query_type)
    if key in _UNSCORED:
        return 0
    if key == ("discovery", "top"):
        # Rank 10 earns the modest fallback cap; rank 1 stays well above 1.
        rank = min(max(score, 0), HEADLINE_RANK_FULL)
        return int(FALLBACK_CAP * rank / HEADLINE_RANK_FULL)
    if key in PROMOTION_LINEAR_SCALES:
        return max(0, min(8000, score * PROMOTION_LINEAR_SCALES[key]))
    if key == ("google", "rising"):
        if delta > 0:
            full_raw, full_rank = LOG_SCALES[key]
            return _log_rank(delta, full_raw, full_rank)
        # A later top harvest can leave score populated and delta at 0 while
        # query_type is still rising. Score that stored heat; do not invent it.
        if score > 0:
            return max(0, min(8000, score * PROMOTION_LINEAR_SCALES[("google", "top")]))
        return 0
    if key in LOG_SCALES:
        full_raw, full_rank = LOG_SCALES[key]
        return _log_rank(score, full_raw, full_rank)
    if query_type == "interest":
        return 0
    return min(FALLBACK_CAP, max(0, score))

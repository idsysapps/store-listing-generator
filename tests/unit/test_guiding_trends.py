"""Unit tests for live guiding trends taken from social and search harvests."""

from datetime import UTC, datetime, timedelta

import pytest

from store_listing.orchestration.guiding_trends import (
    RETIRE_FLOOR,
    SCORING_VERSION,
    TOP_GUIDING_TRENDS,
    GuidingHit,
    GuidingTrend,
    HarvestSignal,
    backfill_guiding_trends,
    canonical_guiding_phrase,
    decay_guiding_trend,
    ensure_guiding_trends_backfilled,
    guiding_hit_score,
    rank_after_hit,
    related_guiding_phrases,
    related_seed_queries,
    should_retire,
    top_guiding_trends,
)

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)


class TestCanonicalGuidingPhrase:
    def test_aliases_collapse_to_six_seven(self) -> None:
        assert canonical_guiding_phrase("six seven") == "six seven"
        assert canonical_guiding_phrase("six-seven") == "six seven"
        assert canonical_guiding_phrase("6 7") == "six seven"
        assert canonical_guiding_phrase("6-7") == "six seven"

    def test_a_halloween_listing_title_yields_six_seven(self) -> None:
        title = "6 7 shirt: six seven viral halloween meme design"
        assert canonical_guiding_phrase(title) == "six seven"

    def test_a_tiktok_hashtag_yields_six_seven(self) -> None:
        assert canonical_guiding_phrase("sixseven", source="tiktok") == "six seven"
        assert canonical_guiding_phrase("#sixseven", source="tiktok") == "six seven"

    def test_an_instagram_hashtag_yields_six_seven(self) -> None:
        assert canonical_guiding_phrase("sixseven", source="instagram") == "six seven"

    def test_a_reddit_post_can_yield_six_seven(self) -> None:
        assert (
            canonical_guiding_phrase("kids yelling six seven at the party", source="reddit")
            == "six seven"
        )

    def test_a_youtube_title_can_yield_six_seven(self) -> None:
        assert (
            canonical_guiding_phrase("Six Seven meme song official", source="youtube")
            == "six seven"
        )

    def test_a_bare_67_needs_merch_context(self) -> None:
        assert canonical_guiding_phrase("67", source="youtube") is None
        assert (
            canonical_guiding_phrase("67", source="youtube", context="six seven shirt")
            == "six seven"
        )
        assert canonical_guiding_phrase("67 meme shirt", source="etsy") == "six seven"

    @pytest.mark.parametrize(
        "title",
        [
            "dancing skeleton shirt for women, funny halloween gifts, tt67",
            "national park sticker, 4 x 2.67 inches",
            "gift for 67 year old dad shirt",
            "gift for mom turning 67, funny shirt",
            "67th birthday shirt",
            "family ornament for family of 2 3 4 5 6 7 8 9 10",
            "vintage welders cap made in usa - size 6 7/8",
            "toddler shirt ages 6-7 years",
        ],
    )
    def test_codes_ages_and_sizes_are_not_six_seven(self, title: str) -> None:
        assert canonical_guiding_phrase(title, source="etsy") != "six seven"

    def test_a_result_harvested_from_six_seven_keeps_its_own_phrase(self) -> None:
        assert canonical_guiding_phrase("pickleball mom", context="six seven") == "pickleball mom"

    def test_shopping_searches_are_dropped(self) -> None:
        assert canonical_guiding_phrase("coffee shops near me") is None

    def test_a_short_search_phrase_is_kept(self) -> None:
        assert canonical_guiding_phrase("new years eve shirt") == "new years eve shirt"

    def test_a_licensed_or_excluded_phrase_is_dropped(self) -> None:
        assert canonical_guiding_phrase("disney princess shirt") is None
        assert canonical_guiding_phrase("tarot reading shirt") is None

    def test_a_single_generic_word_is_dropped(self) -> None:
        assert canonical_guiding_phrase("hoodie") is None

    def test_a_video_title_without_the_meme_is_dropped(self) -> None:
        assert canonical_guiding_phrase("67 Kid - Unstoppable", source="youtube") is None


class TestGuidingHitScore:
    def test_a_weak_youtube_tag_stays_below_the_floor(self) -> None:
        assert guiding_hit_score("youtube", "hashtag", 2, 2) < RETIRE_FLOOR

    def test_a_tag_from_one_video_does_not_count(self) -> None:
        assert guiding_hit_score("youtube", "hashtag", 177, 1) == 0

    def test_a_strong_youtube_tag_counts(self) -> None:
        strong = guiding_hit_score("youtube", "hashtag", 600, 5)
        assert RETIRE_FLOOR < strong < 10000
        assert strong > guiding_hit_score("youtube", "hashtag", 60, 3)

    @pytest.mark.parametrize(
        ("source", "query_type"),
        [("google", "interest"), ("discovery", "top"), ("pinterest", "board"), ("other", "x")],
    )
    def test_unscored_signals_get_no_rank(self, source: str, query_type: str) -> None:
        assert guiding_hit_score(source, query_type, 100, 0) == 0

    def test_large_google_rises_stay_ordered(self) -> None:
        assert guiding_hit_score("google", "rising", 0, 2_000_000) > guiding_hit_score(
            "google", "rising", 0, 50_000
        )


class TestGuidingTrendRank:
    def test_a_fresh_hit_raises_or_holds_rank(self) -> None:
        first = rank_after_hit(previous=0, hit=4000, last_seen=None, now=NOW)
        again = rank_after_hit(previous=first, hit=7000, last_seen=NOW, now=NOW)
        held = rank_after_hit(previous=again, hit=3000, last_seen=NOW, now=NOW)

        assert first == 4000
        assert again == 7000
        assert held >= 3000

    def test_a_missed_harvest_decays_rank(self) -> None:
        later = NOW + timedelta(days=3)
        decayed = decay_guiding_trend(rank_score=8000, last_seen=NOW, now=later)

        assert decayed < 8000
        assert decayed > 0

    def test_a_quiet_trend_retires(self) -> None:
        quiet = NOW - timedelta(days=14)
        assert should_retire(rank_score=200, last_seen=quiet, now=NOW) is True

    def test_a_hot_recent_trend_stays_live(self) -> None:
        assert should_retire(rank_score=6000, last_seen=NOW, now=NOW) is False

    def test_a_holiday_phrase_is_not_offered_out_of_season(self) -> None:
        trends = [
            GuidingTrend(query="halloween coffee", rank_score=9000, last_seen_at=NOW),
            GuidingTrend(query="new years eve party", rank_score=4000, last_seen_at=NOW),
        ]

        chosen = top_guiding_trends(trends, now=NOW)

        assert [trend.query for trend in chosen] == ["new years eve party"]

    def test_a_teacher_shirt_is_not_treated_as_a_holiday_phrase(self) -> None:
        trends = [
            GuidingTrend(query="teacher shirt", rank_score=4000, last_seen_at=NOW),
        ]

        chosen = top_guiding_trends(trends, now=NOW)

        assert [trend.query for trend in chosen] == ["teacher shirt"]

    def test_the_hottest_live_phrases_are_offered_first(self) -> None:
        trends = [
            GuidingTrend(query="older meme", rank_score=1200, last_seen_at=NOW),
            GuidingTrend(query="six seven", rank_score=9000, last_seen_at=NOW),
            GuidingTrend(query="retired phrase", rank_score=9500, last_seen_at=NOW, retired=True),
            GuidingTrend(query="new years eve shirt", rank_score=5000, last_seen_at=NOW),
        ]

        chosen = top_guiding_trends(trends, now=NOW)

        assert [trend.query for trend in chosen] == [
            "six seven",
            "new years eve shirt",
            "older meme",
        ]
        assert len(chosen) <= TOP_GUIDING_TRENDS

    def test_a_cooled_phrase_drops_out_for_a_hotter_one(self) -> None:
        cooled_at = NOW - timedelta(days=10)
        trends = [
            GuidingTrend(query="six seven", rank_score=9000, last_seen_at=cooled_at),
            GuidingTrend(query="pickleball mom", rank_score=4500, last_seen_at=NOW),
        ]

        chosen = top_guiding_trends(trends, now=NOW, limit=1)

        assert [trend.query for trend in chosen] == ["pickleball mom"]

    def test_variants_of_one_phrase_take_one_place(self) -> None:
        trends = [
            GuidingTrend(query="new years eve shirt", rank_score=9000, last_seen_at=NOW),
            GuidingTrend(query="shirt for new years eve", rank_score=8000, last_seen_at=NOW),
            GuidingTrend(query="new years eve shirt women", rank_score=7000, last_seen_at=NOW),
            GuidingTrend(query="pickleball mom", rank_score=4000, last_seen_at=NOW),
        ]

        chosen = top_guiding_trends(trends, now=NOW)

        assert [trend.query for trend in chosen] == ["new years eve shirt", "pickleball mom"]


_NEW_YEAR_ALIAS = (
    "six seven new years countdown sweatshirt, funny number meme sweater, "
    "6 7 new years 2027 crewneck, kids new years eve party shirt, nye humor"
)


_HOT_UNRELATED: tuple[str, ...] = (
    "zion hiking shirt",
    "pickleball mom",
    "coffee lover mug",
    "garden gnome humor",
    "route sixty six",
    "funny grandma names",
    "work from home",
    "welder humor shirt",
)


def _hot_unrelated() -> list[GuidingTrend]:
    return [
        GuidingTrend(query=query, rank_score=9000 - index, last_seen_at=NOW)
        for index, query in enumerate(_HOT_UNRELATED)
    ]


class TestRelatedGuidingPhrases:
    def test_a_new_year_trigger_retrieves_six_seven_from_its_alias(self) -> None:
        trends = [
            *_hot_unrelated(),
            GuidingTrend(
                query="six seven",
                rank_score=3000,
                last_seen_at=NOW,
                aliases=(_NEW_YEAR_ALIAS,),
            ),
        ]

        chosen = related_guiding_phrases(
            trends,
            ["new years eve shirt"],
            now=NOW,
        )
        queries = [phrase["query"] for phrase in chosen]

        assert "six seven" in queries
        six_seven = next(phrase for phrase in chosen if phrase["query"] == "six seven")
        assert _NEW_YEAR_ALIAS in six_seven["aliases"]
        assert queries[:TOP_GUIDING_TRENDS] == [trend.query for trend in _hot_unrelated()]

    def test_six_seven_outside_the_top_eight_still_reaches_a_new_year_request(self) -> None:
        trends = [
            *_hot_unrelated(),
            GuidingTrend(
                query="six seven",
                rank_score=3000,
                last_seen_at=NOW,
                aliases=(_NEW_YEAR_ALIAS,),
            ),
        ]

        top = top_guiding_trends(trends, now=NOW)
        chosen = related_guiding_phrases(
            trends,
            ["2026 into 2027 meme for new year's eve"],
            now=NOW,
            seasonal=True,
        )

        assert "six seven" not in [trend.query for trend in top]
        assert "six seven" in [phrase["query"] for phrase in chosen]

    def test_an_unrelated_seed_does_not_drag_in_every_live_phrase(self) -> None:
        trends = [
            *_hot_unrelated(),
            GuidingTrend(
                query="six seven",
                rank_score=3000,
                last_seen_at=NOW,
                aliases=(_NEW_YEAR_ALIAS,),
            ),
            GuidingTrend(
                query="quiet coffee joke",
                rank_score=1200,
                last_seen_at=NOW,
            ),
        ]

        chosen = related_guiding_phrases(trends, ["baseball dad"], now=NOW)
        queries = [phrase["query"] for phrase in chosen]

        assert "six seven" not in queries
        assert "quiet coffee joke" not in queries
        assert queries == [trend.query for trend in _hot_unrelated()]

    def test_a_seasonal_brief_keeps_a_live_known_meme_without_word_overlap(self) -> None:
        trends = [
            *_hot_unrelated(),
            GuidingTrend(query="six seven", rank_score=3000, last_seen_at=NOW),
        ]

        chosen = related_guiding_phrases(
            trends,
            ["family gathering"],
            now=NOW,
            seasonal=True,
        )

        assert "six seven" in [phrase["query"] for phrase in chosen]


class TestRelatedSeedQueries:
    def test_a_new_year_request_keeps_matching_active_seeds(self) -> None:
        seeds = [
            ("new years eve shirt", "new_years_eve"),
            ("pickleball mom", None),
            ("happy new year shirt", "new_years_eve"),
        ]

        matched = related_seed_queries(seeds, "2026 into 2027 meme for new year's eve")

        assert matched == ["new years eve shirt", "happy new year shirt"]

    def test_an_unrelated_request_matches_no_new_year_seed(self) -> None:
        seeds = [("new years eve shirt", "new_years_eve"), ("pickleball mom", None)]

        assert related_seed_queries(seeds, "shirt for my daughters first baseball game") == []

    def test_a_shared_year_does_not_pull_in_an_unrelated_seed(self) -> None:
        seeds = [
            ("new years eve shirt", "new_years_eve"),
            ("senior volleyball mom shirt 2027", None),
        ]

        matched = related_seed_queries(seeds, "2026 into 2027 meme for new year's eve")

        assert matched == ["new years eve shirt"]


class _History:
    def __init__(
        self, signals: list[HarvestSignal], *, existing: int = 0, version: str | None = None
    ) -> None:
        self.signals = signals
        self.existing = existing
        self.version = version
        self.hits: list[GuidingHit] = []
        self.listed = 0
        self.replaced = 0

    def list_historic_harvest_signals(self, since: datetime) -> list[HarvestSignal]:
        self.listed += 1
        return list(self.signals)

    def replace_guiding_trends(self, hits: list[GuidingHit], version: str) -> None:
        self.replaced += 1
        self.hits = list(hits)
        self.version = version

    def guiding_trends_version(self) -> str | None:
        return self.version

    def count_guiding_trends(self) -> int:
        return self.existing


def _signal(
    query: str,
    *,
    seed: str = "funny",
    source: str = "google",
    query_type: str = "rising",
    score: int = 0,
    delta: int = 60000,
    days: int = 1,
    rejected: bool = False,
) -> HarvestSignal:
    return HarvestSignal(
        query=query,
        source_seed=seed,
        source=source,
        query_type=query_type,
        score=score,
        delta=delta,
        seen_at=NOW - timedelta(days=days),
        rejected=rejected,
    )


class TestBackfillGuidingTrends:
    def test_backfill_merges_aliases_from_existing_harvest_rows(self) -> None:
        history = _History(
            [
                _signal(
                    "6 7 shirt: six seven viral halloween meme design",
                    source="etsy",
                    query_type="search",
                    score=4,
                    delta=0,
                    days=2,
                ),
                _signal("sixseven", source="tiktok", query_type="hashtag", score=800000, delta=12),
                _signal(
                    "67 Kid - Unstoppable",
                    seed="Shin Sonic",
                    source="youtube",
                    query_type="video",
                    score=1000,
                    delta=0,
                    days=90,
                ),
            ]
        )

        result = backfill_guiding_trends(history, now=NOW)

        assert result["observed"] == 1
        assert [hit.query for hit in history.hits] == ["six seven"]
        assert history.hits[0].first_seen_at == NOW - timedelta(days=2)
        assert len(history.hits[0].aliases) == 2

    def test_backfill_keeps_the_latest_heat_for_a_phrase(self) -> None:
        history = _History(
            [
                _signal("six-seven", delta=600000),
                _signal("six seven shirt", source="amazon", query_type="search", score=2, days=20),
            ]
        )

        backfill_guiding_trends(history, now=NOW)

        assert history.hits[0].seen_at == NOW - timedelta(days=1)
        assert history.hits[0].hit_score == guiding_hit_score("google", "rising", 0, 600000)

    def test_backfill_leaves_out_weak_and_stale_phrases(self) -> None:
        history = _History(
            [
                _signal(
                    "finger family", source="youtube", query_type="hashtag", score=177, delta=1
                ),
                _signal("old phrase", days=30),
            ]
        )

        backfill_guiding_trends(history, now=NOW)

        assert history.hits == []

    def test_backfill_leaves_out_queries_curation_rejected(self) -> None:
        history = _History(
            [
                _signal("baby boomer songs", rejected=True),
                _signal("six seven shirt", rejected=True),
            ]
        )

        backfill_guiding_trends(history, now=NOW)

        assert [hit.query for hit in history.hits] == ["six seven"]

    def test_a_known_meme_found_low_in_search_results_still_counts(self) -> None:
        history = _History(
            [
                _signal(
                    "six seven countdown sweatshirt", source="etsy", query_type="search", score=1
                ),
                _signal("plain cotton tote", source="etsy", query_type="search", score=1),
            ]
        )

        backfill_guiding_trends(history, now=NOW)

        assert [hit.query for hit in history.hits] == ["six seven"]

    def test_backfill_skips_when_the_table_is_current(self) -> None:
        history = _History([_signal("six seven")], existing=3, version=SCORING_VERSION)

        assert ensure_guiding_trends_backfilled(history) is None
        assert history.listed == 0

    def test_a_table_built_with_old_scoring_is_rebuilt(self) -> None:
        history = _History([_signal("six seven")], existing=3, version=None)

        assert ensure_guiding_trends_backfilled(history) is not None
        assert history.replaced == 1
        assert history.version == SCORING_VERSION

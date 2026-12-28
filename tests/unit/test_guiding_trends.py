"""Unit tests for live guiding trends taken from social and search harvests."""

from datetime import UTC, datetime, timedelta

from store_listing.orchestration.guiding_trends import (
    TOP_GUIDING_TRENDS,
    GuidingTrend,
    HarvestSignal,
    backfill_guiding_trends,
    canonical_guiding_phrase,
    decay_guiding_trend,
    ensure_guiding_trends_backfilled,
    rank_after_hit,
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

    def test_a_short_search_phrase_is_kept(self) -> None:
        assert canonical_guiding_phrase("new years eve shirt") == "new years eve shirt"

    def test_a_licensed_or_excluded_phrase_is_dropped(self) -> None:
        assert canonical_guiding_phrase("disney princess shirt") is None
        assert canonical_guiding_phrase("tarot reading shirt") is None

    def test_a_single_generic_word_is_dropped(self) -> None:
        assert canonical_guiding_phrase("hoodie") is None

    def test_a_video_title_without_the_meme_is_dropped(self) -> None:
        assert canonical_guiding_phrase("67 Kid - Unstoppable", source="youtube") is None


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


class _History:
    def __init__(self, signals: list[HarvestSignal], *, existing: int = 0) -> None:
        self.signals = signals
        self.existing = existing
        self.observed: list[tuple[str, int, datetime, str]] = []
        self.api_calls = 0
        self.listed = 0

    def list_historic_harvest_signals(self) -> list[HarvestSignal]:
        self.listed += 1
        return list(self.signals)

    def observe_guiding_trend(
        self,
        query: str,
        *,
        hit_score: int,
        seen_at: datetime,
        source: str,
        alias: str | None = None,
    ) -> None:
        self.observed.append((query, hit_score, seen_at, source))

    def decay_and_retire_guiding_trends(self, now: datetime | None = None) -> int:
        return 0

    def count_guiding_trends(self) -> int:
        return self.existing


class TestBackfillGuidingTrends:
    def test_backfill_reads_existing_harvest_rows_and_does_not_need_live_apis(self) -> None:
        history = _History(
            [
                HarvestSignal(
                    query="6 7 shirt: six seven viral halloween meme design",
                    source_seed="viral halloween",
                    source="etsy",
                    query_type="search",
                    score=4,
                    delta=0,
                    seen_at=NOW - timedelta(days=2),
                ),
                HarvestSignal(
                    query="sixseven",
                    source_seed="funny",
                    source="tiktok",
                    query_type="hashtag",
                    score=800000,
                    delta=12,
                    seen_at=NOW - timedelta(days=1),
                ),
                HarvestSignal(
                    query="67 Kid - Unstoppable",
                    source_seed="Shin Sonic",
                    source="youtube",
                    query_type="video",
                    score=1000,
                    delta=0,
                    seen_at=NOW - timedelta(days=90),
                ),
            ]
        )

        result = backfill_guiding_trends(history, now=NOW)

        queries = [row[0] for row in history.observed]
        assert history.api_calls == 0
        assert result["observed"] == 1
        assert queries == ["six seven"]
        assert "67 Kid - Unstoppable" not in queries

    def test_backfill_keeps_the_latest_heat_for_a_phrase(self) -> None:
        history = _History(
            [
                HarvestSignal(
                    query="six seven shirt",
                    source_seed="meme",
                    source="amazon",
                    query_type="search",
                    score=2,
                    delta=0,
                    seen_at=NOW - timedelta(days=20),
                ),
                HarvestSignal(
                    query="six-seven",
                    source_seed="hoodie",
                    source="google",
                    query_type="rising",
                    score=0,
                    delta=6000,
                    seen_at=NOW - timedelta(days=1),
                ),
            ]
        )

        backfill_guiding_trends(history, now=NOW)

        latest = [row for row in history.observed if row[0] == "six seven"][-1]
        assert latest[2] == NOW - timedelta(days=1)
        assert latest[1] >= 6000

    def test_backfill_skips_when_the_table_already_has_phrases(self) -> None:
        history = _History(
            [
                HarvestSignal(
                    query="six seven",
                    source_seed="meme",
                    source="tiktok",
                    query_type="hashtag",
                    score=100,
                    delta=0,
                    seen_at=NOW,
                )
            ],
            existing=3,
        )

        result = ensure_guiding_trends_backfilled(history)

        assert result is None
        assert history.listed == 0
        assert history.observed == []

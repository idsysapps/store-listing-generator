from store_listing.orchestration.guiding_trends import guiding_hit_score
from store_listing.orchestration.promotion import (
    BRIEF_SEED_COOLDOWN_DAYS,
    CONTEXT_SEED_SCORE,
    MAX_ACTIVE_SEEDS,
    MIN_BRIEFABLE_SEEDS,
    STARTER_SEEDS,
    ActiveSeed,
    SeedCandidate,
    compute_novelty_score,
    compute_promotion_score,
    enforce_cap,
)


def candidate(
    cid: int,
    query: str,
    source: str = "google",
    query_type: str = "rising",
    score: int = 0,
    delta: int = 0,
    status: str = "pending",
) -> SeedCandidate:
    return SeedCandidate(
        id=cid,
        query=query,
        source=source,
        query_type=query_type,
        score=score,
        delta=delta,
        promotion_score=compute_promotion_score(source, query_type, score, delta),
        status=status,
    )


class TestComputePromotionScore:
    def test_a_calibrated_source_matches_the_guiding_heat(self) -> None:
        assert compute_promotion_score(
            "google", "rising", score=10, delta=250000
        ) == guiding_hit_score("google", "rising", 10, 250000)
        assert compute_promotion_score("amazon", "search", score=1, delta=0) == guiding_hit_score(
            "amazon", "search", 1, 0
        )
        assert compute_promotion_score("etsy", "search", score=1, delta=0) == guiding_hit_score(
            "etsy", "search", 1, 0
        )

    def test_larger_rises_still_outrank_smaller_ones(self) -> None:
        assert compute_promotion_score("google", "rising", score=10, delta=2_000_000) > (
            compute_promotion_score("google", "rising", score=10, delta=50_000)
        )

    def test_a_youtube_tag_gets_a_usable_score(self) -> None:
        # YouTube tag scores are small counts. The old scale divided by 100_000
        # and stored zero, so those tags never competed (issue #417).
        scored = compute_promotion_score("youtube", "hashtag", score=60, delta=3)

        assert scored > 0
        assert scored == guiding_hit_score("youtube", "hashtag", 60, 3)

    def test_a_youtube_tag_from_one_video_still_scores_for_the_pool(self) -> None:
        # Guiding trends ignore a tag seen on one video. The seed pool still
        # needs a score so the candidate can be compared.
        assert guiding_hit_score("youtube", "hashtag", 177, 1) == 0
        assert compute_promotion_score("youtube", "hashtag", score=177, delta=1) > 0

    def test_discovery_search_uses_the_amazon_scale(self) -> None:
        assert compute_promotion_score("discovery", "search", score=4, delta=0) == (
            compute_promotion_score("amazon", "search", score=4, delta=0)
        )

    def test_a_discovery_still_gets_the_existing_bonus(self) -> None:
        search = compute_promotion_score("discovery", "search", score=4, delta=0)
        novelty = compute_novelty_score("discovery", "search", score=4, delta=0)

        assert novelty > search

    def test_a_pinterest_board_uses_a_modest_fallback(self) -> None:
        board = compute_promotion_score("pinterest", "board", score=1200, delta=9)
        strong_search = compute_promotion_score("pinterest", "search", score=2000, delta=0)

        assert 0 < board <= 1500
        assert board < strong_search

    def test_a_trending_headline_uses_a_modest_fallback(self) -> None:
        # Production headline ranks are 1-10. Using that rank as the score
        # dropped the recent median from 1,500 to 5 (issue #417).
        low = compute_promotion_score("discovery", "top", score=1, delta=0)
        mid = compute_promotion_score("discovery", "top", score=5, delta=0)
        high = compute_promotion_score("discovery", "top", score=10, delta=0)
        marketplace = compute_promotion_score("amazon", "search", score=7, delta=0)

        assert 0 < low < mid < high <= 1500
        assert mid > 5
        assert high < marketplace

    def test_a_rising_row_with_top_shaped_raw_values_does_not_rescore_to_zero(self) -> None:
        # Harvest stores rising heat in delta and leaves score at 0. The
        # candidate upsert can later write top-shaped values onto a rising
        # row, so a real stored score must still rank.
        scored = compute_promotion_score("google", "rising", score=50, delta=0)

        assert scored == compute_promotion_score("google", "top", score=50, delta=0)
        assert scored > 0

    def test_a_rising_row_with_no_stored_heat_stays_zero(self) -> None:
        assert compute_promotion_score("google", "rising", score=0, delta=0) == 0

    def test_a_rising_row_with_a_real_delta_keeps_the_rising_scale(self) -> None:
        assert compute_promotion_score(
            "google", "rising", score=0, delta=250000
        ) == guiding_hit_score("google", "rising", 0, 250000)

    def test_google_interest_stays_unscored(self) -> None:
        assert compute_promotion_score("google", "interest", score=80, delta=0) == 0

    def test_amazon_bsr_riser_remains_zero_until_amazon_ingester(self) -> None:
        assert compute_promotion_score("amazon", "bsr_riser", score=80, delta=60) == 0

    def test_the_score_stays_in_range(self) -> None:
        score = compute_promotion_score("tiktok", "hashtag", score=20_000_000, delta=1)

        assert 0 <= score <= 10000


class TestContextSeedScore:
    def test_calendar_and_evergreen_seeds_use_the_mid_range_score(self) -> None:
        assert 3000 <= CONTEXT_SEED_SCORE <= 6000


class TestEnforceCap:
    def test_no_archive_when_under_cap(self) -> None:
        active = [ActiveSeed(1, "a", 10), ActiveSeed(2, "b", 20)]
        assert enforce_cap(active, incoming=2) == []

    def test_archives_lowest_when_over_cap(self) -> None:
        active = [ActiveSeed(1, "a", 10), ActiveSeed(2, "b", 20)]
        # len(active)=2 + incoming 1 = 3; max would be exceeded only if len active == cap.
        assert enforce_cap(active, incoming=2, max_active=3) == ["a"]

    def test_archives_multiple_when_far_over(self) -> None:
        active = [
            ActiveSeed(1, "lowest", 1),
            ActiveSeed(2, "mid", 50),
            ActiveSeed(3, "highest", 100),
        ]
        assert enforce_cap(active, incoming=1, max_active=2) == ["lowest", "mid"]

    def test_starting_at_cap_keeps_only_best(self) -> None:
        active = [ActiveSeed(1, "l", 5), ActiveSeed(2, "h", 99)]
        archived = enforce_cap(active, incoming=2, max_active=3)
        assert archived == ["l"]

    def test_archives_used_seeds_before_fresh_ones(self) -> None:
        # A seed that already produced a brief is dead weight; a fresh one is
        # the material the next brief batch is made of.
        active = [ActiveSeed(1, "fresh", 10), ActiveSeed(2, "used", 90)]
        archived = enforce_cap(active, incoming=0, max_active=1, briefable_ids={1})
        assert archived == ["used"]

    def test_keeps_the_briefable_reserve(self) -> None:
        # The cap may not eat the material the brief task needs (issue #192).
        active = [
            ActiveSeed(1, "low", 10),
            ActiveSeed(2, "mid", 50),
            ActiveSeed(3, "high", 100),
        ]
        archived = enforce_cap(
            active,
            incoming=0,
            max_active=1,
            briefable_ids={1, 2, 3},
            reserve=2,
        )
        assert archived == ["low"]

    def test_cap_is_soft_when_the_reserve_binds(self) -> None:
        # Starving the brief task is worse than exceeding the cap.
        active = [ActiveSeed(1, "a", 10), ActiveSeed(2, "b", 20)]
        archived = enforce_cap(
            active,
            incoming=0,
            max_active=0,
            briefable_ids={1, 2},
            reserve=2,
        )
        assert archived == []


class TestConstants:
    def test_max_active_seeds_is_two_hundred(self) -> None:
        assert MAX_ACTIVE_SEEDS == 200

    def test_min_briefable_seeds_is_thirty(self) -> None:
        assert MIN_BRIEFABLE_SEEDS == 30

    def test_brief_seed_cooldown_is_fourteen_days(self) -> None:
        assert BRIEF_SEED_COOLDOWN_DAYS == 14

    def test_starter_seeds_are_fifteen(self) -> None:
        assert len(STARTER_SEEDS) == 15

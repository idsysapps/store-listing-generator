"""Unit tests for the one-time seed-pool rescore (issue #417)."""

from store_listing.orchestration.promotion import (
    CONTEXT_SEED_SCORE,
    SEED_POOL_SCORING_VERSION,
    SeedCandidate,
    compute_novelty_score,
    ensure_seed_pool_rescored,
)


class _Pool:
    def __init__(
        self,
        *,
        version: str | None = None,
        candidates: list[SeedCandidate] | None = None,
        seeds: list[dict] | None = None,
    ) -> None:
        self.version = version
        self.candidates = candidates or []
        self.seeds = seeds or []
        self.updated_candidates: dict[int, int] = {}
        self.updated_seeds: dict[int, int] = {}

    def seed_pool_scoring_version(self) -> str | None:
        return self.version

    def set_seed_pool_scoring_version(self, version: str) -> None:
        self.version = version

    def list_pending_candidates(self) -> list[SeedCandidate]:
        return list(self.candidates)

    def update_candidate_promotion_score(self, candidate_id: int, promotion_score: int) -> None:
        self.updated_candidates[candidate_id] = promotion_score

    def list_active_seeds_for_rescore(self) -> list[dict]:
        return list(self.seeds)

    def update_active_seed_promotion_score(self, seed_id: int, promotion_score: int) -> None:
        self.updated_seeds[seed_id] = promotion_score


def _candidate() -> SeedCandidate:
    return SeedCandidate(
        id=4,
        query="funny dog shirt",
        source="amazon",
        query_type="search",
        score=3,
        delta=0,
        promotion_score=1500,
        source_seed="funny shirt",
    )


def test_rescore_rewrites_pending_candidates_from_raw_values() -> None:
    pool = _Pool(candidates=[_candidate()])

    result = ensure_seed_pool_rescored(pool)

    expected = compute_novelty_score(
        "amazon", "search", 3, 0, query="funny dog shirt", seed="funny shirt"
    )
    assert result is not None
    assert pool.updated_candidates[4] == expected
    assert pool.version == SEED_POOL_SCORING_VERSION


def test_rescore_gives_context_seeds_the_mid_range_score() -> None:
    pool = _Pool(
        seeds=[
            {
                "id": 9,
                "query": "cat lover shirt",
                "origin": "evergreen",
                "source": None,
                "query_type": None,
                "score": None,
                "delta": None,
                "source_seed": "",
                "candidate_id": None,
                "candidate_score": None,
            }
        ]
    )

    ensure_seed_pool_rescored(pool)

    assert pool.updated_seeds[9] == CONTEXT_SEED_SCORE


def test_rescore_keeps_a_rising_row_with_stored_top_heat() -> None:
    pool = _Pool(
        candidates=[
            SeedCandidate(
                id=8,
                query="risen phrase",
                source="google",
                query_type="rising",
                score=50,
                delta=0,
                promotion_score=5000,
            )
        ]
    )

    ensure_seed_pool_rescored(pool)

    assert pool.updated_candidates[8] == compute_novelty_score("google", "rising", 50, 0)
    assert pool.updated_candidates[8] > 0


def test_rescore_is_skipped_when_the_stored_version_is_current() -> None:
    pool = _Pool(version=SEED_POOL_SCORING_VERSION, candidates=[_candidate()])

    assert ensure_seed_pool_rescored(pool) is None
    assert pool.updated_candidates == {}

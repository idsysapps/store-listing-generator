"""Unit tests for retrieved trend context."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from store_listing.orchestration.trend_context import (
    DEFAULT_LIMIT,
    DEFAULT_MIN_SIMILARITY,
    TrendHit,
    heat_level,
    retrieve_trend_context,
)
from store_listing.orchestration.trend_index import FakeEmbedder, FakeTrendIndex, TrendPoint

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
TODAY = date(2026, 12, 30)


def _index_with(points: list[TrendPoint]) -> tuple[FakeTrendIndex, FakeEmbedder]:
    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    vectors = embedder.embed([point.embed_text for point in points])
    index.upsert_vectors("trends", points, vectors)
    return index, embedder


def _point(
    phrase: str,
    *,
    heat: int = 3000,
    last_seen: datetime | None = None,
    season: str | None = None,
    on_heatmap: bool = False,
    sources: tuple[str, ...] = ("amazon",),
    evidence_note: str = "",
    audience_note: str = "",
    scene_note: str = "",
) -> TrendPoint:
    seen = last_seen or NOW
    source = ", ".join(sources)
    note = evidence_note or f"seen on {source}; heat {heat}"
    return TrendPoint(
        point_id=phrase,
        phrase=phrase,
        embed_text=phrase,
        sources=sources,
        heat=heat,
        heat_at=seen,
        last_seen=seen,
        season=season,
        on_heatmap=on_heatmap,
        evidence_note=note,
        audience_note=audience_note or f"{source} shoppers looking for {phrase}",
        scene_note=scene_note or f"a {phrase} scene",
    )


def test_stale_points_are_left_out() -> None:
    index, embedder = _index_with(
        [
            _point("funny cat", last_seen=NOW - timedelta(days=20)),
            _point("funny dog"),
        ]
    )
    hits = retrieve_trend_context(
        "funny pet",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
    )
    phrases = [hit.phrase for hit in hits]
    assert "funny cat" not in phrases
    assert "funny dog" in phrases


def test_out_of_season_points_are_left_out() -> None:
    index, embedder = _index_with(
        [
            _point("halloween cat", season="halloween"),
            _point("funny cat"),
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
    )
    phrases = [hit.phrase for hit in hits]
    assert "halloween cat" not in phrases


def test_hits_below_the_similarity_floor_are_dropped() -> None:
    index, embedder = _index_with([_point("garden club"), _point("funny cat")])
    hits = retrieve_trend_context(
        "unrelated astronomy lecture",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.95,
    )
    assert hits == []


def test_ranking_blends_relevance_with_decayed_heat() -> None:
    older = NOW - timedelta(days=10)
    index, embedder = _index_with(
        [
            _point("funny cat", heat=800, last_seen=older),
            _point("funny kitten", heat=7000, last_seen=NOW),
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
        limit=2,
    )
    assert hits
    assert hits[0].phrase in {"funny cat", "funny kitten"}
    kitten = next(hit for hit in hits if hit.phrase == "funny kitten")
    cat = next((hit for hit in hits if hit.phrase == "funny cat"), None)
    if cat is not None:
        assert kitten.decayed_heat > cat.decayed_heat


def test_near_duplicates_of_the_query_are_dropped() -> None:
    index, embedder = _index_with(
        [_point("funny cat"), _point("funny cats"), _point("garden club")]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
    )
    phrases = [hit.phrase for hit in hits]
    assert "funny cat" not in phrases
    assert "funny cats" not in phrases


def test_near_duplicates_of_each_other_are_dropped() -> None:
    index, embedder = _index_with(
        [_point("garden club"), _point("garden clubs"), _point("funny cat")]
    )
    hits = retrieve_trend_context(
        "weekend hobby",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
        limit=3,
    )
    phrases = [hit.phrase for hit in hits]
    garden = [phrase for phrase in phrases if phrase.startswith("garden club")]
    assert len(garden) <= 1


def test_returns_a_few_short_phrases_with_a_heat_level() -> None:
    index, embedder = _index_with(
        [
            _point("funny dog", heat=6000),
            _point("funny hamster", heat=1200),
            _point("funny kitten", heat=400),
            _point("funny bird", heat=900),
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
        limit=2,
    )
    assert 1 <= len(hits) <= 2
    for hit in hits:
        assert isinstance(hit, TrendHit)
        assert hit.heat_level in {"high", "medium", "low"}
        assert hit.phrase == hit.phrase.strip()


def test_heat_level_bands() -> None:
    assert heat_level(6000) == "high"
    assert heat_level(1500) == "medium"
    assert heat_level(200) == "low"


def test_default_match_is_stricter_and_returns_fewer_hits() -> None:
    assert DEFAULT_LIMIT < 3
    assert DEFAULT_MIN_SIMILARITY > 0.35
    index, embedder = _index_with(
        [
            _point("funny dog"),
            _point("funny hamster"),
            _point("funny kitten"),
            _point("cat mom"),
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
    )
    assert len(hits) <= DEFAULT_LIMIT
    phrases = [hit.phrase for hit in hits]
    assert "cat mom" not in phrases


def test_off_topic_hits_are_dropped() -> None:
    index, embedder = _index_with(
        [
            _point("funny dog"),
            _point("garden club"),
            _point("taylor swift"),
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
    )
    phrases = [hit.phrase for hit in hits]
    assert "funny dog" in phrases
    assert "garden club" not in phrases
    assert "taylor swift" not in phrases


def test_retrieval_returns_one_or_two_on_topic_notes() -> None:
    index, embedder = _index_with(
        [
            _point("funny dog", heat=5000, season="new_years_eve"),
            _point("funny hamster", heat=4000),
            _point("funny kitten", heat=3500),
            _point("garden club"),
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
    )
    assert 1 <= len(hits) <= 2
    for hit in hits:
        assert hit.audience_note
        assert hit.scene_note
        assert hit.heat_level in {"high", "medium", "low"}
        assert hit.season in {None, "new_years_eve"}
        assert "garden club" not in hit.audience_note
        assert "garden club" not in hit.scene_note


def test_hits_include_source_heat_season_and_evidence_note() -> None:
    index, embedder = _index_with(
        [
            _point(
                "funny dog",
                heat=5000,
                season="new_years_eve",
                sources=("etsy", "guiding"),
                evidence_note="seen on etsy, guiding; heat 5000; season new_years_eve",
            )
        ]
    )
    hits = retrieve_trend_context(
        "funny cat",
        embedder=embedder,
        index=index,
        now=NOW,
        today=TODAY,
        min_similarity=0.0,
    )
    assert hits
    hit = hits[0]
    assert hit.phrase == "funny dog"
    assert "etsy" in hit.source
    assert hit.heat_level == "high"
    assert hit.season == "new_years_eve"
    assert "new_years_eve" in hit.evidence_note
    assert "etsy" in hit.evidence_note

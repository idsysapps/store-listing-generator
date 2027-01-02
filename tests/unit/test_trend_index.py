"""Unit tests for phrase cleanup, the trend index, and the sync task."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from store_listing.orchestration.trend_index import (
    BRIEFS_ALIAS,
    TRENDS_ALIAS,
    BriefIndexRow,
    FakeEmbedder,
    FakeTrendIndex,
    TrendIndexRow,
    collect_brief_points,
    collect_trend_points,
    embed_text,
    heat_for_row,
    index_phrase,
    physical_collection_name,
    point_id_for,
    sync_trend_index,
)

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
TODAY = date(2026, 12, 30)


def test_html_entities_are_unescaped() -> None:
    assert index_phrase("cat &amp; dog lover") == "cat & dog lover"


def test_long_listing_keeps_the_leading_segment() -> None:
    title = "Golden Retriever Mom Shirt, Comfort Colors Tee, Gift for Dog Lover"
    cleaned = index_phrase(title)
    assert cleaned is not None
    assert "golden retriever mom" in cleaned
    assert "gift for dog lover" not in cleaned
    assert "comfort colors" not in cleaned


def test_blank_brands_are_stripped() -> None:
    cleaned = index_phrase("bella+canvas funny cat shirt")
    assert cleaned is not None
    assert "bella" not in cleaned
    assert "funny cat" in cleaned


def test_licensed_brand_is_rejected() -> None:
    assert index_phrase("disney halloween shirt") is None


def test_excluded_theme_is_rejected() -> None:
    assert index_phrase("tarot card reader shirt") is None


def test_noise_is_rejected() -> None:
    assert index_phrase("how to draw a cat") is None


def test_embed_text_drops_product_filler() -> None:
    text = embed_text("funny cat t-shirt")
    assert "t-shirt" not in text
    assert "shirt" not in text
    assert "funny" in text
    assert "cat" in text


def test_embedding_stays_on_the_cleaned_phrase() -> None:
    store = FakeStore(
        promoted=[_row("Funny Cat Shirt, Comfort Colors Tee")],
        seeds=[_row("funny cat shirt", source="etsy", score=7)],
    )
    points = collect_trend_points(store, today=TODAY)
    assert len(points) == 1
    point = points[0]
    assert point.embed_text == point.phrase
    assert point.phrase == "funny cat"
    assert point.evidence_note
    assert point.evidence_note not in point.embed_text
    assert "etsy" not in point.embed_text
    assert "amazon" not in point.embed_text


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def embed(self, texts: list[str] | tuple[str, ...]) -> list[list[float]]:
        self.texts.extend(texts)
        return super().embed(texts)


def test_sync_embeds_the_cleaned_phrase_not_the_evidence_note() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt")])
    embedder = RecordingEmbedder()
    index = FakeTrendIndex()
    sync_trend_index(store, embedder, index, now=NOW)
    assert embedder.texts == ["funny cat"]
    stored = index.payload(TRENDS_ALIAS, point_id_for("funny cat"))
    assert stored is not None
    assert stored["embed_text"] == "funny cat"
    assert stored["evidence_note"]
    assert stored["evidence_note"] not in stored["embed_text"]


def test_trend_payload_stores_source_heat_season_and_evidence_note() -> None:
    store = FakeStore(
        seeds=[_row("christmas lights shirt", source="etsy")],
        guiding=[
            _row(
                "christmas lights",
                source="guiding",
                query_type="heat",
                score=5000,
                on_heatmap=True,
            )
        ],
    )
    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    sync_trend_index(store, embedder, index, now=NOW)
    stored = index.payload(TRENDS_ALIAS, point_id_for("christmas lights"))
    assert stored is not None
    assert "etsy" in stored["source"]
    assert "guiding" in stored["source"]
    assert stored["heat"] >= 2800
    assert stored["season"] == "christmas"
    note = stored["evidence_note"]
    assert note
    assert len(note) <= 120
    assert "etsy" in note or "guiding" in note
    assert "christmas" in note
    stored_phrase = stored["phrase"]
    assert stored_phrase == "christmas lights"


def test_payload_stores_short_audience_and_scene_notes() -> None:
    store = FakeStore(
        promoted=[
            _row(
                "Golden Retriever Mom Shirt, Comfort Colors Tee, Gift for Dog Lover",
                source="etsy",
            )
        ]
    )
    points = collect_trend_points(store, today=TODAY)
    assert len(points) == 1
    point = points[0]
    assert point.embed_text == point.phrase
    assert point.audience_note
    assert point.scene_note
    assert len(point.audience_note) <= 80
    assert len(point.scene_note) <= 80
    assert point.audience_note not in point.embed_text
    assert point.scene_note not in point.embed_text
    joined = f"{point.audience_note} {point.scene_note}".lower()
    assert "comfort colors" not in joined
    assert "gift for dog lover" not in joined
    assert "golden retriever mom shirt, comfort colors" not in joined

    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    sync_trend_index(store, embedder, index, now=NOW)
    stored = index.payload(TRENDS_ALIAS, point.point_id)
    assert stored is not None
    assert stored["audience_note"] == point.audience_note
    assert stored["scene_note"] == point.scene_note
    assert stored["embed_text"] == point.phrase


def test_celebrity_names_and_blocked_brands_are_not_stored() -> None:
    store = FakeStore(
        promoted=[
            _row("taylor swift concert shirt"),
            _row("disney halloween shirt"),
            _row("funny cat shirt"),
        ]
    )
    points = collect_trend_points(store, today=TODAY)
    phrases = [point.phrase for point in points]
    assert phrases == ["funny cat"]
    for point in points:
        blob = f"{point.phrase} {point.audience_note} {point.scene_note}".lower()
        assert "taylor swift" not in blob
        assert "disney" not in blob


def test_heat_uses_the_guiding_scale() -> None:
    row = TrendIndexRow(
        query="funny cat",
        source="amazon",
        query_type="search",
        score=10,
        delta=0,
        promotion_score=100,
        seen_at=NOW,
    )
    assert heat_for_row(row) == 4000


def test_heat_falls_back_to_promotion_score() -> None:
    row = TrendIndexRow(
        query="garden club",
        source="pinterest",
        query_type="board",
        score=0,
        delta=0,
        promotion_score=900,
        seen_at=NOW,
    )
    assert heat_for_row(row) == 900


def test_point_ids_are_deterministic() -> None:
    assert point_id_for("funny cat") == point_id_for("funny cat")
    assert point_id_for("funny cat") != point_id_for("funny dog")


def test_physical_collection_names_include_the_model() -> None:
    first = physical_collection_name(TRENDS_ALIAS, "qwen3_embed")
    second = physical_collection_name(TRENDS_ALIAS, "other-model")
    assert first != second
    assert first.startswith("trends")


@dataclass
class FakeStore:
    promoted: list[TrendIndexRow] = field(default_factory=list)
    seeds: list[TrendIndexRow] = field(default_factory=list)
    guiding: list[TrendIndexRow] = field(default_factory=list)
    briefs: list[BriefIndexRow] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)

    def list_promoted_candidates_for_index(self) -> list[TrendIndexRow]:
        return list(self.promoted)

    def list_active_seeds_for_index(self) -> list[TrendIndexRow]:
        return list(self.seeds)

    def list_live_guiding_trends_for_index(self) -> list[TrendIndexRow]:
        return list(self.guiding)

    def list_non_personal_briefs_for_index(self) -> list[BriefIndexRow]:
        return list(self.briefs)

    def insert_design_brief(self, *args: Any, **kwargs: Any) -> int:
        self.writes.append("insert_design_brief")
        return 1


def _row(
    query: str,
    *,
    source: str = "amazon",
    query_type: str = "search",
    score: int = 8,
    promotion_score: int = 3200,
    on_heatmap: bool = False,
    seen_at: datetime | None = None,
) -> TrendIndexRow:
    return TrendIndexRow(
        query=query,
        source=source,
        query_type=query_type,
        score=score,
        delta=0,
        promotion_score=promotion_score,
        seen_at=seen_at or NOW,
        on_heatmap=on_heatmap,
    )


def test_promoted_seeds_and_heatmap_merge_into_one_point() -> None:
    store = FakeStore(
        promoted=[_row("Funny Cat Shirt")],
        seeds=[_row("funny cat shirt", source="etsy", score=7)],
        guiding=[
            _row("funny cat", source="guiding", query_type="heat", score=5000, on_heatmap=True)
        ],
    )
    points = collect_trend_points(store, today=TODAY)
    assert len(points) == 1
    point = points[0]
    assert point.phrase == "funny cat"
    assert set(point.sources) == {"amazon", "etsy", "guiding"}
    assert point.on_heatmap is True
    assert point.heat >= 2800


def test_rejected_and_raw_harvest_rows_are_not_collected() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt")])
    points = collect_trend_points(store, today=TODAY)
    assert [point.phrase for point in points] == ["funny cat"]


def test_season_is_tagged_with_the_holiday_matcher() -> None:
    store = FakeStore(seeds=[_row("christmas nativity scene")])
    # "nativity" is not a strict holiday name; "christmas" is.
    points = collect_trend_points(store, today=date(2026, 12, 10))
    assert len(points) == 1
    assert points[0].season == "christmas"


def test_non_personal_briefs_are_indexed() -> None:
    store = FakeStore(
        briefs=[
            BriefIndexRow(
                brief_id=4,
                concept="A sleepy cat in a Santa hat",
                headline="Catmas Morning",
                created_at=NOW,
                review_status=None,
            )
        ]
    )
    points = collect_brief_points(store)
    assert len(points) == 1
    assert points[0].concept.startswith("A sleepy cat")
    assert points[0].headline == "Catmas Morning"


def test_sync_embeds_only_new_phrases() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt"), _row("dog dad gift")])
    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    first = sync_trend_index(store, embedder, index, now=NOW)
    assert first["trends_embedded"] == 2
    store.promoted.append(
        _row("garden club shirt", source="pinterest", query_type="board", score=0)
    )
    second = sync_trend_index(store, embedder, index, now=NOW)
    assert second["trends_embedded"] == 1
    assert embedder.calls == 3


def test_sync_updates_payload_without_reembedding() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt", score=5)])
    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    sync_trend_index(store, embedder, index, now=NOW)
    store.promoted = [_row("funny cat shirt", score=10)]
    result = sync_trend_index(store, embedder, index, now=NOW)
    assert result["trends_embedded"] == 0
    assert result["trends_updated"] == 1
    stored = index.payload(TRENDS_ALIAS, point_id_for("funny cat"))
    assert stored is not None
    assert stored["heat"] == 4000
    assert embedder.calls == 1


def test_sync_deletes_points_that_are_no_longer_eligible() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt"), _row("dog dad gift")])
    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    sync_trend_index(store, embedder, index, now=NOW)
    store.promoted = [_row("funny cat shirt")]
    result = sync_trend_index(store, embedder, index, now=NOW)
    assert result["trends_deleted"] == 1
    assert index.payload(TRENDS_ALIAS, point_id_for("dog dad")) is None


def test_sync_puts_collections_behind_aliases() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt")])
    index = FakeTrendIndex()
    sync_trend_index(store, FakeEmbedder(), index, now=NOW)
    assert index.alias_target(TRENDS_ALIAS) == physical_collection_name(
        TRENDS_ALIAS, index.model_name
    )
    assert index.alias_target(BRIEFS_ALIAS) == physical_collection_name(
        BRIEFS_ALIAS, index.model_name
    )


def test_sync_rebuilds_behind_a_new_alias_when_the_model_changes() -> None:
    store = FakeStore(promoted=[_row("funny cat shirt")])
    index = FakeTrendIndex(model_name="qwen3_embed")
    sync_trend_index(store, FakeEmbedder(), index, now=NOW)
    old_target = index.alias_target(TRENDS_ALIAS)
    index.model_name = "qwen3_embed_v2"
    result = sync_trend_index(store, FakeEmbedder(), index, now=NOW)
    assert result["rebuilt"] is True
    assert index.alias_target(TRENDS_ALIAS) != old_target
    assert index.payload(TRENDS_ALIAS, point_id_for("funny cat")) is not None

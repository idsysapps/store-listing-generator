"""Integration: the Qdrant index stores and retrieves a cleaned phrase."""

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

from store_listing.orchestration.trend_context import retrieve_trend_context
from store_listing.orchestration.trend_index import (
    FakeEmbedder,
    QdrantTrendIndex,
    TrendPoint,
    point_id_for,
    qdrant_configured,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("QDRANT_URL"),
    reason="QDRANT_URL is not set",
)

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


def test_qdrant_round_trip_returns_a_related_phrase() -> None:
    if not qdrant_configured():
        pytest.skip("Qdrant is not configured")
    embedder = FakeEmbedder()
    index = QdrantTrendIndex(url=os.environ["QDRANT_URL"], model_name="fake-embed")
    index.ensure_ready(embedder.dimension)
    point = TrendPoint(
        point_id=point_id_for("funny cat"),
        phrase="funny cat",
        embed_text="funny cat",
        sources=("amazon",),
        heat=4000,
        heat_at=NOW,
        last_seen=NOW,
        season=None,
        on_heatmap=True,
        evidence_note="seen on amazon; heat 4000; evergreen; live heatmap",
    )
    index.replace_collection("trends", [point], embedder.embed(["funny cat"]))
    hits = retrieve_trend_context(
        "funny kitten",
        embedder=embedder,
        index=index,
        now=NOW,
        today=NOW.date(),
        min_similarity=0.0,
    )
    assert any(hit.phrase == "funny cat" for hit in hits)

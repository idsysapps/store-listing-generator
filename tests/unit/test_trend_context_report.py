"""Unit tests for the read-only trend context report."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from store_listing.orchestration.trend_context import TrendHit
from store_listing.orchestration.trend_context_report import (
    copies_listing_title,
    paired_eval_prompts,
    render_context,
    run_report,
)
from store_listing.orchestration.trend_index import FakeEmbedder, FakeTrendIndex, TrendPoint

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


def _hit(
    phrase: str = "cat mom",
    *,
    heat_level: str = "high",
    season: str | None = "christmas",
    source: str = "etsy",
    evidence_note: str = "seen on etsy; heat 4000; season christmas",
) -> TrendHit:
    return TrendHit(
        phrase=phrase,
        heat_level=heat_level,
        similarity=0.8,
        decayed_heat=4000,
        score=0.7,
        source=source,
        season=season,
        evidence_note=evidence_note,
    )


def test_render_context_lists_phrases_and_heat() -> None:
    text = render_context("funny cat", [_hit()])
    assert "funny cat" in text
    assert "cat mom" in text
    assert "high" in text
    assert "christmas" in text
    assert "seen on etsy" in text


def test_paired_prompts_add_context_only_on_one_side() -> None:
    without_context, with_context = paired_eval_prompts(
        seed_query="funny cat",
        related=[_hit()],
        today=NOW.date(),
    )
    without_user = without_context[1]["content"]
    with_user = with_context[1]["content"]
    assert "cat mom" not in without_user
    assert "cat mom" in with_user
    assert (
        "never to copy" in with_context[0]["content"].lower()
        or "do not copy" in with_context[0]["content"].lower()
    )


def test_eval_prompt_gives_a_labeled_note_for_each_hit() -> None:
    _without_context, with_context = paired_eval_prompts(
        seed_query="funny cat",
        related=[_hit()],
        today=NOW.date(),
    )
    user = with_context[1]["content"]
    system = with_context[0]["content"].lower()
    assert '"phrase": "cat mom"' in user or '"phrase":"cat mom"' in user
    assert "high" in user
    assert "christmas" in user
    assert "seen on etsy" in user
    assert "evidence" in user.lower()
    assert "treat" in system and "evidence" in system
    assert "do not copy" in system or "never copy" in system


def test_copies_listing_title_detects_a_long_etsy_phrase() -> None:
    listing = "golden retriever mom shirt comfort colors tee gift for dog lover"
    assert copies_listing_title("Golden Retriever Mom Shirt Comfort Colors", [listing])
    assert not copies_listing_title("A dog waiting by the kitchen door", [listing])


def test_report_does_not_write_briefs() -> None:
    db = MagicMock()
    db.list_briefable_seeds.return_value = []
    db.list_active_seeds_for_index.return_value = []
    db.list_promoted_candidates_for_index.return_value = []
    db.list_live_guiding_trends_for_index.return_value = []
    db.list_non_personal_briefs_for_index.return_value = []
    db.insert_design_brief.side_effect = AssertionError("report must not write")

    index = FakeTrendIndex()
    result = run_report(
        db,
        embedder=FakeEmbedder(),
        index=index,
        llm_completions=None,
        model="",
        generate=False,
        now=NOW,
    )
    assert result["wrote"] is False
    db.insert_design_brief.assert_not_called()
    db.update_brief_confidence.assert_not_called()


def test_report_prints_retrieved_context_for_current_seeds() -> None:
    seed = MagicMock()
    seed.query = "funny cat"
    seed.active_seed_id = 1
    db = MagicMock()
    db.list_briefable_seeds.return_value = [seed]
    db.list_active_seeds_for_index.return_value = []
    db.list_promoted_candidates_for_index.return_value = []
    db.list_live_guiding_trends_for_index.return_value = []
    db.list_non_personal_briefs_for_index.return_value = []

    embedder = FakeEmbedder()
    index = FakeTrendIndex()
    point = TrendPoint(
        point_id="cat-mom",
        phrase="cat mom",
        embed_text="cat mom",
        sources=("etsy",),
        heat=4000,
        heat_at=NOW,
        last_seen=NOW,
        season=None,
        on_heatmap=False,
        evidence_note="seen on etsy; heat 4000; evergreen",
    )
    index.upsert_vectors("trends", [point], embedder.embed(["cat mom"]))

    printed: list[str] = []
    result = run_report(
        db,
        embedder=embedder,
        index=index,
        llm_completions=None,
        model="",
        generate=False,
        now=NOW,
        printer=printed.append,
    )
    assert result["seeds"] == 1
    assert any("funny cat" in line for line in printed)

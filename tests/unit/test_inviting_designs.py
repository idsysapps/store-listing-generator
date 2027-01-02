"""Welcoming designs: mood, carriers, garments and merged trends (issue #423)."""

from __future__ import annotations

import json
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from store_listing.orchestration.copy_review import review_batch_copy
from store_listing.orchestration.design_briefs import (
    DesignBrief,
    plan_batch_text_integration,
    spread_garment_colours,
    system_prompt,
)
from store_listing.orchestration.design_palette import palette_for
from store_listing.orchestration.design_quality import (
    MIN_TEXT_CONTRAST,
    contrast_ratio,
    garment_hex,
)
from store_listing.orchestration.design_silhouettes import (
    apply_silhouette,
    reading_order,
    silhouette_rules,
)
from store_listing.orchestration.image_generation import build_flux_prompt
from store_listing.orchestration.text_integration import (
    PlannedText,
    TextPlan,
    check_text_plan_fit,
)


def _brief(**overrides: Any) -> DesignBrief:
    fields: dict[str, Any] = {
        "concept": "Proud sourdough baker",
        "product_type": "dtf_apparel",
        "specific_products": ["t-shirt"],
        "audience": "home bakers",
        "visual_style": "bold",
        "confidence": 80,
        "reasoning": "trending",
        "source_seed_ids": [1],
        "layout_type": "emblem",
        "copy_mode": "caption",
        "headline_text": "Rise Up",
        "scene_description": "a jar of bubbly sourdough starter overflowing",
    }
    fields.update(overrides)
    return DesignBrief(**fields)


def _llm(answer: dict[str, Any]) -> MagicMock:
    choice = MagicMock()
    choice.message.content = json.dumps(answer)
    raw = MagicMock()
    raw.headers = {}
    raw.parse.return_value = MagicMock(choices=[choice])
    llm = MagicMock()
    llm.with_raw_response.create.return_value = raw
    return llm


def _shirt(colour: str, cost: float = 2.39, name: str = "Core Adult") -> dict[str, Any]:
    return {
        "external_id": f"{name}-{colour}",
        "name": name,
        "brand": "Port & Company",
        "substrate_type": "t-shirt",
        "color": colour,
        "unit_cost": cost,
        "product_type": ["dtf_apparel"],
    }


class TestMood:
    def test_the_writer_is_asked_for_welcoming_scenes(self) -> None:
        prompt = system_prompt(["dtf_apparel"])

        assert "cheerful" in prompt
        assert "welcoming" in prompt
        assert "reverent" in prompt

    def test_the_example_answer_has_a_colourful_ink(self) -> None:
        prompt = system_prompt(["dtf_apparel"])

        assert '"font_color": "#000000"' not in prompt
        assert "light highlights and lines" not in prompt

    def test_a_devotional_design_is_drawn_reverently(self) -> None:
        brief = _brief(
            concept="Our Lady of Guadalupe",
            headline_text="Pray For Us",
            scene_description="roses gathered around a rosary",
            style_preset="art_nouveau",
        )

        prompt = build_flux_prompt(brief)

        assert "reverent" in prompt
        assert "cheerful" not in prompt

    def test_a_stored_muted_scene_is_drawn_bright(self) -> None:
        brief = _brief(
            style_preset="riso_two_color",
            scene_description="a mountain peak in muted earth tones with distressed texture",
        )

        prompt = build_flux_prompt(brief).lower()

        assert "muted" not in prompt
        assert "distressed" not in prompt
        assert "mountain peak" in prompt


class TestLivelyLayouts:
    def test_layouts_ask_for_lively_subjects(self) -> None:
        rules = silhouette_rules().lower()

        assert "lively" in rules
        assert "still horizontal row" not in rules
        assert "nothing has to be happening" not in rules
        assert "ordinary object" not in rules

    def test_the_pun_picture_is_not_called_ordinary(self) -> None:
        prompt = build_flux_prompt(apply_silhouette(_brief(tagline_text="Again"), "pun_frame"))

        assert "ordinary" not in prompt


class TestHeadstones:
    _PLAN: ClassVar[dict[str, Any]] = {
        "plans": [
            {
                "brief": 1,
                "method": "carved",
                "carrier": "headstone",
                "surface": "stone",
                "carrier_description": "a blank weathered stone surface",
                "scene_description": "a jar beside a blank weathered stone headstone",
                "alternatives": [{"method": "carved", "carrier": "none"}],
            }
        ]
    }

    def test_an_unrelated_headstone_is_flagged(self) -> None:
        entries = [{"concept": "Proud sourdough baker", "scene": "a jar of starter"}]
        plan = TextPlan(method="carved", carrier="headstone", surface="stone")

        issues = check_text_plan_fit(entries, {1: PlannedText(plan=plan)})

        assert any("headstone" in issue for issue in issues)

    def test_an_unrelated_headstone_is_left_out(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_TEXT_PLAN", "true")
        brief = _brief()

        planned = plan_batch_text_integration(_llm(self._PLAN), "model", [brief])[0]

        assert planned.scene_description == brief.scene_description
        assert planned.text_plan is not None
        assert planned.text_plan.carrier == "none"
        assert planned.text_plan.method != "carved"

    def test_a_graveyard_design_keeps_its_headstone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_TEXT_PLAN", "true")
        brief = _brief(concept="Halloween graveyard caretaker")

        planned = plan_batch_text_integration(_llm(self._PLAN), "model", [brief])[0]

        assert planned.text_plan is not None
        assert planned.text_plan.carrier == "headstone"


class TestGarmentSpread:
    def test_a_batch_uses_every_offered_colour(self) -> None:
        catalog = [_shirt(c) for c in ("Jet Black", "Dark Heather", "White")]
        briefs = [_brief(recommended_materials=[catalog[0]]) for _ in range(6)]

        spread = spread_garment_colours(briefs, catalog)

        colours = [brief.garment_color for brief in spread]
        assert colours[0] == "Jet Black"
        assert all(colours.count(shirt["color"]) == 2 for shirt in catalog)

    def test_only_the_same_garment_at_the_same_cost_is_swapped_in(self) -> None:
        black = _shirt("Jet Black")
        catalog = [black, _shirt("White", cost=6.0), _shirt("Navy", name="Youth Tee")]
        briefs = [_brief(recommended_materials=[black]) for _ in range(3)]

        assert spread_garment_colours(briefs, catalog) == briefs

    def test_a_brief_without_a_garment_is_left_alone(self) -> None:
        assert spread_garment_colours([_brief()], [_shirt("White")]) == [_brief()]

    @pytest.mark.parametrize("garment", ("Carolina Blue Mist", "True Celadon", "Cherry Blossom"))
    def test_tinted_garments_get_saturated_readable_ink(self, garment: str) -> None:
        for index in range(30):
            brief = _brief(concept=f"garden club {index}", recommended_materials=[_shirt(garment)])
            for ink in palette_for(brief).inks:
                channels = [int(ink[i : i + 2], 16) for i in (1, 3, 5)]
                assert max(channels) - min(channels) >= 90, ink
                assert contrast_ratio(ink, garment_hex(garment)) >= MIN_TEXT_CONTRAST, ink


class TestMergedTrends:
    def _lockup(self) -> DesignBrief:
        return apply_silhouette(
            _brief(
                concept="New year six seven countdown",
                kicker_text="Ring in",
                headline_text="Six Seven",
                tagline_text="tonight",
                scene_description="two party poppers bursting",
            ),
            "vintage_stack",
        )

    def test_the_rewritten_words_keep_the_merged_trend(self) -> None:
        llm = _llm({"options": ["Midnight looks good on me", "Six seven all night long"]})

        kept, _ = review_batch_copy(
            llm, "model", [self._lockup()], seeds={1: "new years eve"}, trends=["six seven"]
        )

        assert " ".join(reading_order(kept[0])) == "Six seven all night long"
        prompt = json.dumps(llm.with_raw_response.create.call_args_list[0].kwargs["messages"])
        assert "Keep the trending phrase 'six seven'" in prompt

    def test_the_draft_stays_when_no_rewrite_keeps_the_trend(self) -> None:
        brief = self._lockup()

        kept, _ = review_batch_copy(
            _llm({"options": ["Midnight looks good on me"]}),
            "model",
            [brief],
            trends=["six seven"],
        )

        assert reading_order(kept[0]) == reading_order(brief)

    def test_a_trend_the_brief_did_not_use_is_not_forced_in(self) -> None:
        kept, _ = review_batch_copy(
            _llm({"options": ["Midnight looks good on me"]}),
            "model",
            [self._lockup()],
            trends=["cozy season"],
        )

        assert " ".join(reading_order(kept[0])) == "Midnight looks good on me"

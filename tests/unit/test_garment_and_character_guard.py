"""Every generated DTF brief gets a garment, and licensed characters stay out."""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from unittest.mock import MagicMock

import pytest

from store_listing.orchestration.brand_guard import licensed_brand
from store_listing.orchestration.design_briefs import (
    BriefableCandidate,
    DesignBrief,
    generate_design_briefs,
    spread_garment_colours,
)


def _brief(**overrides: Any) -> DesignBrief:
    fields: dict[str, Any] = {
        "concept": "Patient angler",
        "product_type": "dtf_apparel",
        "specific_products": ["t-shirt"],
        "audience": "anglers",
        "visual_style": "bold",
        "confidence": 80,
        "reasoning": "trending",
        "source_seed_ids": [1],
        "layout_type": "text_only",
        "copy_mode": "caption",
        "headline_text": "Reel Calm",
    }
    fields.update(overrides)
    return DesignBrief(**fields)


def _garment(colour: str, substrate: str = "t-shirt", **extra: Any) -> dict[str, Any]:
    return {
        "external_id": f"{substrate}-{colour}",
        "name": f"Core {substrate}",
        "brand": "Port & Company",
        "substrate_type": substrate,
        "color": colour,
        "unit_cost": 2.39,
        "product_type": ["dtf_apparel"],
        **extra,
    }


class TestMissingGarments:
    def test_briefs_without_a_garment_share_the_offered_colours(self) -> None:
        catalog = [_garment("Dark Heather"), _garment("Jet Black")]
        briefs = [_brief(recommended_materials=[catalog[0]]), _brief(), _brief(), _brief()]

        colours = [brief.garment_color for brief in spread_garment_colours(briefs, catalog)]

        assert colours.count("Dark Heather") == 2
        assert colours.count("Jet Black") == 2

    def test_a_chosen_garment_is_kept_when_an_earlier_brief_has_none(self) -> None:
        catalog = [_garment("Dark Heather"), _garment("Jet Black")]
        briefs = [_brief(), _brief(recommended_materials=[catalog[0]])]

        spread = spread_garment_colours(briefs, catalog)

        assert [brief.garment_color for brief in spread] == ["Jet Black", "Dark Heather"]

    def test_the_garment_matches_the_product(self) -> None:
        catalog = [_garment("Navy", "hoodie"), _garment("Jet Black")]

        spread = spread_garment_colours([_brief(), _brief(specific_products=["hoodie"])], catalog)

        assert [brief.garment_color for brief in spread] == ["Jet Black", "Navy"]

    def test_no_garment_is_forced_when_none_fits(self) -> None:
        brief = _brief(specific_products=["tote bag"])

        assert spread_garment_colours([brief], [_garment("Jet Black")]) == [brief]

    def test_personal_briefs_are_left_alone(self) -> None:
        brief = _brief(personal_use=True)

        assert spread_garment_colours([brief], [_garment("Jet Black")]) == [brief]


def _seed(seed_id: int, query: str) -> BriefableCandidate:
    return BriefableCandidate(
        active_seed_id=seed_id,
        query=query,
        source="google",
        query_type="rising",
        score=100,
        delta=50,
        promotion_score=100,
        product_tags=["dtf_apparel"],
    )


def _answer(concept: str, scene: str, slot: int = 1) -> dict[str, Any]:
    return {
        "brief": slot,
        "concept": concept,
        "product_type": "dtf_apparel",
        "confidence": 80,
        "source_seed_ids": [1],
        "layout_type": "auto",
        "copy_mode": "caption",
        "kicker_text": "Keep",
        "headline_text": "Buzzing" if slot == 1 else "Glowing",
        "tagline_text": "Along",
        "scene_description": scene,
    }


def _run(seeds: list[BriefableCandidate], answers: list[dict[str, Any]]):
    db = MagicMock()
    db.list_briefable_seeds.return_value = seeds
    db.list_active_materials.return_value = []
    db.list_recent_brief_concepts.return_value = []
    db.insert_design_brief.return_value = 1
    choice = MagicMock()
    choice.message.content = json.dumps({"briefs": answers})
    raw = MagicMock()
    raw.headers = {}
    raw.parse.return_value = MagicMock(choices=[choice])
    llm = MagicMock()
    llm.with_raw_response.create.return_value = raw
    generate_design_briefs(db, llm, "test-model", today=date(2026, 8, 12))
    return db, llm


class TestLicensedCharacters:
    @pytest.fixture(autouse=True)
    def _one_pass(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("store_listing.orchestration.design_briefs.MIN_EVERGREEN_BRIEFS", 0)
        monkeypatch.setattr(
            "store_listing.orchestration.design_briefs.get_upcoming_events", lambda _today: []
        )

    @pytest.mark.parametrize(
        "text",
        (
            "rudolph the red nosed reindeer",
            "rudolf the reindeer",
            "era_rodolfo_el_reno",
            "red-nosed reindeer shirt",
            "the little reindeer with the glowing nose saves the night",
            "a reindeer with an oversized glowing red nose pulling a sleigh",
        ),
    )
    def test_rudolph_is_recognised(self, text: str) -> None:
        assert licensed_brand(text)

    @pytest.mark.parametrize(
        "text",
        (
            "a reindeer in a red scarf",
            "reindeer pulling a sleigh through snow",
            "Rodolfo Garcia",
            "a clown with a red nose",
        ),
    )
    def test_ordinary_reindeer_and_names_pass(self, text: str) -> None:
        assert licensed_brand(text) is None

    def test_a_licensed_seed_never_reaches_the_writer(self) -> None:
        _, llm = _run(
            [_seed(1, "beekeeping shirt"), _seed(2, "rudolph the red nosed reindeer")],
            [_answer("Weekend beekeeper", "a honeybee hauling an oversized honeycomb")],
        )

        prompt = json.dumps(llm.with_raw_response.create.call_args_list[0].kwargs["messages"])
        assert "beekeeping" in prompt
        assert "rudolph" not in prompt.lower()

    def test_a_batch_of_only_licensed_seeds_is_skipped(self) -> None:
        db, llm = _run([_seed(2, "rudolph the red nosed reindeer")], [])

        llm.with_raw_response.create.assert_not_called()
        db.insert_design_brief.assert_not_called()

    def test_a_brief_that_depicts_the_character_is_dropped(self) -> None:
        db, _ = _run(
            [_seed(1, "beekeeping shirt")],
            [
                _answer("Weekend beekeeper", "a honeybee hauling an oversized honeycomb"),
                _answer("Guiding the sleigh", "a reindeer with a glowing red nose", slot=2),
            ],
        )

        concepts = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
        assert concepts == ["Weekend beekeeper"]

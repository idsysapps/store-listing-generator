"""Unit tests for LLM-driven design brief generation."""

import json
import logging
import re
from datetime import date
from typing import Any
from unittest.mock import MagicMock

import pytest

from store_listing.orchestration.brief_prompts import SEASONAL_WORDS
from store_listing.orchestration.design_briefs import (
    BriefableCandidate,
    DesignBrief,
    _drop_repeated_concepts,
    assign_batch_devices,
    assign_batch_templates,
    build_brief_prompt,
    generate_design_briefs,
    parse_brief_response,
    read_brief_response,
    rewrite_lettered_brief,
    screen_scene,
)
from store_listing.orchestration.idea_devices import DEVICE_IDS
from store_listing.orchestration.typography import family_for_voice


def _briefable(
    active_seed_id: int,
    query: str,
    source: str = "google",
    query_type: str = "rising",
    score: int = 100,
    delta: int = 5000,
    product_tags: list[str] | None = None,
) -> BriefableCandidate:
    return BriefableCandidate(
        active_seed_id=active_seed_id,
        query=query,
        source=source,
        query_type=query_type,
        score=score,
        delta=delta,
        promotion_score=5000,
        product_tags=product_tags or [],
    )


class TestBuildBriefPrompt:
    def test_the_prompt_does_not_let_the_model_pick_the_geometry(self) -> None:
        # The model used to answer text_top every time, and the batch came
        # back as one silhouette (issue #238).
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"]
        layout = system.split("COMMERCIAL SILHOUETTE")[0]
        assert "'auto'" in system
        assert "text_top" not in system
        assert "badge" not in layout
        assert "stack_side" not in system

    def test_the_prompt_asks_for_print_artwork_not_a_product_photo(self) -> None:
        # A scene that describes a garment or a mug is rendered as a mockup, and
        # a mockup is not a printable file (issue #188).
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"].lower()
        assert "print artwork" in system
        assert "not a photo of a product" in system

    def test_the_prompt_asks_for_a_headline_in_words(self) -> None:
        # The headline is drawn with a font, and the font has no emoji.
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        assert "no emoji" in messages[0]["content"].lower()

    def test_the_prompt_says_the_concept_is_not_the_product(self) -> None:
        # A concept that names the product ends up in the image prompt and the
        # model draws the product instead of the design (issue #195).
        messages = build_brief_prompt(
            candidates=[_briefable(1, "halloween tote")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"].lower()
        assert "not the product" in system
        assert "a concept that names the product" in system

    def test_the_prompt_says_the_scene_never_names_the_product(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "halloween tote")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"].lower()
        assert "never mention a bag" in system

    def test_the_prompt_offers_a_typography_only_layout(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        assert "text_only" in messages[0]["content"]

    def test_returns_system_and_user_messages(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[{"name": "halloween", "days_until": 10}],
            today=date(2026, 10, 21),
        )

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_user_message_contains_seed_data(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(42, "dad jokes shirt", source="amazon")],
            context=[],
            today=date(2026, 10, 21),
        )

        user_data = json.loads(messages[1]["content"])
        assert "amazon" in user_data["signals_by_source"]
        seeds = user_data["signals_by_source"]["amazon"]
        assert len(seeds) == 1
        assert seeds[0]["id"] == 42
        assert seeds[0]["query"] == "dad jokes shirt"

    def test_groups_seeds_by_source(self) -> None:
        messages = build_brief_prompt(
            candidates=[
                _briefable(1, "dad jokes shirt", source="amazon"),
                _briefable(2, "dad jokes 2026", source="google"),
                _briefable(3, "funny mugs", source="amazon"),
            ],
            context=[],
            today=date(2026, 10, 21),
        )

        user_data = json.loads(messages[1]["content"])
        assert len(user_data["signals_by_source"]["amazon"]) == 2
        assert len(user_data["signals_by_source"]["google"]) == 1

    def test_includes_date_and_context(self) -> None:
        messages = build_brief_prompt(
            candidates=[],
            context=[{"name": "halloween", "days_until": 5}],
            today=date(2026, 10, 26),
        )

        user_data = json.loads(messages[1]["content"])
        assert user_data["date"] == "2026-10-26"
        assert user_data["upcoming_events"][0]["name"] == "halloween"

    def test_includes_top_guiding_trends_beside_the_seed_mix(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "new years eve shirt")],
            context=[],
            today=date(2026, 12, 28),
            guiding_trends=[
                {"query": "six seven", "rank_score": 9000},
                {"query": "pickleball mom", "rank_score": 4000},
            ],
        )

        user_data = json.loads(messages[1]["content"])
        system = messages[0]["content"].lower()
        assert user_data["guiding_trends"][0]["query"] == "six seven"
        assert "merge" in system
        assert "keep the seed" not in system
        assert "do not replace" not in system
        assert "guiding" in system

    def test_related_guiding_aliases_appear_beside_the_seed_mix(self) -> None:
        alias = (
            "six seven new years countdown sweatshirt, funny number meme sweater, "
            "6 7 new years 2027 crewneck"
        )
        messages = build_brief_prompt(
            candidates=[_briefable(1, "new years eve shirt")],
            context=[{"name": "new_years_eve", "days_until": 1}],
            today=date(2026, 12, 30),
            guiding_trends=[
                {
                    "query": "six seven",
                    "rank_score": 3000,
                    "aliases": [alias],
                }
            ],
        )

        user_data = json.loads(messages[1]["content"])
        trend = user_data["guiding_trends"][0]
        assert trend["query"] == "six seven"
        assert alias in trend["aliases"]

    def test_includes_product_tags_per_seed(self) -> None:
        messages = build_brief_prompt(
            candidates=[
                _briefable(1, "dad jokes shirt", product_tags=["dtf_apparel"]),
            ],
            context=[],
            today=date(2026, 10, 21),
        )

        user_data = json.loads(messages[1]["content"])
        source_seeds = user_data["signals_by_source"]["google"]
        assert source_seeds[0]["product_tags"] == ["dtf_apparel"]

    def test_respects_max_seeds_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MAX_SEEDS_PER_BRIEF", 2)

        candidates = [
            _briefable(1, "a"),
            _briefable(2, "b"),
            _briefable(3, "c"),
        ]
        messages = build_brief_prompt(candidates, context=[], today=date(2026, 10, 21))

        user_data = json.loads(messages[1]["content"])
        total = sum(len(seeds) for seeds in user_data["signals_by_source"].values())
        assert total == 2

    def test_system_prompt_offers_the_three_copy_modes(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"]
        assert "type_hero" in system
        assert "caption" in system
        assert "no_text" in system
        assert "kicker_text" in system

    def test_the_hero_subject_must_not_hide_the_letters(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"]
        assert "without hiding them" in system
        assert "weaves through the letters" not in system

    def test_the_prompt_asks_for_sellable_copy(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        system = messages[0]["content"]
        assert "would a stranger wear" in system.lower()
        assert "a second joke in the buyer's own words" in system
        assert "should usually be null" in system
        assert "not a list of words" in system


class TestParseBriefResponse:
    def test_parses_well_formed_json(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Dad Jokes That'll Get You Divorced",
                        "product_type": "dtf_apparel",
                        "specific_products": ["t-shirt", "hoodie"],
                        "audience": "men 30-50, gift buyers",
                        "visual_style": "bold serif text",
                        "confidence": 85,
                        "reasoning": "Amazon buyer intent + Google rising",
                        "source_seed_ids": [1, 2],
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert len(result) == 1
        assert result[0].concept == "Dad Jokes That'll Get You Divorced"
        assert result[0].product_type == "dtf_apparel"
        assert result[0].specific_products == ["t-shirt", "hoodie"]
        assert result[0].confidence == 85
        assert result[0].source_seed_ids == [1, 2]

    def test_handles_json_with_surrounding_text(self) -> None:
        response = 'Here is my analysis:\n{"briefs": [{"concept": "Test", "product_type": "dtf_apparel", "confidence": 50, "source_seed_ids": [1]}]}\nDone.'

        result = parse_brief_response(response)

        assert len(result) == 1
        assert result[0].concept == "Test"

    def test_handles_malformed_json(self) -> None:
        result = parse_brief_response("this is not json at all")
        assert result == []

    def test_reads_a_batch_the_model_appended_something_to(self) -> None:
        # The model answered with the batch and then another object. The
        # parser sliced from the first "{" to the last "}", read two values as
        # one and threw the whole batch away (issue #209).
        response = (
            json.dumps(
                {
                    "briefs": [
                        {
                            "concept": "Coffee Beans",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                        }
                    ]
                }
            )
            + "\n"
            + json.dumps({"notes": {"summary": "a second object"}})
        )

        result = parse_brief_response(response)

        assert len(result) == 1
        assert result[0].concept == "Coffee Beans"

    def test_reads_a_batch_the_model_appended_prose_to(self) -> None:
        response = (
            json.dumps(
                {
                    "briefs": [
                        {
                            "concept": "Coffee Beans",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                        }
                    ]
                }
            )
            + "\nI also wrote a note {like this}."
        )

        result = parse_brief_response(response)

        assert len(result) == 1
        assert result[0].concept == "Coffee Beans"

    def test_merges_a_batch_the_model_split_in_two(self) -> None:
        first = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "One",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )
        second = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Two",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = parse_brief_response(first + "\n" + second)

        assert {brief.concept for brief in result} == {"One", "Two"}

    def test_does_not_duplicate_briefs_when_the_batch_was_repeated(self) -> None:
        batch = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "One",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = parse_brief_response(batch + "\n" + batch)

        assert len(result) == 1
        assert result[0].concept == "One"

    def test_handles_empty_response(self) -> None:
        result = parse_brief_response("")
        assert result == []

    def test_filters_invalid_product_types(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Good brief",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [1],
                    },
                    {
                        "concept": "Bad brief",
                        "product_type": "invalid_type",
                        "confidence": 50,
                        "source_seed_ids": [2],
                    },
                ]
            }
        )

        result = parse_brief_response(response)

        assert len(result) == 1
        assert result[0].concept == "Good brief"

    def test_filters_briefs_without_concept(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [1],
                    },
                    {
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [2],
                    },
                ]
            }
        )

        result = parse_brief_response(response)
        assert result == []

    def test_clamps_confidence_to_valid_range(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Over",
                        "product_type": "dtf_apparel",
                        "confidence": 150,
                        "source_seed_ids": [1],
                    },
                    {
                        "concept": "Under",
                        "product_type": "sublimation",
                        "confidence": -10,
                        "source_seed_ids": [2],
                    },
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].confidence == 100
        assert result[1].confidence == 0

    def test_filters_non_integer_source_ids(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [1, "bad", None, 2],
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].source_seed_ids == [1, 2]

    def test_handles_missing_optional_fields(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Minimal",
                        "product_type": "sticker_vinyl",
                        "confidence": 70,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].specific_products == []
        assert result[0].audience == ""
        assert result[0].visual_style == ""
        assert result[0].reasoning == ""

    def test_non_list_briefs_returns_empty(self) -> None:
        response = json.dumps({"briefs": "not a list"})
        assert parse_brief_response(response) == []

    def test_non_dict_brief_entries_skipped(self) -> None:
        response = json.dumps({"briefs": ["not a dict", 42]})
        assert parse_brief_response(response) == []

    def test_parses_layout_fields(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Born To Be Spooky",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_top",
                        "headline_text": "Born To Be Spooky",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].layout_type == "text_top"
        assert result[0].headline_text == "Born To Be Spooky"
        assert result[0].tagline_text is None

    def test_parses_text_top_bottom_layout(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Rescue Dog Halloween",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "text_top_bottom",
                        "headline_text": "Adopted My",
                        "tagline_text": "Costume Too",
                        "font_color": "#FF6600",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].layout_type == "text_top_bottom"
        assert result[0].headline_text == "Adopted My"
        assert result[0].tagline_text == "Costume Too"
        assert result[0].font_color == "#FF6600"

    def test_defaults_layout_to_full_bleed(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Abstract Pattern",
                        "product_type": "sublimation",
                        "confidence": 70,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].layout_type == "full_bleed"
        assert result[0].headline_text is None
        assert result[0].tagline_text is None

    def test_invalid_layout_type_defaults_to_full_bleed(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [1],
                        "layout_type": "invalid_layout",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].layout_type == "full_bleed"

    def test_parses_a_typography_only_brief(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Candy Scatter",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_only",
                        "headline_text": "Candy Scatter",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].layout_type == "text_only"
        assert result[0].headline_text == "Candy Scatter"

    def test_a_typography_only_brief_needs_no_scene(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Candy Scatter",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_only",
                        "headline_text": "Candy Scatter",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].scene_description is None

    def test_a_scene_that_asks_for_words_loses_them(self) -> None:
        # The image model cannot spell: a scene that quotes the punchline makes
        # it draw the words wrong (issue #208).
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Pumpkin joke",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_top_bottom",
                        "headline_text": "Why Did the Pumpkin",
                        "tagline_text": "Cross the Road?",
                        "scene_description": (
                            "A grinning pumpkin with a speech bubble saying "
                            "'To get to the other side!' with a small ghost peeking out"
                        ),
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        scene = result[0].scene_description
        assert scene is not None
        assert "other side" not in scene
        assert "speech bubble" not in scene
        assert "pumpkin" in scene

    def test_a_scene_that_is_only_words_is_dropped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Pumpkin joke",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_top_bottom",
                        "headline_text": "Why Did the Pumpkin",
                        "scene_description": "the words 'TO GET TO THE OTHER SIDE'",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result == []

    def test_a_typography_only_brief_falls_back_to_a_short_concept(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Candy Scatter",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_only",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].headline_text == "Candy Scatter"

    def test_a_typography_only_brief_without_a_usable_headline_is_dropped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "A concept that is far too long to be a headline for a shirt",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_only",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result == []

    def test_reads_the_copy_mode_and_the_kicker(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Groovy Ghost",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "auto",
                        "copy_mode": "type_hero",
                        "headline_text": "BOO JEE",
                        "kicker_text": "IN MY SPOOKY ERA",
                        "scene_description": "a ghost weaving through the letters",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].copy_mode == "type_hero"
        assert result[0].kicker_text == "IN MY SPOOKY ERA"
        assert result[0].headline_text == "BOO JEE"

    def test_a_no_text_brief_drops_its_copy_and_becomes_full_bleed(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Ghost In A Pumpkin",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "text_top",
                        "copy_mode": "no_text",
                        "headline_text": "BOO",
                        "tagline_text": "A GHOST",
                        "kicker_text": "SPOOKY",
                        "scene_description": "a ghost hiding inside a pumpkin",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].copy_mode == "no_text"
        assert result[0].layout_type == "full_bleed"
        assert result[0].headline_text is None
        assert result[0].tagline_text is None
        assert result[0].kicker_text is None

    def test_a_legacy_art_only_brief_is_no_text(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Ghost In A Pumpkin",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "full_bleed",
                        "headline_text": "A STALE HEADLINE",
                        "scene_description": "a ghost hiding inside a pumpkin",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].copy_mode == "no_text"
        assert result[0].headline_text is None

    def test_a_kicker_on_a_caption_is_dropped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Groovy Ghost",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "layout_type": "auto",
                        "copy_mode": "caption",
                        "headline_text": "BOO JEE",
                        "kicker_text": "IN MY SPOOKY ERA",
                        "scene_description": "a ghost weaving through the letters",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].copy_mode == "caption"
        assert result[0].kicker_text is None


class _ApiError(Exception):
    """An error that carries an HTTP status, like the OpenAI SDK raises."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class TestGenerateDesignBriefs:
    def _mock_db(self, candidates: list[BriefableCandidate] | None = None) -> MagicMock:
        db = MagicMock()
        db.list_briefable_seeds.return_value = candidates or []
        db.list_active_materials.return_value = []
        db.insert_design_brief.return_value = 1
        db.insert_brief_source.return_value = 1
        return db

    def _mock_llm(self, response_json: dict) -> MagicMock:
        llm = MagicMock()
        llm.with_raw_response.create.return_value = self._raw(response_json)
        return llm

    def _raw(self, response_json: dict) -> MagicMock:
        # A brief with no words and no picture is dropped (issue #423). The
        # bare fixtures here are about something else, so they get a picture.
        briefs = response_json.get("briefs")
        if isinstance(briefs, list):
            content = ("headline_text", "tagline_text", "scene_description", "layout_type")
            response_json = {
                **response_json,
                "briefs": [
                    brief
                    if not isinstance(brief, dict) or any(key in brief for key in content)
                    else {**brief, "scene_description": "a heron leaping over a fence"}
                    for brief in briefs
                ],
            }
        choice = MagicMock()
        choice.message.content = json.dumps(response_json)
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        return raw

    def _raw_text(self, content: str) -> MagicMock:
        choice = MagicMock()
        choice.message.content = content
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        return raw

    def test_no_candidates_returns_early(self) -> None:
        db = self._mock_db()
        llm = MagicMock()

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["status"] == "success"
        assert result["briefs_created"] == 0
        assert not llm.with_raw_response.create.called

    def test_no_candidates_says_why_it_skipped(self) -> None:
        # A bare zero used to look like a silent failure (issue #192).
        db = self._mock_db()
        llm = MagicMock()

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["reason"] == "no briefable seeds"
        assert result["briefable"] == 0

    def _wearable(self, concept: str, headline: str, seed_id: int) -> dict:
        return {
            "concept": concept,
            "product_type": "dtf_apparel",
            "confidence": 80,
            "source_seed_ids": [seed_id],
            "layout_type": "text_top",
            "headline_text": headline,
            "scene_description": "a flat graphic of the idea",
        }

    def test_a_missing_christmas_brief_is_asked_for_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("store_listing.orchestration.design_briefs.MIN_EVERGREEN_BRIEFS", 0)
        candidates = [
            BriefableCandidate(
                active_seed_id=1,
                query="elf shirt",
                source="google",
                query_type="rising",
                score=80,
                delta=10,
                promotion_score=4500,
                origin="event",
                theme="christmas",
            ),
            _briefable(2, "funny t-shirt"),
        ]
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw({"briefs": [self._wearable("One More Cup", "One More Cup", 2)]}),
            self._raw({"briefs": [self._wearable("The Shop Elf", "The Shop Elf", 1)]}),
        ]
        db = self._mock_db(candidates)

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 12, 2))

        assert llm.with_raw_response.create.call_count == 2
        second_prompt = llm.with_raw_response.create.call_args_list[1].kwargs["messages"][0][
            "content"
        ]
        assert "christmas" in second_prompt.lower()
        stored = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
        assert stored == ["The Shop Elf"]
        assert result["briefs_created"] == 1

    def test_an_unreadable_christmas_retry_keeps_the_first_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("store_listing.orchestration.design_briefs.MIN_EVERGREEN_BRIEFS", 0)
        candidates = [
            BriefableCandidate(
                active_seed_id=1,
                query="elf shirt",
                source="google",
                query_type="rising",
                score=80,
                delta=10,
                promotion_score=4500,
                origin="event",
                theme="christmas",
            ),
            _briefable(2, "funny t-shirt"),
        ]
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw({"briefs": [self._wearable("One More Cup", "One More Cup", 2)]}),
            self._raw_text("Let's generate the JSON."),
        ]
        db = self._mock_db(candidates)

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 12, 2))

        stored = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
        assert stored == ["One More Cup"]
        assert result["briefs_created"] == 1

    def test_generation_retags_a_collected_christmas_seed_first(self) -> None:
        db = self._mock_db()
        db.list_trend_seeds_with_parent.return_value = [(9, "santa shirt")]

        generate_design_briefs(db, MagicMock(), "test-model", today=date(2026, 12, 2))

        db.assign_seed_season.assert_called_once_with(9, "christmas", date(2026, 12, 25))
        assert (
            db.list_briefable_seeds.call_args_list[0] == db.list_briefable_seeds.call_args_list[-1]
        )
        assert db.method_calls[0][0] == "list_trend_seeds_with_parent"

    def test_a_model_the_endpoint_does_not_serve_is_reported_clearly(self) -> None:
        # The cluster pointed at a model the DGX proxy does not serve, so
        # every brief call failed with a generic LLM error that did not say
        # which model was missing (issue #194).
        db = self._mock_db([_briefable(1, "funny t-shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = _ApiError(
            400,
            "Unknown model: qwen2.5. Available: ['qwen38_briefs', 'qwen_vl_ocr']",
        )

        result = generate_design_briefs(
            db, llm, "qwen2.5:32b-instruct-q4_K_M", today=date(2026, 10, 1)
        )

        assert result["status"] == "error"
        assert "qwen38_briefs" in result["error"]

    def test_the_result_says_which_model_was_asked(self) -> None:
        db = self._mock_db([_briefable(1, "funny t-shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = _ApiError(500, "boom")

        result = generate_design_briefs(db, llm, "qwen38_briefs", today=date(2026, 10, 1))

        assert result["status"] == "error"
        assert "boom" in result["error"]

    def test_an_unreadable_answer_is_a_failure_not_an_empty_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A parse failure used to look like a successful batch of zero
        # briefs, so the whole run was silently lost (issue #209).
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "funny t-shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.return_value = self._raw_text("I could not do it.")

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["status"] == "error"

    def test_an_unreadable_answer_is_asked_again_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "funny t-shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.return_value = self._raw_text("I could not do it.")

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert llm.with_raw_response.create.call_count == 2

    def test_the_second_attempt_can_recover_the_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "funny t-shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw_text("I could not do it."),
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Coffee Beans",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                        }
                    ]
                }
            ),
        ]

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["status"] == "success"
        assert result["briefs_created"] == 1

    def test_the_raw_answer_is_logged_when_it_cannot_be_read(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The raw answer is the only way to see what the model actually sent
        # (issue #209).
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "funny t-shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.return_value = self._raw_text("I could not do it.")

        with caplog.at_level(logging.ERROR):
            generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert "I could not do it." in caplog.text

    def test_reports_how_many_seeds_were_available(self) -> None:
        candidates = [_briefable(42, "dad jokes shirt")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [42],
                    }
                ]
            }
        )

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["briefable"] == 1

    def test_stores_the_copy_mode_and_the_kicker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "groovy ghost shirt")])
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Groovy Ghost",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "auto",
                        "copy_mode": "type_hero",
                        "headline_text": "BOO JEE",
                        "kicker_text": "IN MY SPOOKY ERA",
                        "scene_description": "a ghost weaving through the letters",
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        kwargs = db.insert_design_brief.call_args.kwargs
        # A sellable brief is locked to the day's type-led silhouette. The
        # kicker survives when that lockup has a kicker line.
        assert kwargs["copy_mode"] == "caption"
        assert kwargs["silhouette"] == "vintage_stack"
        assert kwargs["kicker_text"] == "IN MY SPOOKY ERA"
        assert "BOO JEE" in kwargs["visual_style"]
        assert "ghost" not in kwargs["visual_style"].lower()

    def test_a_brief_that_repeats_a_stored_concept_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "gnome train shirt")])
        db.list_recent_brief_concepts.return_value = ["A paper crane unfolding into a real crane"]
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "A paper crane unfolding into a real crane",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "layout_type": "text_top",
                            "headline_text": "CRANE",
                            "scene_description": "a paper crane unfolding",
                        }
                    ]
                }
            ),
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "A completely different scene",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "layout_type": "text_top",
                            "headline_text": "NEW SCENE",
                            "scene_description": "a lighthouse full of lemons",
                        }
                    ]
                }
            ),
        ]

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        concepts = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
        assert concepts == ["A completely different scene"]
        first_prompt = llm.with_raw_response.create.call_args_list[0].kwargs["messages"][1][
            "content"
        ]
        assert "paper crane" not in first_prompt

    def test_the_copy_review_rewrites_a_lockup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setenv("LLM_COPY_REVIEW", "true")
        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "gnome train shirt")])
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Night Train",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "layout_type": "type_hero",
                            "copy_mode": "type_hero",
                            "headline_text": "NIGHT TRAIN",
                            "kicker_text": "OTTER ON THE MOVE",
                            "tagline_text": "THROUGH A KITCHEN",
                            "scene_description": "an otter driving a night train through a kitchen",
                        }
                    ]
                }
            ),
            self._raw({"options": ["Otters ride the rails after dark"]}),
        ]

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        kwargs = db.insert_design_brief.call_args.kwargs
        assert kwargs["tagline_text"] == "after dark"
        assert "Otters" in kwargs["visual_style"]
        assert llm.with_raw_response.create.call_count == 2
        prompt = str(llm.with_raw_response.create.call_args.kwargs["messages"])
        assert "Topic: gnome train" in prompt

    def test_stores_a_no_text_brief_without_copy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        db = self._mock_db([_briefable(1, "ghost pumpkin shirt")])
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Ghost In A Pumpkin",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "text_top",
                        "copy_mode": "no_text",
                        "headline_text": "BOO",
                        "scene_description": "a ghost hiding inside a pumpkin",
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        kwargs = db.insert_design_brief.call_args.kwargs
        # A no_text answer has no lines. The day's first slot is a type stack,
        # so its own scene is the picture that gets drawn.
        assert kwargs["copy_mode"] == "no_text"
        assert kwargs["layout_type"] == "full_bleed"
        assert kwargs["headline_text"] is None
        assert kwargs["silhouette"] is None
        assert kwargs["scene_description"] == "a ghost hiding inside a pumpkin"

    def test_the_briefs_past_the_event_quota_are_not_created(self) -> None:
        # Three briefs for the same event is a season taking the batch
        # (issue #200): only the quota is kept.
        candidates = [_briefable(1, "halloween costume shirt")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": f"Pumpkin {index}",
                        "product_type": "dtf_apparel",
                        "confidence": 80 - index,
                        "source_seed_ids": [1],
                    }
                    for index in range(3)
                ]
            }
        )

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["briefs_created"] == 2
        assert result["dropped"] == 1
        assert db.insert_design_brief.call_count == 2

    def test_a_seasonal_batch_is_asked_for_once_more(self) -> None:
        candidates = [_briefable(1, "halloween costume shirt"), _briefable(2, "cat lover mug")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Pumpkin Party",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert llm.with_raw_response.create.call_count == 2

    def test_the_second_answer_is_used_when_it_has_more_evergreen_briefs(self) -> None:
        candidates = [_briefable(1, "halloween costume shirt"), _briefable(2, "cat lover mug")]
        db = self._mock_db(candidates=candidates)
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Pumpkin Party",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                        }
                    ]
                }
            ),
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Coffee Cat",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [2],
                        },
                        {
                            "concept": "Garden Gnome",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [2],
                        },
                    ]
                }
            ),
        ]

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["briefs_created"] == 2
        assert result["evergreen"] == 2
        concepts = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
        assert concepts == ["Coffee Cat", "Garden Gnome"]

    def test_a_batch_that_is_asked_for_again_still_gets_templates(self) -> None:
        candidates = [_briefable(1, "halloween costume shirt"), _briefable(2, "cat lover mug")]
        db = self._mock_db(candidates=candidates)
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Pumpkin Party",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                        }
                    ]
                }
            ),
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Coffee Cat",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [2],
                            "headline_text": "COFFEE CAT",
                        },
                        {
                            "concept": "Garden Gnome",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [2],
                            "headline_text": "GARDEN GNOME",
                            "tagline_text": "On Duty",
                            "scene_description": "a gnome guarding the tomatoes",
                        },
                    ]
                }
            ),
        ]

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        layouts = [call.kwargs["layout_type"] for call in db.insert_design_brief.call_args_list]
        assert len(set(layouts)) == len(layouts)
        assert not {"auto", "text_top", "text_top_bottom", "full_bleed"} & set(layouts)

    def test_warns_when_a_brief_has_no_usable_source_seed(self, caplog) -> None:
        candidates = [_briefable(42, "dad jokes shirt")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [999],
                    }
                ]
            }
        )

        with caplog.at_level("WARNING"):
            generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert "999" in caplog.text
        assert not db.insert_brief_source.called

    def test_generates_briefs_from_llm(self) -> None:
        candidates = [_briefable(42, "dad jokes shirt", source="amazon")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Dad Jokes That'll Get You Divorced",
                        "product_type": "dtf_apparel",
                        "specific_products": ["t-shirt"],
                        "audience": "men 30-50",
                        "visual_style": "bold text",
                        "confidence": 85,
                        "reasoning": "buyer intent",
                        "source_seed_ids": [42],
                    }
                ]
            }
        )

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["status"] == "success"
        assert result["briefs_created"] == 1
        db.insert_design_brief.assert_called_once()
        db.insert_brief_source.assert_called_once_with(brief_id=1, active_seed_id=42)

    def test_generation_offers_a_related_meme_outside_the_top_guiding_list(self) -> None:
        alias = "6 7 new years 2027 crewneck"
        candidates = [_briefable(7, "new years eve shirt")]
        db = self._mock_db(candidates=candidates)
        db.list_top_guiding_trends.return_value = [
            {"query": "zion hiking shirt", "rank_score": 9000},
        ]
        db.list_live_guiding_trends.return_value = [
            {"query": "zion hiking shirt", "rank_score": 9000, "aliases": []},
            {"query": "six seven", "rank_score": 3000, "aliases": [alias]},
        ]
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Six seven new year",
                        "product_type": "dtf_apparel",
                        "specific_products": ["t-shirt"],
                        "audience": "families",
                        "visual_style": "gold type",
                        "confidence": 85,
                        "reasoning": "year change",
                        "source_seed_ids": [7],
                        "headline_text": "SIX SEVEN",
                        "copy_mode": "caption",
                        "scene_description": "gold numerals turning from six into seven",
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 12, 30))

        prompt = llm.with_raw_response.create.call_args.kwargs["messages"][1]["content"]
        assert "six seven" in prompt
        assert alias in prompt

    def test_logs_the_seasonal_evergreen_mix(self, caplog) -> None:
        # A batch that is all seasonal is the symptom this reports (issue #199).
        candidates = [_briefable(1, "halloween costume shirt")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Pumpkin Party",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        with caplog.at_level("INFO"):
            result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert "seasonal=1" in caplog.text
        assert result["seasonal"] == 1
        assert result["evergreen"] == 0

    def test_reports_an_evergreen_batch_as_evergreen(self) -> None:
        candidates = [_briefable(1, "dad jokes shirt")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Dad Jokes",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["seasonal"] == 0
        assert result["evergreen"] == 1

    def test_validates_source_ids_against_actual_candidates(self) -> None:
        candidates = [_briefable(42, "dad jokes shirt")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [42, 999],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        source_calls = db.insert_brief_source.call_args_list
        assert len(source_calls) == 1
        assert source_calls[0].kwargs["active_seed_id"] == 42

    def test_handles_llm_error_gracefully(self) -> None:
        candidates = [_briefable(1, "hoodie")]
        db = self._mock_db(candidates=candidates)
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = RuntimeError("API down")

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["status"] == "error"
        assert "API down" in result["error"]

    def test_skips_briefs_with_invalid_product_type(self) -> None:
        candidates = [_briefable(1, "hoodie")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Bad",
                        "product_type": "invalid",
                        "confidence": 50,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["briefs_created"] == 0
        assert not db.insert_design_brief.called

    def test_inserts_brief_source_for_each_valid_seed_id(self) -> None:
        candidates = [
            _briefable(10, "dad jokes"),
            _briefable(20, "funny mugs"),
        ]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Multi-source brief",
                        "product_type": "dtf_apparel",
                        "confidence": 75,
                        "source_seed_ids": [10, 20],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        source_calls = db.insert_brief_source.call_args_list
        assert len(source_calls) == 2
        seed_ids = {c.kwargs["active_seed_id"] for c in source_calls}
        assert seed_ids == {10, 20}

    def test_batch_id_is_todays_date(self) -> None:
        candidates = [_briefable(1, "hoodie")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        call_kwargs = db.insert_design_brief.call_args.kwargs
        assert call_kwargs["batch_id"] == "2026-10-01"

    def test_passes_model_to_insert(self) -> None:
        candidates = [_briefable(1, "hoodie")]
        db = self._mock_db(candidates=candidates)
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Test",
                        "product_type": "dtf_apparel",
                        "confidence": 50,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        call_kwargs = db.insert_design_brief.call_args.kwargs
        assert call_kwargs["llm_model"] == "test-model"

    def test_queries_materials_and_passes_to_prompt(self) -> None:
        candidates = [_briefable(1, "hoodie")]
        db = self._mock_db(candidates=candidates)
        db.list_active_materials.return_value = [
            {
                "external_id": "bc3001-white",
                "name": "Bella Canvas 3001",
                "brand": "Bella Canvas",
                "substrate_type": "t-shirt",
                "color": "White",
                "product_type": "dtf_apparel",
                "sku": "BC3001-WHT",
                "unit_cost": 4.50,
            }
        ]
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Hoodie Season",
                        "product_type": "dtf_apparel",
                        "confidence": 75,
                        "source_seed_ids": [1],
                        "recommended_materials": [
                            {
                                "external_id": "bc3001-white",
                                "name": "Bella Canvas 3001",
                                "color": "White",
                                "substrate_type": "t-shirt",
                                "unit_cost": 4.50,
                            }
                        ],
                    }
                ]
            }
        )

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert result["briefs_created"] == 1
        db.list_active_materials.assert_called_once()
        call_kwargs = db.insert_design_brief.call_args.kwargs
        assert call_kwargs["recommended_materials"] is not None

    def test_the_pricing_pass_stores_a_quote(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setenv("LLM_PRICING_REVIEW", "true")
        monkeypatch.setenv("LLM_COPY_REVIEW", "false")
        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        material = {
            "external_id": "bc3001-white",
            "name": "Bella Canvas 3001",
            "brand": "Bella Canvas",
            "substrate_type": "t-shirt",
            "color": "White",
            "sizes": ["S", "M", "L", "XL", "2XL", "3XL"],
            "material_composition": "100% cotton",
            "product_type": ["dtf_apparel"],
            "sku": "BC3001-WHT",
            "unit_cost": 4.50,
        }
        db = self._mock_db([_briefable(1, "coffee shirt")])
        db.list_active_materials.return_value = [material]
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Fueled by Coffee",
                            "product_type": "dtf_apparel",
                            "specific_products": ["t-shirt"],
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "copy_mode": "no_text",
                            "layout_type": "full_bleed",
                            "scene_description": "a steaming coffee cup",
                            "recommended_materials": [
                                {
                                    "external_id": "bc3001-white",
                                    "name": "Bella Canvas 3001",
                                    "color": "White",
                                    "substrate_type": "t-shirt",
                                    "unit_cost": 4.50,
                                }
                            ],
                        }
                    ]
                }
            ),
            self._raw(
                {
                    "positionings": [
                        {
                            "index": 1,
                            "positioning": "premium",
                            "reason": "A broad evergreen design.",
                        }
                    ]
                }
            ),
        ]

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        pricing = db.insert_design_brief.call_args.kwargs["pricing"]
        assert pricing["requested_positioning"] == "premium"
        assert pricing["effective_positioning"] == "premium"
        assert pricing["status"] == "ok"
        assert pricing["quotes"][0]["recommended_price"] == 24.99
        assert pricing["quotes"][0]["print_size"]["required_pixels"] == {
            "width": 3600,
            "height": 3600,
        }
        assert llm.with_raw_response.create.call_count == 2

    def test_pricing_is_computed_without_the_llm_when_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setenv("LLM_PRICING_REVIEW", "false")
        monkeypatch.setenv("LLM_COPY_REVIEW", "false")
        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        material = {
            "external_id": "bc3001-white",
            "name": "Bella Canvas 3001",
            "substrate_type": "t-shirt",
            "color": "White",
            "sizes": ["S", "M", "L"],
            "product_type": ["dtf_apparel"],
            "unit_cost": 4.50,
        }
        db = self._mock_db([_briefable(1, "coffee shirt")])
        db.list_active_materials.return_value = [material]
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Fueled by Coffee",
                        "product_type": "dtf_apparel",
                        "specific_products": ["t-shirt"],
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "copy_mode": "no_text",
                        "layout_type": "full_bleed",
                        "scene_description": "a steaming coffee cup",
                        "recommended_materials": [
                            {
                                "external_id": "bc3001-white",
                                "name": "Bella Canvas 3001",
                                "color": "White",
                                "substrate_type": "t-shirt",
                                "unit_cost": 4.50,
                            }
                        ],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        pricing = db.insert_design_brief.call_args.kwargs["pricing"]
        assert pricing["requested_positioning"] == "standard"
        assert pricing["quotes"][0]["recommended_price"] == 19.99
        assert llm.with_raw_response.create.call_count == 1

    def test_a_listing_description_is_stored_without_the_llm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setenv("LLM_LISTING_COPY", "false")
        monkeypatch.setenv("LLM_COPY_REVIEW", "false")
        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        material = {
            "external_id": "bc3001-white",
            "name": "Bella Canvas 3001",
            "substrate_type": "t-shirt",
            "color": "White",
            "sizes": ["S", "M", "L"],
            "product_type": ["dtf_apparel"],
            "unit_cost": 4.50,
        }
        db = self._mock_db([_briefable(1, "coffee shirt")])
        db.list_active_materials.return_value = [material]
        llm = self._mock_llm(
            {
                "briefs": [
                    {
                        "concept": "Fueled by Coffee",
                        "product_type": "dtf_apparel",
                        "specific_products": ["t-shirt"],
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "copy_mode": "no_text",
                        "layout_type": "full_bleed",
                        "scene_description": "a steaming cup beside a notebook",
                        "recommended_materials": [
                            {
                                "external_id": "bc3001-white",
                                "name": "Bella Canvas 3001",
                                "color": "White",
                                "substrate_type": "t-shirt",
                                "unit_cost": 4.50,
                            }
                        ],
                    }
                ]
            }
        )

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        description = db.insert_design_brief.call_args.kwargs["listing_description"]
        assert description
        assert "steaming mug" not in description.lower()
        assert "t-shirt" in description.lower()

    def test_the_listing_copy_pass_uses_the_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import store_listing.orchestration.design_briefs as mod

        monkeypatch.setenv("LLM_LISTING_COPY", "true")
        monkeypatch.setenv("LLM_COPY_REVIEW", "false")
        monkeypatch.setattr(mod, "MIN_EVERGREEN_BRIEFS", 0)
        material = {
            "external_id": "bc3001-white",
            "name": "Bella Canvas 3001",
            "substrate_type": "t-shirt",
            "color": "White",
            "sizes": ["S", "M", "L"],
            "product_type": ["dtf_apparel"],
            "unit_cost": 4.50,
        }
        db = self._mock_db([_briefable(1, "coffee shirt")])
        db.list_active_materials.return_value = [material]
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "Fueled by Coffee",
                            "product_type": "dtf_apparel",
                            "specific_products": ["t-shirt"],
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "copy_mode": "no_text",
                            "layout_type": "full_bleed",
                            "scene_description": "a steaming cup beside a notebook",
                            "recommended_materials": [
                                {
                                    "external_id": "bc3001-white",
                                    "name": "Bella Canvas 3001",
                                    "color": "White",
                                    "substrate_type": "t-shirt",
                                    "unit_cost": 4.50,
                                }
                            ],
                        }
                    ]
                }
            ),
            self._raw(
                {
                    "listings": [
                        {
                            "index": 1,
                            "description": "A white t-shirt for coffee lovers, featuring "
                            "a warm coffee-inspired design for slow mornings. Wear it on "
                            "the weekend or give it to the friend who runs on espresso.",
                        }
                    ]
                }
            ),
        ]

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        description = db.insert_design_brief.call_args.kwargs["listing_description"]
        assert description.startswith("For coffee lovers")
        assert not description.lower().startswith("a white t-shirt")
        assert llm.with_raw_response.create.call_count == 2


class TestSceneGuard:
    def test_a_product_scene_is_rejected(self) -> None:
        reason = screen_scene("a tote bag full of coffee beans")

        assert reason is not None
        assert "tote" in reason or "product" in reason

    def test_a_flat_graphic_is_allowed(self) -> None:
        assert screen_scene("scattered roasted coffee beans in a flat graphic") is None

    def test_a_mug_inside_the_picture_is_the_graphic(self) -> None:
        scene = "a tiny exhausted snowman sitting huddled inside a giant steaming coffee mug"

        assert screen_scene(scene) is None
        assert screen_scene("the slogan printed on a mug") is not None

    def test_a_negated_product_is_allowed(self) -> None:
        assert screen_scene("steam curling into a cross, no cup, no product, no words") is None

    def test_a_still_row_is_the_graphic(self) -> None:
        assert screen_scene("a row of three birds on a wire", concept="Three birds") is None

    def test_cloth_that_is_not_the_subject_is_rejected(self) -> None:
        reason = screen_scene(
            "three birds in a row beside a pair of jeans",
            concept="Three birds",
        )

        assert reason is not None
        assert "jeans" in reason

    def test_cloth_that_is_the_subject_is_the_graphic(self) -> None:
        assert (
            screen_scene("a row of three denim jackets", concept="Favourite denim jackets") is None
        )

    def test_the_blank_is_never_the_picture(self) -> None:
        assert screen_scene("three birds printed on a shirt", concept="Three birds") is not None
        assert (
            screen_scene("a folded shirt on a table", concept="A joke about a favourite shirt")
            is not None
        )

    def test_a_product_scene_drops_the_brief(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Coffee Tote",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [],
                        "scene_description": "a tote bag full of coffee beans",
                    }
                ]
            }
        )

        briefs, _ = read_brief_response(response)

        assert briefs == []

    def test_a_flat_graphic_scene_keeps_the_brief(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Coffee Beans",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [],
                        "scene_description": "scattered roasted coffee beans in a flat graphic",
                    }
                ]
            }
        )

        briefs, _ = read_brief_response(response)

        assert len(briefs) == 1


class TestBuildBriefPromptWithMaterials:
    def _sample_materials(self) -> list[dict[str, Any]]:
        return [
            {
                "external_id": "bc3001-white",
                "name": "Bella Canvas 3001",
                "brand": "Bella Canvas",
                "substrate_type": "t-shirt",
                "color": "White",
                "product_type": "dtf_apparel",
                "sku": "BC3001-WHT",
                "unit_cost": 4.50,
            },
            {
                "external_id": "mug-11oz-white",
                "name": "11oz Ceramic Mug",
                "brand": "Generic",
                "substrate_type": "mug",
                "color": "White",
                "product_type": "sublimation",
                "sku": "MUG-11OZ-WHT",
                "unit_cost": 2.75,
            },
        ]

    def test_includes_available_materials_in_user_message(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
            materials=self._sample_materials(),
        )

        user_data = json.loads(messages[1]["content"])
        assert "available_materials" in user_data
        assert len(user_data["available_materials"]) == 2
        assert user_data["available_materials"][0]["external_id"] == "bc3001-white"

    def test_materials_carry_a_cost_tier_and_estimated_retail(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
            materials=self._sample_materials(),
        )

        materials = json.loads(messages[1]["content"])["available_materials"]
        tee = materials[0]

        assert tee["cost_tier"] in ("budget", "standard", "premium")
        assert tee["estimated_retail"]["standard"] == 19.99
        assert tee["estimated_retail"]["budget"] == 14.99
        assert tee["estimated_retail"]["premium"] == 24.99

    def test_omits_available_materials_when_none(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
        )

        user_data = json.loads(messages[1]["content"])
        assert "available_materials" not in user_data

    def test_omits_available_materials_when_empty(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
            materials=[],
        )

        user_data = json.loads(messages[1]["content"])
        assert "available_materials" not in user_data

    def test_system_prompt_mentions_materials(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 21),
            materials=self._sample_materials(),
        )

        system_content = messages[0]["content"]
        assert "recommended_materials" in system_content


class TestParseBriefResponseWithMaterials:
    def test_parses_recommended_materials(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Dad Jokes Shirt",
                        "product_type": "dtf_apparel",
                        "confidence": 85,
                        "source_seed_ids": [1],
                        "recommended_materials": [
                            {
                                "external_id": "bc3001-white",
                                "name": "Bella Canvas 3001",
                                "color": "White",
                                "substrate_type": "t-shirt",
                                "unit_cost": 4.50,
                            }
                        ],
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].recommended_materials is not None
        assert len(result[0].recommended_materials) == 1
        assert result[0].recommended_materials[0]["external_id"] == "bc3001-white"

    def test_handles_missing_recommended_materials(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "No Materials Brief",
                        "product_type": "dtf_apparel",
                        "confidence": 70,
                        "source_seed_ids": [1],
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].recommended_materials is None

    def test_handles_non_list_recommended_materials(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Bad Materials",
                        "product_type": "dtf_apparel",
                        "confidence": 70,
                        "source_seed_ids": [1],
                        "recommended_materials": "not a list",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].recommended_materials is None


class TestTheVoiceOfThePrompt:
    def _prompt(self) -> str:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "funny t-shirt")],
            context=[],
            today=date(2026, 10, 21),
        )
        return messages[0]["content"]

    def test_the_prompt_allow_lists_a_seasonal_costume(self) -> None:
        prompt = self._prompt().lower()
        assert "allow-listed" in prompt
        assert "occult" in prompt

    def test_the_prompt_asks_for_a_voice(self) -> None:
        # The store sells three voices and the operator curates afterwards,
        # so every brief has to name the one it is written in (issue #225).
        assert "voice" in self._prompt().lower()

    def test_the_prompt_teaches_the_three_voices(self) -> None:
        prompt = self._prompt().lower()
        for voice in ("deadpan", "loud", "cozy"):
            assert voice in prompt

    def test_the_prompt_shows_what_a_line_looks_like(self) -> None:
        prompt = self._prompt()
        assert "What each voice sounds like" in prompt
        assert "What to avoid in every voice" in prompt

    def test_the_examples_stay_evergreen(self) -> None:
        # A seasonal example anchors every brief in the batch, which is what
        # happened when the rules taught the design-vs-product rule with a
        # holiday example (issue #200).
        prompt = self._prompt().lower()
        for word in SEASONAL_WORDS:
            assert not re.search(rf"\b{re.escape(word)}\b", prompt), f"{word} anchors the prompt"

    def test_the_prompt_asks_the_scene_for_one_idea(self) -> None:
        prompt = self._prompt().lower()
        assert "one idea" in prompt

    def test_the_scene_has_room_for_the_idea(self) -> None:
        # The scene used to be capped at twenty words, which is enough to
        # name objects and not enough to invent anything.
        assert "under 20 words" not in self._prompt().lower()
        assert "under 35 words" in self._prompt().lower()


class TestTheTextGate:
    def _brief(self, headline: str, **extra: Any) -> str:
        brief = {
            "concept": "A Design",
            "product_type": "dtf_apparel",
            "confidence": 80,
            "source_seed_ids": [1],
            "layout_type": "text_top",
            "headline_text": headline,
            "scene_description": "a stone castle with a wide gate",
        }
        brief.update(extra)
        return json.dumps({"briefs": [brief]})

    def test_a_line_is_kept(self) -> None:
        result = parse_brief_response(self._brief("Gobble Til The Drawbridge Drops"))
        assert len(result) == 1

    def test_a_headline_that_names_a_brand_is_dropped(self) -> None:
        # The design that started this (issue #225).
        result = parse_brief_response(self._brief("Thanksgiving in the Magic Kingdom"))
        assert result == []

    def test_a_halloween_costume_is_kept(self) -> None:
        result = parse_brief_response(
            self._brief(
                "Witch Humor",
                scene_description="a smiling witch on a broomstick",
            )
        )
        assert len(result) == 1

    def test_an_occult_practice_is_dropped(self) -> None:
        result = parse_brief_response(self._brief("Tarot Night"))
        assert result == []

    def test_a_noun_list_is_dropped(self) -> None:
        result = parse_brief_response(self._brief("Feast, fun, and fireworks"))
        assert result == []

    def test_semantic_copy_is_left_to_the_editor(self) -> None:
        # A line that restates the picture is a job for the LLM copy editor,
        # not the mechanical safety gate (issue #266).
        result = parse_brief_response(
            self._brief(
                "Stone Castle Wide Gate",
                scene_description="a stone castle with a wide gate",
            )
        )
        assert len(result) == 1

    def test_the_reason_is_reported(self) -> None:
        rejections: list[str] = []

        read_brief_response(self._brief("Feast, fun, and fireworks"), rejections=rejections)

        assert rejections
        assert "list" in rejections[0].lower()

    def test_the_voice_is_parsed(self) -> None:
        result = parse_brief_response(self._brief("Gobble Til The Drawbridge Drops", voice="loud"))
        assert result[0].voice == "loud"

    def test_an_unknown_voice_falls_back(self) -> None:
        result = parse_brief_response(
            self._brief("Gobble Til The Drawbridge Drops", voice="shouty")
        )
        assert result[0].voice == "deadpan"


class TestTheTextIsAskedForAgain:
    def _mock_db(self) -> MagicMock:
        db = MagicMock()
        db.list_briefable_seeds.return_value = [_briefable(1, "funny t-shirt")]
        db.list_active_materials.return_value = []
        db.insert_design_brief.return_value = 1
        db.insert_brief_source.return_value = 1
        return db

    def _raw(self, response_json: dict) -> MagicMock:
        choice = MagicMock()
        choice.message.content = json.dumps(response_json)
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        return raw

    def _bad_brief(self) -> dict:
        return {
            "briefs": [
                {
                    "concept": "A Castle Design",
                    "product_type": "dtf_apparel",
                    "confidence": 80,
                    "source_seed_ids": [1],
                    "layout_type": "text_top",
                    "headline_text": "Thanksgiving in the Magic Kingdom",
                    "scene_description": "a stone castle with a wide gate",
                }
            ]
        }

    def _good_brief(self) -> dict:
        return {
            "briefs": [
                {
                    "concept": "A Castle Design",
                    "product_type": "dtf_apparel",
                    "confidence": 80,
                    "source_seed_ids": [1],
                    "layout_type": "text_top",
                    "headline_text": "Gobble Til The Drawbridge Drops",
                    "scene_description": "a stone castle with a wide gate",
                }
            ]
        }

    def test_a_dropped_brief_is_asked_for_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The batch is worth more with the brief in it than without it, so the
        # model gets one more chance with the reason (issue #225).
        monkeypatch.setattr(
            "store_listing.orchestration.design_briefs.BRIEF_MIX_REGENERATE_ONCE", False
        )
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(self._bad_brief()),
            self._raw(self._good_brief()),
        ]
        db = self._mock_db()

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert llm.with_raw_response.create.call_count == 2
        assert result["briefs_created"] == 1

    def test_the_second_attempt_is_told_what_was_wrong(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "store_listing.orchestration.design_briefs.BRIEF_MIX_REGENERATE_ONCE", False
        )
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(self._bad_brief()),
            self._raw(self._good_brief()),
        ]
        db = self._mock_db()

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        second_prompt = llm.with_raw_response.create.call_args_list[1].kwargs["messages"][0][
            "content"
        ]
        assert "brand" in second_prompt.lower()

    def _wearable(self, concept: str, headline: str, confidence: int) -> dict:
        return {
            "concept": concept,
            "product_type": "dtf_apparel",
            "confidence": confidence,
            "source_seed_ids": [1],
            "layout_type": "text_top",
            "headline_text": headline,
            "scene_description": "a flat graphic of the idea",
        }

    def test_extra_devotions_are_asked_for_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("store_listing.orchestration.design_briefs.MIN_EVERGREEN_BRIEFS", 0)
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        self._wearable("Daily Rosary", "Daily Rosary", 90),
                        self._wearable("Sacred Heart", "Sacred Heart", 40),
                        self._wearable("One More Cup", "One More Cup", 80),
                    ]
                }
            ),
            self._raw({"briefs": [self._wearable("On The Water", "On The Water", 70)]}),
        ]
        db = self._mock_db()

        result = generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert llm.with_raw_response.create.call_count == 2
        second_prompt = llm.with_raw_response.create.call_args_list[1].kwargs["messages"][0][
            "content"
        ]
        assert "was not a devotion" in second_prompt
        stored = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
        assert "Daily Rosary" in stored
        assert "One More Cup" in stored
        assert "On The Water" in stored
        assert "Sacred Heart" not in stored
        assert result["briefs_created"] == 3

    def test_the_voice_is_stored_with_the_brief(self) -> None:
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "A Castle Design",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "layout_type": "text_top",
                            "headline_text": "Gobble Til The Drawbridge Drops",
                            "scene_description": "a stone castle with a wide gate",
                            "voice": "loud",
                        }
                    ]
                }
            )
        ]
        db = self._mock_db()

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        assert db.insert_design_brief.call_args.kwargs["voice"] == "loud"


class TestTheTypeOfTheBrief:
    def _raw(self, response_json: dict) -> MagicMock:
        choice = MagicMock()
        choice.message.content = json.dumps(response_json)
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        return raw

    def test_the_font_family_follows_the_voice(self) -> None:
        # The model picks a tone, the type follows the art direction. The
        # model never picks a font file (issue #226).
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "A Design",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "text_top",
                        "headline_text": "Gobble Til The Drawbridge Drops",
                        "scene_description": "a stone castle with a wide gate",
                        "voice": "loud",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].font_family == family_for_voice("loud")

    def test_the_font_family_is_stored_with_the_brief(self) -> None:
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw(
                {
                    "briefs": [
                        {
                            "concept": "A Castle Design",
                            "product_type": "dtf_apparel",
                            "confidence": 80,
                            "source_seed_ids": [1],
                            "layout_type": "text_top",
                            "headline_text": "Gobble Til The Drawbridge Drops",
                            "scene_description": "a stone castle with a wide gate",
                            "voice": "cozy",
                        }
                    ]
                }
            )
        ]
        db = MagicMock()
        db.list_briefable_seeds.return_value = [_briefable(1, "funny t-shirt")]
        db.list_active_materials.return_value = []
        db.insert_design_brief.return_value = 1
        db.insert_brief_source.return_value = 1

        generate_design_briefs(db, llm, "test-model", today=date(2026, 10, 1))

        stored = db.insert_design_brief.call_args.kwargs
        assert stored["voice"] == "cozy"
        # The day's first slot is a vintage stack. It draws the headline in Pacifico
        # and the style note is the lettering, not the castle scene.
        assert stored["font_family"] == "pacifico"
        assert stored["silhouette"] == "vintage_stack"
        assert stored["layout_type"] == "text_only"
        assert "Gobble" in stored["visual_style"]
        assert "castle" not in stored["visual_style"].lower()


class TestConceptFreshness:
    """The store must not be given the same concept twice (issue #270)."""

    def _brief(self, concept: str, **overrides: Any) -> DesignBrief:
        defaults: dict[str, Any] = {
            "concept": concept,
            "product_type": "dtf_apparel",
            "specific_products": ["t-shirt"],
            "audience": "everyone",
            "visual_style": "bold",
            "confidence": 50,
            "reasoning": "trending",
            "source_seed_ids": [1],
            "layout_type": "auto",
            "headline_text": "GOOD LINE",
        }
        defaults.update(overrides)
        return DesignBrief(**defaults)

    def test_the_prompt_carries_the_subjects_the_store_overuses(self) -> None:
        messages = build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 29),
            recent_concepts=[f"A heron and {thing}" for thing in ("rain", "a boat", "ice", "mud")],
        )

        user = json.loads(messages[1]["content"])
        assert user["overused_subjects"] == ["heron"]
        assert "already in the store" in messages[0]["content"]

    def test_a_repeated_concept_is_dropped(self) -> None:
        briefs = [self._brief("A Paper Crane Unfolding Into A Real Crane")]
        rejections: list[str] = []

        kept = _drop_repeated_concepts(
            briefs,
            ["a paper crane unfolding into a real crane"],
            rejections,
        )

        assert kept == []
        assert rejections
        assert "already" in rejections[0]

    def test_a_repeat_inside_the_batch_is_dropped(self) -> None:
        briefs = [
            self._brief("Same Scene"),
            self._brief("Same Scene"),
            self._brief("Other Scene"),
        ]
        rejections: list[str] = []

        kept = _drop_repeated_concepts(briefs, [], rejections)

        assert [brief.concept for brief in kept] == ["Same Scene", "Other Scene"]
        assert len(rejections) == 1

    def test_a_new_concept_is_kept(self) -> None:
        briefs = [self._brief("A New Scene")]
        rejections: list[str] = []

        kept = _drop_repeated_concepts(briefs, ["Something Else Entirely"], rejections)

        assert len(kept) == 1
        assert rejections == []


class TestTheBatchTemplates:
    def _brief(self, concept: str, **overrides: Any) -> DesignBrief:
        defaults: dict[str, Any] = {
            "concept": concept,
            "product_type": "dtf_apparel",
            "specific_products": ["t-shirt"],
            "audience": "everyone",
            "visual_style": "bold",
            "confidence": 50,
            "reasoning": "trending",
            "source_seed_ids": [1],
            "layout_type": "auto",
            "headline_text": "GOOD LINE",
        }
        defaults.update(overrides)
        return DesignBrief(**defaults)

    def test_the_batch_covers_the_templates(self) -> None:
        briefs = [self._brief(f"concept {index}") for index in range(8)]

        assigned = assign_batch_templates(briefs, "2026-10-22")

        assert len({brief.layout_type for brief in assigned}) == 8

    def test_a_legacy_layout_the_model_named_is_overridden(self) -> None:
        # The model answered text_top eight times; the batch still carries
        # eight different silhouettes (issue #238).
        briefs = [self._brief(f"concept {index}", layout_type="text_top") for index in range(8)]

        assigned = assign_batch_templates(briefs, "2026-10-22")

        assert "text_top" not in {brief.layout_type for brief in assigned}
        assert len({brief.layout_type for brief in assigned}) == 8

    def test_a_brief_without_copy_is_left_art_only(self) -> None:
        briefs = [self._brief("no copy", headline_text=None, tagline_text=None)]

        assigned = assign_batch_templates(briefs, "2026-10-22")

        assert assigned[0].layout_type == "full_bleed"

    def test_a_text_only_brief_keeps_its_layout(self) -> None:
        briefs = [self._brief("only type", layout_type="text_only")]

        assigned = assign_batch_templates(briefs, "2026-10-22")

        assert assigned[0].layout_type == "text_only"


class TestTheIdeaDevices:
    def _messages(self):
        return build_brief_prompt(
            candidates=[_briefable(1, "dad jokes shirt")],
            context=[],
            today=date(2026, 10, 22),
        )

    def _brief(self, concept: str, **overrides: Any) -> DesignBrief:
        defaults: dict[str, Any] = {
            "concept": concept,
            "product_type": "dtf_apparel",
            "specific_products": ["t-shirt"],
            "audience": "everyone",
            "visual_style": "bold",
            "confidence": 50,
            "reasoning": "trending",
            "source_seed_ids": [1],
            "layout_type": "auto",
            "headline_text": "GOOD LINE",
        }
        defaults.update(overrides)
        return DesignBrief(**defaults)

    def test_the_prompt_hands_each_brief_slot_a_device(self) -> None:
        payload = json.loads(self._messages()[1]["content"])

        devices = [slot["idea_device"] for slot in payload["brief_slots"]]
        pictured = [device for device in devices if device]

        assert len(devices) == payload["max_briefs"]
        assert len(set(pictured)) >= 4

    def test_the_system_prompt_names_every_device(self) -> None:
        system = self._messages()[0]["content"]

        for device in DEVICE_IDS:
            assert device in system

    def test_a_brief_keeps_the_device_it_names(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "A raccoon heist",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "auto",
                        "headline_text": "SNACK RUN",
                        "idea_device": "narrative",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].idea_device == "narrative"

    def test_an_unknown_device_is_dropped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "A raccoon heist",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "auto",
                        "headline_text": "SNACK RUN",
                        "idea_device": "something_else",
                    }
                ]
            }
        )

        result = parse_brief_response(response)

        assert result[0].idea_device is None

    def test_the_batch_rotation_covers_the_vocabulary(self) -> None:
        briefs = [self._brief(f"concept {index}") for index in range(8)]

        assigned = assign_batch_devices(briefs, "2026-10-22")

        assert len({brief.idea_device for brief in assigned}) >= 6

    def test_the_batch_rotation_is_deterministic(self) -> None:
        briefs = [self._brief(f"concept {index}") for index in range(8)]

        assert assign_batch_devices(briefs, "2026-10-22") == assign_batch_devices(
            briefs, "2026-10-22"
        )


class TestTheGarmentMaterial:
    def _brief(self, **overrides: Any) -> DesignBrief:
        defaults: dict[str, Any] = {
            "concept": "A Design",
            "product_type": "dtf_apparel",
            "specific_products": ["t-shirt"],
            "audience": "everyone",
            "visual_style": "bold",
            "confidence": 50,
            "reasoning": "trending",
            "source_seed_ids": [1],
            "layout_type": "auto",
            "headline_text": "GOOD LINE",
        }
        defaults.update(overrides)
        return DesignBrief(**defaults)

    def test_the_first_recommended_material_is_the_garment(self) -> None:
        brief = self._brief(
            recommended_materials=[
                {"external_id": "shirt-jet-black-m", "color": "Jet Black"},
                {"external_id": "shirt-white-m", "color": "White"},
            ]
        )

        assert brief.garment_material is not None
        assert brief.garment_material["external_id"] == "shirt-jet-black-m"
        assert brief.garment_color == "Jet Black"

    def test_a_brief_without_materials_has_no_garment_color(self) -> None:
        assert self._brief().garment_color is None


class TestRewriteLetteredBrief:
    """A lettered illustration goes back through the briefs model for a new scene."""

    def _row(self) -> dict[str, Any]:
        return {
            "id": 226,
            "concept": "Skeleton yoga",
            "product_type": "dtf_apparel",
            "audience": "yoga fans",
            "visual_style": "retro",
            "layout_type": "text_top",
            "headline_text": "SPOOKY SEASON",
            "tagline_text": None,
            "copy_mode": "caption",
            "voice": "deadpan",
            "scene_description": "a skeleton doing yoga beside a wooden welcome sign",
        }

    def _raw(self, response_json: dict[str, Any]) -> MagicMock:
        choice = MagicMock()
        choice.message.content = json.dumps(response_json)
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        return raw

    def _llm(self, response_json: dict[str, Any]) -> MagicMock:
        llm = MagicMock()
        llm.with_raw_response.create.return_value = self._raw(response_json)
        return llm

    def _answer(self, scene: str) -> dict[str, Any]:
        return {
            "briefs": [
                {
                    "concept": "Skeleton yoga",
                    "product_type": "dtf_apparel",
                    "confidence": 80,
                    "source_seed_ids": [],
                    "layout_type": "text_top",
                    "headline_text": "SPOOKY SEASON",
                    "copy_mode": "caption",
                    "voice": "deadpan",
                    "scene_description": scene,
                }
            ]
        }

    def test_a_lettered_illustration_is_sent_back_through_the_briefs_model(self) -> None:
        llm = self._llm(self._answer("a skeleton doing yoga on a beach towel"))
        reason = (
            "The illustration came back with lettering. Rewrite the scene "
            "without signs, labels, badges or other readable objects, then regenerate."
        )

        rewritten = rewrite_lettered_brief(llm, "briefs-model", self._row(), reason)

        assert rewritten is not None
        assert rewritten.scene_description == "a skeleton doing yoga on a beach towel"
        assert rewritten.concept == "Skeleton yoga"
        assert rewritten.headline_text == "SPOOKY SEASON"
        messages = llm.with_raw_response.create.call_args.kwargs["messages"]
        system = messages[0]["content"].lower()
        user = messages[1]["content"]
        assert "wooden welcome sign" in user
        assert "must not be repeated" in user
        assert '"scene_description"' not in user
        assert "do not return the previous scene" in system
        assert "signs" in system
        assert "labels" in system
        assert "badges" in system
        assert "lettering" in system

    def test_a_product_mockup_rewrite_keeps_the_same_subject(self) -> None:
        llm = self._llm(self._answer("a family looking at mountains, no shirt"))
        reason = (
            "The illustration came back as a product or mockup. Keep the same "
            "subject and remove only the product or mockup framing, then regenerate."
        )

        rewritten = rewrite_lettered_brief(llm, "briefs-model", self._row(), reason)

        assert rewritten is not None
        messages = llm.with_raw_response.create.call_args.kwargs["messages"]
        system = messages[0]["content"].lower()
        assert "same subject" in system
        assert "mockup" in system
        assert "different flat-graphic picture" not in system

    def test_a_product_mockup_rewrite_drops_the_backdrop(self) -> None:
        llm = self._llm(self._answer("two vintage clocks against a dark navy background"))
        reason = "The illustration came back as a product or mockup."

        rewritten = rewrite_lettered_brief(llm, "briefs-model", self._row(), reason)

        assert rewritten is not None
        assert rewritten.scene_description == "two vintage clocks"
        system = llm.with_raw_response.create.call_args.kwargs["messages"][0]["content"].lower()
        assert "background" in system
        assert "do not add people" in system

    def test_an_unreadable_answer_does_not_rewrite_the_brief(self) -> None:
        choice = MagicMock()
        choice.message.content = "not json"
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        llm = MagicMock()
        llm.with_raw_response.create.return_value = raw

        assert rewrite_lettered_brief(llm, "briefs-model", self._row(), "lettering") is None

    def test_a_plain_scene_answer_is_the_new_picture(self) -> None:
        llm = MagicMock()
        choice = MagicMock()
        choice.message.content = json.dumps(
            {"scene_description": "a skeleton holding a yoga pose under a palm tree"}
        )
        parsed = MagicMock(choices=[choice])
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = parsed
        llm.with_raw_response.create.return_value = raw

        rewritten = rewrite_lettered_brief(llm, "briefs-model", self._row(), "lettering")

        assert rewritten is not None
        assert rewritten.scene_description == "a skeleton holding a yoga pose under a palm tree"
        assert llm.with_raw_response.create.call_count == 1

    def test_a_rewrite_that_still_asks_for_text_is_asked_again(self) -> None:
        llm = MagicMock()
        llm.with_raw_response.create.side_effect = [
            self._raw({"scene_description": "two vintage clocks with floating numerals"}),
            self._raw({"scene_description": "two vintage clocks with blank faces"}),
        ]

        rewritten = rewrite_lettered_brief(llm, "briefs-model", self._row(), "lettering")

        assert rewritten is not None
        assert rewritten.scene_description == "two vintage clocks with blank faces"
        second = llm.with_raw_response.create.call_args.kwargs["messages"]
        assert "numerals" in second[-1]["content"]

    def test_a_second_rewrite_that_asks_for_text_is_not_used(self) -> None:
        llm = self._llm({"scene_description": "a wrench and hammer with decorative script"})

        assert rewrite_lettered_brief(llm, "briefs-model", self._row(), "lettering") is None
        assert llm.with_raw_response.create.call_count == 2

    def test_a_repeated_scene_is_not_a_rewrite(self) -> None:
        scene = "a skeleton doing yoga beside a wooden welcome sign"
        llm = self._llm(self._answer(scene))

        assert rewrite_lettered_brief(llm, "briefs-model", self._row(), "lettering") is None
        assert llm.with_raw_response.create.call_count == 1


class TestSceneAndLabelPlateGuards:
    def test_dictionary_entry_scene_is_screened_out(self) -> None:
        from store_listing.orchestration.design_briefs import screen_scene

        reason = screen_scene("Dictionary entry: 'Trailhead' - where path meets adventure")
        assert reason is not None
        assert "dictionary entry" in reason

    def test_no_text_brief_without_scene_description_is_skipped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Ordinary objects in extraordinary scale",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "copy_mode": "no_text",
                    }
                ]
            }
        )
        assert parse_brief_response(response) == []

    def test_ungrounded_label_plates_are_dropped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Ordinary superhero with a mundane power",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "scene_description": "ordinary person in street clothes with a glowing aura",
                        "label_plates": [{"region": "center", "marks": ["The", "Day"]}],
                    }
                ]
            }
        )
        result = parse_brief_response(response)
        assert len(result) == 1
        assert result[0].label_plates == ()

    def test_grounded_label_plates_are_kept(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Coffee machine control panel",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "scene_description": "retro espresso panel with two blank buttons in the center",
                        "label_plates": [{"region": "center", "marks": ["ON", "GO"]}],
                    }
                ]
            }
        )
        result = parse_brief_response(response)
        assert len(result) == 1
        assert len(result[0].label_plates) == 1

    def test_typography_only_scene_is_screened_out(self) -> None:
        from store_listing.orchestration.design_briefs import screen_scene

        reason = screen_scene("college arch layout with typography, no illustrative scene")
        assert reason is not None
        assert "typography-only" in reason

    def test_text_only_brief_with_incomplete_headline_is_skipped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Home slogan",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "text_only",
                        "headline_text": "Home Is Where",
                    }
                ]
            }
        )
        assert parse_brief_response(response) == []

    def test_visual_concept_cannot_be_text_only_without_scene(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "Office desk with tiny home scene miniature on top",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "layout_type": "text_only",
                        "headline_text": "HOME SWEET DESK",
                    }
                ]
            }
        )
        assert parse_brief_response(response) == []

    def test_no_text_brief_with_drifted_scene_is_skipped(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "pets waiting by the door",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "copy_mode": "no_text",
                        "scene_description": "dry kibble pieces scattered on a kitchen floor",
                    }
                ]
            }
        )
        assert parse_brief_response(response) == []

    def test_no_text_brief_with_aligned_scene_is_kept(self) -> None:
        response = json.dumps(
            {
                "briefs": [
                    {
                        "concept": "pets waiting by the door",
                        "product_type": "dtf_apparel",
                        "confidence": 80,
                        "source_seed_ids": [1],
                        "copy_mode": "no_text",
                        "scene_description": "two sleepy pets sitting by the front door",
                    }
                ]
            }
        )
        result = parse_brief_response(response)
        assert len(result) == 1

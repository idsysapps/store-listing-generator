"""Fresher subjects and no unrequested people (issue #423)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from unittest.mock import MagicMock

import pytest

from store_listing.orchestration.content_scope import PERSON_CONSTRAINT
from store_listing.orchestration.copy_review import (
    CopyBlockReview,
    CopyReview,
    apply_copy_reviews,
    review_batch_copy,
)
from store_listing.orchestration.design_briefs import (
    BriefableCandidate,
    DesignBrief,
    build_brief_prompt,
    generate_design_briefs,
    parse_brief_response,
    system_prompt,
)
from store_listing.orchestration.design_silhouettes import (
    apply_silhouette,
    assign_batch_silhouettes,
    plan_silhouette_slots,
    reading_order,
)
from store_listing.orchestration.image_generation import build_flux_prompt
from store_listing.orchestration.image_pipeline import generate_images_for_briefs
from store_listing.orchestration.subject_freshness import (
    copied_example,
    is_near_duplicate,
    overused_subjects,
)
from store_listing.orchestration.typographic_hero import HeroCopy, build_typographic_hero_prompt

DAY = date(2026, 8, 12)


def _seed(seed_id: int = 1, query: str = "beekeeping shirt") -> BriefableCandidate:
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


def _brief(**overrides: Any) -> DesignBrief:
    fields: dict[str, Any] = {
        "concept": "Weekend beekeeper",
        "product_type": "dtf_apparel",
        "specific_products": ["t-shirt"],
        "audience": "beekeepers",
        "visual_style": "bold",
        "confidence": 80,
        "reasoning": "trending",
        "source_seed_ids": [1],
        "layout_type": "emblem",
        "copy_mode": "caption",
        "headline_text": "Buzz",
        "tagline_text": "Daily",
        "scene_description": "a honeybee hauling an oversized honeycomb",
    }
    fields.update(overrides)
    return DesignBrief(**fields)


def _answer(concept: str, **overrides: Any) -> dict[str, Any]:
    answer: dict[str, Any] = {
        "concept": concept,
        "product_type": "dtf_apparel",
        "confidence": 80,
        "source_seed_ids": [1],
        "layout_type": "auto",
        "copy_mode": "caption",
        "kicker_text": "Keep",
        "headline_text": "Buzzing",
        "tagline_text": "Along",
        "scene_description": "a honeybee hauling an oversized honeycomb",
    }
    answer.update(overrides)
    return answer


def _run(answers: list[dict[str, Any]], recent: list[str], query: str = "beekeeping shirt"):
    db = MagicMock()
    db.list_briefable_seeds.return_value = [_seed(1, query)]
    db.list_active_materials.return_value = []
    db.list_recent_brief_concepts.return_value = recent
    db.insert_design_brief.return_value = 1
    choice = MagicMock()
    choice.message.content = json.dumps({"briefs": answers})
    raw = MagicMock()
    raw.headers = {}
    raw.parse.return_value = MagicMock(choices=[choice])
    llm = MagicMock()
    llm.with_raw_response.create.return_value = raw
    generate_design_briefs(db, llm, "test-model", today=DAY)
    return [call.kwargs for call in db.insert_design_brief.call_args_list]


@pytest.fixture(autouse=True)
def _one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("store_listing.orchestration.design_briefs.MIN_EVERGREEN_BRIEFS", 0)
    monkeypatch.setattr(
        "store_listing.orchestration.design_briefs.get_upcoming_events", lambda _today: []
    )


class TestPeopleOnlyWhenAsked:
    def test_a_scene_with_a_person_keeps_the_guidance(self) -> None:
        prompt = build_flux_prompt(_brief(scene_description="a farmer carrying a hay bale"))

        assert PERSON_CONSTRAINT in prompt

    def test_a_scene_without_a_person_keeps_people_out(self) -> None:
        brief = _brief()
        prompt = build_flux_prompt(brief)

        assert PERSON_CONSTRAINT not in prompt
        assert "family" not in prompt.lower()

    def test_a_hero_without_a_person_keeps_people_out(self) -> None:
        prompt = build_typographic_hero_prompt(
            HeroCopy(hero="BUZZ", subject="a honeybee", sticker=False)
        )

        assert PERSON_CONSTRAINT not in prompt

    def test_a_hero_with_a_person_keeps_the_guidance(self) -> None:
        prompt = build_typographic_hero_prompt(
            HeroCopy(hero="BUZZ", subject="a farmer carrying a hay bale", sticker=False)
        )

        assert PERSON_CONSTRAINT in prompt

    def test_a_personal_brief_keeps_the_guidance(self) -> None:
        assert PERSON_CONSTRAINT in build_flux_prompt(_brief(personal_use=True))


class TestNoFixedExamples:
    @pytest.mark.parametrize(
        "example",
        (
            "gnome",
            "raccoon",
            "teacup",
            "tortoise",
            "quit hogging",
            "sunday supper",
            "cats sleep here",
            "little things i love",
            "fuhn-kul",
            "powered by coffee",
            "kitchen commute",
            "i brought snacks",
            "crush the day",
            "still row",
            "nothing has to be happening",
            "still-life",
        ),
    )
    def test_the_prompt_has_no_example_to_copy(self, example: str) -> None:
        assert example not in system_prompt(["dtf_apparel"]).lower()

    def test_the_prompt_asks_for_a_subject_from_the_seed_in_action(self) -> None:
        prompt = system_prompt(["dtf_apparel"]).lower()

        assert "only this seed" in prompt
        assert "in action" in prompt


class TestFreshSubjects:
    RECENT = (
        "A welder's mask and a cup of coffee",
        "Welder's coffee break moment",
        "A welder at lunch with coffee",
        "Welder pride on the job",
        "The welder's toolbox",
        "A heron fishing at dawn",
    )

    def test_only_repeated_subjects_are_listed(self) -> None:
        subjects = overused_subjects(self.RECENT)

        assert "welder" in subjects
        assert "heron" not in subjects
        assert len(subjects) <= 8

    def test_the_prompt_carries_subjects_and_not_whole_concepts(self) -> None:
        messages = build_brief_prompt([_seed()], [], DAY, recent_concepts=list(self.RECENT))
        payload = json.loads(messages[1]["content"])

        assert "concepts_to_avoid" not in payload
        assert "welder" in payload["overused_subjects"]
        assert "heron" not in messages[1]["content"]

    def test_a_reworded_concept_is_a_near_duplicate(self) -> None:
        assert is_near_duplicate(
            "scale: tiny hiker planting a flag in a giant mountain range",
            "A tiny hiker planting flag in giant mountain range",
        )

    def test_a_different_idea_on_the_same_topic_is_kept(self) -> None:
        assert not is_near_duplicate("Coffee mug racing a sunrise", "Coffee bean juggling donuts")
        assert not is_near_duplicate("Concept 1", "Concept 2")

    @pytest.mark.parametrize(
        "text",
        (
            "a raccoon caught mid-heist, paws full of snack wrappers",
            "A garden gnome driving a night train through a kitchen setting",
            "Powered By Coffee",
            "Quit hogging the nuts",
        ),
    )
    def test_a_copied_example_is_caught(self, text: str) -> None:
        assert copied_example(text)

    def test_an_original_idea_is_not_a_copied_example(self) -> None:
        assert copied_example("a raccoon balancing on a fence post") is None

    def test_a_batch_drops_near_duplicates_and_copies(self) -> None:
        stored = _run(
            [
                _answer("Tiny hiker planting flag in giant mountain range"),
                _answer("Office fuel", headline_text="Powered By Coffee"),
                _answer("Beekeeper guarding the last jar of honey"),
            ],
            ["A tiny hiker planting a flag in a giant mountain range"],
        )

        assert [row["concept"] for row in stored] == ["Beekeeper guarding the last jar of honey"]

    def test_an_overused_subject_foreign_to_the_seed_is_dropped(self) -> None:
        stored = _run([_answer("Welder juggling sparks at midnight")], list(self.RECENT))

        assert stored == []

    def test_an_overused_subject_from_the_seed_is_kept(self) -> None:
        stored = _run(
            [_answer("Welder juggling sparks at midnight")],
            list(self.RECENT),
            query="funny welding shirts",
        )

        assert [row["concept"] for row in stored] == ["Welder juggling sparks at midnight"]


class TestEachSlotHasASeed:
    def test_slots_are_given_different_seeds(self) -> None:
        queries = ["beekeeping shirt", "fishing shirt", "baking shirt", "golf shirt"]
        seeds = [_seed(index, query) for index, query in enumerate(queries, start=1)]

        messages = build_brief_prompt(seeds, [], DAY)
        slots = json.loads(messages[1]["content"])["brief_slots"]

        assert {slot["seed"] for slot in slots[:4]} == {"beekeeping", "fishing", "baking", "golf"}
        assert all(slot["seed_id"] in (1, 2, 3, 4) for slot in slots)

    def test_a_slot_seed_is_the_topic_without_the_listing(self) -> None:
        seed = _seed(1, "fishing shirt for women | comfort colors tee")

        slots = json.loads(build_brief_prompt([seed], [], DAY)[1]["content"])["brief_slots"]

        assert slots[0]["seed"] == "fishing"

    def test_seeds_without_a_usable_topic_get_no_slot(self) -> None:
        seeds = [
            _seed(1, "anime posters demon slayer mitsuri"),
            _seed(2, "waterproof glossy set"),
            _seed(3, "funny t-shirt"),
            _seed(4, "fishing shirt"),
        ]

        slots = json.loads(build_brief_prompt(seeds, [], DAY)[1]["content"])["brief_slots"]

        assert {slot["seed_id"] for slot in slots} == {4}

    def test_one_event_gets_no_more_than_its_share_of_slots(self) -> None:
        seeds = [
            _seed(index, f"christmas {word} shirt")
            for index, word in enumerate(("cookie", "sweater", "lights", "cocoa"), start=1)
        ]
        seeds.append(_seed(9, "fishing shirt"))

        messages = build_brief_prompt(
            seeds, [{"name": "christmas", "days_until": 5}], date(2026, 12, 20)
        )
        slots = json.loads(messages[1]["content"])["brief_slots"]
        row = next(slot for slot in slots if slot.get("observance_drawing"))

        assert "christmas" in row["seed"]
        assert sum("christmas" in slot.get("seed", "") for slot in slots) <= 2

    def test_a_brief_that_forgets_its_seed_is_linked_to_its_slot_seed(self) -> None:
        db = MagicMock()
        db.list_briefable_seeds.return_value = [_seed(7)]
        db.list_active_materials.return_value = []
        db.list_recent_brief_concepts.return_value = []
        db.insert_design_brief.return_value = 1
        choice = MagicMock()
        choice.message.content = json.dumps(
            {"briefs": [_answer("Beekeeper on guard", brief=1, source_seed_ids=[])]}
        )
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = MagicMock(choices=[choice])
        llm = MagicMock()
        llm.with_raw_response.create.return_value = raw

        generate_design_briefs(db, llm, "test-model", today=DAY)

        db.insert_brief_source.assert_called_once_with(brief_id=1, active_seed_id=7)


class TestBriefsKeepTheirSlot:
    def test_lines_survive_a_wrong_copy_mode_on_a_named_layout(self) -> None:
        answer = _answer("Bees", brief=1, silhouette="icon_row", copy_mode="no_text")

        briefs = parse_brief_response(json.dumps({"briefs": [answer]}))

        assert briefs[0].tagline_text == "Along"

    def _slots(self) -> list[str | None]:
        return plan_silhouette_slots(8, DAY.isoformat())

    def test_the_answer_is_asked_to_name_its_slot(self) -> None:
        messages = build_brief_prompt([_seed()], [], DAY)
        slots = json.loads(messages[1]["content"])["brief_slots"]

        assert '"brief": 1' in messages[0]["content"]
        assert all(slot["shape"] for slot in slots)

    def test_a_lettering_slot_gets_no_idea_device(self) -> None:
        messages = build_brief_prompt([_seed()], [], DAY)
        for slot in json.loads(messages[1]["content"])["brief_slots"]:
            lettering = slot["silhouette"] in ("vintage_stack", "dictionary")
            assert (slot["idea_device"] is None) == lettering

    def test_a_slot_named_as_text_is_read(self) -> None:
        briefs = parse_brief_response(json.dumps({"briefs": [_answer("Bees", brief="5")]}))

        assert briefs[0].prompt_slot == 4

    def test_a_brief_moves_to_a_slot_with_the_layout_it_was_written_for(self) -> None:
        slots = self._slots()
        wrong = slots.index("dictionary")
        briefs = parse_brief_response(
            json.dumps({"briefs": [_answer("Bees", brief=wrong + 1, silhouette="band_crest")]})
        )

        assigned = assign_batch_silhouettes(briefs, DAY.isoformat(), planned=8)

        assert assigned[0].silhouette == "band_crest"

    def test_a_layout_named_in_the_concept_is_honoured(self) -> None:
        slots = self._slots()
        wrong = slots.index("dictionary")
        brief = _brief(concept="Band crest for beekeepers", prompt_slot=wrong)

        assigned = assign_batch_silhouettes([brief], DAY.isoformat(), planned=8)

        assert assigned[0].silhouette == "band_crest"

    def test_a_wordless_brief_on_a_lettering_slot_draws_its_own_scene(self) -> None:
        brief = apply_silhouette(
            _brief(headline_text=None, tagline_text=None, copy_mode="no_text"), "vintage_stack"
        )

        assert brief.scene_description == "a honeybee hauling an oversized honeycomb"

    def test_a_bare_concept_is_never_the_scene(self) -> None:
        brief = _brief(
            concept="Five ordinary kitchen objects",
            headline_text=None,
            tagline_text=None,
            scene_description=None,
            prompt_slot=self._slots().index("vintage_stack"),
        )

        assert apply_silhouette(brief, "vintage_stack").scene_description is None
        assert assign_batch_silhouettes([brief], DAY.isoformat(), planned=8) == []

    def test_lines_without_a_scene_move_to_a_lettering_slot(self) -> None:
        brief = _brief(scene_description=None, prompt_slot=self._slots().index("band_crest"))

        assigned = assign_batch_silhouettes([brief], DAY.isoformat(), planned=8)

        assert assigned[0].layout_type == "text_only"
        assert assigned[0].headline_text == "Buzz"

    def test_a_lettering_brief_whose_words_are_dropped_is_dropped(self) -> None:
        drop = CopyBlockReview("drop")
        review = CopyReview(1, True, drop, drop, drop, confidence=0.9)

        assert apply_copy_reviews([apply_silhouette(_brief(), "vintage_stack")], [review]) == []

    def test_the_editor_cannot_take_a_lockup_apart(self) -> None:
        brief = apply_silhouette(
            _brief(subtitle_text="(buzz) - noun", tagline_text="the sound of a busy hive"),
            "dictionary",
        )
        keep, drop = CopyBlockReview("keep"), CopyBlockReview("drop")

        kept = apply_copy_reviews([brief], [CopyReview(1, False, keep, keep, drop)])

        assert kept[0].tagline_text == "the sound of a busy hive"

    def test_a_rewrite_too_long_for_its_lockup_is_not_used(self) -> None:
        brief = apply_silhouette(_brief(kicker_text="Bees"), "collegiate_arch")
        review = CopyReview(
            1,
            False,
            CopyBlockReview("rewrite", "Keep On Buzzing"),
            CopyBlockReview("rewrite", "Hives"),
            CopyBlockReview("keep"),
        )

        kept = apply_copy_reviews([brief], [review])

        assert (kept[0].kicker_text, kept[0].headline_text) == ("Bees", "Buzz")

    def test_a_stored_wordless_stack_is_not_drawn_from_its_concept(self) -> None:
        db = MagicMock()
        db.list_briefs_without_images.return_value = [
            {
                "id": 3,
                "concept": "Five ordinary kitchen objects",
                "product_type": "dtf_apparel",
                "layout_type": "text_only",
                "copy_mode": "caption",
                "silhouette": "vintage_stack",
            }
        ]
        comfyui = MagicMock()

        result = generate_images_for_briefs(
            db_client=db, comfyui_client=comfyui, s3_client=MagicMock()
        )

        assert result["images_generated"] == 0
        comfyui.generate_qwen_image.assert_not_called()


def _writer(*answers: dict[str, Any] | str) -> MagicMock:
    raws = []
    for answer in answers:
        choice = MagicMock()
        choice.message.content = answer if isinstance(answer, str) else json.dumps(answer)
        raw = MagicMock()
        raw.headers = {}
        raw.parse.return_value = MagicMock(choices=[choice])
        raws.append(raw)
    llm = MagicMock()
    llm.with_raw_response.create.side_effect = raws
    return llm


class TestLockupWordsAreWrittenAsOnePhrase:
    def test_a_whole_phrase_is_split_across_the_layout(self) -> None:
        brief = apply_silhouette(_brief(kicker_text="Hive"), "collegiate_arch")
        llm = _writer({"options": ["Honey is worth every sting", "Bees Pay Rent."]})

        kept, issues = review_batch_copy(llm, "model", [brief], seeds={1: "beekeeping shirt"})

        assert issues == []
        assert (kept[0].kicker_text, kept[0].headline_text, kept[0].tagline_text) == (
            "Bees",
            "Pay",
            "Rent",
        )
        assert "Bees / Pay / Rent" in kept[0].visual_style
        prompt = json.dumps(llm.with_raw_response.create.call_args.kwargs["messages"])
        assert "beekeeping" in prompt
        assert "unprinted" not in prompt

    @pytest.mark.parametrize(
        ("silhouette", "phrase"),
        [
            ("vintage_stack", "My bees work harder than me"),
            ("retro_badge", "Sweet on the bees"),
            ("band_crest", "Stung again and still smiling"),
            ("market_label", "I spend my weekends chasing the queen"),
            ("pun_frame", "Show me the honey"),
            ("icon_row", "Hive mind"),
            ("icon_wreath", "Everything I love comes from the hive"),
        ],
    )
    def test_every_layout_reads_the_phrase_in_order(self, silhouette: str, phrase: str) -> None:
        brief = apply_silhouette(_brief(kicker_text="Hive"), silhouette)

        kept, _ = review_batch_copy(_writer({"options": [phrase]}), "model", [brief])

        assert " ".join(reading_order(kept[0])) == phrase

    def test_a_comma_marks_where_the_lines_break(self) -> None:
        brief = apply_silhouette(_brief(kicker_text="Hive"), "vintage_stack")

        kept, _ = review_batch_copy(
            _writer({"options": ["Honey first, questions later"]}), "model", [brief]
        )

        assert reading_order(kept[0]) in {
            ("Honey first", "questions", "later"),
            ("Honey", "first", "questions later"),
        }

    def test_a_dictionary_gets_a_whole_entry(self) -> None:
        brief = apply_silhouette(_brief(subtitle_text="(buzz) - noun"), "dictionary")
        entry = {
            "word": "Hivefive",
            "pronunciation": "(hive-five) - noun",
            "definition": "The greeting beekeepers share after a sting-free afternoon.",
        }

        kept, _ = review_batch_copy(_writer({"options": [entry]}), "model", [brief])

        assert reading_order(kept[0]) == tuple(entry.values())

    def test_two_shirts_in_a_batch_do_not_share_a_phrase(self) -> None:
        brief = apply_silhouette(_brief(kicker_text="Hive"), "collegiate_arch")
        answer = {"options": ["Bees pay rent", "Honey heals everything"]}

        llm = _writer(answer, {"best": 2}, answer)

        kept, _ = review_batch_copy(llm, "model", [brief, brief])

        assert [" ".join(reading_order(b)) for b in kept] == [
            "Honey heals everything",
            "Bees pay rent",
        ]

    def test_an_unusable_idea_is_dropped(self) -> None:
        brief = apply_silhouette(_brief(kicker_text="Hive"), "collegiate_arch")

        kept, _ = review_batch_copy(
            _writer({"reject": "a licensed character", "options": []}), "model", [brief]
        )

        assert kept == []

    def test_a_failed_call_keeps_the_draft_and_the_other_rewrites(self) -> None:
        first = apply_silhouette(_brief(kicker_text="Hive"), "collegiate_arch")
        second = apply_silhouette(_brief(kicker_text="Wax"), "collegiate_arch")
        llm = _writer({"options": ["Bees pay rent"]}, "not json", "not json")

        kept, issues = review_batch_copy(llm, "model", [first, second])

        assert issues == []
        assert kept[0].headline_text == "pay"
        assert kept[1].kicker_text == "Wax"


def test_a_second_attempt_only_fills_the_open_slots() -> None:
    db = MagicMock()
    db.list_briefable_seeds.return_value = [_seed(1), _seed(2, "kayaking shirt")]
    db.list_active_materials.return_value = []
    db.list_recent_brief_concepts.return_value = ["Paddling upstream on purpose"]
    db.insert_design_brief.return_value = 1
    first = {
        "briefs": [
            _answer("Weekend beekeeper", brief=1),
            _answer("Paddling upstream on purpose", brief=2, source_seed_ids=[2]),
        ]
    }
    second = {
        "briefs": [
            _answer("Queen of the orchard", brief=1, headline_text="Reign"),
            _answer(
                "Capsizing with confidence",
                brief=2,
                source_seed_ids=[2],
                headline_text="Flip",
                scene_description="a kayak flipping over a rapid",
            ),
        ]
    }
    llm = _writer(first, second, *([{"briefs": []}] * 40))

    generate_design_briefs(db, llm, "test-model", today=DAY)

    concepts = [call.kwargs["concept"] for call in db.insert_design_brief.call_args_list]
    assert "Queen of the orchard" not in concepts
    assert "Capsizing with confidence" in concepts

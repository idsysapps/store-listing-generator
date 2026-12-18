"""Unit tests for the diversity of a batch of design briefs (issue #200).

A batch of briefs used to be whatever the model felt like on the day, and
the rules the prompts shared used a holiday as their example, so a season
took the whole batch.
"""

import json
import re
from dataclasses import dataclass, field

from store_listing.orchestration.brief_mix import (
    enforce_brief_mix,
    enforce_devotion_cap,
    evergreen_count,
    is_devotion_text,
)
from store_listing.orchestration.brief_prompts import (
    DESIGN_ONLY_RULES,
    DIVERSITY_RULES,
    LAYOUT_RULES,
    PRODUCT_CATALOG,
    SEASONAL_WORDS,
    SELLABILITY_RULES,
    VOICE_RULES,
    content_scope_rules,
    layout_rules,
)
from store_listing.orchestration.design_briefs import (
    build_brief_prompt,
    diversity_rules,
    system_prompt,
)


@dataclass
class _Brief:
    concept: str
    confidence: int = 80
    source_seed_ids: list[int] = field(default_factory=list)


class TestSharedRulesHaveNoSeasonalExample:
    def test_the_shared_rules_mention_no_holiday(self) -> None:
        rules = (f"{PRODUCT_CATALOG} {LAYOUT_RULES} {DESIGN_ONLY_RULES} {DIVERSITY_RULES}").lower()

        for word in SEASONAL_WORDS:
            assert not re.search(rf"\b{re.escape(word)}", rules), f"the rules mention {word}"


class TestTheConceptRule:
    def test_says_the_concept_is_the_idea_not_the_scene(self) -> None:
        rules = DESIGN_ONLY_RULES.lower()

        assert "the concept is the idea" in rules
        assert "not a description of the picture" in rules


class TestDiversityRules:
    def test_the_rules_name_the_quota_per_event(self) -> None:
        rules = diversity_rules(max_per_theme=2, min_evergreen=4)

        assert "At most 2 briefs" in rules

    def test_the_rules_name_the_evergreen_minimum(self) -> None:
        rules = diversity_rules(max_per_theme=2, min_evergreen=4)

        assert "At least 4 briefs" in rules

    def test_the_rules_say_the_calendar_is_not_the_default(self) -> None:
        rules = diversity_rules().lower()

        assert "not the default" in rules


class TestBuildBriefPrompt:
    def _messages(self, **kwargs):
        from store_listing.orchestration.design_briefs import BriefableCandidate

        candidate = BriefableCandidate(
            active_seed_id=1,
            query="dad jokes shirt",
            source="google",
            query_type="rising",
            score=100,
            delta=5000,
            promotion_score=5000,
        )
        return build_brief_prompt(
            candidates=[candidate],
            context=kwargs.pop("context", []),
            today=kwargs.pop("today", __import__("datetime").date(2026, 10, 21)),
            **kwargs,
        )

    def test_the_prompt_caps_the_briefs_per_event(self) -> None:
        messages = self._messages()

        assert "At most" in messages[0]["content"]

    def test_the_prompt_requires_evergreen_briefs(self) -> None:
        messages = self._messages()

        assert "evergreen" in messages[0]["content"]

    def test_the_prompt_does_not_pass_the_event_seed_lists(self) -> None:
        messages = self._messages(
            context=[{"name": "halloween", "days_until": 10, "seeds": ["spooky mug"]}]
        )

        payload = json.loads(messages[1]["content"])
        assert payload["upcoming_events"] == [
            {"name": "halloween", "days_until": 10, "theme": "halloween"}
        ]
        assert "spooky mug" not in messages[1]["content"]

    def test_the_prompt_asks_for_evergreen_reasoning(self) -> None:
        messages = self._messages()

        assert "timely or evergreen" in messages[0]["content"]

    def test_extra_instructions_reach_the_prompt(self) -> None:
        messages = self._messages(extra_instructions=["Write more evergreen briefs."])

        assert "Write more evergreen briefs." in messages[0]["content"]


class TestEnforceBriefMix:
    def test_the_briefs_past_the_event_quota_are_dropped(self) -> None:
        briefs = [
            _Brief("Pumpkin Party", source_seed_ids=[1]),
            _Brief("Witch Brew", source_seed_ids=[1]),
            _Brief("Ghost Rider", source_seed_ids=[1]),
        ]
        seed_themes = {1: "halloween"}

        kept, dropped = enforce_brief_mix(briefs, seed_themes, max_per_theme=2)

        assert len(kept) == 2
        assert len(dropped) == 1

    def test_the_kept_briefs_are_the_most_confident_ones(self) -> None:
        briefs = [
            _Brief("Low", confidence=40, source_seed_ids=[1]),
            _Brief("High", confidence=90, source_seed_ids=[1]),
            _Brief("Middle", confidence=60, source_seed_ids=[1]),
        ]
        seed_themes = {1: "halloween"}

        kept, _dropped = enforce_brief_mix(briefs, seed_themes, max_per_theme=2)

        assert [brief.concept for brief in kept] == ["High", "Middle"]

    def test_two_events_keep_their_own_quota(self) -> None:
        briefs = [
            _Brief("Pumpkin Party", source_seed_ids=[1]),
            _Brief("Witch Brew", source_seed_ids=[1]),
            _Brief("Christmas Sweater", source_seed_ids=[2]),
            _Brief("Santa Mug", source_seed_ids=[2]),
        ]
        seed_themes = {1: "halloween", 2: "christmas"}

        kept, dropped = enforce_brief_mix(briefs, seed_themes, max_per_theme=2)

        assert len(kept) == 4
        assert dropped == []

    def test_evergreen_briefs_are_never_dropped(self) -> None:
        briefs = [
            _Brief("Pumpkin Party", source_seed_ids=[1]),
            _Brief("Witch Brew", source_seed_ids=[1]),
            _Brief("Coffee Cat", source_seed_ids=[2]),
            _Brief("Garden Gnome", source_seed_ids=[3]),
        ]
        seed_themes = {1: "halloween", 2: None, 3: "pets"}

        kept, _dropped = enforce_brief_mix(briefs, seed_themes, max_per_theme=2)

        assert "Coffee Cat" in [brief.concept for brief in kept]
        assert "Garden Gnome" in [brief.concept for brief in kept]

    def test_the_evergreen_count_ignores_the_event_briefs(self) -> None:
        briefs = [
            _Brief("Pumpkin Party", source_seed_ids=[1]),
            _Brief("Coffee Cat", source_seed_ids=[2]),
        ]
        seed_themes = {1: "halloween", 2: None}

        assert evergreen_count(briefs, seed_themes) == 1


@dataclass
class _Copy:
    concept: str
    confidence: int = 80
    headline_text: str | None = None
    tagline_text: str | None = None
    kicker_text: str | None = None
    scene_description: str | None = None
    visual_style: str | None = None
    source_seed_ids: list[int] = field(default_factory=list)


class TestDevotionIsTheException:
    def test_the_scope_fits_the_audience_without_naming_the_faith(self) -> None:
        rules = content_scope_rules().lower()

        assert "most designs do not name the faith" in rules
        assert "do not turn a hobby" in rules
        assert "leaving the faith unnamed" in rules
        assert "only when the seed is already a devotion" in rules

    def test_a_seasonal_family_shirt_is_not_a_devotion(self) -> None:
        assert not is_devotion_text("Christmas Family")
        assert not is_devotion_text("Santa")
        assert not is_devotion_text("an easter lily")
        assert not is_devotion_text("ugly sweater")

    def test_a_batch_keeps_one_devotion_and_drops_the_rest(self) -> None:
        briefs = [
            _Copy("Rosary", confidence=90, headline_text="Daily Rosary"),
            _Copy("Sacred Heart", confidence=70, headline_text="Sacred Heart"),
            _Copy("Family Faith Anchor", confidence=60, headline_text="Faith"),
            _Copy("The Bread of Life", confidence=55, headline_text="Bread"),
            _Copy("Coffee", confidence=50, headline_text="One More Cup"),
            _Copy("Fishing", confidence=50, headline_text="On The Water"),
            _Copy("Softball", confidence=50, headline_text="Weekend Warrior"),
            _Copy("Plants", confidence=40, headline_text="Houseplant"),
        ]

        kept, dropped = enforce_devotion_cap(briefs, max_devotional=1)

        assert [brief.concept for brief in kept if _is_devotion(brief)] == ["Rosary"]
        assert "Coffee" in [brief.concept for brief in kept]
        assert "Fishing" in [brief.concept for brief in kept]
        assert "Softball" in [brief.concept for brief in kept]
        assert "Plants" in [brief.concept for brief in kept]
        assert {brief.concept for brief in dropped} == {
            "Sacred Heart",
            "Family Faith Anchor",
            "The Bread of Life",
        }

    def test_big_bread_on_a_food_seed_is_not_kept_as_a_devotion(self) -> None:
        assert not is_devotion_text("Big Bread")
        brief = _Copy(
            "Big Bread",
            headline_text="Bread",
            visual_style="Lettering only: Lord / Bread / Of The.",
            source_seed_ids=[7],
        )

        kept, dropped = enforce_devotion_cap([brief], max_devotional=1, seed_themes={7: "food"})

        assert [b.concept for b in kept] == []
        assert [b.concept for b in dropped] == ["Big Bread"]


def _is_devotion(brief: _Copy) -> bool:
    return any(
        is_devotion_text(text)
        for text in (
            brief.concept,
            brief.headline_text,
            brief.tagline_text,
            brief.kicker_text,
            brief.scene_description,
        )
    )


class TestSellabilityNamesABuyer:
    def test_the_rules_ask_for_one_buyer_and_a_lockup(self) -> None:
        rules = SELLABILITY_RULES.lower()

        assert "one buyer" in rules
        assert "lockup" in rules
        assert "having fun" in rules
        assert "only for a seed that is already a devotion" in rules
        for word in SEASONAL_WORDS:
            assert not re.search(rf"\b{re.escape(word)}\b", rules), word

    def test_the_diversity_rules_keep_fun_ahead_of_a_devotion(self) -> None:
        rules = DIVERSITY_RULES.lower()

        assert "trades" in rules
        assert "pets" in rules
        assert "a devotion stays on a devotion seed" in rules
        for word in SEASONAL_WORDS:
            assert not re.search(rf"\b{re.escape(word)}\b", rules), word


class TestTheTaglineRule:
    def test_does_not_ask_the_tagline_to_name_the_occasion(self) -> None:
        rules = (SELLABILITY_RULES + VOICE_RULES).lower()

        assert "the tagline names the occasion" not in rules
        assert "only names the occasion" in rules


class TestTheDtfRules:
    def test_the_dtf_batch_is_told_the_garment_is_the_background(self) -> None:
        prompt = system_prompt(["dtf_apparel"]).lower()

        assert "the garment is the background" in prompt
        assert "printed backdrop" in prompt

    def test_a_non_dtf_batch_does_not_get_the_dtf_rules(self) -> None:
        prompt = system_prompt(["sublimation"]).lower()

        assert "the garment is the background" not in prompt

    def test_the_dtf_layout_note_says_the_shirt_is_the_background(self) -> None:
        rules = layout_rules(["dtf_apparel"]).lower()

        assert "garment colour is the background" in rules
        assert "do not fill the print area" in rules

    def test_the_first_material_is_the_garment(self) -> None:
        prompt = system_prompt(["dtf_apparel"]).lower()

        assert "the first one is the garment" in prompt
        assert "font_color must contrast" in prompt

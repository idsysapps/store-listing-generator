"""LLM-driven design brief generation from curated trend signals.

Synthesizes active seeds and their trend data into actionable design
briefs that a graphic designer can immediately execute.
"""

from __future__ import annotations

import json
import logging
import os
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from typing import Any, Final, Protocol

from store_listing.orchestration.art_direction import family_for, preset_for
from store_listing.orchestration.brand_guard import licensed_brand
from store_listing.orchestration.brief_mix import (
    BRIEF_MIX_REGENERATE_ONCE,
    DEVOTION_CAP_REGENERATE_ONCE,
    MAX_BRIEFS_PER_THEME,
    MAX_DEVOTIONAL_BRIEFS,
    MIN_EVERGREEN_BRIEFS,
    classify_brief_mix,
    enforce_brief_mix,
    enforce_devotion_cap,
    enforce_style_mix,
    event_theme_for_query,
    evergreen_count,
    is_devotion_seed,
    known_event_names,
)
from store_listing.orchestration.brief_prompts import (
    DESIGN_ONLY_RULES,
    DIVERSITY_RULES,
    art_direction_rules,
    concept_freshness_rules,
    content_scope_rules,
    copy_mode_rules,
    dtf_rules,
    layout_rules,
    product_belongs_to,
    product_catalog,
    sellability_rules,
    voice_rules,
)
from store_listing.orchestration.content_scope import content_rejection
from store_listing.orchestration.context_seeds import get_upcoming_events
from store_listing.orchestration.copy_modes import (
    CAPTION,
    HERO_LAYOUT_TYPES,
    NO_TEXT,
    TYPE_HERO,
    assign_batch_copy_modes,
    clean_kicker,
    copy_mode_from_row,
    normalise_copy_mode,
    normalise_kicker,
)
from store_listing.orchestration.design_silhouettes import (
    assign_batch_silhouettes,
    plan_silhouette_slots,
    reserve_observance_drawing,
    silhouette_for,
    silhouette_rules,
    slot_shape,
)
from store_listing.orchestration.design_templates import (
    LEGACY_LAYOUTS,
    TEMPLATE_IDS,
    assign_templates,
    canvas_size,
    resolve_template,
)
from store_listing.orchestration.guiding_trends import related_guiding_phrases, trends_from_payloads
from store_listing.orchestration.headline_voice import DEFAULT_VOICE, normalise_voice, screen_text
from store_listing.orchestration.idea_devices import (
    DEVICE_IDS,
    device_for,
    idea_device_rules,
    plan_device_slots,
)
from store_listing.orchestration.json_response import (
    LLMResponseParseError,
    extract_json_objects,
    merge_items,
)
from store_listing.orchestration.label_plates import (
    LabelPlate,
    plates_from_value,
    plates_to_value,
)
from store_listing.orchestration.llm_client import (
    create_answer,
    is_model_missing_error,
    model_error_message,
)
from store_listing.orchestration.pricing import (
    PricingPolicy,
    build_pricing,
    estimated_prices,
    fallback_positioning,
    policy_from_env,
    print_spec_for,
)
from store_listing.orchestration.promotion import ORIGIN_TREND
from store_listing.orchestration.scene_cleanup import without_backdrop
from store_listing.orchestration.scene_text import readable_mark_cues, strip_lettering
from store_listing.orchestration.seed_curation import (
    PRODUCT_TAGS,
    _log_llm_response,
    inherit_parent_seasons,
)
from store_listing.orchestration.subject_freshness import (
    copied_example,
    find_near_duplicate,
    overused_subjects,
    same_topic,
    seed_topic,
    stray_subject,
)
from store_listing.orchestration.text_integration import (
    ATTACHABLE_CARRIERS,
    SURFACE_METHODS,
    PlannedText,
    TextPlan,
    build_text_plan_entries,
    build_text_plan_prompt,
    carrier_is_attached,
    check_text_plan_fit,
    check_text_plan_mix,
    headstone_fits,
    infer_surface,
    read_text_plan_response,
    text_plan_from_value,
)

logger = logging.getLogger(__name__)

MAX_SEEDS_PER_BRIEF = int(os.environ.get("LLM_MAX_BRIEF_SEEDS", "20"))
MAX_BRIEFS = int(os.environ.get("LLM_MAX_BRIEFS", "8"))

# How long a concept stays in the store before the model may write it again.
# The same seed pool comes back every day, so without this the model wrote the
# same scenes over and over and the store filled with duplicate products
# (issue #270).
BRIEF_CONCEPT_COOLDOWN_DAYS = int(os.environ.get("LLM_BRIEF_CONCEPT_COOLDOWN_DAYS", "30"))


def _text_plan_enabled() -> bool:
    """Whether the batch gets a second pass that plans how its text lives."""
    return os.environ.get("LLM_TEXT_PLAN", "true").lower() not in ("0", "false", "no")


def _text_plan_regenerate_once() -> bool:
    """Whether a batch whose text mix is poor is planned once more."""
    return os.environ.get("LLM_TEXT_PLAN_REGENERATE", "true").lower() not in (
        "0",
        "false",
        "no",
    )


# Whether a batch whose text was rejected is asked for again with the reason.
BRIEF_TEXT_REGENERATE_ONCE = os.environ.get("LLM_BRIEF_TEXT_REGENERATE", "true").lower() not in (
    "0",
    "false",
    "no",
)


def system_prompt(enabled: Sequence[str] | None = None) -> str:
    """The prompt for the brief batch, offering only what is in production.

    The catalog names the product types that are in production right now, so
    a store that focuses on DTF apparel is never offered mugs (issue #215).
    """
    types = list(enabled) if enabled else sorted(PRODUCT_TAGS)
    catalog = product_catalog(types)
    product_types = ", ".join(f"'{t}'" for t in types)
    return (
        "You are a print-on-demand design strategist. Your job is to synthesize trend "
        "signals into actionable design briefs that a graphic designer can immediately "
        "execute.\n\n"
        f"{catalog}\n"
        f"{content_scope_rules()}\n"
        "For each brief:\n"
        "- concept: A specific, design-ready phrase or visual idea (not a category)\n"
        f"- product_type: exactly one of {product_types}\n"
        "- specific_products: array of 1-3 specific products from the catalog above\n"
        "- audience: who would buy this (demographics, interests)\n"
        "- visual_style: the colours and the details of this one design (colour "
        "palette, the details of the drawing). Do NOT name a style or a look in this "
        "field - the style_preset decides the look. Do NOT include any text/slogan "
        "either - text is rendered separately via the layout fields below.\n"
        "- confidence: 0-100, how confident you are this will sell\n"
        "- reasoning: why this concept is timely or evergreen and marketable (cite the "
        "trend signals)\n"
        "- source_seed_ids: array of seed IDs from the input that inspired this brief\n\n"
        "GUIDING TRENDS: guiding_trends are phrases that are popular right now. "
        "The seed or upcoming event is the trigger. When a related live phrase "
        "makes a better joke with that trigger, merge them into one idea: the "
        "concept, headline, kicker, and tagline may carry the combined joke. "
        "Leave the phrase unused when it does not fit. One brief, one joke. "
        "Do not paste two unrelated trends onto one shirt.\n\n"
        f"{layout_rules(types)}\n"
        f"{dtf_rules(types)}\n"
        f"{copy_mode_rules()}\n"
        f"{sellability_rules()}\n"
        f"{concept_freshness_rules()}\n"
        f"{voice_rules()}\n"
        f"{art_direction_rules()}\n"
        f"{idea_device_rules()}\n"
        f"{silhouette_rules()}\n"
        f"{DESIGN_ONLY_RULES}\n"
        "MATERIALS — picking the garment and the substrate:\n"
        "- recommended_materials: array of 1-3 objects from available_materials, each with "
        "{external_id, name, color, substrate_type, unit_cost}. The FIRST one is the garment the "
        "design is printed on; its color is the garment colour. Pick materials that suit the "
        "design, the product and the margin. Each material also carries cost_tier and "
        "estimated_retail for budget/standard/premium: pick a blank whose likely retail fits "
        "the product's price band. DTF bands are t-shirt $19.99-$29.99, hoodie/sweatshirt "
        "$34.99-$49.99, onesie $14.99-$19.99, hat/cap $19.99-$24.99 and tote $24.99-$34.99. "
        "A high-confidence design may use a premium blank; a weaker one should use a budget "
        "or standard blank.\n"
        "- If the first material's color is black or dark, the black areas of the design are "
        "the shirt, not ink: design in bright, light colours. If it is light or white, the "
        "design is printed in ink. Vary the garment colour across the batch.\n"
        "- Never write the headline, the tagline, or a label into the scene. "
        "label_plates is how a picture carries short labels that must be read, "
        "such as the keys of a control. Each plate is a region and an ordered "
        "list of marks, and each mark is at most four characters. The scene "
        "describes those controls as blank shapes and does not contain the "
        "marks. Omit label_plates when the picture has no such labels.\n"
        "- font_color must contrast with the first material's color: a bright, light "
        "coloured ink on a black/dark garment, a deep coloured ink on a white/light garment.\n"
        "- Only recommend a material whose product_type matches the brief.\n"
        "- If no materials are available for the product_type, omit recommended_materials.\n\n"
        "IMPORTANT: Do not suggest designs requiring licensed IP (movie characters, "
        "team logos, brand names). Create original concepts inspired by cultural moments.\n\n"
        "Return ONLY valid JSON with this exact structure:\n"
        '{"briefs": [{"brief": 1, "silhouette": "the silhouette of that brief slot", '
        '"source_seed_ids": [the seed_id of that brief slot], '
        '"concept": "the joke or attitude behind the design, in a few words", '
        '"product_type": "...", "specific_products": [...], '
        '"audience": "...", "visual_style": "...", "confidence": 0-100, '
        '"reasoning": "...", '
        '"layout_type": "auto", "headline_text": "... or null", '
        '"tagline_text": "... or null", "copy_mode": "caption", '
        '"kicker_text": "... or null", "subtitle_text": "... or null", '
        '"footer_text": "... or null", "font_color": "#RRGGBB", '
        '"voice": "deadpan | loud | cozy", '
        '"idea_device": "juxtaposition | transformation | scale | narrative | '
        'collection | pattern or null", '
        '"style_preset": "vintage_screenprint | seventies_retro | halftone_comic | '
        "riso_two_color | hand_inked_woodcut | kawaii_flat | art_nouveau | "
        'distressed_band_tee", '
        '"scene_description": "...", '
        '"label_plates": [{"region": "center", "marks": ["1", "2"]}], '
        '"recommended_materials": [{"external_id": "...", "name": "...", '
        '"color": "...", "substrate_type": "...", "unit_cost": 0.00}]}]}'
    )


@dataclass(frozen=True)
class BriefableCandidate:
    active_seed_id: int
    query: str
    source: str
    query_type: str
    score: int
    delta: int
    promotion_score: int
    product_tags: list[str] = field(default_factory=list)
    origin: str = ORIGIN_TREND
    theme: str | None = None
    seasonal_window_end: date | None = None


VALID_LAYOUT_TYPES: set[str] = {
    "auto",
    "full_bleed",
    "text_only",
    # The templates the pipeline assigns.
    *TEMPLATE_IDS,
    # The ids the briefs used before the templates existed.
    *LEGACY_LAYOUTS,
}

# The most words a headline may have. A typography-only design without a
# headline falls back to its concept, and a long concept is not a headline.
MAX_HEADLINE_WORDS = 6


def headline_for_text_only(concept: str, headline_text: str | None) -> str | None:
    """The headline of a typography-only design.

    A typography-only design is nothing but its text, so it needs a headline.
    A short concept makes a fine headline, a long one does not.
    """
    if headline_text and headline_text.strip():
        return headline_text
    words = concept.split()
    if 1 <= len(words) <= MAX_HEADLINE_WORDS:
        return concept
    return None


@dataclass(frozen=True)
class DesignBrief:
    concept: str
    product_type: str
    specific_products: list[str]
    audience: str
    visual_style: str
    confidence: int
    reasoning: str
    source_seed_ids: list[int]
    layout_type: str = "full_bleed"
    headline_text: str | None = None
    tagline_text: str | None = None
    # How the design carries its words: 'type_hero', 'caption' or 'no_text'.
    # The template stays geometry; this is whether the design uses a copy
    # treatment at all and which model draws it (issue #258).
    copy_mode: str = CAPTION
    # A short line above the hero word. Only the typographic hero path draws it.
    kicker_text: str | None = None
    font_color: str | None = None
    regeneration_feedback: str | None = None
    scene_description: str | None = None
    # The copy a buyer reads on the product page. This is not the scene
    # description used to generate the artwork (issue #297).
    listing_description: str | None = None
    recommended_materials: list[dict[str, Any]] | None = None
    # The voice of the text of the design: 'deadpan', 'loud' or 'cozy'.
    voice: str = DEFAULT_VOICE
    # The family the text of the design is drawn in.
    font_family: str | None = None
    # The look the design is drawn in.
    style_preset: str | None = None
    # How the scene carries its idea: 'juxtaposition', 'transformation', ...
    idea_device: str | None = None
    # How the words live in the design: painted into the art, carved into a
    # stone, printed on a label. Written by the text-plan pass; None keeps the
    # design on the flat compositor treatment it had before (issue #246).
    text_plan: TextPlan | None = None
    # The recommended price and DTF print size for this brief, stored as a
    # snapshot so a later cost-book change cannot move an existing listing
    # (issue #295).
    pricing: dict[str, Any] | None = None
    # A commercial layout: vintage_stack, retro_badge, band_crest, flat_icon,
    # collegiate_arch or icon_row. None keeps the ordinary template.
    silhouette: str | None = None
    # A kicker the parser kept for a silhouette even when the brief is not a
    # hero. It is not stored; the silhouette assignment copies it onto
    # kicker_text when a slot draws it.
    stacked_kicker: str | None = None
    # Extra lines for a market label. They are not a hero kicker.
    subtitle_text: str | None = None
    footer_text: str | None = None
    # Short labels drawn onto blank controls after the picture is generated.
    # The strings are exact; the boxes are measured from the picture.
    label_plates: tuple[LabelPlate, ...] = ()
    # A personal item keeps the customer's words, including a franchise name.
    personal_use: bool = False
    # Reference photos and the facts behind a personal graphic. They are not
    # their own columns: they ride in the text_plan JSON and are read back here.
    reference_urls: tuple[str, ...] = ()
    design_facts: tuple[str, ...] = ()
    design_subjects: str | None = None
    design_lettering: str | None = None
    # Quoted shirt text is drawn by the compositor. A voice line is drawn by
    # the image model.
    customer_lettering: bool = False
    # Personal custom briefs only: qwen_image_2.1 (default) or flux2_dev.
    # Sellable briefs ignore this and stay on Flux Schnell.
    image_model: str | None = None
    # The brief_slot this answer was written for, 0-based. The silhouette
    # assignment uses it so a dropped brief does not deal a new shape.
    prompt_slot: int | None = None

    @property
    def garment_material(self) -> dict[str, Any] | None:
        """The first recommended material is the garment the design is printed on."""
        for material in self.recommended_materials or []:
            if isinstance(material, dict) and material.get("external_id"):
                return material
        return None

    @property
    def garment_color(self) -> str | None:
        """The colour of the published garment, or None for a legacy/custom brief."""
        material = self.garment_material
        colour = material.get("color") if material else None
        return colour.strip() if isinstance(colour, str) and colour.strip() else None


class DesignBriefDBClient(Protocol):
    def list_briefable_seeds(
        self, cooldown_days: int | None = None, limit: int | None = None
    ) -> list[BriefableCandidate]: ...

    def list_top_guiding_trends(self, limit: int = 8) -> list[dict[str, Any]]: ...

    def list_trend_seeds_with_parent(self) -> list[tuple[int, str]]: ...

    def assign_seed_season(self, seed_id: int, theme: str, seasonal_window_end: date) -> int: ...

    def list_recent_brief_concepts(self, days: int = 30) -> list[str]: ...

    def list_active_materials(
        self,
        product_type: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def insert_design_brief(
        self,
        concept: str,
        product_type: str,
        specific_products: list[str],
        audience: str,
        visual_style: str,
        confidence: int,
        reasoning: str,
        llm_model: str,
        batch_id: str,
        layout_type: str = "full_bleed",
        headline_text: str | None = None,
        tagline_text: str | None = None,
        copy_mode: str = CAPTION,
        kicker_text: str | None = None,
        font_color: str | None = None,
        scene_description: str | None = None,
        personal_use: bool = False,
        recommended_materials: list[dict[str, Any]] | None = None,
        voice: str = DEFAULT_VOICE,
        font_family: str | None = None,
        style_preset: str | None = None,
        text_plan: dict[str, Any] | None = None,
        pricing: dict[str, Any] | None = None,
        listing_description: str | None = None,
        silhouette: str | None = None,
        subtitle_text: str | None = None,
        footer_text: str | None = None,
        label_plates: list[dict[str, Any]] | None = None,
        image_status: str | None = None,
    ) -> int: ...

    def update_design_brief(
        self,
        brief_id: int,
        *,
        concept: str,
        product_type: str,
        specific_products: list[str],
        audience: str,
        visual_style: str,
        confidence: int,
        reasoning: str,
        llm_model: str,
        batch_id: str,
        layout_type: str = "full_bleed",
        headline_text: str | None = None,
        tagline_text: str | None = None,
        copy_mode: str = CAPTION,
        kicker_text: str | None = None,
        font_color: str | None = None,
        scene_description: str | None = None,
        personal_use: bool = False,
        voice: str = DEFAULT_VOICE,
        font_family: str | None = None,
        style_preset: str | None = None,
        text_plan: dict[str, Any] | None = None,
        listing_description: str | None = None,
        label_plates: list[dict[str, Any]] | None = None,
        image_status: str = "pending",
    ) -> None: ...

    def update_brief_image_status(
        self, brief_id: int, status: str, error: str | None = None
    ) -> None: ...

    def update_listing_description(
        self, brief_id: int, listing_description: str, visual_style: str
    ) -> None: ...

    def insert_brief_source(self, brief_id: int, active_seed_id: int) -> int | None: ...


def diversity_rules(
    max_per_theme: int = MAX_BRIEFS_PER_THEME,
    min_evergreen: int = MIN_EVERGREEN_BRIEFS,
) -> str:
    """The diversity rules with the quotas filled in."""
    return DIVERSITY_RULES.format(max_per_theme=max_per_theme, min_evergreen=min_evergreen)


def _concept_key(concept: str) -> str:
    """A concept as a key, so the same idea written twice reads the same."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", concept.lower()).split())


# A scene that is a photo of the blank is a product mockup, not print artwork.
# The brief prompt already forbids these; the model occasionally ignores it
# (issue #299). A mug drawn inside the picture is the graphic, so the word
# itself is allowed. "on a mug" is still a mockup.
_PRODUCT_CONTEXT_PHRASES: Final[tuple[str, ...]] = (
    "mockup",
    "mock-up",
    "product photo",
    "product shot",
    "product image",
    "product mockup",
    "on a t-shirt",
    "on a shirt",
    "on a hoodie",
    "on a sweatshirt",
    "on a tote",
    "on a mug",
    "on a tumbler",
    "on a phone case",
    "on a pillow",
    "on a blanket",
    "on a sticker sheet",
    "person wearing",
    "model wearing",
    "wearing a",
    "on a hanger",
    "flat lay",
)
_PRODUCT_NOUNS: Final[tuple[str, ...]] = (
    "t-shirt",
    "shirt",
    "tee",
    "hoodie",
    "sweatshirt",
    "tank top",
    "tote",
    "tote bag",
    "onesie",
    "tumbler",
    "phone case",
    "pillow",
    "blanket",
    "sticker sheet",
)
_NEGATION = re.compile(r"\b(?:no|without|not)\s+$", re.IGNORECASE)


def _positive_mention(text: str, phrase: str) -> bool:
    """Whether the phrase occurs somewhere that is not negated.

    A scene says "no mug" in a repair instruction; that is not a product scene.
    """
    for match in re.finditer(rf"\b{re.escape(phrase)}\b", text):
        prefix = text[max(0, match.start() - 16) : match.start()]
        if _NEGATION.search(prefix):
            continue
        return True
    return False


def _text_field(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    return value if isinstance(value, str) else None


def merchandise_rejection(raw: dict[str, Any]) -> str | None:
    """Why a brief answer is outside the theme library, or None when it is in it.

    The raw answer is screened before a no-text design clears its lines, so a
    theme that lived only in a headline is still dropped.
    """
    return content_rejection(
        ("concept", _text_field(raw, "concept")),
        ("headline", _text_field(raw, "headline_text")),
        ("tagline", _text_field(raw, "tagline_text")),
        ("kicker", _text_field(raw, "kicker_text")),
        ("subtitle", _text_field(raw, "subtitle_text")),
        ("footer", _text_field(raw, "footer_text")),
        ("scene", _text_field(raw, "scene_description")),
        ("audience", _text_field(raw, "audience")),
    )


# Cloth in the picture is the subject only when the concept is about that cloth.
# The blank itself (a shirt, a hoodie) is the product, so it is never the picture.
_CLOTH_NOUNS: Final[tuple[str, ...]] = (
    "jeans",
    "denim",
    "shorts",
    "pants",
    "trousers",
    "dress",
    "skirt",
    "blouse",
    "fabric",
    "sleeve",
    "collar",
    "jacket",
    "coat",
    "sweater",
)


def screen_scene(scene: str | None, concept: str | None = None) -> str | None:
    """Why a scene looks like a product mockup, or None when it is artwork."""
    if not scene:
        return None
    text = scene.lower()
    for phrase in _PRODUCT_CONTEXT_PHRASES:
        if _positive_mention(text, phrase):
            return f"the scene describes a product context: '{phrase}'"
    if _positive_mention(text, "dictionary entry"):
        return "the scene describes a dictionary entry text layout instead of a flat graphic"
    for phrase in (
        "no illustrative scene",
        "layout with typography",
        "typography only",
        "text-only layout",
    ):
        if phrase in text:
            return f"the scene describes a typography-only layout: '{phrase}'"
    for noun in _PRODUCT_NOUNS:
        if _positive_mention(text, noun):
            return f"the scene names the product '{noun}'"
    concept_text = concept.lower() if isinstance(concept, str) else ""
    for noun in _CLOTH_NOUNS:
        if _positive_mention(text, noun) and not _positive_mention(concept_text, noun):
            return f"the scene names cloth '{noun}' that the concept is not about"
    return None


def _drop_repeated_concepts(
    briefs: Sequence[DesignBrief],
    recent_concepts: Sequence[str],
    rejections: list[str],
    *,
    seeds: dict[int, str] | None = None,
    events: Sequence[str] = (),
) -> list[DesignBrief]:
    """The briefs whose concept the store does not have yet.

    The model is asked to write something new, but the same seed pool comes
    back every day and the model often lands on the same scene again. A
    repeat is a duplicate product, so it is dropped and the reason is
    collected for the batch that is asked again (issue #270).

    A reworded repeat, a copy of an old prompt example and an overused
    subject that has nothing to do with the brief's seeds go too (issue #423).
    """
    known = [concept for concept in recent_concepts if concept and concept.strip()]
    seen = {_concept_key(concept) for concept in known}
    overused = overused_subjects(known)
    kept: list[DesignBrief] = []
    for brief in briefs:
        key = _concept_key(brief.concept)
        if not key:
            kept.append(brief)
            continue
        if key in seen:
            rejections.append(f"the concept '{brief.concept}' is already in the store")
            continue
        reason = _stale_reason(brief, known, overused, seeds or {}, events)
        if reason is not None:
            logger.info("Dropping brief %r: %s", brief.concept, reason)
            rejections.append(reason)
            continue
        seen.add(key)
        known.append(brief.concept)
        kept.append(brief)
    return kept


def _stale_reason(
    brief: DesignBrief,
    known: Sequence[str],
    overused: Sequence[str],
    seeds: dict[int, str],
    events: Sequence[str],
) -> str | None:
    """Why a brief is too close to something the store has seen, or None."""
    for text in (brief.concept, brief.scene_description, brief.visual_style):
        if licensed_brand(text):
            return f"the brief '{brief.concept}' depicts a licensed name or character"
    twin = find_near_duplicate(brief.concept, known)
    if twin is not None:
        return f"the concept '{brief.concept}' repeats '{twin}', which is already in the store"
    lines = (
        brief.kicker_text or brief.stacked_kicker,
        brief.headline_text,
        brief.subtitle_text,
        brief.tagline_text,
        brief.footer_text,
    )
    # A line split across a lockup's fields is read as one.
    joined = " ".join(line for line in lines if line)
    for text in (brief.concept, brief.scene_description, joined):
        example = copied_example(text)
        if example is not None:
            return f"the brief '{brief.concept}' copies the worn-out idea '{example}'"
    own = [seeds[seed_id] for seed_id in brief.source_seed_ids if seed_id in seeds]
    # A brief that names no seed may have come from any of them.
    stray = stray_subject(brief.concept, overused, own or list(seeds.values()))
    if stray is not None and (not events or stray_subject(stray, overused, events)):
        return f"the subject '{stray}' is overused and has nothing to do with its seed"
    return None


def _material_cost_tier(cost: float | None, median: float) -> str:
    if cost is None or median <= 0:
        return "standard"
    if cost <= median * 0.8:
        return "budget"
    if cost >= median * 1.2:
        return "premium"
    return "standard"


def _enrich_materials_for_prompt(
    materials: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add the cost tier and estimated retail the model needs to pick a blank.

    The model is good at choosing a substrate that suits the design; it is bad
    at arithmetic. The tier and the three retail estimates ground its choice
    in the cost book instead of the abstract instruction to "suit the margin"
    (issue #295).
    """
    costs = [
        float(material["unit_cost"])
        for material in materials
        if isinstance(material, dict)
        and isinstance(material.get("unit_cost"), (int, float))
        and not isinstance(material.get("unit_cost"), bool)
    ]
    median = statistics.median(costs) if costs else 0.0
    enriched: list[dict[str, Any]] = []
    for material in materials:
        if not isinstance(material, dict):
            continue
        copy = dict(material)
        raw_cost = copy.get("unit_cost")
        cost = float(raw_cost) if isinstance(raw_cost, (int, float)) else None
        copy["cost_tier"] = _material_cost_tier(cost, median)
        product_types = copy.get("product_type")
        if isinstance(product_types, str):
            product_types = [product_types]
        if not product_types or "dtf_apparel" in product_types:
            estimates = estimated_prices(copy, "dtf_apparel", [], (1024, 1024))
            if estimates:
                copy["estimated_retail"] = estimates
        # The raw attributes are for the print-size resolver, not the prompt.
        copy.pop("attributes", None)
        enriched.append(copy)
    return enriched


def build_brief_prompt(
    candidates: list[BriefableCandidate],
    context: list[dict[str, Any]],
    today: date,
    materials: list[dict[str, Any]] | None = None,
    extra_instructions: list[str] | None = None,
    enabled: Sequence[str] | None = None,
    recent_concepts: Sequence[str] = (),
    guiding_trends: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    truncated = candidates[:MAX_SEEDS_PER_BRIEF]

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in truncated:
        by_source[c.source].append(
            {
                "id": c.active_seed_id,
                "query": c.query,
                "query_type": c.query_type,
                "score": c.score,
                "delta": c.delta,
                "promotion_score": c.promotion_score,
                "product_tags": c.product_tags,
            }
        )

    payload: dict[str, Any] = {
        "date": today.isoformat(),
        # The events are named, but their seed lists are not: the seed lists
        # sat next to the signals and read as the instruction (issue #200).
        "upcoming_events": [
            {
                "name": event.get("name"),
                "days_until": event.get("days_until"),
                "theme": event.get("theme") or event.get("name"),
            }
            for event in context
        ],
        "max_briefs": MAX_BRIEFS,
        # One device per brief, so the batch covers the vocabulary instead of
        # the model writing the same still life eight times (issue #240).
        "brief_slots": _brief_slots(
            today, observance=bool(context), candidates=truncated, context=context
        ),
        "signals_by_source": dict(by_source),
    }
    if guiding_trends:
        payload["guiding_trends"] = [
            _guiding_trend_payload(trend) for trend in guiding_trends if trend.get("query")
        ]

    overused = overused_subjects(recent_concepts)
    if overused:
        # Only a few overused subjects. The full list of stored concepts was
        # read as material to write from (issues #270, #423).
        payload["overused_subjects"] = overused

    if materials:
        payload["available_materials"] = _enrich_materials_for_prompt(materials)

    user_content = json.dumps(payload, indent=2)

    system = system_prompt(enabled)
    if extra_instructions:
        system = f"{system}\n" + "\n".join(extra_instructions)
    system = f"{system}\n{diversity_rules()}"

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]


def _brief_from(
    b: dict[str, Any],
    enabled: Sequence[str] | None = None,
    materials: list[dict[str, Any]] | None = None,
    rejections: list[str] | None = None,
) -> DesignBrief | None:
    """The brief in one answer object, or None when it is not usable."""
    concept = b.get("concept", "")
    if not concept:
        return None

    scope_reason = merchandise_rejection(b)
    if scope_reason is not None:
        logger.warning("Skipping brief %r: %s", concept, scope_reason)
        if rejections is not None:
            rejections.append(scope_reason)
        return None

    product_type = b.get("product_type", "")
    if product_type not in PRODUCT_TAGS:
        return None

    if enabled and product_type not in enabled:
        if len(enabled) > 1:
            # The model answered with a type that is not in production and
            # there is no single type to fall back to.
            logger.warning(
                "Skipping brief %r: the product type %s is not in production",
                concept,
                product_type,
            )
            return None
        # One type is in production, so the brief is that type.
        product_type = enabled[0]

    raw_products = b.get("specific_products", [])
    specific_products = (
        [p for p in raw_products if isinstance(p, str)] if isinstance(raw_products, list) else []
    )
    kept_products = [
        product for product in specific_products if product_belongs_to(product, product_type)
    ]
    if specific_products and not kept_products:
        logger.warning(
            "Brief %r named the products %s, which are not %s products",
            concept,
            specific_products,
            product_type,
        )
    specific_products = kept_products

    confidence = b.get("confidence", 0)
    if not isinstance(confidence, int):
        confidence = 0
    confidence = max(0, min(100, confidence))

    raw_ids = b.get("source_seed_ids") or []
    if not isinstance(raw_ids, list):
        raw_ids = [raw_ids]
    source_seed_ids = [
        int(i) for i in raw_ids if isinstance(i, int) or (isinstance(i, str) and i.isdigit())
    ]

    raw_layout = b.get("layout_type")
    layout_type = raw_layout if raw_layout in VALID_LAYOUT_TYPES else "full_bleed"
    # A missing layout is not the same as an explicit full_bleed: a model that
    # wrote a headline but forgot the layout wrote a caption, not art-only.
    layout_hint = raw_layout if raw_layout in VALID_LAYOUT_TYPES else None

    headline_text = b.get("headline_text")
    if headline_text is not None and not isinstance(headline_text, str):
        headline_text = None

    tagline_text = b.get("tagline_text")
    if tagline_text is not None and not isinstance(tagline_text, str):
        tagline_text = None

    raw_copy_mode = b.get("copy_mode")
    if not isinstance(raw_copy_mode, str):
        raw_copy_mode = None
    raw_scene = b.get("scene_description")
    copy_mode = normalise_copy_mode(
        raw_copy_mode,
        layout_type=layout_hint,
        headline_text=headline_text,
        tagline_text=tagline_text,
        scene_description=raw_scene if isinstance(raw_scene, str) else None,
    )
    held_kicker = clean_kicker(b.get("kicker_text"))
    kicker_text = normalise_kicker(b.get("kicker_text"), copy_mode=copy_mode)
    subtitle_text = clean_kicker(b.get("subtitle_text"))
    footer_text = clean_kicker(b.get("footer_text"))
    if copy_mode == NO_TEXT:
        # A no-text design has no copy at all, even when the model ignored the
        # instruction and wrote some. The layout is forced art-only so the
        # renderer cannot accidentally composite the stale words.
        layout_type = "full_bleed"
        headline_text = None
        tagline_text = None
        kicker_text = None
        held_kicker = None
        subtitle_text = None
        footer_text = None
    elif copy_mode == TYPE_HERO:
        # The hero path ignores the template, but the template is the fallback
        # when Qwen is off. A hero brief cannot live on a full-bleed or
        # text-only row.
        if layout_type in ("full_bleed", "text_only"):
            layout_type = "auto"
    elif (
        layout_type == "full_bleed"
        and (headline_text or tagline_text)
        and (raw_layout is None or (raw_copy_mode == CAPTION and raw_layout == "full_bleed"))
    ):
        # A caption with copy cannot be art-only. A missing layout is filled
        # in; an explicit caption is corrected. An explicit full_bleed with
        # stale copy was already treated as no_text above.
        layout_type = "auto"

    font_color = b.get("font_color")
    if font_color is not None and not isinstance(font_color, str):
        font_color = None

    scene_description = b.get("scene_description")
    if scene_description is not None and not isinstance(scene_description, str):
        scene_description = None
    if scene_description is not None:
        # The image model cannot spell, so a scene that quotes the words to
        # draw comes back misspelled - the bubble on the image of brief
        # #100 read "To get to the onthe sid" (issue #208). The scene
        # keeps the picture and loses the words.
        scene_description = strip_lettering(scene_description) or None
        if scene_description is None:
            logger.warning("Skipping brief %r: the scene description is only words", concept)
            return None
        scene_reason = screen_scene(
            scene_description, concept if isinstance(concept, str) else None
        )
        if scene_reason is not None:
            logger.warning("Skipping brief %r: %s", concept, scene_reason)
            if rejections is not None:
                rejections.append(f"{scene_reason} (scene: {scene_description!r})")
            return None
        if (
            b.get("copy_mode") == NO_TEXT
            and isinstance(concept, str)
            and not _scene_matches_concept(concept, scene_description)
        ):
            logger.warning(
                "Skipping brief %r: scene_description drifted from concept (%r)",
                concept,
                scene_description,
            )
            if rejections is not None:
                rejections.append(
                    f"the scene does not depict the concept subject (scene: {scene_description!r})"
                )
            return None
    elif b.get("copy_mode") == NO_TEXT:
        logger.warning("Skipping brief %r: no_text brief missing scene_description", concept)
        return None

    if layout_type == "text_only":
        from store_listing.orchestration.copy_review import is_incomplete_headline

        headline_text = headline_for_text_only(concept, headline_text)
        if headline_text is None:
            logger.warning("Skipping brief %r: a text_only design needs a headline", concept)
            return None
        if is_incomplete_headline(headline_text):
            logger.warning(
                "Skipping brief %r: text_only headline %r is an incomplete thought",
                concept,
                headline_text,
            )
            return None
        if not scene_description and _concept_needs_artwork(concept):
            logger.warning(
                "Skipping brief %r: visual concept cannot be text_only without a scene",
                concept,
            )
            return None

    voice = normalise_voice(b.get("voice") if isinstance(b.get("voice"), str) else None)
    # The device is how the scene carries its idea. A device we do not use is
    # no device; the batch slot fills it in later (issue #240).
    idea_device = b.get("idea_device")
    if not isinstance(idea_device, str):
        idea_device = None
    if device_for(idea_device) is None:
        idea_device = None
    # The look of the design. A brief that names a look we do not print has
    # no look, and the voice decides the type then (issue #227).
    style_preset = b.get("style_preset")
    if not isinstance(style_preset, str):
        style_preset = None
    preset = preset_for(style_preset)
    if preset is None:
        style_preset = None
    # The family of the type is decided here, not by the model: the model picks
    # a tone, and the type follows the art direction (issue #226).
    font_family = family_for(preset, voice)

    # The text of a design is the part the buyer reads, so it is the part that
    # has to be good. A headline that names a brand, that lists three nouns or
    # that only restates the picture is dropped and the batch asks again
    # (issue #225). A no-text design has no text to screen.
    if copy_mode != NO_TEXT:
        reason = screen_text(
            headline_text,
            tagline=tagline_text,
            scene=scene_description,
            voice=voice,
        )
        if reason is not None:
            logger.warning("Skipping brief %r: %s", concept, reason)
            if rejections is not None:
                rejections.append(f"{reason} (headline: {headline_text!r})")
            return None

    recommended_materials = b.get("recommended_materials")
    if recommended_materials is not None and not isinstance(recommended_materials, list):
        recommended_materials = None
    if recommended_materials is not None:
        recommended_materials = _usable_materials(recommended_materials, product_type, materials)

    return DesignBrief(
        concept=concept,
        product_type=product_type,
        specific_products=specific_products,
        audience=str(b.get("audience", "")),
        visual_style=str(b.get("visual_style", "")),
        confidence=confidence,
        reasoning=str(b.get("reasoning", "")),
        source_seed_ids=source_seed_ids,
        layout_type=layout_type,
        headline_text=headline_text,
        tagline_text=tagline_text,
        copy_mode=copy_mode,
        kicker_text=kicker_text,
        font_color=font_color,
        scene_description=scene_description,
        recommended_materials=recommended_materials,
        voice=voice,
        font_family=font_family,
        style_preset=style_preset,
        idea_device=idea_device,
        stacked_kicker=held_kicker,
        subtitle_text=subtitle_text,
        footer_text=footer_text,
        label_plates=(
            plates_from_value(b.get("label_plates"))
            if _scene_supports_label_plates(scene_description)
            else ()
        ),
    )


_LABEL_PLATE_SCENE_RE = re.compile(
    r"\b(?:blank|unlabeled|unlabelled|empty)\s+"
    r"(?:button|buttons|key|keys|control|controls|dial|dials|switch|switches|"
    r"plate|plates|plaque|plaques|tag|tags|badge|badges|panel|panels|"
    r"box|boxes|shape|shapes|tab|tabs|slot|slots|gauge|gauges|ribbon|ribbons|banner|banners)\b",
    re.IGNORECASE,
)


def _scene_supports_label_plates(scene: str | None) -> bool:
    """Whether the scene describes blank controls/shapes that label_plates can stamp."""
    if not scene:
        return False
    return bool(_LABEL_PLATE_SCENE_RE.search(scene))


_VISUAL_CONCEPT_RE = re.compile(
    r"(?:^|\b)(?:scale:|tiny|miniature|wreath|scene|illustration|drawing|sketch|silhouette|landscape|horizon)\b",
    re.IGNORECASE,
)


def _concept_needs_artwork(concept: str | None) -> bool:
    """Whether the concept explicitly describes a visual scene that cannot be text_only."""
    if not concept:
        return False
    return bool(_VISUAL_CONCEPT_RE.search(concept))


_CONCEPT_ALIGNMENT_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "arch",
        "badge",
        "classic",
        "collection",
        "crest",
        "cute",
        "design",
        "emblem",
        "everyday",
        "flat",
        "from",
        "funny",
        "graphic",
        "humor",
        "icon",
        "icons",
        "idea",
        "into",
        "life",
        "minimal",
        "modern",
        "ordinary",
        "pattern",
        "pride",
        "quote",
        "retro",
        "scale",
        "scene",
        "shirt",
        "simple",
        "stack",
        "style",
        "that",
        "theme",
        "this",
        "tiny",
        "vintage",
        "vibe",
        "vibes",
        "with",
        "word",
        "words",
        "wreath",
    }
)


def _scene_matches_concept(concept: str, scene: str) -> bool:
    """Whether scene_description retains at least one core subject word from concept."""
    words = [
        w.lower()
        for w in re.findall(r"[A-Za-z]{4,}", concept)
        if w.lower() not in _CONCEPT_ALIGNMENT_STOPWORDS
    ]
    if len(words) < 3:
        return True
    scene_lower = scene.lower()
    for word in words:
        stem = word[:4] if len(word) > 4 else word
        if stem in scene_lower:
            return True
    return False


def _usable_materials(
    recommended: list[Any],
    product_type: str,
    materials: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """The recommended materials that we actually offered.

    The model can invent a material, and it can recommend a substrate that
    does not serve the product type of the brief. Both are dropped: a brief
    that names a material we do not carry cannot be printed on it
    (issue #215).

    Without a list of offered materials there is nothing to check against, so
    the recommendations are kept as they are.
    """
    if materials is None:
        return [entry for entry in recommended if isinstance(entry, dict)]
    if not materials:
        return []

    by_id = {m.get("external_id"): m for m in materials if m.get("external_id")}

    usable: list[dict[str, Any]] = []
    for entry in recommended:
        if not isinstance(entry, dict):
            continue
        material = by_id.get(entry.get("external_id"))
        if material is None:
            logger.warning(
                "Dropping a recommended material we did not offer: %s", entry.get("external_id")
            )
            continue
        types = material.get("product_type") or []
        if isinstance(types, str):
            types = [types]
        if types and product_type not in types:
            logger.warning(
                "Dropping the recommended material %s: it does not serve %s",
                entry.get("external_id"),
                product_type,
            )
            continue
        # Keep the offered material, not the model's echo: its unit_cost,
        # sizes and substrate are the cost book's, and the pricing and print
        # size depend on them (issue #295).
        usable.append(dict(material))
    return usable


def _same_blank(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Whether two materials are one garment in different colours at one cost."""
    return all(
        first.get(key) == second.get(key)
        for key in ("name", "brand", "substrate_type", "unit_cost", "product_type")
    )


def _fitting_garments(
    brief: DesignBrief, materials: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The offered garments of the kind the brief names, cheapest blank first."""
    wanted = print_spec_for("dtf_apparel", {}, list(brief.specific_products or [])[:1])
    fitting: list[dict[str, Any]] = []
    for material in materials:
        colour = material.get("color")
        types = material.get("product_type") or []
        if isinstance(types, str):
            types = [types]
        if not material.get("external_id") or not isinstance(colour, str) or not colour.strip():
            continue
        if types and "dtf_apparel" not in types:
            continue
        if print_spec_for("dtf_apparel", material) == wanted:
            fitting.append(material)
    if not fitting:
        return []
    cheapest = min(fitting, key=lambda m: float(m.get("unit_cost") or 0))
    return [m for m in fitting if _same_blank(cheapest, m)]


def spread_garment_colours(
    briefs: Sequence[DesignBrief], materials: Sequence[dict[str, Any]] | None
) -> list[DesignBrief]:
    """The batch shared out over the colours its garment comes in.

    The model put nearly every design on the same shirt. A brief keeps its
    colour while that colour is among the least used, and otherwise moves to
    another offered colour of the same garment at the same cost.

    A brief the model gave no garment gets one afterwards. Without a garment
    its inks had to suit any shirt and came out dull.
    """
    used: defaultdict[str, int] = defaultdict(int)
    spread: list[DesignBrief] = []
    for brief in briefs:
        chosen = brief.recommended_materials or []
        colour = (brief.garment_color or "").lower()
        if not colour or brief.personal_use or brief.product_type != "dtf_apparel":
            spread.append(brief)
            continue
        options: dict[str, dict[str, Any]] = {colour: chosen[0]}
        for material in materials or ():
            other = material.get("color")
            if isinstance(other, str) and other.strip() and _same_blank(chosen[0], material):
                options.setdefault(other.strip().lower(), material)
        pick = min(options, key=lambda name: used[name])
        used[pick] += 1
        if pick != colour:
            garment = dict(options[pick])
            rest = [m for m in chosen[1:] if m.get("external_id") != garment.get("external_id")]
            brief = replace(brief, recommended_materials=[garment, *rest])
        spread.append(brief)
    for index, brief in enumerate(spread):
        if brief.garment_color or brief.personal_use or brief.product_type != "dtf_apparel":
            continue
        fitting = _fitting_garments(brief, materials or ())
        if not fitting:
            continue
        garment = min(fitting, key=lambda m: used[m["color"].strip().lower()])
        used[garment["color"].strip().lower()] += 1
        spread[index] = replace(brief, recommended_materials=[dict(garment)])
    return spread


def _as_lockup_answer(b: dict[str, Any], *, has_scene: bool) -> dict[str, Any]:
    """An answer for a lettered layout, with its lines kept.

    The layout decides the copy mode. A stray 'no_text' or 'text_only' in the
    answer used to throw away the lines the model had just written.
    """
    if merchandise_rejection(b) is not None:
        return b
    answer = {**b, "copy_mode": CAPTION, "layout_type": "auto"}
    scene = b.get("scene_description")
    if not has_scene or (
        isinstance(scene, str) and scene.strip().lower() in ("", "null", "none", "n/a")
    ):
        answer["scene_description"] = None
    return answer


def read_brief_response(
    text: str,
    enabled: Sequence[str] | None = None,
    materials: list[dict[str, Any]] | None = None,
    rejections: list[str] | None = None,
) -> tuple[list[DesignBrief], str | None]:
    """The briefs in the answer, and the reason the answer could not be read.

    The model does not always answer with only JSON: it appends a note,
    repeats the batch, or splits it in two. The answer is read value by
    value and the batches are merged, because a parser that read two values
    as one threw the whole batch away (issue #209).

    ``rejections`` collects the reasons the briefs were dropped for, so the
    batch can ask again with the reason in the prompt (issue #225).
    """
    objects = extract_json_objects(text)
    if not objects:
        return [], "no JSON object in the LLM response"

    if not any(isinstance(obj.get("briefs"), list) for obj in objects):
        return [], "the LLM response has no 'briefs' array"

    raw_briefs = [b for b in merge_items(objects, "briefs") if isinstance(b, dict)]

    result: list[DesignBrief] = []
    seen: set[tuple[str, str]] = set()
    for index, b in enumerate(raw_briefs):
        # The layout the answer says it wrote for. The assignment moves the
        # brief to a slot of that layout and then locks it (issue #423).
        written_for = b.get("silhouette")
        spec = (
            silhouette_for(re.sub(r"[\s-]+", "_", written_for.strip()))
            if isinstance(written_for, str)
            else None
        )
        if spec is not None and spec.copy_mode == CAPTION:
            b = _as_lockup_answer(b, has_scene=spec.layout_type != "text_only")
        brief = _brief_from(b, enabled, materials, rejections)
        if brief is None:
            continue
        if spec is not None:
            brief = replace(brief, silhouette=spec.id)
        # A repeated batch must not become two briefs.
        key = (brief.concept, brief.product_type)
        if key in seen:
            continue
        seen.add(key)
        named = b.get("brief")
        if isinstance(named, str) and named.strip().isdigit():
            named = int(named.strip())
        slot = named - 1 if isinstance(named, int) and named >= 1 else index
        result.append(replace(brief, prompt_slot=slot))

    return result, None


def parse_brief_response(text: str) -> list[DesignBrief]:
    """The briefs in the answer, or an empty list when it cannot be read."""
    briefs, _ = read_brief_response(text)
    return briefs


def offered_materials(
    db_client: DesignBriefDBClient,
    product_type: str | None,
) -> list[dict[str, Any]]:
    """The materials the model is offered.

    The catalogue is filtered by the product type in production, because a
    brief of one type cannot be printed on the substrate of another
    (issue #215).

    When the filter matches nothing the model is offered every active
    material instead: cost-book publishes a material without a product type,
    so the typed list can be empty while the catalogue is full. An empty list
    would leave the briefs without a substrate and drop every recommendation
    (issue #236).
    """
    if not product_type:
        return db_client.list_active_materials()

    materials = db_client.list_active_materials(product_type=product_type)
    if materials:
        return materials

    logger.warning(
        "No material serves the product type %s, offering every active material instead",
        product_type,
    )
    return db_client.list_active_materials()


def _guiding_trend_payload(trend: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": trend.get("query"),
        "rank_score": trend.get("rank_score"),
    }
    aliases = trend.get("aliases")
    if isinstance(aliases, list) and aliases:
        payload["aliases"] = aliases
    return payload


def _load_raw_guiding_trends(
    db_client: DesignBriefDBClient, method_name: str
) -> list[dict[str, Any]]:
    loader = getattr(db_client, method_name, None)
    if not callable(loader):
        return []
    try:
        raw = loader()
    except Exception:
        logger.warning("Could not load guiding trends for the brief batch", exc_info=True)
        return []
    if not isinstance(raw, list):
        return []
    return [trend for trend in raw if isinstance(trend, dict) and trend.get("query")]


def _load_guiding_trends(
    db_client: DesignBriefDBClient,
    candidates: Sequence[BriefableCandidate] | None = None,
    context: Sequence[dict[str, Any]] | None = None,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Live phrases for a brief batch, including related phrases outside the top list."""
    live = _load_raw_guiding_trends(db_client, "list_live_guiding_trends")
    if live:
        triggers = [candidate.query for candidate in candidates or ()]
        triggers.extend(
            str(event.get("name")) for event in context or () if isinstance(event.get("name"), str)
        )
        moment = datetime.combine(today, datetime.min.time(), tzinfo=UTC) if today else None
        return related_guiding_phrases(
            trends_from_payloads(live, now=moment),
            triggers,
            now=moment,
            seasonal=bool(context),
        )
    return _load_raw_guiding_trends(db_client, "list_top_guiding_trends")


def _event_themes_of(
    briefs: Sequence[Any],
    seed_themes: dict[int, str | None],
) -> set[str]:
    """The live events a batch's source seeds belong to."""
    names = known_event_names()
    found: set[str] = set()
    for brief in briefs:
        for seed_id in brief.source_seed_ids:
            theme = seed_themes.get(seed_id)
            if theme is not None and theme in names:
                found.add(theme)
                break
    return found


def _missing_live_events(
    context: list[dict[str, Any]],
    candidates: Sequence[BriefableCandidate],
    briefs: Sequence[Any],
    seed_themes: dict[int, str | None],
) -> list[str]:
    """Live events that were offered as seeds and are missing from the batch."""
    offered = {
        theme
        for candidate in candidates
        if (theme := seed_themes.get(candidate.active_seed_id)) is not None
    }
    present = _event_themes_of(briefs, seed_themes)
    missing: list[str] = []
    for event in context:
        name = event.get("name")
        if isinstance(name, str) and name in offered and name not in present:
            missing.append(name)
    return missing


def generate_design_briefs(
    db_client: DesignBriefDBClient,
    llm_completions: Any,
    model: str,
    today: date | None = None,
    enabled: Sequence[str] | None = None,
) -> dict[str, Any]:
    today = today or datetime.now(tz=UTC).date()
    inherit_parent_seasons(db_client, today)

    candidates = db_client.list_briefable_seeds(limit=MAX_SEEDS_PER_BRIEF)
    # A seed stored before its name was on the list would still be offered.
    for candidate in candidates or ():
        if licensed_brand(candidate.query):
            logger.info("Leaving out seed %r: it names a licensed name", candidate.query)
    candidates = [c for c in candidates or () if not licensed_brand(c.query)]
    if not candidates:
        logger.warning("Design brief generation skipped: no briefable seeds")
        return {
            "status": "success",
            "briefs_created": 0,
            "briefable": 0,
            "reason": "no briefable seeds",
        }

    # The materials of the types in production: a brief of another type
    # cannot be printed on them (issue #215).
    material_type = enabled[0] if enabled and len(enabled) == 1 else None
    materials = offered_materials(db_client, material_type)
    context = get_upcoming_events(today)
    # The store already holds these concepts. The model is told what they are
    # so it writes something else, and a repeat is dropped afterwards
    # (issue #270).
    recent_concepts = list(db_client.list_recent_brief_concepts(BRIEF_CONCEPT_COOLDOWN_DAYS) or [])
    guiding_trends = _load_guiding_trends(db_client, candidates, context, today)
    messages = build_brief_prompt(
        candidates,
        context,
        today,
        materials=materials,
        enabled=enabled,
        recent_concepts=recent_concepts,
        guiding_trends=guiding_trends,
    )

    rejections: list[str] = []
    briefs, error = _request_briefs_with_retry(
        llm_completions, model, messages, enabled, materials, rejections
    )
    if briefs is None:
        return {"status": "error", "error": error or "LLM brief generation failed"}

    seed_queries = {
        c.active_seed_id: " ".join(filter(None, (c.query, c.theme))) for c in candidates
    }
    event_names = [str(event.get("name") or "") for event in context]

    slot_seeds = {
        slot["brief"] - 1: slot["seed_id"]
        for slot in _brief_slots(
            today, observance=bool(context), candidates=candidates, context=context
        )
        if "seed_id" in slot
    }

    def fresh(batch: Sequence[DesignBrief]) -> list[DesignBrief]:
        linked = [
            replace(brief, source_seed_ids=[slot_seeds[brief.prompt_slot]])
            if not brief.source_seed_ids and brief.prompt_slot in slot_seeds
            else brief
            for brief in batch
        ]
        return _drop_repeated_concepts(
            linked, recent_concepts, rejections, seeds=seed_queries, events=event_names
        )

    briefs = fresh(briefs)

    if rejections and BRIEF_TEXT_REGENERATE_ONCE:
        # The text of some briefs was rejected. Ask once more and say what was
        # wrong, because a brief with a bad headline is a design nobody wears
        # and a batch that is a batch is worth more than a batch that is short
        # (issue #225).
        logger.info("Asking for the briefs again: %d texts were rejected", len(rejections))
        retry_messages = build_brief_prompt(
            candidates,
            context,
            today,
            materials=materials,
            enabled=enabled,
            recent_concepts=recent_concepts,
            guiding_trends=guiding_trends,
            extra_instructions=[
                (
                    f"The previous answer had {len(rejections)} briefs whose text was "
                    f"rejected: {'; '.join(rejections[:5])}. Write new briefs whose headline "
                    "is a line a buyer would wear: it says something in the voice of the "
                    "brief, it is not a caption of the picture, it is not a list of nouns "
                    "and it names no brand or franchise. Every brief takes a new subject "
                    "from its own seed."
                ),
            ],
        )
        retry_briefs, retry_error = _request_briefs(
            llm_completions, model, retry_messages, enabled, materials, []
        )
        if retry_error:
            logger.warning("The second brief attempt failed: %s", retry_error)
        if retry_briefs:
            # A slot has one seed, so a second answer for a filled slot would
            # repeat that subject (issue #423).
            filled = {brief.prompt_slot for brief in briefs if brief.prompt_slot in slot_seeds}
            retry_briefs = [brief for brief in retry_briefs if brief.prompt_slot not in filled]
            briefs = _merge_briefs(briefs, retry_briefs)
            briefs = fresh(briefs)

    valid_ids = {c.active_seed_id for c in candidates}
    batch_id = today.isoformat()
    seed_themes = {
        c.active_seed_id: (c.theme or event_theme_for_query(c.query)) for c in candidates
    }

    kept, dropped = enforce_brief_mix(briefs, seed_themes)
    evergreen = evergreen_count(kept, seed_themes)
    logger.info(
        "Design brief batch: %d briefs, %d evergreen, %d dropped over the event quota",
        len(kept),
        evergreen,
        len(dropped),
    )

    # The shop sells eight looks and three voices, so a batch that came back
    # with the same look three times over looks like one design repeated
    # (issue #227).
    kept, style_dropped = enforce_style_mix(kept)
    if style_dropped:
        logger.info(
            "Dropped %d briefs over the look quota: %s",
            len(style_dropped),
            ", ".join(brief.concept for brief in style_dropped),
        )
        dropped = list(dropped) + list(style_dropped)

    if evergreen < MIN_EVERGREEN_BRIEFS and BRIEF_MIX_REGENERATE_ONCE:
        # The model answered with a season. Ask once more, and say what went
        # wrong, before shipping a batch that is not a batch (issue #200).
        retry_messages = build_brief_prompt(
            candidates,
            context,
            today,
            materials=materials,
            enabled=enabled,
            recent_concepts=recent_concepts,
            guiding_trends=guiding_trends,
            extra_instructions=[
                (
                    f"The previous answer was {evergreen} evergreen briefs out of "
                    f"{len(kept)}. Write at least {MIN_EVERGREEN_BRIEFS} briefs that are "
                    "not tied to a calendar event."
                ),
            ],
        )
        retry_briefs, retry_error = _request_briefs(
            llm_completions, model, retry_messages, enabled, materials
        )
        if retry_error:
            logger.warning("The second brief attempt failed: %s", retry_error)
        retry_briefs = fresh(retry_briefs or [])
        if retry_briefs:
            retry_kept, retry_dropped = enforce_brief_mix(retry_briefs, seed_themes)
            retry_evergreen = evergreen_count(retry_kept, seed_themes)
            if (len(retry_kept), retry_evergreen) > (len(kept), evergreen):
                kept, dropped = retry_kept, retry_dropped
                briefs = retry_briefs
                evergreen = retry_evergreen

    missing_events = _missing_live_events(context, candidates, kept, seed_themes)
    if missing_events:
        # The seasonal slots were offered and the answer skipped them. Ask once
        # more for the live event before shipping a December batch of Halloween.
        named = ", ".join(missing_events)
        logger.info("Asking for the live event again: %s", named)
        retry_messages = build_brief_prompt(
            candidates,
            context,
            today,
            materials=materials,
            enabled=enabled,
            recent_concepts=recent_concepts,
            guiding_trends=guiding_trends,
            extra_instructions=[
                (
                    f"The previous answer had no brief for {named}. Write shirt designs "
                    f"from the {named} seeds. A batch keeps at most {MAX_BRIEFS_PER_THEME} "
                    "briefs for one event."
                ),
            ],
        )
        try:
            retry_briefs, retry_error = _request_briefs(
                llm_completions, model, retry_messages, enabled, materials
            )
        except LLMResponseParseError as exc:
            logger.warning("The live-event retry could not be read: %s", exc)
            retry_briefs, retry_error = None, str(exc)
        if retry_error:
            logger.warning("The live-event retry failed: %s", retry_error)
        retry_briefs = fresh(retry_briefs or [])
        if retry_briefs:
            retry_kept, retry_dropped = enforce_brief_mix(retry_briefs, seed_themes)
            if set(missing_events) <= _event_themes_of(retry_kept, seed_themes):
                kept, dropped = retry_kept, retry_dropped
                briefs = retry_briefs
                evergreen = evergreen_count(kept, seed_themes)

    kept, devotion_dropped = enforce_devotion_cap(kept, seed_themes=seed_themes)
    if devotion_dropped:
        logger.info(
            "Dropped %d briefs over the devotion cap: %s",
            len(devotion_dropped),
            ", ".join(brief.concept for brief in devotion_dropped),
        )
        dropped = list(dropped) + list(devotion_dropped)
    if devotion_dropped and DEVOTION_CAP_REGENERATE_ONCE:
        # The model named the faith on seeds that were not devotions. Ask once
        # more, then keep at most the devotion cap from the combined answer.
        retry_messages = build_brief_prompt(
            candidates,
            context,
            today,
            materials=materials,
            enabled=enabled,
            recent_concepts=recent_concepts,
            guiding_trends=guiding_trends,
            extra_instructions=[
                (
                    "The previous answer named the faith on a seed that was not a "
                    f"devotion. Keep at most {MAX_DEVOTIONAL_BRIEFS} brief that is a "
                    "saint, a sacrament, a rosary, or a prayer, and only when its seed "
                    "is already a devotion. The rest are ordinary designs a wholesome "
                    "family would wear."
                ),
            ],
        )
        retry_briefs, retry_error = _request_briefs(
            llm_completions, model, retry_messages, enabled, materials
        )
        if retry_error:
            logger.warning("The devotion retry failed: %s", retry_error)
        retry_briefs = fresh(retry_briefs or [])
        if retry_briefs:
            retry_kept, retry_dropped = enforce_brief_mix(retry_briefs, seed_themes)
            retry_kept, style_dropped = enforce_style_mix(retry_kept)
            merged, merged_dropped = enforce_devotion_cap(
                _merge_briefs(kept, retry_kept), seed_themes=seed_themes
            )
            if len(merged) > len(kept):
                kept = merged
                dropped = (
                    list(dropped) + list(retry_dropped) + list(style_dropped) + list(merged_dropped)
                )

    # The copy mode is a batch decision too: a batch with no typographic hero
    # gets one of its shortest captions promoted, and hero briefs are capped at
    # half. No-text is never forced (issue #258).
    kept = assign_batch_copy_modes(kept)
    # The geometry is rotated by the batch, not picked by the model: a batch
    # that the model answered with text_top for the eighth time still gets
    # eight different silhouettes (issue #238). This runs after the last
    # attempt, so a batch that was asked for again still carries templates.
    kept = assign_batch_templates(kept, batch_id)
    # The idea device is rotated too, so the batch is not eight still lifes
    # (issue #240).
    observance = bool(context)
    kept = assign_batch_devices(kept, batch_id, observance=observance, planned=MAX_BRIEFS)

    # Lock the shirt the prompt asked for before copy review. Required flanks
    # are then protected, and an incomplete lockup is dropped here.
    kept = assign_batch_silhouettes(kept, batch_id, planned=MAX_BRIEFS, observance=observance)

    # The text is the part the buyer reads, so the model edits it before the
    # images are made. It can keep, drop or rewrite a line, and it decides
    # whether the design stands alone without a tagline (issue #266). A
    # required flank on a lockup is never dropped.
    from store_listing.orchestration.copy_review import (
        copy_review_enabled,
        review_batch_copy,
    )

    if copy_review_enabled():
        kept, copy_issues = review_batch_copy(
            llm_completions,
            model,
            kept,
            seeds={c.active_seed_id: c.query for c in candidates},
            trends=[str(trend["query"]) for trend in guiding_trends if trend.get("query")],
        )
        if copy_issues:
            logger.info("Copy review: %s", "; ".join(copy_issues))
        if not kept:
            return {
                "status": "success",
                "briefs_created": 0,
                "briefable": len(candidates),
                "reason": "every brief was rejected by the copy review",
            }

    # Now that the templates and devices are known, the model decides how the
    # words live in each design. It sees the whole batch and plans the mix; the
    # code only checks the plan and renders it (issue #246). Lockups skip this.
    kept = plan_batch_text_integration(llm_completions, model, kept)

    if dropped:
        logger.info(
            "Dropped %d briefs over the event quota: %s",
            len(dropped),
            ", ".join(brief.concept for brief in dropped),
        )

    mix = classify_brief_mix(kept, seed_themes)
    logger.info("Design brief mix: %s", mix.summary())

    kept = spread_garment_colours(kept, materials)

    # The design is written; now put a price on it. The pricing model sees the
    # actual template, the calculated print size/cost and the material cost,
    # and chooses only a positioning. The code computes the price and the
    # guardrails downgrade a tier that does not fit (issue #295).
    from store_listing.orchestration.pricing_review import choose_batch_positionings

    pricing_policy = policy_from_env()
    pricing_choices, pricing_issues = choose_batch_positionings(
        llm_completions,
        model,
        kept,
        policy=pricing_policy,
    )
    if pricing_issues:
        logger.warning("Pricing pass fell back: %s", "; ".join(pricing_issues))
    kept = [
        replace(
            brief,
            pricing=_pricing_for_brief(brief, pricing_choices.get(index), pricing_policy),
        )
        for index, brief in enumerate(kept, start=1)
    ]

    # A placeholder until the print exists. The buyer description is rewritten
    # from the finished image (issue #297).
    from store_listing.orchestration.listing_copy import write_batch_listing_copy

    kept, listing_issues = write_batch_listing_copy(llm_completions, model, kept)
    if listing_issues:
        logger.warning("Listing copy fell back: %s", "; ".join(listing_issues))

    created = 0
    for brief in kept:
        brief_id = db_client.insert_design_brief(
            concept=brief.concept,
            product_type=brief.product_type,
            specific_products=brief.specific_products,
            audience=brief.audience,
            visual_style=brief.visual_style,
            confidence=brief.confidence,
            reasoning=brief.reasoning,
            llm_model=model,
            batch_id=batch_id,
            layout_type=brief.layout_type,
            headline_text=brief.headline_text,
            tagline_text=brief.tagline_text,
            copy_mode=brief.copy_mode,
            kicker_text=brief.kicker_text,
            font_color=brief.font_color,
            scene_description=brief.scene_description,
            recommended_materials=brief.recommended_materials,
            voice=brief.voice,
            font_family=brief.font_family,
            style_preset=brief.style_preset,
            text_plan=brief.text_plan.to_dict() if brief.text_plan else None,
            pricing=brief.pricing,
            listing_description=brief.listing_description,
            silhouette=brief.silhouette,
            subtitle_text=brief.subtitle_text,
            footer_text=brief.footer_text,
            label_plates=plates_to_value(brief.label_plates),
        )
        linked = 0
        for seed_id in brief.source_seed_ids:
            if seed_id in valid_ids:
                db_client.insert_brief_source(brief_id=brief_id, active_seed_id=seed_id)
                linked += 1
        if not linked:
            logger.warning(
                "Design brief '%s' has no usable source seed (asked for %s)",
                brief.concept,
                brief.source_seed_ids,
            )
        created += 1

    logger.info("Design brief generation: created=%d from %d candidates", created, len(candidates))

    return {
        "status": "success",
        "briefs_created": created,
        "briefable": len(candidates),
        "seasonal": mix.seasonal,
        "evergreen": mix.evergreen,
        "dropped": len(dropped),
    }


def assign_batch_templates(briefs: Sequence[DesignBrief], batch_id: str) -> list[DesignBrief]:
    """The briefs with a template assigned by the batch.

    The model decides whether a brief has copy, no copy at all, or only copy.
    The geometry is rotated here, so a batch always covers the templates
    (issue #238).
    """
    return [
        replace(brief, layout_type=template_id)
        for brief, template_id in zip(briefs, assign_templates(briefs, batch_id), strict=True)
    ]


def _seed_theme(candidate: BriefableCandidate) -> str | None:
    theme = candidate.theme or event_theme_for_query(candidate.query)
    return theme if theme in known_event_names() else None


def _slot_seeds(
    candidates: Sequence[BriefableCandidate],
    context: Sequence[dict[str, Any]],
    count: int,
    observance_index: int | None,
) -> dict[int, BriefableCandidate]:
    """One seed for each slot, so every brief has a subject of its own.

    Left to choose from twenty seeds, the model blended them or ignored them
    (issue #423). Different topics come first, an event gets no more slots
    than the mix allows, and the observance row gets a seed of its event.
    """
    usable = [
        candidate
        for candidate in candidates[:MAX_SEEDS_PER_BRIEF]
        if seed_topic(candidate.query) is not None
        and content_rejection(("seed", candidate.query)) is None
        and licensed_brand(candidate.query) is None
    ]
    live = [str(event.get("name")) for event in context if event.get("name")]

    def live_event(candidate: BriefableCandidate) -> str | None:
        named = event_theme_for_query(candidate.query.replace("_", " "))
        for theme in (candidate.theme, named):
            if theme in live:
                return theme
        return None

    chosen: dict[int, BriefableCandidate] = {}
    per_theme: dict[str, int] = defaultdict(int)
    seasonal_room = max(0, count - MIN_EVERGREEN_BRIEFS)
    devotions = 0

    def take(index: int, candidate: BriefableCandidate) -> bool:
        nonlocal seasonal_room, devotions
        theme = _seed_theme(candidate)
        devout = is_devotion_seed(candidate.query, candidate.theme)
        if devout and devotions >= MAX_DEVOTIONAL_BRIEFS:
            return False
        if theme is not None:
            if per_theme[theme] >= MAX_BRIEFS_PER_THEME or seasonal_room <= 0:
                return False
            per_theme[theme] += 1
            seasonal_room -= 1
        devotions += devout
        chosen[index] = candidate
        return True

    if observance_index is not None:
        for candidate in usable:
            if live_event(candidate) and take(observance_index, candidate):
                break

    # A seed of each live event goes first, then the rest in their order.
    leaders: dict[str, BriefableCandidate] = {}
    covered = {live_event(candidate) for candidate in chosen.values()}
    for candidate in usable:
        event = live_event(candidate)
        if event and event not in covered:
            leaders.setdefault(event, candidate)
    ordered = [*leaders.values(), *(c for c in usable if c not in leaders.values())]

    free = [index for index in range(count) if index not in chosen]
    for distinct in (True, False):
        for candidate in ordered:
            if not free:
                return chosen
            if candidate in chosen.values():
                continue
            if distinct and any(same_topic(candidate.query, c.query) for c in chosen.values()):
                continue
            if take(free[0], candidate):
                free.pop(0)
    # Too few seeds for the batch: the everyday ones take another angle.
    spare = [
        candidate
        for candidate in chosen.values()
        if _seed_theme(candidate) is None and not is_devotion_seed(candidate.query, candidate.theme)
    ]
    for offset, index in enumerate(free):
        if spare:
            chosen[index] = spare[offset % len(spare)]
    return chosen


def _brief_slots(
    today: date,
    *,
    observance: bool,
    candidates: Sequence[BriefableCandidate] = (),
    context: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """The device and silhouette each brief is written against.

    An upcoming observance reserves one slot as a row. The greeting for
    that row is set in type afterwards. The picture does not include the blank.

    Each slot carries the shape of its lines, and a slot without a picture
    has no idea device: a device there made the model invent a scene for a
    lettering shirt (issue #423).
    """
    silhouettes, devices, observance_index = _slot_plan(
        MAX_BRIEFS, today.isoformat(), observance=observance
    )
    seeds = _slot_seeds(candidates, context, MAX_BRIEFS, observance_index)
    slots: list[dict[str, Any]] = []
    for index, (device, silhouette) in enumerate(zip(devices, silhouettes, strict=True)):
        slot: dict[str, Any] = {"brief": index + 1}
        seed = seeds.get(index)
        if seed is not None:
            slot["seed"] = seed_topic(seed.query)
            slot["seed_id"] = seed.active_seed_id
        if index == observance_index:
            slot["observance_drawing"] = True
            names = [str(event["name"]) for event in context if event.get("name")]
            if names:
                own = (
                    [seed.theme, event_theme_for_query(seed.query.replace("_", " "))]
                    if seed
                    else []
                )
                event_name = next((name for name in own if name in names), names[0])
                slot["event"] = str(event_name).replace("_", " ")
        slot["silhouette"] = silhouette
        slot["shape"] = slot_shape(silhouette)
        slot["idea_device"] = device
        slots.append(slot)
    return slots


def _slot_plan(
    count: int, batch_id: str, *, observance: bool
) -> tuple[list[str | None], list[str | None], int | None]:
    """The silhouettes and devices of a batch, with devices only on pictures."""
    silhouettes = plan_silhouette_slots(count, batch_id)
    rotation = plan_device_slots(count, batch_id)
    observance_index: int | None = None
    if observance:
        silhouettes, _, observance_index = reserve_observance_drawing(silhouettes, rotation)
    # A row or a ring is a set. Every other layout draws one subject.
    single = [device for device in DEVICE_IDS if device not in ("collection", "pattern")]
    order = [device for device in dict.fromkeys(rotation) if device in single]
    order += [device for device in single if device not in order]
    spare = iter(order * (count // len(order) + 1))
    devices: list[str | None] = []
    for index, silhouette in enumerate(silhouettes):
        spec = silhouette_for(silhouette)
        if index == observance_index or silhouette == "icon_wreath":
            devices.append("collection")
        elif silhouette == "icon_row":
            # The copy review spares a collection row, which is meant for
            # the observance row alone.
            devices.append("pattern")
        elif spec is not None and spec.layout_type == "text_only":
            devices.append(None)
        else:
            devices.append(next(spare))
    return silhouettes, devices, observance_index


def assign_batch_devices(
    briefs: Sequence[DesignBrief],
    batch_id: str,
    *,
    observance: bool = False,
    planned: int | None = None,
) -> list[DesignBrief]:
    """The briefs with an idea device assigned by the batch.

    The model writes each brief against a device slot, and the slot is what
    the scene was written for. The slot wins here so a batch covers the
    vocabulary even when the model repeated itself (issue #240).

    An observance batch keeps the collection device on the row the prompt
    reserved, matched by ``prompt_slot`` against the same plan.
    """
    if not observance and planned is None:
        return [
            replace(brief, idea_device=device)
            for brief, device in zip(briefs, plan_device_slots(len(briefs), batch_id), strict=True)
        ]
    count = planned if planned is not None else len(briefs)
    _, devices, _ = _slot_plan(count, batch_id, observance=observance)
    assigned: list[DesignBrief] = []
    for index, brief in enumerate(briefs):
        slot_index = brief.prompt_slot
        if not isinstance(slot_index, int) or not 0 <= slot_index < len(devices):
            slot_index = index if index < len(devices) else 0
        # A picture written for a lettering slot keeps the device it named.
        assigned.append(replace(brief, idea_device=devices[slot_index] or brief.idea_device))
    return assigned


def _pricing_for_brief(
    brief: DesignBrief,
    choice: Any,
    policy: PricingPolicy,
) -> dict[str, Any] | None:
    """The brief's pricing snapshot, or None when it cannot be priced."""
    if not brief.recommended_materials:
        return None
    requested = choice.positioning if choice is not None else fallback_positioning(brief.confidence)
    reason = choice.reason if choice is not None else "deterministic fallback"
    snapshot = build_pricing(
        brief.recommended_materials,
        brief.product_type,
        brief.specific_products,
        canvas_size(brief.layout_type),
        brief.confidence,
        requested,
        reason,
        policy,
    )
    return snapshot.to_dict() if snapshot is not None else None


def _plan_entry_indexes(briefs: Sequence[DesignBrief]) -> list[int]:
    """The positions of the briefs the text planner sees.

    A full-bleed brief has no words, so it has no text plan; the other briefs
    keep their order, which is how the 1-based answer is matched back. A
    typographic hero draws its own words, so it is not sent either: a carrier
    written into its scene would be drawn by Qwen and break the emblem.
    """
    return [
        index
        for index, brief in enumerate(briefs)
        if brief.copy_mode != TYPE_HERO
        and brief.silhouette is None
        and brief.layout_type not in HERO_LAYOUT_TYPES
        and resolve_template(brief.layout_type, brief.headline_text, brief.tagline_text)
        != "full_bleed"
    ]


def plan_batch_text_integration(
    llm_completions: Any,
    model: str,
    briefs: Sequence[DesignBrief],
    extra_instructions: Sequence[str] | None = None,
) -> list[DesignBrief]:
    """The briefs with the model's text-integration plan attached.

    This is a second pass, after the batch has its templates and idea devices.
    It sees the template each brief will be drawn on, so the carrier it writes
    into the scene is in the place the design expects the words. One call per
    batch; a failed call leaves the briefs on the existing treatment.
    """
    result = list(briefs)
    if not _text_plan_enabled():
        return result

    indexes = _plan_entry_indexes(result)
    if not indexes:
        return result
    entries = build_text_plan_entries([result[index] for index in indexes])
    if not entries:
        return result

    planned = _request_text_plans(llm_completions, model, entries, extra_instructions)
    if planned is None:
        return result

    planned_briefs = _apply_text_plans(result, indexes, planned)
    mix_issues = check_text_plan_mix([entry.plan for entry in planned.values()])
    fit_issues = check_text_plan_fit(entries, planned)
    issues = fit_issues + mix_issues
    if issues:
        logger.info("The text plan needs another pass: %s", "; ".join(issues))
        if _text_plan_regenerate_once():
            feedback = (
                "The previous plan did not pass the checks: "
                + "; ".join(issues)
                + ". Fix every issue and keep the concept fit. When the batch has four "
                "or more briefs, use at least four methods, no method more than twice, "
                "at most one third carriers, and at least half with no carrier."
            )
            retry = _request_text_plans(llm_completions, model, entries, [feedback])
            if retry is not None:
                # A retry may answer for only some briefs; keep the first plan
                # for the ones it skipped.
                merged = {**planned, **retry}
                retry_fit = check_text_plan_fit(entries, merged)
                retry_mix = check_text_plan_mix([entry.plan for entry in merged.values()])
                if (len(retry_fit), len(retry_mix)) < (len(fit_issues), len(mix_issues)):
                    logger.info("The second text-plan pass improved the plan")
                    planned_briefs = _apply_text_plans(result, indexes, merged)
                else:
                    logger.warning(
                        "The second text-plan pass did not improve the plan: %s",
                        "; ".join(retry_fit + retry_mix),
                    )
    return planned_briefs


def _request_text_plans(
    llm_completions: Any,
    model: str,
    entries: list[dict[str, Any]],
    extra_instructions: Sequence[str] | None = None,
) -> dict[int, PlannedText] | None:
    """The text plans in the model's answer, or None when there are none.

    A planner that fails must not lose a batch: the briefs already exist and
    keep the treatment they had before this pass.
    """
    messages = build_text_plan_prompt(entries, extra_instructions)
    raw, error = create_answer(llm_completions, model, messages, "text_plans", temperature=0)
    if error is not None:
        logger.warning("The text-plan pass failed: %s", error)
        return None

    try:
        response = raw.parse()
        if not response.choices:
            logger.warning("The text-plan pass returned empty choices")
            return None
        content = response.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        logger.warning("The text-plan answer could not be read: %s", e)
        return None

    plans, parse_error = read_text_plan_response(content, len(entries))
    if parse_error is not None:
        logger.warning("The text-plan answer was unusable: %s", parse_error)
        logger.warning("Raw text-plan answer: %s", content)
        return None
    return plans


def _sanitise_text_plan(plan: TextPlan, product_type: str) -> TextPlan:
    """A plan that does not contradict the product or its own method.

    The planner is asked to fix these, but a batch must never render a
    garment mockup or a carved word with no surface. The fallback is the
    model's own non-carrier alternative, then painted; the brief keeps its
    words either way (issue #246).
    """
    if plan.needs_carrier and plan.surface == "none":
        plan = replace(
            plan,
            surface=infer_surface(plan.carrier, plan.carrier_description),
        )
    if product_type == "dtf_apparel" and plan.carrier == "apparel":
        return replace(
            plan,
            method=plan.non_carrier_method or "painted",
            carrier="none",
            carrier_description=None,
            region="any",
            surface="none",
        )
    if plan.method in SURFACE_METHODS and plan.carrier == "none":
        return replace(
            plan,
            method=plan.non_carrier_method or "painted",
            carrier="none",
            carrier_description=None,
            region="any",
            surface="none",
        )
    if plan.method == "typographic" and plan.carrier != "none":
        return replace(
            plan,
            carrier="none",
            carrier_description=None,
            region="any",
            surface="none",
        )
    return plan


def _apply_text_plans(
    briefs: list[DesignBrief],
    indexes: Sequence[int],
    plans: dict[int, PlannedText],
) -> list[DesignBrief]:
    """The briefs with the plans and revised carrier scenes applied."""
    result = list(briefs)
    for number, planned in plans.items():
        if number < 1 or number > len(indexes):
            continue
        index = indexes[number - 1]
        brief = result[index]
        plan = _sanitise_text_plan(planned.plan, brief.product_type)
        if plan.carrier == "headstone" and not headstone_fits(
            brief.concept, brief.scene_description, brief.headline_text, brief.tagline_text
        ):
            fallback = plan.non_carrier_method
            plan = replace(
                plan,
                method=fallback if fallback and fallback not in SURFACE_METHODS else "painted",
                carrier="none",
                carrier_description=None,
                region="any",
                surface="none",
            )
        scene = brief.scene_description
        if planned.scene_description:
            scene = planned.scene_description
        if plan != planned.plan:
            logger.warning(
                "Adjusted an unusable text plan for brief %r: %s/%s -> %s/%s",
                brief.concept,
                planned.plan.method,
                planned.plan.carrier,
                plan.method,
                plan.carrier,
            )
            if not plan.needs_carrier:
                scene = brief.scene_description
        if plan.carrier in ATTACHABLE_CARRIERS and not carrier_is_attached(plan, scene):
            logger.warning(
                "Dropping an unattached %s carrier for brief %r; the words fall "
                "back to %s in the template zone",
                plan.carrier,
                brief.concept,
                plan.non_carrier_method or "painted",
            )
            plan = replace(
                plan,
                method=plan.non_carrier_method or "painted",
                carrier="none",
                carrier_description=None,
                region="any",
                surface="none",
            )
            scene = brief.scene_description
        result[index] = replace(
            brief,
            text_plan=plan,
            scene_description=scene,
        )
    return result


class TextPlanDBClient(Protocol):
    def list_briefs_by_batch(self, batch_id: str) -> list[dict[str, Any]]: ...

    def update_brief_text_plan(
        self,
        brief_id: int,
        text_plan: dict[str, Any] | None,
        scene_description: str | None,
    ) -> None: ...


def _brief_from_row(row: dict[str, Any]) -> DesignBrief:
    """A brief from a stored row, for a replan pass."""
    copy_mode = copy_mode_from_row(row)
    layout_type = str(row.get("layout_type") or "full_bleed")
    headline_text = row.get("headline_text")
    tagline_text = row.get("tagline_text")
    kicker_text = row.get("kicker_text") if copy_mode == TYPE_HERO else None
    if copy_mode == NO_TEXT:
        layout_type = "full_bleed"
        headline_text = None
        tagline_text = None
        kicker_text = None
    elif (copy_mode == TYPE_HERO and layout_type in ("full_bleed", "text_only")) or (
        copy_mode == CAPTION
        and layout_type == "full_bleed"
        and (headline_text or tagline_text or row.get("text_plan"))
    ):
        layout_type = "auto"
    return DesignBrief(
        concept=str(row.get("concept") or ""),
        product_type=str(row.get("product_type") or "dtf_apparel"),
        specific_products=[],
        audience=str(row.get("audience") or ""),
        visual_style=str(row.get("visual_style") or ""),
        confidence=0,
        reasoning="",
        source_seed_ids=[],
        layout_type=layout_type,
        headline_text=headline_text,
        tagline_text=tagline_text,
        copy_mode=copy_mode,
        kicker_text=kicker_text,
        font_color=row.get("font_color"),
        regeneration_feedback=row.get("regeneration_feedback"),
        scene_description=row.get("scene_description"),
        recommended_materials=row.get("recommended_materials"),
        voice=str(row.get("voice") or DEFAULT_VOICE),
        font_family=row.get("font_family"),
        style_preset=row.get("style_preset"),
        text_plan=text_plan_from_value(row.get("text_plan")),
        silhouette=row.get("silhouette"),
        stacked_kicker=None if copy_mode in (TYPE_HERO, NO_TEXT) else row.get("kicker_text"),
        subtitle_text=None if copy_mode == NO_TEXT else row.get("subtitle_text"),
        footer_text=None if copy_mode == NO_TEXT else row.get("footer_text"),
        label_plates=plates_from_value(row.get("label_plates")),
    )


def replan_batch(
    llm_completions: Any,
    model: str,
    db_client: TextPlanDBClient,
    batch_id: str,
    extra_instructions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Rewrite the text plans of an existing batch and store the changes.

    The image renderer only executes a stored plan, so a batch that was
    written before the plan existed (or that got a poor plan) needs this pass
    before its images can be re-rendered. Briefs the planner cannot improve
    keep their current plan.
    """
    rows = db_client.list_briefs_by_batch(batch_id)
    if not rows:
        return {"status": "skipped", "batch_id": batch_id, "reason": "no briefs in batch"}

    briefs = [_brief_from_row(row) for row in rows]
    planned = plan_batch_text_integration(llm_completions, model, briefs, extra_instructions)
    updated = 0
    for row, before, after in zip(rows, briefs, planned, strict=True):
        if after.text_plan is None:
            continue
        if (
            after.text_plan == before.text_plan
            and after.scene_description == before.scene_description
        ):
            continue
        db_client.update_brief_text_plan(
            row["id"],
            after.text_plan.to_dict(),
            after.scene_description,
        )
        updated += 1
    return {
        "status": "success",
        "batch_id": batch_id,
        "briefs": len(briefs),
        "updated": updated,
    }


def _merge_briefs(first: list[DesignBrief], second: list[DesignBrief]) -> list[DesignBrief]:
    """Two batches of briefs as one, without the repeats.

    The second attempt answers for the same seeds, so it can repeat a brief
    the first answer already gave.
    """
    merged = list(first)
    seen = {(brief.concept, brief.product_type) for brief in first}
    for brief in second:
        key = (brief.concept, brief.product_type)
        if key in seen:
            continue
        seen.add(key)
        merged.append(brief)
    return merged


def _scene_identity(scene: str | None) -> str:
    """A scene as a comparison key, so a copied sentence reads as the same scene."""
    return " ".join((scene or "").casefold().split())


def _lettering_rewrite_messages(
    brief_row: dict[str, Any],
    reason: str,
) -> list[dict[str, str]]:
    """Ask for one new picture, not a filled-in copy of the brief.

    The batch brief prompt hands the model a brief object and a schema with
    scene_description in it, and the model writes that sentence back. A call
    that asks only for a new scene, and names the old one as the picture that
    failed, writes a different picture.
    """
    scene = (str(brief_row.get("scene_description") or "")).strip()
    headline = brief_row.get("headline_text") or "none"
    product_mockup = "mockup" in reason.lower() or "product photo" in reason.lower()
    if product_mockup:
        system = (
            "The image model drew a product mockup around this design. Keep the "
            "same subject. Remove only the product or mockup framing: no shirt, "
            "no tote, no bag, no garment. Write the pictured design as isolated "
            "print artwork.\n"
            f"{reason}\n"
            'Return ONLY JSON: {"scene_description": "..."}.\n'
            "One sentence, under 35 words. Keep the same subject. Do not add people "
            "the previous scene does not show. Leave out any background, backdrop, "
            "or sky behind the subject. Do not invent a different picture. Do not "
            "put the headline in the scene. Do not name the product the design is "
            "printed on.\n"
        )
        previous = f"Previous scene, keep this subject: {scene}"
    else:
        system = (
            "The image model drew writing or a product mockup into this design. Write a "
            "different flat-graphic picture of the same idea.\n"
            f"{reason}\n"
            'Return ONLY JSON: {"scene_description": "..."}.\n'
            "One sentence, under 35 words. No signs, labels, badges, menus, screens, "
            "newspapers, packaging, or anything a person would read. Do not ask for "
            "text, script, typography, words, numbers, or numerals anywhere in the "
            "picture, and do not write out a year or a time in digits. For clocks, dials, "
            "gauges, or calendars, explicitly specify blank, numeral-free faces with no "
            "digits or numbers. Do not put the "
            "headline in the scene. Do not return the previous scene. Do not name the "
            "product the design is printed on.\n"
        )
        previous = f"Previous scene, which failed and must not be repeated: {scene}"
    user = (
        f"Idea: {brief_row.get('concept') or 'the design'}. "
        f"Headline, which must NOT appear in the picture: {headline}. "
        f"Voice: {brief_row.get('voice') or 'deadpan'}. "
        f"Look: {brief_row.get('style_preset') or brief_row.get('visual_style') or 'the look'}.\n"
        f"{previous}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _scene_from_rewrite(text: str) -> str | None:
    """The scene_description in a rewrite answer."""
    for obj in extract_json_objects(text):
        scene = obj.get("scene_description")
        if isinstance(scene, str) and scene.strip():
            return scene.strip()
        briefs = obj.get("briefs")
        if not isinstance(briefs, list):
            continue
        for brief in briefs:
            if not isinstance(brief, dict):
                continue
            nested = brief.get("scene_description")
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
    return None


def _ask_for_scene(llm_completions: Any, model: str, messages: list[dict[str, str]]) -> str | None:
    """The scene the briefs model wrote, or None when it wrote none."""
    raw, error = create_answer(llm_completions, model, messages, "scene rewrite")
    if error is not None or raw is None:
        logger.warning("The lettering rewrite failed: %s", error or "no response")
        return None
    try:
        response = raw.parse()
        _log_llm_response(response, raw.headers, "scene rewrite")
        content = response.choices[0].message.content or ""
    except Exception as parse_error:  # noqa: BLE001
        logger.warning("The lettering rewrite could not be read: %s", parse_error)
        return None

    scene = _scene_from_rewrite(content)
    if scene is None:
        logger.warning("The lettering rewrite had no scene: %s", content[:500])
        return None
    return scene


def rewrite_lettered_brief(
    llm_completions: Any,
    model: str,
    brief_row: dict[str, Any],
    reason: str,
) -> DesignBrief | None:
    """Ask the briefs model for a different picture of the same idea.

    The call asks for a scene and nothing else. The previous scene is named as
    the picture that failed, not as a field to copy. A reply that cannot be
    read, names the product, or repeats that picture is left unused.
    """
    messages = _lettering_rewrite_messages(brief_row, reason)
    product_mockup = "mockup" in reason.lower() or "product photo" in reason.lower()
    scene = _ask_for_scene(llm_completions, model, messages)
    if scene is None:
        return None
    if not product_mockup:
        # A rewrite that asks for numerals or script fails the same way the
        # first scene did, so the model gets one more try (issue #430).
        cues = readable_mark_cues(strip_lettering(scene))
        if cues:
            logger.info("Asking again for a scene without %s: %s", ", ".join(cues), scene)
            retry = [
                *messages,
                {"role": "assistant", "content": json.dumps({"scene_description": scene})},
                {
                    "role": "user",
                    "content": (
                        f"That scene still asks for readable marks: {', '.join(cues)}. "
                        "Write a new scene of objects and shapes only, with no text, "
                        "script, words, numbers, or numerals. Return ONLY the same JSON."
                    ),
                },
            ]
            scene = _ask_for_scene(llm_completions, model, retry)
            if scene is None:
                return None
            cues = readable_mark_cues(strip_lettering(scene))
            if cues:
                logger.warning(
                    "The lettering rewrite for brief %s still asks for %s: %s",
                    brief_row.get("id"),
                    ", ".join(cues),
                    scene,
                )
                return None
    scene = strip_lettering(scene).strip()
    if not scene:
        logger.warning("The lettering rewrite was only words for brief %s", brief_row.get("id"))
        return None
    scene_reason = screen_scene(scene, str(brief_row.get("concept") or ""))
    if scene_reason is not None:
        logger.warning("The lettering rewrite was rejected: %s", scene_reason)
        return None
    current = strip_lettering((str(brief_row.get("scene_description") or "")).strip())
    if product_mockup and (brief_row.get("product_type") or "dtf_apparel") == "dtf_apparel":
        scene = without_backdrop(scene)
    if not product_mockup and _scene_identity(scene) == _scene_identity(current):
        logger.warning(
            "The lettering rewrite repeated the scene of brief %s: %s",
            brief_row.get("id"),
            scene,
        )
        return None
    headline = brief_row.get("headline_text")
    return DesignBrief(
        concept=str(brief_row.get("concept") or ""),
        product_type=str(brief_row.get("product_type") or "dtf_apparel"),
        specific_products=[],
        audience=str(brief_row.get("audience") or ""),
        visual_style=str(brief_row.get("visual_style") or ""),
        confidence=0,
        reasoning="",
        source_seed_ids=[],
        headline_text=headline if isinstance(headline, str) else None,
        scene_description=scene,
        voice=str(brief_row.get("voice") or "deadpan"),
        style_preset=brief_row.get("style_preset")
        if isinstance(brief_row.get("style_preset"), str)
        else None,
    )


def _request_briefs_with_retry(
    llm_completions: Any,
    model: str,
    messages: list[dict[str, str]],
    enabled: Sequence[str] | None = None,
    materials: list[dict[str, Any]] | None = None,
    rejections: list[str] | None = None,
) -> tuple[list[DesignBrief] | None, str | None]:
    """Ask for a batch of briefs, and ask again when the answer was unreadable.

    A parse failure used to be reported as a successful batch of zero briefs,
    so the whole run was lost without a word in the logs (issue #209). The
    model gets one more chance, and if the second answer is unreadable too
    the run fails.
    """
    briefs: list[DesignBrief] | None = None
    error: str | None = None
    for attempt in (1, 2):
        try:
            briefs, error = _request_briefs(
                llm_completions, model, messages, enabled, materials, rejections
            )
            break
        except LLMResponseParseError as e:
            error = str(e)
            if attempt == 1:
                logger.info("Asking for the briefs again after an unreadable answer: %s", e)
    return briefs, error


def _request_briefs(
    llm_completions: Any,
    model: str,
    messages: list[dict[str, str]],
    enabled: Sequence[str] | None = None,
    materials: list[dict[str, Any]] | None = None,
    rejections: list[str] | None = None,
) -> tuple[list[DesignBrief] | None, str | None]:
    """Ask the model for a batch of briefs: (briefs, error).

    An answer that cannot be read raises `LLMResponseParseError`: the model
    answered, but the answer was not JSON, and losing the batch silently is
    what the parse failure looked like (issue #209).
    """
    raw, error = create_answer(llm_completions, model, messages, "briefs")
    if error is not None:
        return None, error

    try:
        headers = raw.headers
        response = raw.parse()
        _log_llm_response(response, headers, "briefs")
        if not response.choices:
            logger.warning(
                "LLM brief generation returned empty choices: model=%s, id=%s, body=%s",
                getattr(response, "model", None),
                getattr(response, "id", None),
                getattr(raw, "text", None),
            )
            return None, "LLM returned empty choices"
        content = response.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        message = model_error_message(e, model)
        if is_model_missing_error(e):
            logger.error("LLM brief generation failed: %s", message)
        else:
            logger.warning("LLM brief generation call failed: %s", e)
        return None, message

    briefs, parse_error = read_brief_response(content, enabled, materials, rejections)
    if parse_error is not None:
        logger.error("The LLM brief response could not be read: %s", parse_error)
        # The raw answer is the only way to see what the model actually sent.
        logger.error("Raw LLM brief response: %s", content)
        raise LLMResponseParseError(parse_error)

    return briefs, None

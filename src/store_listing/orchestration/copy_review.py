"""The LLM copy editor for the text a design carries.

The text is the part of a t-shirt a buyer reads, so it is the part that has to
be good. Mechanical rules cannot tell a sellable line from a scene description,
so the editorial decision belongs to the model: it decides whether to keep,
drop or rewrite a line, and whether the design already stands alone.

The code in this module only builds the context, reads the answer and applies
it. It deliberately has no word-overlap or preposition rules: those are not a
substitute for taste.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

from store_listing.orchestration.brief_prompts import content_scope_rules
from store_listing.orchestration.content_scope import content_rejection
from store_listing.orchestration.copy_modes import NO_TEXT
from store_listing.orchestration.design_briefs import DesignBrief
from store_listing.orchestration.json_response import extract_json_objects, merge_items
from store_listing.orchestration.llm_client import create_answer
from store_listing.orchestration.lockup_copy import write_lockup_copy, writes_lockup_copy

logger = logging.getLogger(__name__)

__all__ = [
    "CopyBlockReview",
    "CopyReview",
    "apply_copy_reviews",
    "build_copy_review_prompt",
    "copy_review_enabled",
    "parse_copy_review_response",
    "request_copy_reviews",
    "review_batch_copy",
]

KEEP: Final[str] = "keep"
DROP: Final[str] = "drop"
REWRITE: Final[str] = "rewrite"
REJECT: Final[str] = "reject"

_BLOCK_ACTIONS: Final[frozenset[str]] = frozenset({KEEP, DROP, REWRITE})
_HEADLINE_ACTIONS: Final[frozenset[str]] = frozenset({KEEP, DROP, REWRITE})
_OVERALL_ACTIONS: Final[frozenset[str]] = frozenset({KEEP, REJECT})
_ART_ONLY_LAYOUT: Final[str] = "full_bleed"

_COPY_EDITOR_PROMPT: Final[
    str
] = """Every review object MUST begin with a numeric "confidence" field between 0 and 1. A review without it is invalid.

You are the creative director for a print-on-demand t-shirt store.
You review the copy of a design before any image is generated. Your job is to
decide whether each line makes the shirt more wearable, or whether it should be
dropped or rewritten.

DESIGN PRINCIPLES
- A buyer wears an identity, a joke, an occasion or an attitude, not a product
  description.
- The concept is the idea the design sells: a joke, an identity, an occasion,
  an attitude or a visual pun. A concept that only names a scene is a picture,
  not an idea.
- The scene is the execution of the idea, not the idea itself. A scene that
  lists objects, or a single object sitting still, is clip art. A collection
  that is a deliberate set of distinct, lively subjects is the design, not
  clip art: do not REJECT it for being a set.
- The illustration shows the scene. Do not explain what the image already
  shows.
- One idea, one joke, one identity. Extra text dilutes the design.
- The design must work at three distances: as a thumbnail, from across the
  room, and up close.
- Ask: would a stranger wear this without the product description?
- Specificity beats a broad pun. A line for a niche, an inside joke, a
  profession or a subculture is stronger than a line for everyone.
- The strongest design often has no words at all. A line that only
  re-describes the picture is worse than no line.
- A headline must work as the main line a person wears. A headline that only
  names what the picture shows — the object, the setting — describes the
  picture; it is a caption, not a line.
- A headline must be a complete, self-contained thought — never a truncated
  fragment or clause ending in a dangling word ("Home Is Where", "Built For",
  "Made Of"). REWRITE or DROP an incomplete headline.
- A kicker sets up the hero; it must not repeat it.
- A tagline is optional on an ordinary caption. When the design already stands
  alone, DROP is the best answer. Only keep or rewrite a tagline when it adds
  a second joke, identity, attitude or brand-like line. A tagline that only names the occasion or the setting is describing the brief, not the design:
  DROP it. Do not keep a tagline just because it names the occasion
  ("All Souls Day", "Christmas", "Sunday brunch").
- A commercial silhouette that requires both flanks is different: for
  collegiate_arch and market_label, kicker and tagline are required. KEEP or
  REWRITE them. Never DROP a required flank.
- The lines of a commercial silhouette are one complete thought in reading
  order, not a list of related words. When they are a list, REWRITE the lines
  so the joined reading order is one sentence a person would say. Never DROP
  a required flank to get there; rewrite it so it belongs to the sentence.
  An optional subtitle or footer that does not continue the sentence is DROP.
  A market_label is read as the arch, the script under the arch, the left
  word, the right word, then the footer. A collegiate_arch is read as the
  left word, the arched word, then the right word. The arched word is the
  pivot of the clause, not a label for the picture. Each of those three
  lines is one word.
- A pun_frame is the arch, the picture, then the punchline, and those three
  are one sentence. The picture is the noun, and it stays an ordinary object.
  Both lines are required. A cheeky double entendre is KEEP. Never DROP either
  line, and never rewrite it into a polite caption that no longer needs the
  picture.
- An icon_wreath has one script sentence in the open centre. The ring is the
  things that sentence names. KEEP the sentence. Do not turn it into a list
  of labels, and do not drop it because the picture already shows the objects.
- A tagline is a line, not a list of words.
- A tagline never names a brand, a franchise or a trademark.
- Do not keep a tagline just because it names the occasion. An occasion in
  the brief (a holiday, a memorial day, a setting) is context for the
  artwork, not a tagline. BAD: "All Souls Day" on a pet memorial — the art
  already carries the memorial and the headline carries the feeling. GOOD:
  a second joke or identity the picture cannot show.
- An icon_row is different. Its only line is the script under the row. When
  that line is a short greeting of an observance the brief is already about,
  KEEP it. Do not drop it for naming the observance. Do not invent an
  observance the brief does not already have. On every other brief, a tagline
  that only names the occasion is still dropped.
- A rewrite is not a way to keep text for its own sake. If the design does not
  need a second line, drop it.
- Some scenes carry the words in the picture: a blank sign, banner, headstone,
  screen, label or band. A design with a carrier does not stand alone — the
  blank place is where the line goes. KEEP or REWRITE the headline to fill it;
  do not DROP it.

A description names what is drawn. A line says what the buyer feels, claims
or jokes about. Every rewrite comes from that brief's own subject.

Return one review for every brief. Use these actions:
- headline: KEEP, DROP or REWRITE. DROP is the preferred answer when the
  illustration explains the idea by itself and the scene has no blank
  carrier: the design becomes art-only, with no words at all, and the kicker
  and the tagline go with it. REWRITE only when the line adds a joke, an
  identity, an attitude or an occasion the picture cannot show. If the best
  rewrite would still describe the picture, DROP the headline instead.
- A caption is picture-first: when the picture already carries the idea, DROP
  the headline. A type_hero is line-first: a description must become a phrase
  worth wearing, or the brief is rejected; drop a hero's headline only when
  the scene is strong enough to be the whole design.
- kicker: KEEP, DROP or REWRITE.
- tagline: KEEP, DROP or REWRITE.
- overall_action: KEEP when the idea is worth making; REJECT when the concept
  is only a scene, a product description or a list of objects, even if a line
  could be written for it. REJECT when a food, hobby, pet or trade is rewritten
  as a saint, sacrament or prayer. REJECT when the concept is only a vague noun
  without one wearable thought. REJECT when the design is outside the merchandise
  library below. A seasonal costume is allow-listed. Do not rewrite an excluded
  idea into a softer version of it. Judge the idea before the copy.
- design_stands_alone: true when the concept and the illustration already
  deliver the idea without words.
- Give a short reason for every decision and a confidence from 0 to 1.
- REQUIRED: every review object MUST include a numeric "confidence" field
  between 0 and 1. Never omit it.

Return ONLY valid JSON with this shape:
{"reviews":[{"index":1,"design_stands_alone":true,"headline":{"action":"KEEP","rewrite":null,"reason":"..."},"kicker":{"action":"KEEP","rewrite":null,"reason":"..."},"tagline":{"action":"DROP","rewrite":null,"reason":"..."},"overall_action":"KEEP","overall_reason":"...","confidence":0.9}]}
"""

_SYSTEM_PROMPT: Final[str] = _COPY_EDITOR_PROMPT + "\n" + content_scope_rules()

_RE_REVIEW_PROMPT: Final[str] = """This is a re-review of copy that the previous pass rewrote.
Judge the current candidate as a final line. You may still KEEP or DROP a
block. Do not rewrite it again: a line that still needs another rewrite is a
line that should be dropped (or a brief that should be REJECTed when the
headline is the problem)."""


_DANGLING_HEADLINE_ENDINGS = frozenset(
    {
        "where",
        "when",
        "which",
        "that",
        "who",
        "of",
        "to",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "and",
        "or",
        "but",
        "the",
        "a",
        "an",
    }
)


def is_incomplete_headline(headline: str | None) -> bool:
    """Whether a headline ends in a dangling word that leaves the thought incomplete."""
    if not headline or not headline.strip():
        return False
    words = [w.strip(".,!?;:\"'()-") for w in headline.strip().split()]
    words = [w.lower() for w in words if w]
    if len(words) < 2:
        return False
    return words[-1] in _DANGLING_HEADLINE_ENDINGS


def copy_review_enabled() -> bool:
    """Whether the brief pipeline asks the model to edit the copy."""
    value = os.environ.get("LLM_COPY_REVIEW", "true").strip().lower()
    return value not in ("0", "false", "no")


@dataclass(frozen=True)
class CopyBlockReview:
    """The editor's decision about one text block."""

    action: str
    rewrite: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class CopyReview:
    """The editor's decision about one brief."""

    index: int
    design_stands_alone: bool
    headline: CopyBlockReview
    kicker: CopyBlockReview
    tagline: CopyBlockReview
    subtitle: CopyBlockReview = field(default_factory=lambda: CopyBlockReview(KEEP))
    footer: CopyBlockReview = field(default_factory=lambda: CopyBlockReview(KEEP))
    overall_action: str = KEEP
    overall_reason: str = ""
    confidence: float = 0.0


def _word_limits(brief: DesignBrief) -> dict[str, int]:
    """The most words each line of a lockup holds."""
    from store_listing.orchestration.design_silhouettes import silhouette_for

    spec = silhouette_for(brief.silhouette)
    if spec is None:
        return {}
    return {role.field: role.max_words for role in spec.roles if not role.graphic}


def _fit_to_lockup(brief: DesignBrief, review: CopyReview) -> CopyReview:
    """The editor's decisions, held to the shape of the lockup (issue #423).

    Lines the layout does not draw stay empty, and the pieces of a phrase are
    not dropped one by one. A rewrite with a line too long for its place is
    set aside whole, because half a rewrite no longer reads as one phrase.
    """
    limits = _word_limits(brief)
    if not limits:
        return review
    blocks = {
        name: getattr(review, name)
        for name in ("kicker", "headline", "subtitle", "tagline", "footer")
    }
    too_long = any(
        block.action == REWRITE and len((block.rewrite or "").split()) > limits[name]
        for name, block in blocks.items()
        if name in limits
    )
    if too_long:
        logger.info("Keeping the lines of %r: the rewrite does not fit its layout", brief.concept)
    whole_drop = (
        "headline" in limits and blocks["headline"].action == DROP and not _required_fields(brief)
    )
    fitted: dict[str, Any] = {}
    for name, block in blocks.items():
        held = (block.action == REWRITE and too_long) or (block.action == DROP and not whole_drop)
        if name not in limits or held:
            fitted[name] = CopyBlockReview(KEEP)
    return replace(review, **fitted)


def _brief_payload(index: int, brief: DesignBrief) -> dict[str, Any]:
    from store_listing.orchestration.design_silhouettes import reading_order, silhouette_for

    spec = silhouette_for(brief.silhouette)
    required = (
        [role.field for role in spec.roles if role.required and not role.graphic]
        if spec is not None
        else []
    )
    return {
        "index": index,
        "copy_mode": brief.copy_mode,
        "silhouette": brief.silhouette,
        "required_lines": required,
        "reading_order": list(reading_order(brief)),
        "concept": brief.concept,
        "product_type": brief.product_type,
        "audience": brief.audience,
        "kicker": brief.kicker_text,
        "headline": brief.headline_text,
        "subtitle": brief.subtitle_text,
        "tagline": brief.tagline_text,
        "footer": brief.footer_text,
        "scene": brief.scene_description,
    }


def build_copy_review_prompt(
    briefs: Sequence[DesignBrief],
    *,
    extra_instructions: Sequence[str] | None = None,
    re_review: bool = False,
) -> list[dict[str, str]]:
    """The messages that ask the local model to edit the copy."""
    entries = [
        _brief_payload(index, brief)
        for index, brief in enumerate(briefs, start=1)
        if brief.copy_mode != NO_TEXT
    ]
    system = _SYSTEM_PROMPT
    if re_review:
        system = f"{system}\n\n{_RE_REVIEW_PROMPT}"
    if extra_instructions:
        system = f"{system}\n\n" + "\n".join(extra_instructions)

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({"briefs": entries}, ensure_ascii=False)},
    ]


def _block_review(value: Any, allowed: frozenset[str]) -> CopyBlockReview | None:
    if not isinstance(value, dict):
        return None
    raw_action = value.get("action")
    if not isinstance(raw_action, str):
        return None
    action = raw_action.strip().lower()
    if action not in allowed:
        return None
    raw_rewrite = value.get("rewrite")
    if raw_rewrite is not None and not isinstance(raw_rewrite, str):
        return None
    rewrite = raw_rewrite.strip() if isinstance(raw_rewrite, str) else None
    if action == REWRITE and not rewrite:
        return None
    raw_reason = value.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) else ""
    return CopyBlockReview(action=action, rewrite=rewrite, reason=reason)


def _optional_block(value: Any, allowed: frozenset[str]) -> CopyBlockReview:
    """A missing block stays as it is. A broken block does too."""
    if not isinstance(value, dict):
        return CopyBlockReview(KEEP)
    parsed = _block_review(value, allowed)
    return parsed if parsed is not None else CopyBlockReview(KEEP)


def _review_from(value: Any) -> CopyReview | None:
    if not isinstance(value, dict):
        return None
    index = value.get("index")
    if not isinstance(index, int) or index < 1:
        return None

    headline = _block_review(value.get("headline"), _HEADLINE_ACTIONS)
    kicker = _block_review(value.get("kicker"), _BLOCK_ACTIONS)
    tagline = _block_review(value.get("tagline"), _BLOCK_ACTIONS)
    if headline is None or kicker is None or tagline is None:
        return None

    raw_overall = value.get("overall_action", KEEP)
    if not isinstance(raw_overall, str):
        return None
    overall_action = raw_overall.strip().lower()
    if overall_action not in _OVERALL_ACTIONS:
        return None

    raw_confidence = value.get("confidence", 0.0)
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    raw_reason = value.get("overall_reason")
    overall_reason = raw_reason.strip() if isinstance(raw_reason, str) else ""

    return CopyReview(
        index=index,
        design_stands_alone=bool(value.get("design_stands_alone", False)),
        headline=headline,
        kicker=kicker,
        tagline=tagline,
        subtitle=_optional_block(value.get("subtitle"), _BLOCK_ACTIONS),
        footer=_optional_block(value.get("footer"), _BLOCK_ACTIONS),
        overall_action=overall_action,
        overall_reason=overall_reason,
        confidence=confidence,
    )


def parse_copy_review_response(
    text: str,
    *,
    expected_indexes: set[int],
) -> tuple[list[CopyReview], str | None]:
    """The reviews the model wrote, and why the answer was not complete."""
    objects = extract_json_objects(text)
    items = merge_items(objects, "reviews")
    if not items:
        return [], "the answer has no 'reviews' array"

    by_index: dict[int, CopyReview] = {}
    for item in items:
        review = _review_from(item)
        if review is None or review.index not in expected_indexes:
            continue
        by_index[review.index] = review

    missing = expected_indexes - set(by_index)
    if missing:
        return list(by_index.values()), f"missing reviews for indexes {sorted(missing)}"
    return [by_index[index] for index in sorted(by_index)], None


def _apply_block(
    value: str | None,
    review: CopyBlockReview,
) -> str | None:
    if review.action == DROP:
        return None
    if review.action == REWRITE:
        return review.rewrite
    return value


def _scope_reason(
    brief: DesignBrief,
    *,
    headline: str | None,
    kicker: str | None,
    tagline: str | None,
    subtitle: str | None = None,
    footer: str | None = None,
) -> str | None:
    """Why the brief, after the editor's rewrite, is outside the library."""
    return content_rejection(
        ("concept", brief.concept),
        ("scene", brief.scene_description),
        ("audience", brief.audience),
        ("headline", headline),
        ("kicker", kicker),
        ("subtitle", subtitle),
        ("tagline", tagline),
        ("footer", footer),
    )


def _required_fields(brief: DesignBrief) -> frozenset[str]:
    from store_listing.orchestration.design_silhouettes import silhouette_for

    spec = silhouette_for(brief.silhouette)
    if spec is None:
        return frozenset()
    return frozenset(role.field for role in spec.roles if role.required and not role.graphic)


def _apply_required_block(
    value: str | None,
    review: CopyBlockReview,
    *,
    required: bool,
) -> str | None:
    """Apply an edit, but keep a required line that the editor tried to clear."""
    if required and review.action == DROP:
        return value
    updated = _apply_block(value, review)
    if required and (updated is None or not str(updated).strip()):
        return value
    return updated


def apply_copy_reviews(
    briefs: Sequence[DesignBrief],
    reviews: Sequence[CopyReview],
) -> list[DesignBrief]:
    """The briefs with the editor's decisions applied."""
    from store_listing.orchestration.design_silhouettes import (
        missing_required_lines,
        rendered_visual_style,
    )

    by_index = {review.index: review for review in reviews}
    result: list[DesignBrief] = []
    for index, brief in enumerate(briefs, start=1):
        review = by_index.get(index)
        if review is None:
            reason = _scope_reason(
                brief,
                headline=brief.headline_text,
                kicker=brief.kicker_text,
                tagline=brief.tagline_text,
            )
            if reason is None:
                result.append(brief)
            else:
                logger.info("Dropping brief %r: %s", brief.concept, reason)
            continue
        if review.overall_action == REJECT and not (
            brief.silhouette == "icon_row" and brief.idea_device == "collection"
        ):
            logger.info(
                "Dropping brief %r after the copy review: %s",
                brief.concept,
                review.overall_reason or "the editor rejected the copy",
            )
            continue

        review = _fit_to_lockup(brief, review)
        required = _required_fields(brief)
        headline = _apply_required_block(
            brief.headline_text, review.headline, required="headline" in required
        )
        script_only = brief.silhouette in {"icon_row", "icon_wreath"} and not brief.headline_text
        if headline is None and script_only:
            # The row's only line is the script under it. A missing headline is
            # the silhouette, not a decision to drop the words.
            tagline = _apply_required_block(
                brief.tagline_text, review.tagline, required="tagline" in required
            )
            if tagline is None:
                result.append(
                    replace(
                        brief,
                        headline_text=None,
                        kicker_text=None,
                        tagline_text=None,
                        subtitle_text=None,
                        footer_text=None,
                        copy_mode=NO_TEXT,
                        layout_type=_ART_ONLY_LAYOUT,
                    )
                )
                continue
            updated = replace(
                brief,
                headline_text=None,
                kicker_text=None,
                tagline_text=tagline,
            )
            if brief.silhouette:
                updated = replace(updated, visual_style=rendered_visual_style(updated))
            result.append(updated)
            continue
        if headline is None:
            # The editor decided the picture explains itself. An art-only
            # design carries no words at all, so a kicker or tagline that
            # survived the drop goes too. A lockup with required lines cannot
            # become art-only this way.
            if required:
                logger.info(
                    "Keeping brief %r on its lockup: required lines cannot be cleared",
                    brief.concept,
                )
                result.append(brief)
                continue
            if not (brief.scene_description or "").strip():
                # Without words and without a picture there is nothing left
                # to print (issue #423).
                logger.info(
                    "Dropping brief %r: its words were dropped and it has no picture",
                    brief.concept,
                )
                continue
            reason = _scope_reason(brief, headline=None, kicker=None, tagline=None)
            if reason is not None:
                logger.info("Dropping brief %r: %s", brief.concept, reason)
                continue
            result.append(
                replace(
                    brief,
                    headline_text=None,
                    kicker_text=None,
                    tagline_text=None,
                    subtitle_text=None,
                    footer_text=None,
                    copy_mode=NO_TEXT,
                    layout_type=_ART_ONLY_LAYOUT,
                )
            )
            continue

        kicker = _apply_required_block(
            brief.kicker_text, review.kicker, required="kicker" in required
        )
        tagline = _apply_required_block(
            brief.tagline_text, review.tagline, required="tagline" in required
        )
        subtitle = _apply_required_block(
            brief.subtitle_text, review.subtitle, required="subtitle" in required
        )
        footer = _apply_required_block(
            brief.footer_text, review.footer, required="footer" in required
        )
        reason = _scope_reason(
            brief,
            headline=headline,
            kicker=kicker,
            tagline=tagline,
            subtitle=subtitle,
            footer=footer,
        )
        if reason is not None:
            logger.info("Dropping brief %r: %s", brief.concept, reason)
            continue
        updated = replace(
            brief,
            headline_text=headline,
            kicker_text=kicker,
            tagline_text=tagline,
            subtitle_text=subtitle,
            footer_text=footer,
        )
        if missing_required_lines(updated):
            logger.info(
                "Dropping brief %r: silhouette %s is missing required lines after copy review",
                brief.concept,
                brief.silhouette,
            )
            continue
        if brief.silhouette:
            updated = replace(updated, visual_style=rendered_visual_style(updated))
        result.append(updated)
    return result


def _answer_content(raw: Any) -> tuple[str | None, str | None]:
    try:
        response = raw.parse()
        if not response.choices:
            return None, "the model returned no choices"
        content = response.choices[0].message.content or ""
        return content, None
    except Exception as error:  # noqa: BLE001 - report the failure, do not hide it
        return None, str(error)


def _has_rewrite(reviews: Sequence[CopyReview]) -> bool:
    return any(
        block.action == REWRITE
        for review in reviews
        for block in (review.headline, review.kicker, review.tagline)
    )


def request_copy_reviews(
    llm_completions: Any,
    model: str,
    briefs: Sequence[DesignBrief],
    *,
    extra_instructions: Sequence[str] | None = None,
    re_review: bool = False,
    attempts: int = 3,
) -> tuple[list[CopyReview], list[str]]:
    """One editor call: the reviews and any reason the answer was unusable.

    The endpoint is asked again when the answer cannot be used. A design that
    is not reviewed is a design that keeps its copy, so one dropped
    connection should not decide the outcome.
    """
    if not any(brief.copy_mode != NO_TEXT for brief in briefs):
        return [], []

    messages = build_copy_review_prompt(
        briefs,
        extra_instructions=extra_instructions,
        re_review=re_review,
    )
    expected = {index for index, brief in enumerate(briefs, start=1) if brief.copy_mode != NO_TEXT}
    last: list[str] = []

    for _ in range(max(1, attempts)):
        raw, error = create_answer(
            llm_completions,
            model,
            messages,
            "copy_review",
            temperature=0,
        )
        if error is not None:
            last = [f"copy review failed: {error}"]
            continue

        content, read_error = _answer_content(raw)
        if read_error is not None or content is None:
            last = [f"copy review failed: {read_error or 'empty answer'}"]
            continue

        reviews, parse_error = parse_copy_review_response(content, expected_indexes=expected)
        if parse_error is None:
            return reviews, []
        last = [f"copy review was incomplete: {parse_error}"]

    return [], last


def review_batch_copy(
    llm_completions: Any,
    model: str,
    briefs: Sequence[DesignBrief],
    *,
    extra_instructions: Sequence[str] | None = None,
    max_passes: int = 2,
    min_confidence: float = 0.6,
    seeds: Mapping[int, str] | None = None,
    trends: Sequence[str] = (),
) -> tuple[list[DesignBrief], list[str]]:
    """Ask the local model to edit the copy, then apply its decisions.

    Every design is reviewed on its own. Batching the editor changes its
    mind: the same design is judged differently depending on the briefs next
    to it, so one call per design is what makes the decision a property of
    that design.

    A rewrite is sent through one more review. If the model still wants to
    rewrite it, the next decision is applied as written; the caller only gets
    the final briefs, so the renderer never has to know about the review.

    A low-confidence review is not applied. The original copy is returned
    with the reason, so a person can look at it instead of acting on an
    uncertain edit.

    A brief on a commercial lockup gets its words written as one whole phrase
    instead (issue #423). ``seeds`` maps seed ids to their queries, so that
    phrase stays on the brief's topic.
    """
    original = list(briefs)
    if any(brief.copy_mode != NO_TEXT and writes_lockup_copy(brief) for brief in original):
        return _review_with_lockups(
            llm_completions,
            model,
            original,
            extra_instructions=extra_instructions,
            max_passes=max_passes,
            min_confidence=min_confidence,
            seeds=seeds,
            trends=trends,
        )
    if not any(brief.copy_mode != NO_TEXT for brief in original):
        return original, []

    current = original
    passes = max(1, max_passes)
    for pass_number in range(passes):
        reviewed: list[DesignBrief] = []
        rewrote = False
        for brief in current:
            if brief.copy_mode == NO_TEXT:
                reviewed.append(brief)
                continue

            reviews, review_issues = request_copy_reviews(
                llm_completions,
                model,
                [brief],
                extra_instructions=extra_instructions,
                re_review=pass_number > 0,
            )
            if review_issues:
                return original, review_issues

            uncertain = [review for review in reviews if review.confidence < min_confidence]
            if uncertain:
                reason = (
                    f"copy review confidence was below {min_confidence:.2f} for "
                    f"brief {brief.concept!r}"
                )
                return original, [reason]

            if _has_rewrite(reviews):
                rewrote = True
            applied = apply_copy_reviews([brief], reviews)
            if applied:
                reviewed.append(applied[0])

        current = reviewed
        if not current or not rewrote or pass_number + 1 >= passes:
            break

    return current, []


def _review_with_lockups(
    llm_completions: Any,
    model: str,
    briefs: Sequence[DesignBrief],
    *,
    extra_instructions: Sequence[str] | None,
    max_passes: int,
    min_confidence: float,
    seeds: Mapping[int, str] | None,
    trends: Sequence[str] = (),
) -> tuple[list[DesignBrief], list[str]]:
    """Write the lockups' words and review the other briefs as before."""
    from store_listing.orchestration.design_silhouettes import reading_order

    kept: list[DesignBrief] = []
    issues: list[str] = []
    used: list[str] = []
    for brief in briefs:
        if brief.copy_mode != NO_TEXT and writes_lockup_copy(brief):
            written = write_lockup_copy(
                llm_completions, model, brief, seeds=seeds, used=used, trends=trends
            )
            if written is None:
                continue
            reviewed = apply_copy_reviews([written], [])
            if reviewed:
                used.append(" ".join(reading_order(written)))
            kept.extend(reviewed)
            continue
        reviewed, found = review_batch_copy(
            llm_completions,
            model,
            [brief],
            extra_instructions=extra_instructions,
            max_passes=max_passes,
            min_confidence=min_confidence,
        )
        kept.extend(reviewed)
        issues.extend(found)
    return kept, issues

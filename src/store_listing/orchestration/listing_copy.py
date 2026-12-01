"""Write the marketplace description a buyer reads on the product page.

The scene description is an image-generation prompt. It describes the picture,
not the product, and it cannot be pasted into an Amazon listing. This pass
writes the listing copy after the design, headline and material are final, so
it cannot quote copy that the copy editor removed.

The pass is optional. A deterministic fallback keeps the field populated when
the model is disabled or unavailable (issue #297).
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from store_listing.orchestration.brief_prompts import content_scope_rules
from store_listing.orchestration.content_scope import excluded_theme
from store_listing.orchestration.design_briefs import DesignBrief
from store_listing.orchestration.json_response import extract_json_objects, merge_items
from store_listing.orchestration.llm_client import create_answer

logger = logging.getLogger(__name__)

__all__ = [
    "ListingCopy",
    "ListingImageWriter",
    "brief_from_listing_row",
    "build_listing_copy_entries",
    "build_listing_copy_prompt",
    "build_listing_rewrite_prompt",
    "fallback_listing_description",
    "listing_copy_enabled",
    "parse_listing_copy_response",
    "regenerate_stored_listing",
    "rewrite_listing_description",
    "write_batch_listing_copy",
]

MIN_DESCRIPTION_CHARS: Final[int] = 40
MAX_DESCRIPTION_CHARS: Final[int] = 1200

# A description that uses these phrases is describing the picture again.
_SCENE_PHRASES: Final[tuple[str, ...]] = (
    "this image",
    "the image",
    "this illustration",
    "the illustration",
    "illustration shows",
    "shows a",
    "depicts",
    "mockup",
    "design file",
    "prompt",
    "the scene",
    "this scene",
)

# A description that catalogues the lettering is not selling copy.
_LITERAL_PHRASES: Final[tuple[str, ...]] = (
    "the words",
    "the word ",
    "the phrase",
)

# Claims an Amazon listing must not make without evidence.
_BANNED_CLAIMS: Final[tuple[str, ...]] = (
    "best seller",
    "best-selling",
    "perfect gift",
    "guaranteed",
    "lifetime warranty",
    "free shipping",
)

_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")

_LISTING_PROMPT: Final[str] = """You write Amazon product descriptions for a print-on-demand store.
Each description is what a buyer reads on the product page. It must sell the
shirt: catchy, buyer-facing, and true to the print that will ship.

RULES
- Write 2-4 sentences of plain text. No HTML, markdown, bullet points or emojis.
- Start with who the design is for, or with the attitude of the headline.
- Say when to wear or give it.
- Do not name the garment colour. Do not open with the shirt, such as
  "A Dark Heather t-shirt" or "a jet black t-shirt". The photos already show
  the colour and the garment.
- Do not describe the scene, illustration, artwork, mockup, design file or prompt.
- Stay true to the locked shirt. A text-only shirt has no picture: sell the
  line, do not invent people, objects, or a scene. A pictorial shirt may name
  only the subject that is on the print.
- Do not catalogue the lettering. Never write "the words", "the word", or
  "the phrase" as a list of what is printed.
- Do not invent material, size, price, shipping, discounts, warranties or claims
  such as "best seller" or "perfect gift".
- Do not name a brand, franchise, team or trademark.
- Do not wrap the whole description in quotation marks.
- A seasonal costume is allow-listed. Do not depict or promote an excluded theme.

BAD: "A jet black t-shirt with a skeleton doing yoga on a beach towel." The
photos already show the shirt, and the sentence describes the picture.
BAD: "For siblings: the words Siblings and Always." That catalogues the print.
GOOD: "For brothers and sisters who still finish each other's sentences:
Siblings Always. Wear it to the next family gathering or give it to the one
who knows you best."

Return ONLY valid JSON with this shape:
{"listings":[{"index":1,"description":"..."}]}
"""

_SYSTEM_PROMPT: Final[str] = _LISTING_PROMPT + "\n" + content_scope_rules()

# Used when the model, and the fallback built from the brief, are both outside
# the library. The buyer still gets a description, and it carries no theme.
_SAFE_LISTING: Final[str] = "An original printed design for everyday outfits and gifting."


def listing_copy_enabled() -> bool:
    """Whether the brief pipeline asks the model to write the listing copy."""
    value = os.environ.get("LLM_LISTING_COPY", "false").strip().lower()
    return value not in ("0", "false", "no")


@dataclass(frozen=True)
class ListingCopy:
    """The model's description for one brief."""

    index: int
    description: str


def _primary_material(brief: DesignBrief) -> dict[str, Any] | None:
    for material in brief.recommended_materials or []:
        if isinstance(material, dict) and material.get("external_id"):
            return material
    return None


def _product_name(brief: DesignBrief) -> str:
    if brief.specific_products:
        return brief.specific_products[0].strip()
    names = {
        "dtf_apparel": "apparel",
        "sublimation": "sublimation product",
        "sticker_vinyl": "sticker",
    }
    return names.get(brief.product_type, brief.product_type.replace("_", " "))


def _entry(index: int, brief: DesignBrief) -> dict[str, Any]:
    material = _primary_material(brief)
    return {
        "index": index,
        "concept": brief.concept,
        "product_type": brief.product_type,
        "specific_products": list(brief.specific_products),
        "audience": brief.audience,
        "reasoning": brief.reasoning,
        "shirt_style": brief.silhouette,
        "layout_type": brief.layout_type,
        "headline": brief.headline_text,
        "tagline": brief.tagline_text,
        "kicker": brief.kicker_text,
        "primary_material": (
            {
                "name": material.get("name"),
                "substrate_type": material.get("substrate_type"),
            }
            if material
            else None
        ),
    }


def build_listing_copy_entries(briefs: Sequence[DesignBrief]) -> list[dict[str, Any]]:
    """The briefs the listing writer sees, without their scene prompts."""
    return [_entry(index, brief) for index, brief in enumerate(briefs, start=1)]


def build_listing_copy_prompt(entries: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """The messages that ask the model for marketplace descriptions."""
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"briefs": list(entries)}, indent=2)},
    ]


_REWRITE_NOTE: Final[str] = """
The operator is revising one existing description. Follow the guidance when given.
Use the concept, audience and reasoning to sell the shirt. The current description
is context. Do not copy a garment-colour opening from it.
"""


def build_listing_rewrite_prompt(
    brief: DesignBrief,
    *,
    guidance: str,
    current: str | None,
) -> list[dict[str, str]]:
    """The messages that ask the model to revise one stored description."""
    payload = {
        "briefs": build_listing_copy_entries([brief]),
        "current_description": current,
        "guidance": guidance.strip(),
    }
    return [
        {"role": "system", "content": _SYSTEM_PROMPT + "\n" + _REWRITE_NOTE},
        {"role": "user", "content": json.dumps(payload, indent=2)},
    ]


def _clean_description(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = _HTML_TAG.sub(" ", value)
    text = _WHITESPACE.sub(" ", text).strip()
    if not (MIN_DESCRIPTION_CHARS <= len(text) <= MAX_DESCRIPTION_CHARS):
        return None
    lowered = text.lower()
    if any(phrase in lowered for phrase in _SCENE_PHRASES):
        return None
    if any(phrase in lowered for phrase in _LITERAL_PHRASES):
        return None
    if any(claim in lowered for claim in _BANNED_CLAIMS):
        return None
    return text


def _listing_from(value: Any, expected_indexes: set[int]) -> ListingCopy | None:
    if not isinstance(value, dict):
        return None
    index = value.get("index")
    if not isinstance(index, int) or index not in expected_indexes:
        return None
    description = _clean_description(value.get("description"))
    if description is None:
        return None
    return ListingCopy(index=index, description=description)


def parse_listing_copy_response(
    text: str,
    *,
    expected_indexes: set[int],
) -> tuple[dict[int, ListingCopy], str | None]:
    """The descriptions in an answer, and why the answer was incomplete."""
    objects = extract_json_objects(text)
    items = merge_items(objects, "listings")
    if not items:
        return {}, "the answer has no 'listings' array"

    copies: dict[int, ListingCopy] = {}
    for item in items:
        copy = _listing_from(item, expected_indexes)
        if copy is not None:
            copies[copy.index] = copy

    missing = expected_indexes - set(copies)
    if missing:
        return copies, f"missing listings for indexes {sorted(missing)}"
    return {index: copies[index] for index in sorted(copies)}, None


def _answer_content(raw: Any) -> tuple[str | None, str | None]:
    try:
        response = raw.parse()
        if not response.choices:
            return None, "the model returned no choices"
        return response.choices[0].message.content or "", None
    except Exception as error:  # noqa: BLE001 - report the failure, do not hide it
        return None, str(error)


def _request_listing_copy(
    llm_completions: Any,
    model: str,
    entries: Sequence[dict[str, Any]],
    *,
    attempts: int = 2,
    messages: Sequence[dict[str, str]] | None = None,
) -> tuple[dict[int, ListingCopy], list[str]]:
    if not entries:
        return {}, []
    if messages is None:
        messages = build_listing_copy_prompt(entries)
    else:
        messages = list(messages)
    expected = {int(entry["index"]) for entry in entries}
    last: list[str] = []

    for _ in range(max(1, attempts)):
        raw, error = create_answer(
            llm_completions,
            model,
            messages,
            "listing_copy",
            temperature=0.3,
        )
        if error is not None:
            last = [f"listing copy failed: {error}"]
            continue
        content, read_error = _answer_content(raw)
        if read_error is not None or content is None:
            last = [f"listing copy failed: {read_error or 'empty answer'}"]
            continue
        copies, parse_error = parse_listing_copy_response(content, expected_indexes=expected)
        if parse_error is None:
            return copies, []
        last = [f"listing copy was incomplete: {parse_error}"]

    return {}, last


def _garment_terms(product: str) -> list[str]:
    """Product names a description might use for the shirt the buyer can see."""
    cleaned = product.strip()
    terms = [
        "t-shirts",
        "t-shirt",
        "tees",
        "tee",
        "tshirt",
        "shirts",
        "shirt",
        "hoodies",
        "hoodie",
        "sweatshirts",
        "sweatshirt",
    ]
    if cleaned:
        terms.append(cleaned)
        if cleaned.endswith("s") and len(cleaned) > 1:
            terms.append(cleaned[:-1])
        else:
            terms.append(f"{cleaned}s")
    unique: list[str] = []
    seen: set[str] = set()
    for term in terms:
        key = term.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(term)
    unique.sort(key=len, reverse=True)
    return unique


def _strip_garment_opener(text: str, brief: DesignBrief) -> str:
    """Drop a leading "A Dark Heather t-shirt" clause. The photos show the shirt."""
    garment = (
        "(?:" + "|".join(re.escape(term) for term in _garment_terms(_product_name(brief))) + ")"
    )
    colour = (brief.garment_color or "").strip()
    patterns = [rf"^(?:a|an)\s+{garment}\b"]
    if colour:
        patterns.insert(0, rf"^(?:a|an)\s+{re.escape(colour)}\s+{garment}\b")
    for pattern in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match is None:
            continue
        rest = text[match.end() :].lstrip(" \t,;:-–—.")
        if not rest or len(rest) < MIN_DESCRIPTION_CHARS:
            return text
        if rest[0].islower():
            rest = rest[0].upper() + rest[1:]
        return rest
    return text


def fallback_listing_description(brief: DesignBrief) -> str:
    """A plain, marketplace-safe description when the model is unavailable."""
    product = _product_name(brief)
    headline = (brief.headline_text or "").strip().rstrip(".!? ")
    if not headline:
        # A no-text concept can still be a scene description. The fallback must
        # not turn it back into one, so it stays deliberately generic.
        headline = "An original design"

    if product:
        first = f"{headline}. Printed on {product}."
    else:
        first = f"{headline}. A printed apparel design."

    audience = (brief.audience or "").strip()
    if audience:
        return f"{first} Designed for {audience}."
    return f"{first} A wearable design for everyday outfits and gifting."


def _publishable_description(candidate: str, fallback: str) -> str:
    """The description a buyer may read.

    A seasonal costume stays. An excluded theme is replaced, and if the
    fallback built from the brief is excluded too, a plain line is used.
    """
    if excluded_theme(candidate):
        candidate = fallback
    if excluded_theme(candidate):
        return _SAFE_LISTING
    return candidate


def _buyer_description(candidate: str, fallback: str, brief: DesignBrief) -> str:
    """The description a buyer reads, without a shirt-colour opening."""
    return _strip_garment_opener(_publishable_description(candidate, fallback), brief)


def write_batch_listing_copy(
    llm_completions: Any,
    model: str,
    briefs: Sequence[DesignBrief],
    *,
    enabled: bool | None = None,
) -> tuple[list[DesignBrief], list[str]]:
    """Write a description for every brief, with a deterministic fallback."""
    original = list(briefs)
    if not original:
        return original, []

    fallback = {
        index: fallback_listing_description(brief) for index, brief in enumerate(original, start=1)
    }
    if enabled is None:
        enabled = listing_copy_enabled()
    if not enabled:
        return [
            replace(
                brief,
                listing_description=_buyer_description(fallback[index], fallback[index], brief),
            )
            for index, brief in enumerate(original, start=1)
        ], []

    entries = build_listing_copy_entries(original)
    copies, issues = _request_listing_copy(llm_completions, model, entries)
    if issues:
        return [
            replace(
                brief,
                listing_description=_buyer_description(fallback[index], fallback[index], brief),
            )
            for index, brief in enumerate(original, start=1)
        ], issues

    result: list[DesignBrief] = []
    for index, brief in enumerate(original, start=1):
        copy = copies.get(index)
        description = copy.description if copy is not None else fallback[index]
        result.append(
            replace(
                brief,
                listing_description=_buyer_description(description, fallback[index], brief),
            )
        )
    return result, []


class ListingImageWriter:
    """The buyer description, read from the finished print.

    The brief is written before any pixels exist, so its description can name
    a picture the file does not contain. This pass looks at the print and
    replaces that description.
    """

    def __init__(self, *, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def describe(
        self,
        image_bytes: bytes,
        brief_row: dict[str, Any],
        *,
        guidance: str | None = None,
    ) -> str | None:
        """The description of this print, or None when the reading cannot be used."""
        from store_listing.orchestration.text_validation import encode_image_for_vision

        lines: list[str] = []
        for key in (
            "kicker_text",
            "headline_text",
            "subtitle_text",
            "tagline_text",
            "footer_text",
        ):
            text = brief_row.get(key)
            if isinstance(text, str) and text.strip():
                lines.append(text.strip())
        known = ", ".join(lines) if lines else "none"
        style = brief_row.get("silhouette") or brief_row.get("layout_type") or "the shirt"
        audience_raw = brief_row.get("audience")
        audience = audience_raw.strip() if isinstance(audience_raw, str) else ""
        concept_raw = brief_row.get("concept")
        concept = concept_raw.strip() if isinstance(concept_raw, str) else ""
        reasoning_raw = brief_row.get("reasoning")
        reasoning = reasoning_raw.strip() if isinstance(reasoning_raw, str) else ""
        who = audience or "the buyer"
        idea = concept or "this design"
        why = reasoning or "none"
        guidance_text = guidance.strip() if isinstance(guidance, str) else ""
        guidance_line = f"Operator guidance to follow: {guidance_text}. " if guidance_text else ""
        prompt = (
            "Look at this finished print file and write a catchy Amazon product description "
            "that sells the shirt. The print is the truth: only name lettering and pictures "
            "that are visible. "
            f"The shirt style is {style}. "
            f"The printed lines, spelled correctly, are: {known}. "
            f"Who it is for: {who}. "
            f"The design idea: {idea}. "
            f"Why it sells: {why}. "
            f"{guidance_line}"
            "Sell the attitude of the line. Do not say 'the words', 'the word', or "
            "'the phrase', and do not catalogue the lettering. Do not invent people, "
            "objects, or a scene that is not on the print. "
            "Write 2 to 4 sentences of plain text. No HTML, markdown, or quotation marks "
            "around the whole description. Do not name the garment colour. Do not open "
            "with the shirt. Do not say 'this image' or 'the illustration'. "
            "Return only the description."
        )
        try:
            data_url = encode_image_for_vision(image_bytes)
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
            )
            answer = response.choices[0].message.content or ""
        except Exception as error:  # noqa: BLE001 - a down vision model keeps the placeholder
            logger.warning("Listing description from the print failed: %s", error)
            return None
        return _clean_description(answer)


def brief_from_listing_row(row: dict[str, Any]) -> DesignBrief:
    """The stored fields the listing writer needs for one brief."""
    products = row.get("specific_products") or []
    if isinstance(products, str):
        products = [products]
    materials = row.get("recommended_materials")
    if isinstance(materials, str):
        materials = json.loads(materials)
    return DesignBrief(
        concept=str(row.get("concept") or ""),
        product_type=str(row.get("product_type") or "dtf_apparel"),
        specific_products=[str(item) for item in products if item],
        audience=str(row.get("audience") or ""),
        visual_style=str(row.get("visual_style") or ""),
        confidence=0,
        reasoning=str(row.get("reasoning") or ""),
        source_seed_ids=[],
        layout_type=str(row.get("layout_type") or "full_bleed"),
        silhouette=row.get("silhouette") if isinstance(row.get("silhouette"), str) else None,
        headline_text=row.get("headline_text"),
        tagline_text=row.get("tagline_text"),
        kicker_text=row.get("kicker_text"),
        subtitle_text=row.get("subtitle_text"),
        footer_text=row.get("footer_text"),
        recommended_materials=materials if isinstance(materials, list) else None,
        listing_description=row.get("listing_description"),
    )


def rewrite_listing_description(
    llm_completions: Any,
    model: str,
    brief: DesignBrief,
    *,
    guidance: str,
    current: str | None,
) -> tuple[str, list[str]]:
    """A revised description. A failed call keeps the description already stored."""
    current_text = (current or "").strip()
    kept = (
        current_text
        if len(current_text) >= MIN_DESCRIPTION_CHARS
        else fallback_listing_description(brief)
    )
    messages = build_listing_rewrite_prompt(brief, guidance=guidance, current=current_text or None)
    copies, issues = _request_listing_copy(
        llm_completions,
        model,
        build_listing_copy_entries([brief]),
        messages=messages,
    )
    copy = copies.get(1)
    if issues or copy is None:
        return kept, issues or ["listing copy was incomplete"]
    return _buyer_description(copy.description, kept, brief), []


def _print_bytes(storage: Any, row: dict[str, Any]) -> bytes | None:
    """The finished print bytes, preferring the transparent DTF file."""
    if storage is None:
        return None
    for key_name in ("image_key_transparent", "image_key_raw"):
        key = row.get(key_name)
        if not isinstance(key, str) or not key.strip():
            continue
        try:
            image = storage.download(key.strip())
        except Exception as error:  # noqa: BLE001 - missing print falls back to text
            logger.warning("Could not download listing print %s: %s", key, error)
            continue
        if image:
            return image
    return None


def regenerate_stored_listing(
    db: Any,
    brief_id: int,
    guidance: str = "",
    *,
    listing_writer: Any | None = None,
    storage: Any | None = None,
    llm_completions: Any | None = None,
    model: str = "",
) -> dict[str, Any]:
    """Rewrite one stored listing from the print (vision) or brief fields (text)."""
    row = db.get_listing_brief(brief_id)
    if row is None:
        return {"status": "not_found", "brief_id": brief_id}

    guidance_text = guidance.strip() if isinstance(guidance, str) else ""
    if guidance_text and excluded_theme(guidance_text):
        return {
            "status": "rejected",
            "reason": "guidance is outside the theme library",
            "brief_id": brief_id,
        }

    current = row.get("listing_description")
    current_text = current.strip() if isinstance(current, str) else ""
    description: str | None = None
    issues: list[str] = []

    image_bytes = _print_bytes(storage, row)
    if image_bytes is not None and listing_writer is not None:
        description = listing_writer.describe(
            image_bytes,
            row,
            guidance=guidance_text or None,
        )
        if description is None:
            issues = ["vision listing rewrite was unusable"]

    if description is None and llm_completions is not None and model:
        brief = brief_from_listing_row(row)
        description, issues = rewrite_listing_description(
            llm_completions,
            model,
            brief,
            guidance=guidance_text,
            current=current_text or None,
        )

    if description is None:
        return {
            "status": "unchanged" if current_text else "error",
            "brief_id": brief_id,
            "listing_description": current_text or None,
            "issues": issues or ["listing rewrite unavailable"],
        }

    if description == current_text:
        return {
            "status": "unchanged",
            "brief_id": brief_id,
            "listing_description": description,
            "issues": issues,
        }

    db.update_brief_listing_description(brief_id, description)
    return {
        "status": "success",
        "brief_id": brief_id,
        "listing_description": description,
        "issues": issues,
    }

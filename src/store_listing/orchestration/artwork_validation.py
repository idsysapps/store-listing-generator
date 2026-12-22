"""Check that a generated image is flat print artwork and not a product.

The text gate reads the words back out of an image. Nothing looked at the
picture itself, so a brief whose scene named a bag produced an image of a
bag, and that bag was uploaded as the print file (issue #195).

The verdict is deliberately coarse - the image is either a flat graphic or it
is a product. An answer that cannot be read is ``unknown`` and the image is
kept: a vision model that is down must not throw away good designs.

The artwork must not carry words either. The image model cannot spell, so a
lettering that it drew is a lettering that is wrong: the bubble on the image
of brief #100 read "To get to the onthe sid" (issue #208). The text of the
design is drawn on afterwards with a font, so the artwork has to be free of it.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from store_listing.orchestration.text_validation import encode_image_for_vision

logger = logging.getLogger(__name__)

__all__ = [
    "ARTWORK",
    "ARTWORK_CLASSIFICATION_PROMPT",
    "ARTWORK_TEXT_PROMPT",
    "CHARACTER_IDENTITY_PROMPT",
    "HAS_TEXT",
    "MATCH",
    "MISMATCH",
    "NO_LETTERING",
    "PRODUCT",
    "UNKNOWN",
    "ArtworkTextResult",
    "ArtworkTextValidator",
    "ArtworkValidationResult",
    "ArtworkValidator",
    "CharacterIdentityResult",
    "CharacterIdentityValidator",
    "NoTextResult",
    "parse_identity_verdict",
    "parse_text_verdict",
    "parse_verdict",
]

ARTWORK = "artwork"
PRODUCT = "product"
UNKNOWN = "unknown"
HAS_TEXT = "text"
NO_LETTERING = "nolettering"

ARTWORK_CLASSIFICATION_PROMPT = (
    "Look at this image. Is it a flat print graphic - a design that could be printed "
    "on a product - or is it a product itself or a photo/mockup of a product (a bag, "
    "a tote bag, a pouch, a shirt, a hoodie, a mug, a tumbler, a phone case, a pillow, "
    "a blanket, a physical sticker sheet with backing paper or peel edges, or a photo "
    "of a printed item)? A flat print illustration that depicts an object, such as a "
    "coffee cup, or a flat row, grid, or stack of isolated icons on a solid background "
    "is still ARTWORK. "
    "A drawing of a shirt, hoodie, sweatshirt, or other blank garment is PRODUCT, "
    "even when it is a flat illustration and not a photograph, even when the "
    "shirt or garment silhouette appears in the middle of or surrounded by an "
    "illustration, and even when an icon wreath or cluster of objects is arranged "
    "in the outline or shape of a shirt or garment. The garment is what "
    "the design is printed on, not the design. It is also PRODUCT when the image "
    "is a product photo or mockup with the object as the product, or a photo of a "
    "printed item. Answer with exactly one word: ARTWORK or PRODUCT."
)

ARTWORK_TEXT_PROMPT = (
    "Look at this image. Does it contain readable marks: words, digits, labels, "
    "or handwriting? Answer TEXT if it does, otherwise NOTEXT."
)

MATCH = "match"
MISMATCH = "mismatch"

CHARACTER_IDENTITY_PROMPT = (
    "Look at this image. Does it show the named character(s) below as that "
    "character, not a generic substitute and not a different franchise "
    "character? Answer MATCH if it does, MISMATCH if it does not."
)


@dataclass
class ArtworkValidationResult:
    """Verdict for a single generated image."""

    is_product: bool
    verdict: str
    error: str | None = None


@dataclass
class ArtworkTextResult:
    """Whether the artwork carries lettering of its own."""

    has_text: bool
    verdict: str
    error: str | None = None


@dataclass
class NoTextResult:
    """Whether a no-text design really carries no words.

    ``matched`` is true only for an explicit ``NOTEXT`` verdict. The ordinary
    lettering gate keeps an unreadable answer because the compositor will add
    the copy anyway; a no-text design has no compositor, so an unreadable
    answer is not proof that the artwork is safe to print.
    """

    matched: bool
    verdict: str
    error: str | None = None


@dataclass
class CharacterIdentityResult:
    """Whether the picture shows the named character(s)."""

    matched: bool
    verdict: str
    error: str | None = None


def parse_identity_verdict(answer: str | None) -> str:
    """Normalize a MATCH/MISMATCH answer from the vision model."""
    text = (answer or "").strip().upper()
    if re.search(r"\bMISMATCH\b", text):
        return MISMATCH
    if re.search(r"\bMATCH\b", text):
        return MATCH
    return UNKNOWN


def parse_verdict(answer: str) -> str:
    """Read the verdict out of the model's answer.

    The model is asked for a single word, so the first word is the answer.
    A longer answer is scanned for the keyword, and anything that cannot be
    read is ``unknown``.
    """
    cleaned = answer.strip().upper()
    if not cleaned:
        return UNKNOWN

    words = re.findall(r"[A-Z]+", cleaned)
    if words:
        if words[0] == "ARTWORK":
            return ARTWORK
        if words[0] == "PRODUCT":
            return PRODUCT

    if "ARTWORK" in cleaned:
        return ARTWORK
    if "PRODUCT" in cleaned:
        return PRODUCT
    return UNKNOWN


def quoted_mark(answer: str) -> bool:
    """Whether the answer quotes a digit or a label after the verdict.

    A model that says NOTEXT and then reads a 5 or an OK has found a readable
    mark. The mark is lettering whichever way it is spelled.
    """
    tokens = re.findall(r"[A-Z0-9]+", answer.strip().upper())
    return any(token not in {"TEXT", "NOTEXT", "NO"} for token in tokens)


def parse_text_verdict(answer: str) -> str:
    """Read the lettering verdict out of the model's answer."""
    cleaned = answer.strip().upper()
    if not cleaned:
        return UNKNOWN

    words = re.findall(r"[A-Z]+", cleaned)
    if words:
        if words[0] == "TEXT":
            return HAS_TEXT
        if words[0] in ("NOTEXT", "NO"):
            return NO_LETTERING

    if "NOTEXT" in cleaned or "NO TEXT" in cleaned:
        return NO_LETTERING
    if "TEXT" in cleaned:
        return HAS_TEXT
    return UNKNOWN


class ArtworkValidator:
    """Reads a generated image back out of the vision model to judge the artwork."""

    def __init__(self, *, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def validate(self, image_bytes: bytes) -> ArtworkValidationResult:
        """Classify the image as artwork or as a product.

        A failure is reported as ``unknown`` and never as a product: the
        artwork is only rejected when the model says so.
        """
        try:
            data_url = encode_image_for_vision(image_bytes)
            answer = self._classify(data_url)
        except Exception as e:  # noqa: BLE001
            logger.warning("Artwork validation failed: %s", e)
            return ArtworkValidationResult(is_product=False, verdict=UNKNOWN, error=str(e))

        verdict = parse_verdict(answer)
        if verdict == UNKNOWN:
            logger.warning("The artwork verdict could not be read: %r", answer)
        return ArtworkValidationResult(is_product=verdict == PRODUCT, verdict=verdict)

    def _classify(self, data_url: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ARTWORK_CLASSIFICATION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
        return response.choices[0].message.content or ""


class ArtworkTextValidator:
    """Reads a generated image back out to see whether the artwork has words in it.

    The design text is drawn on the artwork afterwards, with a font, so the
    artwork itself has to be free of lettering: the image model cannot spell
    and a letter it draws is a letter that is wrong (issue #208).

    An answer that cannot be read is ``unknown`` and the image is kept: a
    vision model that is down must not throw away good designs.
    """

    def __init__(self, *, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def validate(self, image_bytes: bytes, *, scene: str | None = None) -> ArtworkTextResult:
        """Report whether the artwork carries lettering of its own.

        Words, digits, and labels the image model drew are lettering. The
        words of the design, and any declared plate, are drawn afterwards.
        """
        try:
            data_url = encode_image_for_vision(image_bytes)
            answer = self._classify(data_url, scene=scene)
        except Exception as e:  # noqa: BLE001
            logger.warning("Artwork lettering validation failed: %s", e)
            return ArtworkTextResult(has_text=False, verdict=UNKNOWN, error=str(e))

        verdict = parse_text_verdict(answer)
        if verdict == NO_LETTERING and quoted_mark(answer):
            verdict = HAS_TEXT
        if verdict == UNKNOWN:
            logger.warning("The artwork lettering verdict could not be read: %r", answer)
        return ArtworkTextResult(has_text=verdict == HAS_TEXT, verdict=verdict)

    def validate_no_text(self, image_bytes: bytes, *, scene: str | None = None) -> NoTextResult:
        """The inverted gate: accept only an explicit "no lettering" verdict.

        Unknown and failed readings fail closed. A no-text design has no
        compositor pass to correct a letter that the image model drew, so the
        absence of words has to be verified rather than assumed.
        """
        result = self.validate(image_bytes, scene=scene)
        return NoTextResult(
            matched=result.verdict == NO_LETTERING,
            verdict=result.verdict,
            error=result.error,
        )

    def _classify(self, data_url: str, *, scene: str | None = None) -> str:
        prompt = ARTWORK_TEXT_PROMPT
        described = (scene or "").strip()
        if described:
            prompt = f"{prompt} The picture was asked to show: {described}."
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
        return response.choices[0].message.content or ""


class CharacterIdentityValidator:
    """Checks that a personal render shows the named character (issue #394).

    An unreadable answer is ``unknown`` and the image is kept: a vision model
    that is down must not throw away good designs.
    """

    def __init__(self, *, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def validate(self, image_bytes: bytes, *, characters: Sequence[str]) -> CharacterIdentityResult:
        names = [name.strip() for name in characters if name and name.strip()]
        if not names:
            return CharacterIdentityResult(matched=True, verdict=MATCH)
        try:
            data_url = encode_image_for_vision(image_bytes)
            answer = self._classify(data_url, names)
        except Exception as e:  # noqa: BLE001
            logger.warning("Character identity validation failed: %s", e)
            return CharacterIdentityResult(matched=True, verdict=UNKNOWN, error=str(e))
        verdict = parse_identity_verdict(answer)
        if verdict == UNKNOWN:
            logger.warning("The character identity verdict could not be read: %r", answer)
            return CharacterIdentityResult(matched=True, verdict=UNKNOWN)
        return CharacterIdentityResult(matched=verdict == MATCH, verdict=verdict)

    def _classify(self, data_url: str, names: list[str]) -> str:
        listed = ", ".join(names)
        prompt = f"{CHARACTER_IDENTITY_PROMPT} Named character(s): {listed}."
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
        return response.choices[0].message.content or ""

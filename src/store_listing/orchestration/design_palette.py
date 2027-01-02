"""The colours of one sellable DTF design.

Every silhouette used to take the fixed palette of its look, and eight of the
nine looks in rotation were charcoal, cream and dark red. Three quarters of
the catalogue came out in the same muted inks, and a charcoal line vanished
on a black shirt (issue #422).

A design now gets one of several bright palettes. The concept picks it, so a
batch varies and a render of the same brief keeps its colours. Each palette
has an ink set for dark garments, one for white garments, a deeper one for
tinted garments and one for a brief that names no garment. Pink and magenta
stay out: the artwork is keyed out of a magenta backdrop.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Final

from store_listing.orchestration.brief_mix import is_devotion_text
from store_listing.orchestration.design_quality import (
    GARMENT_HEX,
    MIN_TEXT_CONTRAST,
    contrast_ratio,
)

__all__ = [
    "BRIGHT_NEGATIVE",
    "COLOUR_PHRASE",
    "REVERENT_PHRASE",
    "DesignPalette",
    "bright_look",
    "colour_phrase",
    "palette_for",
    "readable_ink",
    "uses_bright_palette",
    "without_spot_colours",
]


@dataclass(frozen=True)
class DesignPalette:
    """Three coloured inks and one neutral, chosen for one garment."""

    # The main line first, then the supporting lines.
    inks: tuple[str, str, str]
    # The same colours as words the image model follows.
    names: tuple[str, str, str]
    # For small text that has to stay easy to read.
    neutral: str
    # The garment colour the inks were chosen against.
    garment: str


# The name for the image model, then the ink on a dark, a white and a tinted
# garment, and the ink that reads on both white and black.
_Ink = tuple[str, str, str, str, str]
_GOLD: Final[_Ink] = ("golden yellow", "#FFC21A", "#C27400", "#8A4B00", "#C77800")
_ORANGE: Final[_Ink] = ("tangerine orange", "#FF8A1F", "#E65100", "#A63D00", "#E65100")
_VERMILION: Final[_Ink] = ("vermilion orange", "#FF7A3D", "#D84315", "#B02A00", "#D84315")
_TURQUOISE: Final[_Ink] = ("turquoise", "#22D3C5", "#00897B", "#00695C", "#00897B")
_SKY: Final[_Ink] = ("sky blue", "#3DB8FF", "#0083C9", "#005F8A", "#0083C9")
_ROYAL: Final[_Ink] = ("royal blue", "#6FA8FF", "#2563EB", "#1A4FD0", "#2563EB")
_EMERALD: Final[_Ink] = ("emerald green", "#3DDC84", "#00994D", "#006644", "#00994D")
_LIME: Final[_Ink] = ("lime green", "#A6E22E", "#3F8F00", "#2F6B00", "#4C8F00")

_PALETTES: Final[tuple[tuple[_Ink, _Ink, _Ink], ...]] = (
    (_GOLD, _TURQUOISE, _VERMILION),
    (_ORANGE, _SKY, _GOLD),
    (_TURQUOISE, _GOLD, _ORANGE),
    (_SKY, _VERMILION, _GOLD),
    (_LIME, _ORANGE, _SKY),
    (_VERMILION, _GOLD, _TURQUOISE),
    (_EMERALD, _GOLD, _ORANGE),
    (_GOLD, _ROYAL, _EMERALD),
    (_ROYAL, _LIME, _GOLD),
    (_ORANGE, _EMERALD, _SKY),
)

_DARK, _WHITE, _TINTED, _EITHER = 1, 2, 3, 4
_NEUTRAL: Final[dict[int, str]] = {
    _DARK: "#FFF6E5",
    _WHITE: "#1B2433",
    _TINTED: "#1B2433",
    _EITHER: "#767676",
}
# Garment names outside the catalogue that are still dark.
_DARK_WORDS: Final[tuple[str, ...]] = ("black", "dark", "charcoal", "navy", "graphite", "midnight")

_HEX_RE: Final[re.Pattern[str]] = re.compile(r"#?[0-9a-fA-F]{6}")
# Below this spread between channels a colour reads as black, white or grey.
_MIN_CHROMA: Final[int] = 90

_SPOT_COLOURS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:one|two|three|four|\d)(?:\s*(?:or|-|to)\s*(?:two|three|four|\d))?\s+)?"
    r"(?:flat\s+)?spot[- ]colou?rs?\b",
    re.IGNORECASE,
)

# The looks that are drawn in the bright palette, with the linework each keeps.
# kawaii_flat and seventies_retro already have colour of their own, and the
# photographic and 3D looks belong to personal designs.
_BRIGHT_LOOKS: Final[dict[str, str]] = {
    "vintage_screenprint": "retro screenprint illustration, bold simple shapes, crisp edges",
    "distressed_band_tee": "bold concert poster illustration, dynamic shapes, high contrast",
    "halftone_comic": "comic book illustration, bold ink outlines, high contrast",
    "riso_two_color": "risograph-inspired illustration, bold simple shapes, playful offset edges",
    "hand_inked_woodcut": "hand-inked illustration, bold carved linework, rich colour fills",
    "art_nouveau": "art nouveau illustration, flowing organic linework, rich jewel tones",
}
_SILHOUETTE_LOOK: Final[str] = "bold graphic illustration, clean outlines, crisp simple shapes"

# Replaces the negative of a muted look, which forbade full colour and clean art.
BRIGHT_NEGATIVE: Final[str] = (
    "photorealistic, 3d render, dull colours, desaturated, monochrome, greyscale, worn ink"
)


def _garment_of(brief: Any) -> str | None:
    garment = getattr(brief, "garment_color", None)
    if not isinstance(garment, str):
        return None
    name = " ".join(garment.lower().split())
    if name in GARMENT_HEX:
        return GARMENT_HEX[name]
    if any(word in name for word in _DARK_WORDS):
        return GARMENT_HEX["charcoal"]
    return None


def _ink_set(garment: str | None, chosen: tuple[_Ink, _Ink, _Ink]) -> int:
    if garment is None:
        return _EITHER
    if contrast_ratio(garment, "#FFFFFF") > contrast_ratio(garment, "#000000"):
        return _DARK
    if all(contrast_ratio(ink[_WHITE], garment) >= MIN_TEXT_CONTRAST for ink in chosen):
        return _WHITE
    return _TINTED


def palette_for(brief: Any) -> DesignPalette:
    """The bright palette of this brief on its garment."""
    key = " ".join(str(getattr(brief, "concept", "") or "").lower().split())
    chosen = _PALETTES[hashlib.sha256(key.encode()).digest()[0] % len(_PALETTES)]
    garment = _garment_of(brief)
    inks = _ink_set(garment, chosen)
    first, second, third = chosen
    return DesignPalette(
        inks=(first[inks], second[inks], third[inks]),
        names=(first[0], second[0], third[0]),
        neutral=_NEUTRAL[inks],
        garment=garment or "#FFFFFF",
    )


def uses_bright_palette(brief: Any) -> bool:
    """Whether this brief is a sellable DTF design, which is drawn bright."""
    return getattr(brief, "product_type", None) == "dtf_apparel" and not getattr(
        brief, "personal_use", False
    )


def bright_look(preset_id: str | None, *, silhouette: bool = False) -> str | None:
    """The linework that goes with the bright palette, or None to keep the look."""
    if silhouette:
        return _SILHOUETTE_LOOK
    return _BRIGHT_LOOKS.get((preset_id or "").strip().lower())


# What the image model is told about the colour of a picture. The palette's
# colours are left to the lettering: naming them here repainted a trout neon
# green, however softly it was asked.
COLOUR_PHRASE: Final[str] = (
    "vivid full colour illustration, bright cheerful colours, "
    "each subject in a rich version of its own natural colours"
)


REVERENT_PHRASE: Final[str] = (
    "reverent full colour illustration, rich dignified colours, "
    "each subject in a rich version of its own natural colours"
)

# Muted finishes that earlier briefs wrote into their scenes.
_MUTED_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:muted|desaturated|washed[- ]out|faded|dusty|earthy|earth)(?:[- ]toned?)?"
    r"(?:\s+(?:earth|earthy|vintage|retro))?\s+(?:colou?rs?|tones?|palette|hues?)\b",
    re.IGNORECASE,
)
_WORN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:distressed|grungy|grunge|faded|muted|desaturated)\s+", re.IGNORECASE
)


def colour_phrase(brief: Any) -> str:
    """How the picture is coloured: cheerful, or reverent for a devotion."""
    words = " ".join(
        str(getattr(brief, name, None) or "")
        for name in ("concept", "scene_description", "headline_text", "tagline_text")
    )
    return REVERENT_PHRASE if is_devotion_text(words) else COLOUR_PHRASE


def without_spot_colours(scene: str) -> str:
    """A stored scene without the colour limits and worn finishes it was written with."""
    scene = _SPOT_COLOURS_RE.sub("full colour", scene)
    scene = _MUTED_RE.sub("rich colours", scene)
    return _WORN_RE.sub("", scene)


def readable_ink(colour: str | None, palette: DesignPalette) -> str | None:
    """The brief's own ink when it is a colour that reads on the garment."""
    value = (colour or "").strip()
    if not _HEX_RE.fullmatch(value):
        return None
    digits = value.lstrip("#")
    red, green, blue = (int(digits[index : index + 2], 16) for index in (0, 2, 4))
    if max(red, green, blue) - min(red, green, blue) < _MIN_CHROMA:
        return None
    # The print gate counts this range as leftover key colour.
    if red > 180 and green < 90 and 60 < blue < 200:
        return None
    ink = f"#{digits}"
    return ink if contrast_ratio(ink, palette.garment) >= MIN_TEXT_CONTRAST else None

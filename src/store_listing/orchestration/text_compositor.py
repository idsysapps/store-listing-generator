"""Composite the brief's headline and tagline onto the generated artwork.

The diffusion model draws the artwork and nothing else. It cannot spell, so the
text it produced was misspelled, duplicated or dropped, and the briefs that
lost the race were thrown away by the OCR gate (issue #187). The headline and
the tagline are drawn here instead: the artwork comes from the model, the text
comes from a font.

The text is drawn with a halo so it stays readable over busy artwork - and so
the OCR gate can read it back.

A typography-only design has no artwork at all: the canvas is blank and only
the text is drawn on it (issue #196).

The type itself is decided in ``typography``: the family comes from the art
direction and the treatment from the voice of the brief. The text used to be
drawn in one font with an outline around it, which is the "meme font" look
(issue #226).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from store_listing.orchestration.design_quality import (
    MIN_TEXT_CONTRAST,
    contrast_ratio,
    garment_hex,
)
from store_listing.orchestration.design_templates import (
    DesignTemplate,
    resolve_template,
    template_for,
)
from store_listing.orchestration.text_embed import (
    TextEmbedProfile,
    embed_layer,
    profile_for,
)
from store_listing.orchestration.text_integration import TextPlan
from store_listing.orchestration.typography import (
    DEFAULT_FONT,
    TextTreatment,
    accent_for,
    family_for_voice,
    font_path,
    tagline_family_for_voice,
    treatment_for_voice,
)

logger = logging.getLogger(__name__)

FONT_PATH = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "DejaVuSans-Bold.ttf"

# Share of the canvas height the headline and the tagline are drawn in.
HEADLINE_ZONE = 0.15
TAGLINE_ZONE = 0.12
# Horizontal margin, as a share of the canvas width.
MARGIN_X = 0.05
# Smallest font size that is still worth drawing.
MIN_FONT_SIZE = 10
# Distance between two lines of a wrapped headline, as a multiple of the size.
LINE_SPACING = 1.15
# Width of the halo around the text, as a multiple of the font size.
HALO_RATIO = 0.06
# Share of the zone that stays empty around the text.
ZONE_PADDING = 0.2
# How far the shadow of the text sits from the text, as a share of the size.
SHADOW_RATIO = 0.045
# The empty space around a word that is drawn in the accent colour.
BLOCK_PADDING = 0.18
# The margin the text keeps inside a band, as a share of the band.
BAND_INSET = 0.08

# The alpha value above which a pixel counts as printed ink when the compositor
# looks for a clear band (issue #292).
INK_ALPHA_THRESHOLD = 8
# A box is clear when less than this share of it is ink.
CLEAR_INK_SHARE = 0.01
# The gap between a text box and the artwork, as a share of the canvas height.
TEXT_ART_GAP = 0.01
# The margin a moved text box keeps from the canvas edge, as a share of the
# canvas height.
CANVAS_MARGIN = 0.02
# A clear template zone is kept unless moving buys a lot: the penalty is
# larger than any possible ink-share saving.
KEEP_TEMPLATE_PENALTY = 1.0

# A typography-only design has no artwork to make room for, so the text sits
# in the middle of the canvas instead of at its edges.
TEXT_ONLY_HEADLINE_TOP = 0.25
TEXT_ONLY_HEADLINE_HEIGHT = 0.30
TEXT_ONLY_TAGLINE_TOP = 0.55
TEXT_ONLY_TAGLINE_HEIGHT = 0.20

# The size of a render, and the colours a blank canvas comes in.
CANVAS_SIZE = (1024, 1024)
# The DTF renders are keyed out of this colour, so the blank DTF canvas uses
# it too.
DTF_KEY_COLOUR = (255, 0, 255)
# The print-through products print the background as-is, so their canvas is
# the white of the paper.
PAPER_COLOUR = (255, 255, 255)

# Where a silhouette line sits, as shares of the canvas: (x, y, width, height).
ROLE_BOXES: dict[str, tuple[float, float, float, float]] = {
    "top": (0.08, 0.08, 0.84, 0.18),
    "middle": (0.08, 0.36, 0.84, 0.22),
    "bottom": (0.05, 0.62, 0.90, 0.28),
    "centre_band": (0.10, 0.40, 0.80, 0.14),
    "arc_top": (0.06, 0.04, 0.88, 0.30),
    "arch_belly": (0.24, 0.24, 0.52, 0.11),
    "flank_left": (0.06, 0.42, 0.26, 0.16),
    "flank_right": (0.68, 0.42, 0.26, 0.16),
    "script_below": (0.12, 0.72, 0.76, 0.16),
    "script_centre": (0.18, 0.36, 0.64, 0.28),
    "crest_banner": (0.12, 0.62, 0.76, 0.12),
    "crest_tiny": (0.22, 0.78, 0.56, 0.10),
    "script_above": (0.08, 0.04, 0.84, 0.20),
    "stack_kicker": (0.08, 0.26, 0.84, 0.16),
    "stack_script": (0.14, 0.44, 0.72, 0.14),
    "stack_closer": (0.04, 0.58, 0.92, 0.22),
    "status_title": (0.06, 0.22, 0.88, 0.14),
    "status_word": (0.22, 0.38, 0.56, 0.10),
    "status_bar": (0.10, 0.50, 0.80, 0.14),
    "status_wait": (0.16, 0.68, 0.68, 0.10),
    "dict_word": (0.12, 0.24, 0.76, 0.16),
    "dict_speak": (0.16, 0.44, 0.68, 0.07),
    "dict_definition": (0.16, 0.56, 0.68, 0.24),
}


@dataclass(frozen=True)
class DrawnRole:
    """One line of a commercial silhouette, ready to draw."""

    text: str
    family: str
    color: str
    uppercase: bool
    region: str
    arc: str | None = None
    rule: str | None = None
    tracking: float = 0.04
    outline: bool = False
    graphic: str | None = None
    graphic_color: str | None = None
    max_font_size: int | None = None


@dataclass
class LayoutSpec:
    """What has to be drawn, and where.

    The template decides what is drawn: ``hero_top`` has the art above the copy,
    ``hero_bottom`` has the copy above the art, ``wide_scene`` is a landscape
    canvas, and so on. A ``text_only`` brief is typography and nothing else, so
    it is drawn in the middle of the canvas. The specification is normalised so
    that it is the single source of truth for the pipeline - the text that is
    drawn and the text that is validated have to be the same text.
    """

    layout_type: str  # a template id, or a legacy layout id that maps to one
    headline_text: str | None = None
    tagline_text: str | None = None
    font_color: str = "#000000"
    # The family the headline is drawn in, and the one the tagline is drawn in.
    # Without one the voice of the brief decides.
    font_family: str | None = None
    tagline_font_family: str | None = None
    # The voice of the brief, which decides the treatment of the text.
    voice: str = "deadpan"
    # The garment the design is printed on. The accent word is only drawn when
    # it keeps enough contrast against this colour (issue #307, brief 213).
    garment_color: str | None = None
    # A treatment that replaces the one of the voice.
    treatment_override: TextTreatment | None = None
    # How the words live in the design. Without a plan the design keeps the
    # flat compositor treatment it had before (issue #246).
    text_plan: TextPlan | None = None
    # Feature-flagged DTF safe embedding for a planned carrier. The text is
    # still drawn from the font; this only textures the ink.
    text_embed_profile: str | None = None
    # Silhouette lines. When these are set they replace the headline and the
    # tagline: each line has its own family, colour, case and box.
    roles: tuple[DrawnRole, ...] | None = None
    # The other inks of the design's palette. Without them the tagline shares
    # the headline colour and the accent comes from the old house pair.
    tagline_color: str | None = None
    accent_color: str | None = None

    def __post_init__(self) -> None:
        self.layout_type = resolve_template(self.layout_type, self.headline_text, self.tagline_text)
        if self.layout_type == "full_bleed":
            self.headline_text = None
            self.tagline_text = None
        if not self.font_family:
            self.font_family = family_for_voice(self.voice)
        if not self.tagline_font_family:
            self.tagline_font_family = tagline_family_for_voice(self.voice)

    @property
    def needs_text(self) -> bool:
        return bool(self.headline_text or self.tagline_text or self.roles)

    @property
    def family(self) -> str:
        """The family the headline is drawn in."""
        return self.font_family or family_for_voice(self.voice)

    @property
    def tagline_family(self) -> str:
        """The family the tagline is drawn in."""
        return self.tagline_font_family or tagline_family_for_voice(self.voice)

    @property
    def treatment(self) -> TextTreatment:
        """How the text is drawn: the case, the tracking, the colours."""
        treatment = (
            self.treatment_override
            if self.treatment_override is not None
            else treatment_for_voice(self.voice)
        )
        if self.accent_color and treatment.accent_color is None:
            treatment = replace(treatment, accent_color=self.accent_color)
        if treatment.accent_word is None or not self.garment_color:
            return treatment
        accent = treatment.accent_color or accent_for(self.font_color)
        if contrast_ratio(accent, garment_hex(self.garment_color)) < MIN_TEXT_CONTRAST:
            # The accent word is a second ink. If it disappears into the
            # garment, draw the whole line in the main ink instead.
            return replace(treatment, accent_word=None)
        return treatment

    @property
    def tagline_ink(self) -> str:
        """The colour the tagline is drawn in."""
        return self.tagline_color or self.font_color

    @property
    def tagline_treatment(self) -> TextTreatment:
        """The tagline's treatment. A coloured tagline is the accent itself."""
        if self.tagline_color:
            return replace(self.treatment, accent_word=None)
        return self.treatment


@dataclass(frozen=True)
class ClearPlacements:
    """Pixel boxes for the text, chosen so they do not cross the artwork."""

    headline: tuple[int, int, int, int] | None = None
    tagline: tuple[int, int, int, int] | None = None


def blank_canvas(
    product_type: str,
    *,
    transparent: bool = False,
    size: tuple[int, int] = CANVAS_SIZE,
) -> bytes:
    """A blank canvas to draw a typography-only design on.

    The DTF design is keyed out of a magenta background, so its canvas is
    magenta; the print-through products print the background as the paper, so
    theirs is white. The transparent canvas is what the DTF print file is
    made of.
    """
    if transparent:
        colour = (0, 0, 0, 0)
    elif product_type == "dtf_apparel":
        colour = (*DTF_KEY_COLOUR, 255)
    else:
        colour = (*PAPER_COLOUR, 255)

    image = Image.new("RGBA", size, colour)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _font(size: int, family: str = DEFAULT_FONT) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(family)), size)


def _glyph_pixels(mask: Any) -> bytes:
    """The pixels of a glyph mask.

    The mask is an image core, which carries its pixels as a buffer. The
    stubs of Pillow do not say so, so the buffer is read through ``Any``.
    """
    return bytes(cast(Any, mask))


def _missing_glyph(font: ImageFont.FreeTypeFont) -> tuple[tuple[int, int], bytes]:
    """The bitmap the font draws for a character it has no glyph for.

    The private use area is a safe probe: no font has a glyph there. The
    bitmap is compared and not the bounding box, because the box of the
    missing glyph is the box of a real letter in some families - Anton drew
    every capital letter as the missing glyph that way, and every headline
    came out empty.
    """
    mask = font.getmask("\ue000", mode="L")
    return (mask.size, _glyph_pixels(mask))


def _drop_unsupported(text: str, family: str = DEFAULT_FONT) -> str:
    """Remove the characters the font cannot draw.

    A missing glyph is drawn as an empty box, which is worse than leaving the
    character out. The vendored fonts have no emoji and no CJK.
    """
    font = _font(32, family)
    missing = _missing_glyph(font)
    kept: list[str] = []
    for character in text:
        if character.isspace():
            kept.append(character)
            continue
        mask = font.getmask(character, mode="L")
        if (mask.size, _glyph_pixels(mask)) == missing:
            logger.warning("Dropping %r from the text: the font has no glyph for it", character)
        else:
            kept.append(character)
    return "".join(kept)


def _measure_run(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, tracking: float
) -> float:
    """The width of a word, with the tracking between the letters."""
    if not text:
        return 0.0
    if tracking <= 0:
        return draw.textlength(text, font=font)
    width = sum(draw.textlength(character, font=font) for character in text)
    return width + tracking * (len(text) - 1)


def _measure_line(
    draw: ImageDraw.ImageDraw,
    line: str,
    font: ImageFont.FreeTypeFont,
    tracking: float,
) -> float:
    """The width of a line, as it is drawn."""
    words = line.split(" ")
    if not words:
        return 0.0
    space = draw.textlength(" ", font=font) + tracking
    width = _measure_run(draw, words[0], font, tracking)
    for word in words[1:]:
        width += space + _measure_run(draw, word, font, tracking)
    return width


def _break_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    tracking: float,
) -> list[str]:
    """Split a word that is wider than the line into pieces that fit."""
    pieces: list[str] = []
    current = ""
    for character in text:
        candidate = current + character
        if current and _measure_run(draw, candidate, font, tracking) > max_width:
            pieces.append(current)
            current = character
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    tracking: float,
) -> list[str]:
    """Break the text into lines that fit the width."""
    words = text.split()
    if not words:
        return [""]

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if _measure_line(draw, candidate, font, tracking) <= max_width:
            current = candidate
            continue
        lines.append(current)
        current = word
    lines.append(current)

    wrapped: list[str] = []
    for line in lines:
        if _measure_line(draw, line, font, tracking) <= max_width:
            wrapped.append(line)
        else:
            wrapped.extend(_break_to_width(draw, line, font, max_width, tracking))
    return wrapped


def _line_height(font: ImageFont.FreeTypeFont) -> int:
    """The height of a line of text, from the metrics of the family.

    A script family has long ascenders and descenders, so the height of a
    line is taken from the font instead of from its size.
    """
    ascent, descent = font.getmetrics()
    return max(1, int((ascent + descent) * LINE_SPACING))


def _fit(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    max_height: int,
    family: str,
    treatment: TextTreatment,
    max_size: int | None = None,
) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    """Find the biggest font size at which the text fits the zone.

    A word is never split down the middle: a narrow column shrinks the type
    instead of breaking ``GOBBLE`` into ``GOBBL`` and ``E``, which reads as a
    typo to the buyer and to the text gate.
    """
    words = text.split()
    size = max(MIN_FONT_SIZE, max_height if max_size is None else min(max_height, max_size))
    while size >= MIN_FONT_SIZE:
        font = _font(size, family)
        tracking = treatment.tracking * size
        longest_word = max(
            (_measure_run(draw, word, font, tracking) for word in words),
            default=0.0,
        )
        lines = _wrap(draw, text, font, max_width, tracking)
        if longest_word <= max_width and len(lines) * _line_height(font) <= max_height:
            return font, lines
        size -= 2

    font = _font(MIN_FONT_SIZE, family)
    return font, _wrap(draw, text, font, max_width, treatment.tracking * MIN_FONT_SIZE)


def _halo_colour(color: str) -> str:
    """The halo colour that keeps the text readable on any artwork.

    Light text gets a dark halo and dark text a light one, so the text stays
    legible over busy artwork and the OCR gate can read it back.
    """
    hex_value = color.lstrip("#")
    if len(hex_value) < 6:
        return "#000000"
    try:
        red = int(hex_value[0:2], 16)
        green = int(hex_value[2:4], 16)
        blue = int(hex_value[4:6], 16)
    except ValueError:
        return "#000000"

    brightness = (0.299 * red + 0.587 * green + 0.114 * blue) / 255
    return "#000000" if brightness > 0.5 else "#FFFFFF"


def _contrast_colour(color: str) -> str:
    """The colour that stands out against the given colour."""
    return _halo_colour(color)


def _segments(line: str, start_word: int, accent_word: int | None) -> list[tuple[str, bool]]:
    """The words of a line, and which of them is the accent word."""
    segments: list[tuple[str, bool]] = []
    index = start_word
    for word in line.split(" "):
        segments.append((word, accent_word is not None and index == accent_word))
        index += 1
    return segments


def _draw_run(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
    tracking: float,
    halo: int = 0,
    halo_fill: str = "#000000",
) -> float:
    """Draw a word, letter by letter so the tracking can be applied."""
    for index, character in enumerate(text):
        draw.text(
            (x, y),
            character,
            font=font,
            fill=fill,
            stroke_width=halo,
            stroke_fill=halo_fill,
        )
        x += draw.textlength(character, font=font)
        if index < len(text) - 1:
            x += tracking
    return x


def _draw_line(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: int,
    line: str,
    font: ImageFont.FreeTypeFont,
    *,
    fill_for,
    tracking: float,
    start_word: int,
    accent_word: int | None,
    halo: int = 0,
    halo_fill: str = "#000000",
) -> None:
    """Draw one line of text, word by word."""
    space = draw.textlength(" ", font=font) + tracking
    for index, (word, is_accent) in enumerate(_segments(line, start_word, accent_word)):
        if index:
            x += space
        x = _draw_run(
            draw,
            x,
            y,
            word,
            font,
            fill_for(is_accent),
            tracking,
            halo,
            halo_fill,
        )


def _draw_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    color: str,
    box: tuple[int, int, int, int],
    family: str = DEFAULT_FONT,
    treatment: TextTreatment | None = None,
    bar: str | None = None,
    align: str = "center",
    force_outline: bool = False,
    zone_padding: float = ZONE_PADDING,
    max_font_size: int | None = None,
) -> None:
    """Draw the text centred (or left-aligned) in the given box.

    ``bar`` is the colour of a band that is drawn behind the text. The text on
    a band is drawn in the colour that stands out against it, so it stays
    readable whatever the band is.

    ``force_outline`` adds a contrasting outline even when the treatment does
    not ask for one. The transparent DTF render needs it: its text is shown on
    white, and a light brief colour would otherwise disappear. The band
    templates are left alone because the band already guarantees contrast.
    """
    treatment = treatment or TextTreatment()
    text = text.strip()
    if treatment.uppercase:
        text = text.upper()
    text = _drop_unsupported(text, family)
    if not text:
        return

    x, y, width, height = box
    # The text on a band keeps a margin inside it, so it does not touch the
    # edge of the band.
    fit_width = int(width * (1 - BAND_INSET)) if bar is not None else width
    fit_height = int(height * (1 - zone_padding))
    font, lines = _fit(
        draw,
        text,
        fit_width,
        fit_height,
        family,
        treatment,
        max_size=max_font_size,
    )

    if bar is not None:
        color = _contrast_colour(bar)
        treatment = TextTreatment(
            uppercase=treatment.uppercase,
            tracking=treatment.tracking,
            style=treatment.style,
        )

    line_height = _line_height(font)
    total_height = line_height * len(lines)
    top = y + max(0, (height - total_height) // 2)

    tracking = treatment.tracking * font.size
    accent = treatment.accent_color or accent_for(color)
    shadow_color = _halo_colour(color)
    offset = max(1, int(font.size * SHADOW_RATIO))
    halo = max(1, int(font.size * HALO_RATIO)) if treatment.style == "halo" else 0
    if force_outline and bar is None:
        halo = max(halo, max(2, int(font.size * HALO_RATIO)))

    if bar is not None:
        draw.rectangle([x, y, x + width, y + height], fill=bar)

    def fill_for(is_accent: bool) -> str:
        return accent if is_accent else color

    word_index = 0
    for index, line in enumerate(lines):
        line_width = _measure_line(draw, line, font, tracking)
        line_x = int(x) if align == "left" else int(x + (width - line_width) / 2)
        line_y = top + index * line_height

        if treatment.style == "block":
            padding = int(font.size * BLOCK_PADDING)
            draw.rectangle(
                [
                    line_x - padding,
                    line_y - padding // 2,
                    line_x + line_width + padding,
                    line_y + line_height - padding // 2,
                ],
                fill=accent,
            )
        elif treatment.style == "shadow":
            _draw_line(
                draw,
                line_x + offset,
                line_y + offset,
                line,
                font,
                fill_for=lambda _is_accent: shadow_color,
                tracking=tracking,
                start_word=word_index,
                accent_word=treatment.accent_word,
            )

        _draw_line(
            draw,
            line_x,
            line_y,
            line,
            font,
            fill_for=fill_for,
            tracking=tracking,
            start_word=word_index,
            accent_word=treatment.accent_word,
            halo=halo,
            halo_fill=shadow_color,
        )
        word_index += len(line.split())


def _draw_upward_arc(
    base: Image.Image,
    text: str,
    *,
    color: str,
    box: tuple[int, int, int, int],
    family: str,
    treatment: TextTreatment | None,
    force_outline: bool,
) -> None:
    """Draw a wide shallow arch. Each glyph is rotated along the curve."""
    treatment = treatment or TextTreatment()
    text = text.strip()
    if treatment.uppercase:
        text = text.upper()
    text = _drop_unsupported(text, family)
    if not text:
        return

    x, y, width, height = box
    if width < 1 or height < 1:
        return

    probe = ImageDraw.Draw(base)
    size = max(MIN_FONT_SIZE, int(height * 0.55))
    tracking_em = max(treatment.tracking, 0.04)
    while size > MIN_FONT_SIZE:
        font = _font(size, family)
        rise = min(int(size * 0.34), int(height * 0.28))
        fits_width = _measure_run(probe, text, font, tracking_em * size) <= width * 0.90
        fits_height = size + rise <= height * 0.92
        if fits_width and fits_height:
            break
        size -= 2
    font = _font(size, family)
    tracking = tracking_em * size
    rise = min(int(size * 0.34), int(height * 0.28))
    widths = [probe.textlength(character, font=font) for character in text]
    total = sum(widths) + tracking * max(0, len(text) - 1)
    if total <= 0:
        return

    halo = max(1, int(size * HALO_RATIO)) if treatment.style == "halo" else 0
    if force_outline:
        halo = max(halo, max(2, int(size * HALO_RATIO)))
    baseline = y + height - int(size * 0.55)
    if baseline - rise < y + int(size * 0.45):
        baseline = y + int(size * 0.45) + rise

    cursor = 0.0
    origin = x + (width - total) / 2
    pad = max(4, halo + 2)
    # One vertical reference for the whole run, so a hyphen keeps its height.
    _, line_top, _, line_bottom = font.getbbox(text)
    for character, character_width in zip(text, widths):
        centre = cursor + character_width / 2
        along = centre / total
        slope = -rise * math.pi * math.cos(math.pi * along) / total
        angle = -math.degrees(math.atan(slope))
        # Size the glyph layer from the real ink box + stroke so descenders
        # and outline are not clipped before rotation (issue #398).
        left, _, right, _ = font.getbbox(character)
        top, bottom = line_top, line_bottom
        advance = math.ceil(character_width)
        ink_w = max(advance, right - left)
        ink_h = max(size, bottom - top)
        glyph_w = ink_w + pad * 2 + halo * 2
        glyph_h = ink_h + pad * 2 + halo * 2
        glyph = Image.new("RGBA", (int(glyph_w), int(glyph_h)), (0, 0, 0, 0))
        ImageDraw.Draw(glyph).text(
            (pad + halo - left, pad + halo - top),
            character,
            font=font,
            fill=color,
            stroke_width=halo,
            stroke_fill=_halo_colour(color),
        )
        rotated = glyph.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        cx = origin + centre
        cy = baseline - rise * math.sin(math.pi * along)
        paste_x = int(cx - rotated.width / 2)
        paste_y = int(cy - rotated.height / 2)
        # Clamp so a clear-band slide cannot hang off the canvas.
        paste_x = max(0, min(paste_x, base.size[0] - 1))
        paste_y = max(0, min(paste_y, base.size[1] - 1))
        base.alpha_composite(rotated, (paste_x, paste_y))
        cursor += character_width + tracking


def _draw_rule(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: str,
    kind: str,
) -> None:
    """A thin rule under a line. It is a stroke, not a filled plate."""
    x, y, width, height = box
    if width < 4 or height < 4:
        return
    y_line = y + height // 2
    x0 = x + int(width * 0.08)
    x1 = x + int(width * 0.92)
    if kind == "wavy":
        points: list[tuple[int, int]] = []
        span = max(1, x1 - x0)
        for step in range(0, span + 1, 8):
            points.append((x0 + step, y_line + int(3 * math.sin(step / 14))))
        if len(points) >= 2:
            draw.line(points, fill=color, width=3)
        return
    draw.line([(x0, y_line), (x1, y_line)], fill=color, width=3)


def _clearer_box(
    alpha: np.ndarray | None,
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    reserved: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[int, int, int, int]:
    """The same line, slid a short way into open shirt, never onto another line."""
    x, y, box_width, box_height = box
    if alpha is None or box_width < 1 or box_height < 1:
        return box

    def rank(top: int) -> tuple[int, float, int]:
        share = _ink_share(alpha, (x, top, box_width, box_height))
        clear = 0 if share <= CLEAR_INK_SHARE else 1
        return (clear, share, abs(top - y))

    best = box
    best_rank = rank(y)
    step = max(2, box_height // 6)
    window = int(height * 0.22)
    start = max(0, y - window)
    stop = min(height - box_height, y + window)
    for top in range(start, max(start, stop) + 1, step):
        candidate = (x, top, box_width, box_height)
        if any(_boxes_overlap(candidate, other) for other in reserved):
            continue
        candidate_rank = rank(top)
        if candidate_rank < best_rank:
            best = candidate
            best_rank = candidate_rank
    return best


def _draw_loading_bar(
    base: Image.Image,
    box: tuple[int, int, int, int],
    *,
    stroke: str,
    stripe: str,
) -> None:
    """A progress capsule: a stroke, stripes part way across, shirt in the rest.

    The filled part is diagonal stripes with gaps, so the garment shows through
    between them. It is not a solid plate. The outline continues past the
    stripes to the empty end of the bar.
    """
    x, y, width, height = box
    inset = max(4, int(height * 0.22))
    top = y + inset
    bottom = y + height - inset
    bar_height = bottom - top
    if bar_height < 10 or width < 24:
        return
    radius = bar_height // 2
    right = x + width - 1
    fill_right = x + int(width * 0.68)

    stripes = Image.new("RGBA", base.size, (0, 0, 0, 0))
    stripe_draw = ImageDraw.Draw(stripes)
    stripe_width = max(5, bar_height // 4)
    start = x - bar_height
    while start < fill_right + bar_height:
        stripe_draw.line(
            [(start, bottom), (start + bar_height, top)],
            fill=stripe,
            width=stripe_width,
        )
        start += stripe_width * 2

    clip = Image.new("L", base.size, 0)
    clip_draw = ImageDraw.Draw(clip)
    clip_draw.rounded_rectangle((x, top, right, bottom), radius=radius, fill=255)
    clip_draw.rectangle((fill_right, 0, base.size[0], base.size[1]), fill=0)
    red, green, blue, alpha = stripes.split()
    base.alpha_composite(Image.merge("RGBA", (red, green, blue, ImageChops.multiply(alpha, clip))))

    ImageDraw.Draw(base).rounded_rectangle(
        (x, top, right, bottom),
        radius=radius,
        outline=stroke,
        width=max(3, bar_height // 10),
    )


def _draw_roles(
    base: Image.Image,
    draw: ImageDraw.ImageDraw,
    roles: tuple[DrawnRole, ...],
    width: int,
    height: int,
    *,
    alpha: np.ndarray | None,
) -> None:
    """Draw each silhouette line in its own box, family and colour."""
    placed = {
        role.region: _box(ROLE_BOXES[role.region], width, height)
        for role in roles
        if role.region in ROLE_BOXES
    }
    for role in roles:
        placement = ROLE_BOXES.get(role.region)
        if placement is None:
            continue
        own = placed[role.region]
        reserved = tuple(box for region, box in placed.items() if region != role.region)
        # Arched headlines stay in their crest band; sliding them lands on the
        # subject (issue #398 / brief 552).
        box = own if role.arc else _clearer_box(alpha, own, width, height, reserved)
        text_box = box
        rule_box: tuple[int, int, int, int] | None = None
        if role.rule:
            rule_band = max(12, int(box[3] * 0.16))
            gap = 8
            text_box = (box[0], box[1], box[2], max(1, box[3] - rule_band - gap))
            rule_box = (box[0], box[1] + box[3] - rule_band, box[2], rule_band)
        if role.graphic == "loading_bar":
            _draw_loading_bar(
                base,
                box,
                stroke=role.color,
                stripe=role.graphic_color or role.color,
            )
            continue
        treatment = TextTreatment(
            uppercase=role.uppercase,
            tracking=role.tracking,
            style="shadow",
        )
        if role.arc:
            _draw_arc_text(
                draw,
                role.text,
                color=role.color,
                box=text_box,
                family=role.family,
                treatment=treatment,
                force_outline=role.outline,
                direction=role.arc,
                base=base,
            )
        else:
            _draw_text(
                draw,
                role.text,
                color=role.color,
                box=text_box,
                family=role.family,
                treatment=treatment,
                force_outline=role.outline,
                max_font_size=role.max_font_size,
            )
        if rule_box is not None and role.rule:
            _draw_rule(draw, rule_box, role.color, role.rule)


def _draw_arc_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    color: str,
    box: tuple[int, int, int, int],
    family: str = DEFAULT_FONT,
    treatment: TextTreatment | None = None,
    force_outline: bool = False,
    direction: str = "down",
    base: Image.Image | None = None,
) -> None:
    """Draw the text along a curve.

    ``down`` follows the bottom of a roundel. ``up`` is the collegiate arch:
    the middle of the word is higher than the ends, and the glyphs stay
    inside the box.
    """
    if direction == "up":
        if base is None:
            return
        _draw_upward_arc(
            base,
            text,
            color=color,
            box=box,
            family=family,
            treatment=treatment,
            force_outline=force_outline,
        )
        return

    treatment = treatment or TextTreatment()
    text = text.strip()
    if treatment.uppercase:
        text = text.upper()
    text = _drop_unsupported(text, family)
    if not text:
        return

    x, y, width, height = box
    if width < 1 or height < 1:
        return

    size = max(MIN_FONT_SIZE, int(height * 0.55))
    tracking = treatment.tracking
    while size > MIN_FONT_SIZE:
        font = _font(size, family)
        if _measure_run(draw, text, font, tracking * size) <= width:
            break
        size -= 2
    font = _font(size, family)
    tracking = treatment.tracking * size

    widths = [draw.textlength(character, font=font) for character in text]
    total = sum(widths) + tracking * max(0, len(text) - 1)
    if total <= 0:
        return

    # A shallow arc: a radius of 2.5x the width keeps the curve gentle, so the
    # text stays inside its band and the vision model can still read it.
    radius = width * 2.5
    half = math.asin(min(1.0, width / (2 * radius)))
    arc = 2 * half
    centre_x = x + width / 2
    centre_y = y + height - radius
    halo = max(1, int(size * HALO_RATIO)) if treatment.style == "halo" else 0
    if force_outline:
        halo = max(halo, max(2, int(size * HALO_RATIO)))

    position = math.pi / 2 + half
    for character, character_width in zip(text, widths):
        angle = position - arc * ((character_width / 2) / total)
        draw.text(
            (
                centre_x + radius * math.cos(angle),
                centre_y + radius * math.sin(angle),
            ),
            character,
            font=font,
            fill=color,
            anchor="mm",
            stroke_width=halo,
            stroke_fill=_halo_colour(color),
        )
        position -= arc * ((character_width + tracking) / total)


def _bar_colour(layout: LayoutSpec, template: DesignTemplate) -> str | None:
    """The band behind the text, only when the words need a surface.

    A bar is printed ink. A typographic plan that needs no carrier puts the
    words straight on the garment, so it gets no plate (issue #288). Ink that
    already contrasts with the garment does not need a plate either: white
    type on a dark shirt is the shirt showing through, not a navy box.
    """
    if not template.bar:
        return None
    if layout.accent_color:
        # Palette inks are chosen to read on the garment.
        return None
    plan = layout.text_plan
    if plan is not None and not plan.needs_carrier:
        return None
    if (
        layout.garment_color
        and contrast_ratio(layout.font_color, garment_hex(layout.garment_color))
        >= MIN_TEXT_CONTRAST
    ):
        return None
    return accent_for(layout.font_color)


def _alpha_mask(image_bytes: bytes) -> np.ndarray | None:
    """The alpha channel of a keyed render, or None when it has none."""
    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            if "A" not in opened.getbands():
                return None
            alpha = np.asarray(opened.convert("RGBA").getchannel("A"))
    except OSError:
        return None
    # The array may be a view into the image that the context manager closes.
    return alpha.copy()


def _ink_share(alpha: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """The share of a pixel box that is printed ink."""
    x, y, width, height = box
    region = alpha[y : y + height, x : x + width]
    if region.size == 0:
        return 1.0
    return float((region > INK_ALPHA_THRESHOLD).mean())


def _candidate_boxes(
    placement: tuple[int, int, int, int],
    alpha: np.ndarray,
    *,
    gap: int,
    margin: int,
) -> list[tuple[int, int, int, int]]:
    """The places a text box could go: its zone, above the art, below it, or an edge.

    The ink extent is measured only inside the columns the text occupies, so a
    side-column template whose own column is clear is not moved by artwork
    elsewhere on the canvas.
    """
    x, _y, width, height = placement
    canvas_height, canvas_width = alpha.shape
    candidates = [placement]

    columns = alpha[:, x : x + width] > INK_ALPHA_THRESHOLD
    ink_rows = np.flatnonzero(columns.sum(axis=1) >= 2)
    if ink_rows.size:
        top = int(ink_rows[0])
        bottom = int(ink_rows[-1])
        above = top - gap - height
        below = bottom + gap
        if above >= 0:
            candidates.append((x, above, width, height))
        if below + height <= canvas_height:
            candidates.append((x, below, width, height))

    candidates.append((x, margin, width, height))
    candidates.append((x, canvas_height - height - margin, width, height))

    unique: list[tuple[int, int, int, int]] = []
    for candidate in candidates:
        if candidate[0] < 0 or candidate[0] + candidate[2] > canvas_width:
            continue
        if candidate[1] < 0 or candidate[1] + candidate[3] > canvas_height:
            continue
        if candidate not in unique:
            unique.append(candidate)
    return unique


def _boxes_overlap(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    """Whether two text boxes share any pixels."""
    x1, y1, width1, height1 = first
    x2, y2, width2, height2 = second
    return not (x1 + width1 <= x2 or x2 + width2 <= x1 or y1 + height1 <= y2 or y2 + height2 <= y1)


def _clear_placements(
    layout: LayoutSpec,
    ink_mask_bytes: bytes | None,
    width: int,
    height: int,
) -> ClearPlacements | None:
    """Choose text boxes that keep the headline and tagline off the artwork.

    The template's clear band is a request to the image model, not a promise:
    a subject can reach into it. The keyed alpha is the truth, so the text is
    moved to the nearest band that the ink leaves clear. A clear template zone
    is kept; a band that is already crossed is moved (issue #292).
    """
    if ink_mask_bytes is None or layout.layout_type == "text_only":
        return None
    alpha = _alpha_mask(ink_mask_bytes)
    if alpha is None or alpha.shape != (height, width):
        return None

    template = template_for(layout.layout_type)
    headline_template = (
        _box(template.headline, width, height)
        if layout.headline_text and template.headline
        else None
    )
    tagline_template = (
        _box(template.tagline, width, height) if layout.tagline_text and template.tagline else None
    )
    if headline_template is None and tagline_template is None:
        return None

    gap = max(1, int(height * TEXT_ART_GAP))
    margin = int(height * CANVAS_MARGIN)
    headline_candidates = (
        _candidate_boxes(headline_template, alpha, gap=gap, margin=margin)
        if headline_template is not None
        else []
    )
    tagline_candidates = (
        _candidate_boxes(tagline_template, alpha, gap=gap, margin=margin)
        if tagline_template is not None
        else []
    )
    # A roundel's tagline follows the bottom of the circle. Moving it would
    # turn the arc upside down, so its own band is the only candidate.
    if template.arc_tagline and tagline_template is not None:
        tagline_candidates = [tagline_template]

    headline_clear = (
        headline_template is not None and _ink_share(alpha, headline_template) <= CLEAR_INK_SHARE
    )
    tagline_clear = (
        tagline_template is not None and _ink_share(alpha, tagline_template) <= CLEAR_INK_SHARE
    )

    best: tuple[float, ClearPlacements] | None = None
    for headline_box in headline_candidates or [None]:
        for tagline_box in tagline_candidates or [None]:
            if (
                headline_box is not None
                and tagline_box is not None
                and _boxes_overlap(headline_box, tagline_box)
            ):
                continue
            score = 0.0
            if headline_box is not None:
                score += _ink_share(alpha, headline_box)
                if headline_clear and headline_box != headline_template:
                    score += KEEP_TEMPLATE_PENALTY
                if headline_template is not None:
                    score += 0.001 * abs(headline_box[1] - headline_template[1]) / height
            if tagline_box is not None:
                score += _ink_share(alpha, tagline_box)
                if tagline_clear and tagline_box != tagline_template:
                    score += KEEP_TEMPLATE_PENALTY
                if tagline_template is not None:
                    score += 0.001 * abs(tagline_box[1] - tagline_template[1]) / height
            if best is None or score < best[0]:
                best = (score, ClearPlacements(headline=headline_box, tagline=tagline_box))

    if best is None:
        return ClearPlacements(headline=headline_template, tagline=tagline_template)
    return best[1]


def composite_text(
    image_bytes: bytes,
    layout: LayoutSpec,
    *,
    transparent: bool = False,
    ink_mask_bytes: bytes | None = None,
) -> bytes:
    """Draw the brief's headline and tagline onto the artwork.

    ``transparent`` marks the keyed DTF render, which is shown on whatever the
    garment or the catalog page is. The text gets a contrasting outline there
    so a light brief colour does not disappear into the background.

    ``ink_mask_bytes`` is the keyed render whose alpha says which pixels are
    printed ink. The raw file has no alpha (it still carries the key colour),
    so the raw compositor pass passes the keyed file here. When neither a mask
    nor a transparent render is available, the template zones are used
    unchanged (issue #292).
    """
    if layout.layout_type == "full_bleed" or not layout.needs_text:
        return image_bytes

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGBA")
    except OSError as error:
        logger.warning("Cannot composite the text onto the artwork: %s", error)
        return image_bytes

    width, height = image.size
    plan = layout.text_plan
    placements: ClearPlacements | None = None
    if plan is None or not plan.needs_carrier:
        mask = ink_mask_bytes
        if mask is None and transparent:
            mask = image_bytes
        placements = _clear_placements(layout, mask, width, height)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if layout.roles:
        mask_bytes = ink_mask_bytes if ink_mask_bytes is not None else image_bytes
        _draw_roles(
            overlay,
            draw,
            layout.roles,
            width,
            height,
            alpha=_alpha_mask(mask_bytes),
        )
        return _composite(image, overlay)

    margin_x = int(width * MARGIN_X)
    text_width = width - 2 * margin_x
    treatment = layout.treatment

    if layout.text_plan is not None and (
        layout.text_plan.method != "typographic" or layout.text_plan.needs_carrier
    ):
        planned = _composite_planned(image, layout, transparent=transparent, placements=placements)
        if planned is not None:
            return planned

    if layout.layout_type == "text_only":
        _draw_text_only(
            draw,
            layout,
            margin_x=margin_x,
            text_width=text_width,
            height=height,
            force_outline=transparent,
        )
        return _composite(image, overlay)

    template = template_for(layout.layout_type)
    bar = _bar_colour(layout, template)

    if layout.headline_text and template.headline:
        box = (
            placements.headline
            if placements is not None and placements.headline is not None
            else _box(template.headline, width, height)
        )
        _draw_text(
            draw,
            layout.headline_text,
            color=layout.font_color,
            box=box,
            family=layout.family,
            treatment=treatment,
            bar=bar,
            align=template.align,
            force_outline=transparent,
        )
    if layout.tagline_text and template.tagline:
        box = (
            placements.tagline
            if placements is not None and placements.tagline is not None
            else _box(template.tagline, width, height)
        )
        if template.arc_tagline:
            _draw_arc_text(
                draw,
                layout.tagline_text,
                color=layout.tagline_ink,
                box=box,
                family=layout.tagline_family,
                treatment=layout.tagline_treatment,
                force_outline=transparent,
            )
        else:
            _draw_text(
                draw,
                layout.tagline_text,
                color=layout.tagline_ink,
                box=box,
                family=layout.tagline_family,
                treatment=layout.tagline_treatment,
                bar=bar,
                align=template.align,
                force_outline=transparent,
            )

    return _composite(image, overlay)


def _box(
    placement: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """A placement in shares of the canvas as a box in pixels."""
    x, y, box_width, box_height = placement
    return (
        int(x * width),
        int(y * height),
        int(box_width * width),
        int(box_height * height),
    )


def _composite(image: Image.Image, overlay: Image.Image) -> bytes:
    result = Image.alpha_composite(image, overlay)
    buffer = BytesIO()
    result.save(buffer, format="PNG")
    return buffer.getvalue()


# The colours the compositor looks for when it has to find a carrier. The
# names are the surface vocabulary of the text plan. A surface has several
# shades because the image model draws the same wood light or dark, and a
# single swatch would miss half of them.
SURFACE_COLOURS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "paper": ((246, 241, 232), (255, 255, 255), (228, 218, 200)),
    "kraft": ((193, 154, 107), (160, 120, 80), (210, 175, 130)),
    "wood": ((139, 94, 60), (101, 67, 33), (180, 130, 90), (80, 55, 35)),
    "chalkboard": ((35, 40, 38), (50, 55, 52), (20, 25, 24)),
    "metal": ((168, 173, 178), (120, 125, 130), (200, 205, 210)),
    "stone": ((140, 140, 135), (110, 110, 105), (170, 170, 165), (90, 90, 85)),
    "fabric": ((201, 181, 155), (150, 130, 110), (220, 205, 185), (245, 240, 230)),
    "glass": ((190, 214, 220), (150, 180, 190), (220, 235, 240)),
    "red": ((196, 18, 48), (211, 23, 69), (139, 0, 36), (180, 30, 50)),
    "none": ((246, 241, 232),),
}

# The nine zones of the canvas, as (x, y, width, height) shares. They overlap
# so a carrier near a boundary is still found.
_REGION_RECTS: dict[str, tuple[float, float, float, float]] = {
    "top_left": (0.0, 0.0, 0.5, 0.5),
    "top_center": (0.25, 0.0, 0.5, 0.5),
    "top_right": (0.5, 0.0, 0.5, 0.5),
    "middle_left": (0.0, 0.25, 0.5, 0.5),
    "center": (0.25, 0.25, 0.5, 0.5),
    "middle_right": (0.5, 0.25, 0.5, 0.5),
    "bottom_left": (0.0, 0.5, 0.5, 0.5),
    "bottom_center": (0.25, 0.5, 0.5, 0.5),
    "bottom_right": (0.5, 0.5, 0.5, 0.5),
    "any": (0.0, 0.0, 1.0, 1.0),
}


def _composite_planned(
    image: Image.Image,
    layout: LayoutSpec,
    *,
    transparent: bool,
    placements: ClearPlacements | None = None,
) -> bytes | None:
    """Draw the text the way the brief planned it.

    Without a carrier the template's text zone is the surface. With one, the
    compositor looks for the carrier in the planned region and fits the text
    to it; a carrier that is not there falls back to the zone, so the design
    never loses its words.
    """
    plan = layout.text_plan
    if plan is None:
        return None

    width, height = image.size
    template = template_for(layout.layout_type)
    margin_x = int(width * MARGIN_X)
    text_width = width - 2 * margin_x

    headline_box: tuple[int, int, int, int] | None = None
    tagline_box: tuple[int, int, int, int] | None = None
    if layout.layout_type == "text_only":
        headline_box = (
            margin_x,
            int(height * TEXT_ONLY_HEADLINE_TOP),
            text_width,
            int(height * TEXT_ONLY_HEADLINE_HEIGHT),
        )
        tagline_box = (
            margin_x,
            int(height * TEXT_ONLY_TAGLINE_TOP),
            text_width,
            int(height * TEXT_ONLY_TAGLINE_HEIGHT),
        )
    else:
        if placements is not None and placements.headline is not None:
            headline_box = placements.headline
        elif template.headline is not None:
            headline_box = _box(template.headline, width, height)
        if placements is not None and placements.tagline is not None:
            tagline_box = placements.tagline
        elif template.tagline is not None:
            tagline_box = _box(template.tagline, width, height)

    surface_colour: tuple[int, int, int] | None = None
    detected: tuple[int, int, int, int] | None = None
    method = plan.method
    if plan.needs_carrier:
        # The planner named the region; that is where the carrier is. The
        # template zone is only where the fallback text goes if the carrier
        # is not there. A line-art carrier has no surface colour to match, so
        # the enclosed white shape is the second chance.
        detected = _detect_carrier(image, plan) or _detect_line_art_carrier(image, plan)
        if detected is None:
            # The planner's region is a hint, not a cage: the image model can
            # put the carrier farther out than planned. The whole canvas is
            # the second chance before the flat fallback.
            detected = _detect_line_art_carrier(image, plan, whole_canvas=True) or _detect_carrier(
                image, plan, whole_canvas=True
            )
        carrier = detected or _fallback_band(plan, headline_box, tagline_box, width, height)
        if detected is None:
            # The carrier was not drawn, or not where the plan said. The
            # model's own non-carrier alternative is the fallback; the words
            # still go where the carrier was meant to be.
            method = plan.non_carrier_method or plan.method
        surface_colour = _mean_colour(image, carrier) or _surface_colour(plan.surface)
        if layout.headline_text and layout.tagline_text:
            if layout.text_embed_profile:
                # The embedded band reads better with a larger headline and a
                # compact tagline; the normal carrier split leaves too much
                # empty ribbon around a single-line lockup.
                headline_box = (
                    carrier[0],
                    carrier[1] + int(carrier[3] * 0.04),
                    carrier[2],
                    int(carrier[3] * 0.68),
                )
                tagline_box = (
                    carrier[0],
                    carrier[1] + int(carrier[3] * 0.75),
                    carrier[2],
                    int(carrier[3] * 0.21),
                )
            else:
                headline_box = (
                    carrier[0],
                    carrier[1] + int(carrier[3] * 0.06),
                    carrier[2],
                    int(carrier[3] * 0.58),
                )
                tagline_box = (
                    carrier[0],
                    carrier[1] + int(carrier[3] * 0.68),
                    carrier[2],
                    int(carrier[3] * 0.24),
                )
        elif layout.headline_text:
            headline_box = carrier
        elif layout.tagline_text:
            tagline_box = carrier
    else:
        sample = headline_box or tagline_box
        if sample is not None:
            surface_colour = _mean_colour(image, sample)

    ink = _resolve_ink(plan, layout.font_color, surface_colour)

    # DTF safe embedding is only valid when the carrier was actually found.
    # If it was not, the existing clean fallback keeps the words.
    embed_profile = profile_for(layout.text_embed_profile)
    if embed_profile is not None and plan.needs_carrier and detected is not None:
        embedded = _composite_embedded(
            image,
            headline_text=layout.headline_text,
            tagline_text=layout.tagline_text,
            headline_box=headline_box,
            tagline_box=tagline_box,
            ink=ink,
            headline_family=layout.family,
            tagline_family=layout.tagline_family,
            treatment=layout.treatment,
            profile=embed_profile,
        )
        if embedded is not None:
            return embedded

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    align = "center" if plan.needs_carrier else template.align
    if layout.headline_text and headline_box is not None:
        _draw_text(
            draw,
            layout.headline_text,
            color=ink,
            box=headline_box,
            family=layout.family,
            treatment=layout.treatment,
            align=align,
            force_outline=transparent,
        )
    if layout.tagline_text and tagline_box is not None:
        if template.arc_tagline and not plan.needs_carrier:
            _draw_arc_text(
                draw,
                layout.tagline_text,
                color=ink,
                box=tagline_box,
                family=layout.tagline_family,
                treatment=layout.treatment,
                force_outline=transparent,
            )
        else:
            _draw_text(
                draw,
                layout.tagline_text,
                color=ink,
                box=tagline_box,
                family=layout.tagline_family,
                treatment=layout.treatment,
                align=align,
                force_outline=transparent,
            )

    overlay = apply_material(overlay, method, ink, surface_colour)
    return _composite(image, overlay)


def _composite_embedded(
    image: Image.Image,
    *,
    headline_text: str | None,
    tagline_text: str | None,
    headline_box: tuple[int, int, int, int] | None,
    tagline_box: tuple[int, int, int, int] | None,
    ink: str,
    headline_family: str,
    tagline_family: str,
    treatment: TextTreatment,
    profile: TextEmbedProfile,
) -> bytes | None:
    """Draw the lockup, texture it, and paste only the inked pixels back.

    The crop is supersampled so the grain and the displacement have room to
    work. Only the processed text alpha is used for the paste, which keeps the
    carrier edge, the artwork and every non-text pixel untouched.
    """
    boxes = [box for box in (headline_box, tagline_box) if box is not None]
    if not boxes:
        return None

    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    carrier_width = right - left
    carrier_height = bottom - top
    # The normal carrier split is tuned for two-line lockups. The embedded
    # pass wants one large headline and a small tagline; otherwise the fit
    # leaves most of the ribbon empty.
    if tagline_text and tagline_box is not None:
        headline_target = (
            left,
            top + int(carrier_height * 0.02),
            carrier_width,
            int(carrier_height * 0.76),
        )
        tagline_target = (
            left,
            top + int(carrier_height * 0.77),
            carrier_width,
            int(carrier_height * 0.22),
        )
    else:
        headline_target = (left, top, carrier_width, carrier_height)
        tagline_target = None
    pad = max(4, int(max(right - left, bottom - top) * 0.12))
    crop_box = _clamp_box(
        (left - pad, top - pad, right - left + pad * 2, bottom - top + pad * 2),
        image.width,
        image.height,
    )
    crop = _crop(image, crop_box)
    scale = max(1, profile.scale)
    work_size = (crop.width * scale, crop.height * scale)
    work = crop.resize(work_size, Image.Resampling.LANCZOS)

    flat = TextTreatment(
        uppercase=treatment.uppercase,
        tracking=treatment.tracking,
        style="flat",
        accent_word=treatment.accent_word,
        accent_color=treatment.accent_color,
    )
    layers: list[Image.Image] = []
    if headline_text and headline_target is not None:
        headline_layer = Image.new("RGBA", work_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(headline_layer)
        _draw_text(
            draw,
            headline_text,
            color=ink,
            box=_local_box(headline_target, crop_box, scale),
            family=headline_family,
            treatment=flat,
            align="center",
            force_outline=False,
            zone_padding=0.04,
            max_font_size=max(8, int(carrier_height * 0.50)) * scale,
        )
        if headline_layer.getchannel("A").getbbox() is not None:
            layers.append(embed_layer(headline_layer, work, profile))
    if tagline_text and tagline_target is not None:
        # The tagline is small. Distress it with texture and lighting, but not
        # with binary holes: a hole in an 8-14px letter turns a real word into
        # a different word.
        tagline_layer = Image.new("RGBA", work_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(tagline_layer)
        _draw_text(
            draw,
            tagline_text,
            color=ink,
            box=_local_box(tagline_target, crop_box, scale),
            family=tagline_family,
            treatment=flat,
            align="center",
            force_outline=False,
            zone_padding=0.04,
            max_font_size=max(10, int(carrier_height * 0.28)) * scale,
        )
        if tagline_layer.getchannel("A").getbbox() is not None:
            tagline_profile = replace(
                profile,
                warp=profile.warp * 0.35,
                arc=profile.arc * 0.35,
                wear=0.0,
                alpha_hpass=0.0,
            )
            layers.append(embed_layer(tagline_layer, work, tagline_profile))

    if not layers:
        return None
    layer = layers[0]
    for extra in layers[1:]:
        layer = Image.alpha_composite(layer, extra)
    result = Image.alpha_composite(work, layer).resize(
        crop.size,
        Image.Resampling.LANCZOS,
    )
    mask = layer.getchannel("A").resize(crop.size, Image.Resampling.LANCZOS)
    # Keep the final paste binary as well: a soft mask here would reintroduce
    # semi-transparent ink at the glyph edges, which is the DTF failure this
    # stage exists to prevent.
    mask = mask.point([255 if value >= 128 else 0 for value in range(256)])
    output = image.copy()
    output.paste(result, (crop_box[0], crop_box[1]), mask)
    buffer = BytesIO()
    output.save(buffer, format="PNG")
    return buffer.getvalue()


def _clamp_box(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    """Clamp a (x, y, width, height) box to the canvas."""
    x, y, box_width, box_height = box
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    box_width = max(1, min(box_width, width - x))
    box_height = max(1, min(box_height, height - y))
    return x, y, box_width, box_height


def _local_box(
    box: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int],
    scale: int,
) -> tuple[int, int, int, int]:
    """A canvas box in the coordinates of the supersampled crop."""
    return (
        (box[0] - crop_box[0]) * scale,
        (box[1] - crop_box[1]) * scale,
        box[2] * scale,
        box[3] * scale,
    )


def _crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """A crop of a (x, y, width, height) box.

    Pillow's crop takes the right and bottom edges, not a size, and mixing the
    two conventions silently crops nothing.
    """
    x, y, width, height = box
    return image.crop((x, y, x + width, y + height))


def _region_box(region: str, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, box_width, box_height = _REGION_RECTS.get(region, _REGION_RECTS["any"])
    return (
        int(x * width),
        int(y * height),
        int(box_width * width),
        int(box_height * height),
    )


def _expand(
    box: tuple[int, int, int, int], share: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """A box with a margin, clamped to the canvas."""
    dx = int(box[2] * share)
    dy = int(box[3] * share)
    x = max(0, box[0] - dx)
    y = max(0, box[1] - dy)
    return (x, y, min(width, box[0] + box[2] + dx) - x, min(height, box[1] + box[3] + dy) - y)


def _intersection(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    x = max(first[0], second[0])
    y = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    if right <= x or bottom <= y:
        return None
    return (x, y, right - x, bottom - y)


def _fallback_band(
    plan: TextPlan,
    headline_box: tuple[int, int, int, int] | None,
    tagline_box: tuple[int, int, int, int] | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Where the words go when the carrier is not there.

    A template zone that overlaps the planned region wins; otherwise a band
    in the middle of the region, which is where the brief put the carrier.
    """
    region = _region_box(plan.region, width, height)
    for zone in (headline_box, tagline_box):
        if zone is None:
            continue
        overlap = _intersection(region, zone)
        if overlap is not None:
            return overlap
    return (
        region[0] + int(region[2] * 0.08),
        region[1] + int(region[3] * 0.35),
        int(region[2] * 0.84),
        int(region[3] * 0.30),
    )


def _largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """The largest all-true rectangle in a boolean mask, as x, y, width, height.

    The bounding box of every matching pixel is not the carrier: a stone
    headstone standing in front of a stone wall shares a colour with the
    wall, and the union spans the whole scene. The largest solid block is the
    object itself (issue #246).
    """
    if mask.ndim != 2 or mask.size == 0:
        return None
    heights = np.zeros(mask.shape[1], dtype=np.int32)
    best: tuple[int, int, int, int] | None = None
    best_area = 0
    for y in range(mask.shape[0]):
        heights = np.where(mask[y], heights + 1, 0)
        stack: list[int] = []
        for x in range(mask.shape[1] + 1):
            height = int(heights[x]) if x < mask.shape[1] else 0
            while stack and height < int(heights[stack[-1]]):
                top = stack.pop()
                bar_height = int(heights[top])
                left = stack[-1] + 1 if stack else 0
                width = x - left
                area = bar_height * width
                if area > best_area:
                    best_area = area
                    best = (left, y - bar_height + 1, width, bar_height)
            stack.append(x)
    return best


def _trim_rectangle(
    mask: np.ndarray,
    rectangle: tuple[int, int, int, int],
    max_share: float = 0.5,
) -> tuple[int, int, int, int]:
    """Strip rows and columns that belong to a wider object.

    A wall running behind a headstone shares its colour, so the largest
    rectangle can include the strip of wall directly above the stone. That
    row continues far outside the box; the headstone's rows do not. Trimming
    those rows leaves the object the words belong on (issue #246).
    """
    x0, y0, width, height = rectangle
    while height > 0:
        row = mask[y0, x0 : x0 + width]
        inside = int(row.sum())
        outside = int(mask[y0, :].sum()) - inside
        if outside <= width * max_share:
            break
        y0 += 1
        height -= 1
    while height > 0:
        row = mask[y0 + height - 1, x0 : x0 + width]
        inside = int(row.sum())
        outside = int(mask[y0 + height - 1, :].sum()) - inside
        if outside <= width * max_share:
            break
        height -= 1
    while width > 0:
        column = mask[y0 : y0 + height, x0]
        inside = int(column.sum())
        outside = int(mask[:, x0].sum()) - inside
        if outside <= height * max_share:
            break
        x0 += 1
        width -= 1
    while width > 0:
        column = mask[y0 : y0 + height, x0 + width - 1]
        inside = int(column.sum())
        outside = int(mask[:, x0 + width - 1].sum()) - inside
        if outside <= height * max_share:
            break
        width -= 1
    return (x0, y0, width, height)


def _grow_rectangle(
    mask: np.ndarray,
    rectangle: tuple[int, int, int, int],
    min_share: float = 0.5,
) -> tuple[int, int, int, int]:
    """A rectangle grown to the edges of the surface around it.

    The largest solid block sits inside the carrier; a crack or a grain line
    can stop it short. A row or column that is still mostly surface belongs
    to the carrier, so the box grows one step at a time until the surface
    ends. A row that continues far outside the box is a different object (the
    stone wall behind a headstone), so it does not count.
    """
    x0, y0, width, height = rectangle
    rows, columns = mask.shape
    changed = True
    while changed:
        changed = False
        if x0 > 0:
            column = mask[y0 : y0 + height, x0 - 1]
            inside = int(column.sum())
            outside = int(mask[:, x0 - 1].sum()) - inside
            if inside >= height * min_share and outside <= height * 0.5:
                x0 -= 1
                width += 1
                changed = True
        if x0 + width < columns:
            column = mask[y0 : y0 + height, x0 + width]
            inside = int(column.sum())
            outside = int(mask[:, x0 + width].sum()) - inside
            if inside >= height * min_share and outside <= height * 0.5:
                width += 1
                changed = True
        if y0 > 0:
            row = mask[y0 - 1, x0 : x0 + width]
            inside = int(row.sum())
            outside = int(mask[y0 - 1, :].sum()) - inside
            if inside >= width * min_share and outside <= width * 0.5:
                y0 -= 1
                height += 1
                changed = True
        if y0 + height < rows:
            row = mask[y0 + height, x0 : x0 + width]
            inside = int(row.sum())
            outside = int(mask[y0 + height, :].sum()) - inside
            if inside >= width * min_share and outside <= width * 0.5:
                height += 1
                changed = True
    return (x0, y0, width, height)


def _block_max(mask: np.ndarray, factor: int) -> np.ndarray:
    """A mask reduced by taking the maximum of each factor x factor block."""
    height, width = mask.shape
    if height < factor or width < factor:
        return mask.copy()
    rows = height // factor
    columns = width // factor
    trimmed = mask[: rows * factor, : columns * factor]
    return trimmed.reshape(rows, factor, columns, factor).max(axis=(1, 3))


def _detect_line_art_carrier(
    image: Image.Image,
    plan: TextPlan,
    *,
    whole_canvas: bool = False,
) -> tuple[int, int, int, int] | None:
    """Find a flat carrier drawn inside a dark outline.

    The linocut and ink presets draw a headstone or a sign as a flat area
    inside black linework, and the riso preset paints it a flat colour the
    surface palette did not expect. The carrier is still the largest flat
    area that the linework encloses: the sky touches the edge of the search,
    and the stones of a wall are small. That enclosed area is the carrier
    (issue #246).
    """
    width, height = image.size
    search = (
        (0, 0, width, height)
        if whole_canvas
        else _expand(_region_box(plan.region, width, height), 0.15, width, height)
    )
    if search[2] < 1 or search[3] < 1:
        return None
    gray = np.asarray(_crop(image, search).convert("L"), dtype=np.int16)
    dark = gray < 100
    factor = 4
    open_cells = ~_block_max(dark, factor)
    rows, columns = open_cells.shape
    if rows < 2 or columns < 2:
        return None

    visited = np.zeros_like(open_cells, dtype=bool)
    best: tuple[int, int, int, int] | None = None
    best_area = 0
    for start_y in range(rows):
        for start_x in range(columns):
            if not open_cells[start_y, start_x] or visited[start_y, start_x]:
                continue
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True
            area = 0
            min_x = max_x = start_x
            min_y = max_y = start_y
            touches_border = False
            while stack:
                y, x = stack.pop()
                area += 1
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)
                if x == 0 or y == 0 or x == columns - 1 or y == rows - 1:
                    touches_border = True
                if y > 0 and open_cells[y - 1, x] and not visited[y - 1, x]:
                    visited[y - 1, x] = True
                    stack.append((y - 1, x))
                if y + 1 < rows and open_cells[y + 1, x] and not visited[y + 1, x]:
                    visited[y + 1, x] = True
                    stack.append((y + 1, x))
                if x > 0 and open_cells[y, x - 1] and not visited[y, x - 1]:
                    visited[y, x - 1] = True
                    stack.append((y, x - 1))
                if x + 1 < columns and open_cells[y, x + 1] and not visited[y, x + 1]:
                    visited[y, x + 1] = True
                    stack.append((y, x + 1))
            if touches_border or area < 200:
                continue
            if area > best_area:
                best_area = area
                best = (
                    search[0] + min_x * factor,
                    search[1] + min_y * factor,
                    (max_x - min_x + 1) * factor,
                    (max_y - min_y + 1) * factor,
                )
    if best is None:
        return None
    x0, y0, box_width, box_height = best
    if box_width < 40 or box_height < 20:
        return None
    inset_x = max(2, int(box_width * 0.04))
    inset_y = max(2, int(box_height * 0.04))
    return (
        x0 + inset_x,
        y0 + inset_y,
        max(1, box_width - 2 * inset_x),
        max(1, box_height - 2 * inset_y),
    )


def _detect_carrier(
    image: Image.Image,
    plan: TextPlan,
    *,
    whole_canvas: bool = False,
) -> tuple[int, int, int, int] | None:
    """The box of the carrier the scene was asked to draw, or None.

    The planner named the region, so that is the search area. The surface
    colour is the hint; the largest solid block of that colour is the carrier.
    A flat canvas that happens to match the hint is still bounded by the
    region, so it cannot swallow the whole design.
    """
    width, height = image.size
    search = (
        (0, 0, width, height)
        if whole_canvas
        else _expand(_region_box(plan.region, width, height), 0.15, width, height)
    )
    if search[2] < 1 or search[3] < 1:
        return None

    # int32: a squared channel difference is up to 65025, which overflows
    # int16 and turns the distance into garbage.
    targets = np.array(_surface_colours(plan.surface), dtype=np.int32)
    rgba = np.asarray(_crop(image, search).convert("RGBA"), dtype=np.int32)
    rgb = rgba[:, :, :3]
    differences = rgb[:, :, None, :] - targets[None, None, :, :]
    distance = np.sqrt((differences**2).sum(axis=3)).min(axis=2)
    mask = (distance <= 60) & (rgba[:, :, 3] > 20)
    if int(mask.sum()) < 200 or int(mask.sum()) < int(mask.size * 0.005):
        return None

    rectangle = _largest_rectangle(mask)
    if rectangle is None:
        return None
    x0, y0, box_width, box_height = _trim_rectangle(mask, rectangle)
    if box_width < 40 or box_height < 20:
        return None
    x0, y0, box_width, box_height = _grow_rectangle(mask, (x0, y0, box_width, box_height))
    if box_width < 40 or box_height < 20:
        return None

    # Stay inside the surface: the text should not spill over its edge.
    inset_x = max(2, int(box_width * 0.04))
    inset_y = max(2, int(box_height * 0.04))
    return (
        search[0] + x0 + inset_x,
        search[1] + y0 + inset_y,
        max(1, box_width - 2 * inset_x),
        max(1, box_height - 2 * inset_y),
    )


def _surface_colours(surface: str) -> tuple[tuple[int, int, int], ...]:
    return SURFACE_COLOURS.get(surface, SURFACE_COLOURS["paper"])


def _surface_colour(surface: str) -> tuple[int, int, int]:
    return _surface_colours(surface)[0]


def _mean_colour(image: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int] | None:
    """The average visible colour of a box, ignoring transparent pixels."""
    if box[2] < 1 or box[3] < 1:
        return None
    pixels = np.asarray(_crop(image, box).convert("RGBA"), dtype=np.float32)
    visible = pixels[pixels[:, :, 3] > 20]
    if visible.size == 0:
        return None
    mean = visible[:, :3].mean(axis=0)
    return (int(mean[0]), int(mean[1]), int(mean[2]))


def _rgb(colour: str) -> tuple[int, int, int]:
    value = colour.lstrip("#")
    if len(value) != 6:
        return (0, 0, 0)
    try:
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    except ValueError:
        return (0, 0, 0)


def _luminance(colour: tuple[int, int, int]) -> float:
    return (0.299 * colour[0] + 0.587 * colour[1] + 0.114 * colour[2]) / 255


def _resolve_ink(
    plan: TextPlan,
    font_color: str,
    surface: tuple[int, int, int] | None,
) -> str:
    """The colour the words are drawn in, made legible on their surface.

    The model picks the ink; the compositor has the final say when the choice
    would disappear into the carrier, because a design whose text the OCR gate
    cannot read is a design that never ships.
    """
    if plan.ink == "accent":
        ink = accent_for(font_color)
    elif plan.ink == "light":
        ink = "#F7F3E8"
    elif plan.ink == "dark":
        ink = "#111111"
    else:
        ink = plan.ink

    if surface is not None and abs(_luminance(_rgb(ink)) - _luminance(surface)) < 0.32:
        return "#F7F3E8" if _luminance(surface) < 0.5 else "#111111"
    return ink


def _tinted(
    size: tuple[int, int],
    colour: tuple[int, int, int],
    mask: Image.Image,
    opacity: int = 255,
) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    solid = Image.new("RGBA", size, (*colour, opacity))
    layer.paste(solid, (0, 0), mask)
    return layer


def _offset(layer: Image.Image, dx: int, dy: int) -> Image.Image:
    result = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    result.paste(layer, (dx, dy), layer)
    return result


_STICKER_THRESHOLD = [0 if value <= 30 else 255 for value in range(256)]
_INSET_ALPHA = [int(value * 0.9) for value in range(256)]
# The fill of a painted word keeps a brush grain, but a light one: a 22%
# stipple made the letters read as a halftone screen from across the room.
_PAINT_GRAIN = [225 + value * 30 // 255 for value in range(256)]


def apply_material(
    overlay: Image.Image,
    method: str,
    ink: str,
    surface: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Apply the material of a text plan to a drawn text layer.

    Barriers are deliberately light: the OCR gate reads the raw render, so a
    texture may not eat the letters. Each material changes the edge, the
    shadow or the surround, not the glyphs themselves.
    """
    alpha = overlay.getchannel("A")
    if method == "sticker":
        mask = alpha.point(_STICKER_THRESHOLD)
        border = mask.filter(ImageFilter.MaxFilter(7))
        shadow = _offset(
            _tinted(overlay.size, (0, 0, 0), border.filter(ImageFilter.GaussianBlur(1.6)), 90),
            3,
            3,
        )
        white = _tinted(overlay.size, (255, 255, 255), border, 255)
        return Image.alpha_composite(Image.alpha_composite(shadow, white), overlay)

    if method == "neon":
        colour = _rgb(ink)
        wide = _tinted(overlay.size, colour, alpha.filter(ImageFilter.GaussianBlur(18)), 200)
        tight = _tinted(overlay.size, colour, alpha.filter(ImageFilter.GaussianBlur(6)), 240)
        return Image.alpha_composite(Image.alpha_composite(wide, tight), overlay)

    if method == "embroidery":
        # The bevel is the raised edge of the thread; the diagonal lines over
        # the fill are the stitches themselves. Both are light enough that the
        # OCR gate still reads the raw render.
        dark = _offset(_tinted(overlay.size, (0, 0, 0), alpha, 110), 1, 1)
        light = _offset(_tinted(overlay.size, (255, 255, 255), alpha, 110), -1, -1)
        width, height = overlay.size
        pattern = Image.new("L", overlay.size, 0)
        pattern_draw = ImageDraw.Draw(pattern)
        step = max(5, min(width, height) // 55)
        for x in range(-height, width + height, step):
            pattern_draw.line(
                [(x, 0), (x + height, height)],
                fill=190,
                width=max(2, step // 2),
            )
        stitches = _tinted(
            overlay.size,
            (255, 255, 255) if _luminance(_rgb(ink)) < 0.5 else (0, 0, 0),
            ImageChops.multiply(alpha, pattern),
            80,
        )
        base = Image.alpha_composite(dark, light)
        return Image.alpha_composite(Image.alpha_composite(base, overlay), stitches)

    if method == "carved":
        light = _offset(_tinted(overlay.size, (255, 255, 255), alpha, 150), -1, -1)
        dark = _offset(_tinted(overlay.size, (0, 0, 0), alpha, 160), 1, 1)
        inset = overlay.copy()
        inset.putalpha(alpha.point(_INSET_ALPHA))
        return Image.alpha_composite(Image.alpha_composite(light, dark), inset)

    if method == "chalk":
        rough = alpha.filter(ImageFilter.GaussianBlur(0.9))
        dust = _offset(_tinted(overlay.size, _rgb(ink), rough, 55), 1, 1)
        return Image.alpha_composite(dust, overlay)

    if method == "printed":
        shadow = _offset(_tinted(overlay.size, (0, 0, 0), alpha, 50), 1, 1)
        return Image.alpha_composite(shadow, overlay)

    if method == "painted":
        # Paint sinks into the surface: a darker bleed under the edge, and a
        # grain in the fill. The grain never drops below 200/255, so the ink
        # stays readable.
        colour = _rgb(ink)
        bleed_colour = (
            max(0, colour[0] - 40),
            max(0, colour[1] - 40),
            max(0, colour[2] - 40),
        )
        bleed = _tinted(
            overlay.size, bleed_colour, alpha.filter(ImageFilter.GaussianBlur(1.2)), 130
        )
        shadow = _offset(_tinted(overlay.size, (0, 0, 0), alpha, 60), 2, 2)
        grain = Image.effect_noise(overlay.size, 40).convert("L").point(_PAINT_GRAIN)
        grain_rgb = Image.merge("RGB", (grain, grain, grain))
        textured = ImageChops.multiply(overlay.convert("RGB"), grain_rgb).convert("RGBA")
        textured.putalpha(alpha)
        return Image.alpha_composite(Image.alpha_composite(shadow, bleed), textured)

    return overlay


def _draw_text_only(
    draw: ImageDraw.ImageDraw,
    layout: LayoutSpec,
    *,
    margin_x: int,
    text_width: int,
    height: int,
    force_outline: bool = False,
) -> None:
    """Draw a typography-only design in the middle of the canvas.

    There is no artwork to leave room for, so the headline sits above the
    middle of the canvas and the tagline below it.
    """
    treatment = layout.treatment
    if layout.headline_text:
        _draw_text(
            draw,
            layout.headline_text,
            color=layout.font_color,
            box=(
                margin_x,
                int(height * TEXT_ONLY_HEADLINE_TOP),
                text_width,
                int(height * TEXT_ONLY_HEADLINE_HEIGHT),
            ),
            family=layout.family,
            treatment=treatment,
            force_outline=force_outline,
        )
    if layout.tagline_text:
        _draw_text(
            draw,
            layout.tagline_text,
            color=layout.tagline_ink,
            box=(
                margin_x,
                int(height * TEXT_ONLY_TAGLINE_TOP),
                text_width,
                int(height * TEXT_ONLY_TAGLINE_HEIGHT),
            ),
            family=layout.tagline_family,
            treatment=layout.tagline_treatment,
            force_outline=force_outline,
        )

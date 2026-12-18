"""The art direction of a design.

Every DTF brief came out as the same flat vector clip-art, because the prompt
bolted a fixed tail onto whatever the model wrote in ``visual_style``. The art
direction is a closed vocabulary now: the model picks one of the presets, and
the preset brings its own prompt, its own palette, its own negative prompt and
its own type.

Two rules hold for every preset:

- a preset may not describe a surface. A paper texture would survive the DTF
  cutout as a grey rectangle and would wreck the despill, so the grain, the
  halftone and the cracked ink are applied as an overlay after the keying, on
  the artwork only.
- the background instruction comes last in the prompt, so a look that asks for
  something else cannot win over the white paper of a print-through product
  (issue #188).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from store_listing.orchestration.typography import family_for_voice, tagline_family_for_voice

__all__ = [
    "PRESETS",
    "PRESET_IDS",
    "Preset",
    "family_for",
    "forbids_lifelike",
    "negative_for",
    "palette_allows_magenta",
    "palette_names",
    "palette_phrase",
    "preset_catalog",
    "preset_for",
    "prompt_for",
    "tagline_family_for",
]


@dataclass(frozen=True)
class Preset:
    """One look a design can be drawn in."""

    id: str
    label: str
    # What the image model is told to draw.
    prompt: str
    # What the image model is told not to draw.
    negative: str
    # The colours of the look.
    palette: tuple[str, ...]
    # The type of the look: the family of the headline and of the tagline.
    headline_family: str
    tagline_family: str
    # The texture that is applied to the artwork after the keying: 'grain',
    # 'crackle' or nothing.
    texture: str | None = None
    # Whether to smooth small dot screens and specks out of the generated art
    # before the texture and the type go on. A halftone grid drawn by the
    # image model read as little squares, so every look is despeckled; a
    # 5 x 5 median removes the dots and keeps the bold shapes.
    despeckle: bool = True


# The looks. The type of a look stays in the same period as the art, and the
# expressive families go on the tagline, which the OCR gate only reports on.
PRESETS: Final[dict[str, Preset]] = {
    "vintage_screenprint": Preset(
        id="vintage_screenprint",
        label="Vintage screenprint",
        prompt=(
            "vintage screenprint, three flat spot colours, faded ink, slight "
            "registration offset, bold simple shapes, no gradients"
        ),
        negative="photorealistic, 3d render, glossy, smooth gradient, neon glow",
        palette=("#F2E8D5", "#C1502E", "#1F3050", "#E0A526"),
        headline_family="alfa_slab",
        tagline_family="bebas",
        texture="grain",
    ),
    "seventies_retro": Preset(
        id="seventies_retro",
        label="Seventies retro",
        prompt=(
            "1970s retro graphic, groovy wavy shapes, warm sunset palette, thick "
            "rounded linework, flat colour"
        ),
        negative="modern, minimal, corporate, 3d render, photorealistic",
        palette=("#E2703A", "#F2B233", "#7A8B4A", "#4A2C1A"),
        headline_family="bungee",
        tagline_family="pacifico",
    ),
    "halftone_comic": Preset(
        id="halftone_comic",
        label="Comic book",
        prompt=(
            "comic book illustration, heavy black ink, cross-hatched shading, bold "
            "linework, high contrast"
        ),
        negative=(
            "halftone dots, ben-day dots, dot screen, soft shading, pastel, "
            "photorealistic, gradient mesh, 3d render"
        ),
        palette=("#111111", "#FDF6E3", "#D6342C", "#FFC72C"),
        headline_family="anton",
        tagline_family="bebas",
        texture=None,
        despeckle=True,
    ),
    "riso_two_color": Preset(
        id="riso_two_color",
        label="Riso two colour",
        prompt=(
            "risograph print, two flat ink colours, slight offset misregistration, "
            "bold simple shapes"
        ),
        negative="full colour, photorealistic, smooth gradient, 3d render",
        palette=("#FF48B0", "#0078BF", "#FFF8E7"),
        headline_family="bebas",
        tagline_family="abril",
        texture="grain",
    ),
    "hand_inked_woodcut": Preset(
        id="hand_inked_woodcut",
        label="Hand inked woodcut",
        prompt=(
            "hand-inked linocut, bold black linework, cross hatching, carved shapes, flat colour"
        ),
        negative="digital vector, clean geometric, smooth gradient, 3d render",
        palette=("#1A1A1A", "#EFE6D5", "#2F4F3E"),
        headline_family="rye",
        tagline_family="bebas",
    ),
    "kawaii_flat": Preset(
        id="kawaii_flat",
        label="Kawaii flat",
        prompt=(
            "kawaii illustration, cute rounded shapes, thick uniform outline, pastel "
            "colours, simple flat"
        ),
        negative="gritty, realistic, detailed shading, dark, 3d render",
        palette=("#FF9EC4", "#7FD8BE", "#FFE29A", "#2B2B2B"),
        headline_family="bungee",
        tagline_family="pacifico",
    ),
    "art_nouveau": Preset(
        id="art_nouveau",
        label="Art nouveau",
        prompt=(
            "art nouveau illustration, flowing organic linework, ornamental border, "
            "muted jewel tones, flat colour"
        ),
        negative="modern, geometric, neon, 3d render, photorealistic",
        palette=("#9CAF88", "#6B2737", "#C9A227", "#F5EFE0"),
        headline_family="abril",
        tagline_family="bebas",
    ),
    "distressed_band_tee": Preset(
        id="distressed_band_tee",
        label="Distressed band tee",
        prompt=(
            "distressed vintage concert print graphic, cracked ink, heavy wear, "
            "high contrast, bold simple shapes"
        ),
        negative="clean vector, glossy, pastel, cute, 3d render",
        palette=("#2A2A2A", "#E8E1D5", "#8C1C13"),
        headline_family="anton",
        tagline_family="bebas",
        texture="crackle",
    ),
    "photorealistic": Preset(
        id="photorealistic",
        label="Photorealistic",
        prompt=(
            "lifelike photographic subject, real materials and lighting, sharp detail, "
            "natural colour"
        ),
        negative="cartoon, clip art, flat vector, cel shade, plastic toy look",
        palette=("#F5F0E6", "#2A2A2A", "#C4A574", "#4A6FA5"),
        headline_family="bebas",
        tagline_family="abril",
        texture=None,
    ),
    "3d": Preset(
        id="3d",
        label="3D",
        prompt=(
            "fully rendered 3D CGI subject, volumetric shading, clean geometry, studio lighting"
        ),
        negative="photorealistic photo, flat 2d vector, hand ink, noisy grain",
        palette=("#F5F0E6", "#1F3050", "#E0A526", "#C1502E"),
        headline_family="bebas",
        tagline_family="anton",
        texture=None,
    ),
    "2d": Preset(
        id="2d",
        label="2D",
        prompt=(
            "flat graphic illustration, clean print shapes, bold outlines, simple colour fills"
        ),
        negative="photorealistic, 3d render, glossy, depth of field, cinematic lighting",
        palette=("#F2E8D5", "#1F3050", "#C1502E", "#E0A526"),
        headline_family="bebas",
        tagline_family="anton",
        texture=None,
    ),
    "flat_3d": Preset(
        id="flat_3d",
        label="Flat 3D",
        prompt=(
            "soft cel-shaded stylized 3D, simple volumes, clean colour breaks, not a photograph"
        ),
        negative="photorealistic, noisy grain, hyper detailed skin pores, flat 2d clip art",
        palette=("#F5EFE0", "#2F4F3E", "#C9A227", "#6B2737"),
        headline_family="bungee",
        tagline_family="bebas",
        texture=None,
    ),
}

# The looks, in the order they are offered to the model.
PRESET_IDS: Final[tuple[str, ...]] = tuple(PRESETS)


def preset_for(name: str | None) -> Preset | None:
    """The look a brief named, or None when it named none we sell."""
    if not name:
        return None
    return PRESETS.get(name.strip().lower())


def preset_catalog() -> tuple[dict[str, str], ...]:
    """Id and label for every selectable style, for GraphQL and clients."""
    return tuple({"id": preset.id, "label": preset.label} for preset in PRESETS.values())


def prompt_for(preset: Preset | None) -> str:
    """What the image model is told about the look of the design."""
    return preset.prompt if preset else ""


def forbids_lifelike(preset: Preset | None) -> bool:
    """Whether this look tells the image model not to draw a lifelike picture.

    A personal brief that asks for a lifelike subject cannot wear a look whose
    negative forbids one. The positive prompt may name photorealism without
    forbidding it.
    """
    if preset is None:
        return False
    text = preset.negative.lower()
    return any(
        phrase in text
        for phrase in ("realistic", "photorealistic", "flat colour", "flat color", "flat spot")
    )


PALETTE_NAMES: Final[dict[str, str]] = {
    "#F2E8D5": "cream",
    "#C1502E": "rust",
    "#1F3050": "navy",
    "#E0A526": "gold",
    "#E2703A": "orange",
    "#F2B233": "gold",
    "#7A8B4A": "olive",
    "#4A2C1A": "brown",
    "#111111": "black",
    "#FDF6E3": "cream",
    "#D6342C": "red",
    "#FFC72C": "yellow",
    "#FF48B0": "pink",
    "#0078BF": "blue",
    "#FFF8E7": "cream",
    "#1A1A1A": "black",
    "#EFE6D5": "cream",
    "#2F4F3E": "forest green",
    "#FF9EC4": "pink",
    "#7FD8BE": "mint",
    "#FFE29A": "butter",
    "#2B2B2B": "charcoal",
    "#9CAF88": "sage",
    "#6B2737": "burgundy",
    "#C9A227": "gold",
    "#F5EFE0": "cream",
    "#2A2A2A": "charcoal",
    "#E8E1D5": "bone",
    "#8C1C13": "oxblood",
}


def palette_names(preset: Preset | None) -> tuple[str, ...]:
    """The colours of the look, as words the image model can follow."""
    if preset is None or not preset.palette:
        return ()
    names = [PALETTE_NAMES.get(colour.upper(), colour) for colour in preset.palette]
    return tuple(dict.fromkeys(names))


def palette_phrase(preset: Preset | None) -> str:
    """The colours of the look as a prompt phrase."""
    names = palette_names(preset)
    return "palette: " + ", ".join(names) if names else ""


def palette_allows_magenta(preset: Preset | None) -> bool:
    """Whether the look deliberately contains a pink/magenta colour."""
    if preset is None:
        return False
    for colour in preset.palette:
        value = colour.lstrip("#")
        if len(value) != 6:
            continue
        red = int(value[0:2], 16)
        green = int(value[2:4], 16)
        blue = int(value[4:6], 16)
        if red > 200 and blue > 120 and green < 180 and (red - green) > 40 and (blue - green) > 10:
            return True
    return False


def negative_for(preset: Preset | None, *, allow_surface: bool = False) -> str:
    """What the image model is told not to draw.

    The background is not on this list: the background instruction comes last
    in the prompt, so the magenta of a DTF render and the paper of a
    print-through product are never painted over (issue #188).

    ``allow_surface`` is for a design whose text lives on a carrier: the
    carrier is a surface in the picture, so the look must not forbid one
    (issue #246). The lettering is still forbidden: the carrier is blank.
    """
    parts = ["no paper texture", "no background texture"]
    if not allow_surface:
        parts.append("no surface")
    parts.append("no lettering")
    parts.append("no halftone dots, no Ben-Day dots, no dot screen")
    # A drawn garment survives the cutout as an outline around the subject.
    parts.append("no t-shirt, no shirt, no garment, no mockup")
    if allow_surface:
        # The carrier itself may be a sign; it has to stay blank. Naming the
        # lettered objects around it keeps a diner from growing a "DINER"
        # sign next to the blank one.
        parts.append("no lettering on signs, no menus with text, no shop signs with letters")
    if preset:
        parts.append(preset.negative)
    return ", ".join(parts)


def family_for(preset: Preset | None, voice: str | None) -> str:
    """The family the headline is drawn in.

    The look decides the family - the type has to be in the same period as
    the art - and the voice decides it when there is no look.
    """
    if preset:
        return preset.headline_family
    return family_for_voice(voice)


def tagline_family_for(preset: Preset | None, voice: str | None) -> str:
    """The family the tagline is drawn in."""
    if preset:
        return preset.tagline_family
    return tagline_family_for_voice(voice)

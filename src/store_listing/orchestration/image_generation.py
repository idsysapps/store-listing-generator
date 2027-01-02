"""Image generation from design briefs via ComfyUI + Flux Schnell on the DGX.

Leonardo.ai, the Ideogram text-routing workaround and the AWS Bedrock image
calls were removed in #111: the self-hosted DGX is the only generation path.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

from store_listing.orchestration.art_direction import (
    negative_for,
    palette_allows_magenta,
    palette_phrase,
    preset_for,
    prompt_for,
)
from store_listing.orchestration.chroma_key import (
    backdrop_key_colour,
    clear_edge_plate,
    key_out_background,
    magenta_share,
)
from store_listing.orchestration.comfyui_client import ComfyUIClient, ComfyUIError
from store_listing.orchestration.content_scope import (
    EXCLUDED_IMAGE_TERMS,
    PERSON_CONSTRAINT,
    content_rejection,
)
from store_listing.orchestration.copy_modes import (
    NO_TEXT,
    isolated_motif_scene,
    scene_fills_print_area,
)
from store_listing.orchestration.design_briefs import DesignBrief
from store_listing.orchestration.design_palette import (
    BRIGHT_NEGATIVE,
    bright_look,
    colour_phrase,
    palette_for,
    readable_ink,
    uses_bright_palette,
    without_spot_colours,
)
from store_listing.orchestration.design_silhouettes import silhouette_for
from store_listing.orchestration.design_templates import (
    FULL_BLEED_COMPOSITIONS,
    canvas_size,
    composition_for,
    resolve_template,
)
from store_listing.orchestration.personal_design import (
    arrangement_line,
    fetch_reference,
    graphic_prompt,
)
from store_listing.orchestration.scene_cleanup import scene_shows_people, without_backdrop
from store_listing.orchestration.scene_text import strip_lettering, with_plain_clock_faces

logger = logging.getLogger(__name__)

PRODUCT_TYPE_CONTEXT: dict[str, str] = {
    # dtf_apparel is the one product whose background is removed, so it is
    # rendered on a flat saturated magenta that can be keyed out exactly.
    # A dark background does not work: the background removal then fills the
    # enclosed counters of letters like O, R and A instead of cutting them out.
    # Magenta also keeps white artwork and white text visible. See issue #111.
    #
    # The composition is not described here: it belongs to the template, so
    # the prompt does not ask for a centred object every time (issue #238).
    "dtf_apparel": (
        "screen-printed apparel graphic, bold outlines, flat colors, DTF transfer "
        "print, no sticker border, no printed background"
    ),
    # These are printed full-bleed, so their background is kept and has to be
    # white - it becomes the paper.
    "sublimation": "full-color sublimation print, seamless edges, vibrant colors",
    "sticker_vinyl": "sticker decal, clean cut lines, bold outlines",
}

# The background of the artwork, per product type. It is the last instruction
# of the prompt: a visual style that asks for a black background must not win
# over the white paper a print-through product is printed on (issue #188).
BACKGROUND_INSTRUCTIONS: dict[str, str] = {
    "dtf_apparel": (
        "isolated on a solid pure magenta background, plain magenta backdrop, "
        "chroma key background, uniform flat magenta color"
    ),
    "sublimation": "isolated on a solid pure white background, plain white backdrop",
    "sticker_vinyl": "isolated on a solid pure white background, plain white backdrop",
}

# Every product is printed as artwork, never as a photo of a printed product.
# A lockup whose scene is only the layout instruction has no subject. The
# image model then draws the blank the words sit around.
_LAYOUT_ONLY_SCENES: tuple[str, ...] = (
    "one flat icon",
    "a horizontal row of flat icons",
    "one or two flat shapes",
)
_GARMENT_WORDS: frozenset[str] = frozenset(
    {"t-shirt", "tee", "shirt", "hoodie", "sweatshirt", "tank"}
)


def scene_is_layout_only(scene: str) -> bool:
    """Whether the scene names a layout and not a subject."""
    return scene.lower().strip().startswith(_LAYOUT_ONLY_SCENES)


def subject_without_garment(concept: str) -> str:
    """The concept with the blank taken out, so the picture is not a shirt."""
    kept = [word for word in concept.split() if word.strip(".,").lower() not in _GARMENT_WORDS]
    return " ".join(kept)


NO_MOCKUP = (
    "no product mockup, no garment, no bag, no tote bag, no pouch, no shirt, no hoodie, "
    "no mug, no tumbler, no phone case, no pillow, no blanket, no sticker sheet, "
    "no photo of a printed item"
)

# The designs should be crisp and clear. The image model used to draw a
# halftone or a dot screen even when the look did not ask for one; naming the
# texture as unwanted is the only chance the prompt has to keep it out. The
# deterministic screen is gone and the comic look is despeckled.
CLEAN_PRINT = (
    "crisp clean artwork, smooth flat colours, no halftone dots, no Ben-Day dots, "
    "no dot screen, no visible print grid"
)

# The carrier is a surface the compositor has to find again. Naming its colour
# and material in the prompt makes the image model draw a large flat area the
# surface palette can match; the plan's description alone was too loose
# (issue #246).
SURFACE_PROMPTS: dict[str, str] = {
    "paper": "a large flat cream paper surface",
    "kraft": "a large flat tan kraft-paper surface",
    "wood": "a large flat warm brown wooden surface",
    "chalkboard": "a large flat dark charcoal chalkboard surface",
    "metal": "a large flat light grey metal surface",
    "stone": "a large flat pale grey stone surface",
    "fabric": "a large flat cream fabric surface",
    "glass": "a large flat pale blue glass surface",
    "red": "a large flat deep red printed surface",
    "none": "",
}

# The image is the graphic that gets printed, not the thing it is printed on.
# A scene that names the product - a trick-or-treat bag, a hoodie - makes the
# model draw the product (issue #195).
DESIGN_ONLY = "print artwork only, the graphic that gets printed, not the object it is printed on"

# What the retry asks for when the artwork came back as a product.
# The pictured objects stay: a mug, a clock, or a tool can be the design.
ARTWORK_RETRY_HINT = (
    "Draw the pictured graphic alone, isolated on magenta. Keep the same "
    "subject, objects, and people. No bag, no tote, no pouch, no garment, "
    "no shirt, no mockup, no product photo."
)

# The same retry for a DTF scene. Qwen runs at cfg 1 and draws the products a
# prohibition names, so this hint only says what to draw. The scene's own
# prompt already carries the person guidance when the scene shows people.
DTF_SCENE_RETRY_HINT = (
    "Keep the same subject and draw only that as a standalone illustration, "
    "with empty magenta space on every side."
)

# What a DTF scene without a silhouette is drawn as (issue #427). Naming
# apparel, a transfer or a list of products made Qwen draw those products.
DTF_SCENE_OPENING = (
    "A standalone illustration of only this subject, floating on a solid pure magenta field"
)
DTF_SCENE_CONTEXT = "bold outlines, flat colors"

# Art-only layouts. A single subject is drawn once: the repeating layouts
# turned one pair of clocks into a sheet of them.
DTF_SCENE_COMPOSITIONS = (
    "The whole subject is visible with a wide margin of empty magenta on every side.",
    "The whole subject is visible in a balanced arrangement, with empty magenta on every side.",
    "The whole subject is visible in a loose arrangement, with empty magenta on every side.",
    "The whole subject is visible in a compact arrangement, with empty magenta on every side.",
)

# The artwork must not carry words: the text of the design is drawn on it
# afterwards, with a font (issue #208).
NO_LETTERING_RETRY_HINT = (
    "No lettering: no signs, no titles, no sentences, no handwriting, no digits and no labels."
)

# The product types whose background is printed as-is and is therefore white.
WHITE_BACKGROUND_PRODUCTS = frozenset({"sublimation", "sticker_vinyl"})

DEFAULT_FONT_COLOR = "#000000"
LIGHT_INK = "#F2E8D5"
_DARK_GARMENT_WORDS = (
    "black",
    "jet black",
    "dark heather",
    "dark",
    "charcoal",
    "navy",
    "graphite",
    "midnight",
)


def is_dark_garment(colour: str | None) -> bool:
    """Whether the published garment is dark enough to supply the black areas."""
    value = (colour or "").strip().lower()
    return any(word in value for word in _DARK_GARMENT_WORDS)


def _is_dark_colour(colour: str) -> bool:
    digits = colour.lstrip("#")
    if len(digits) != 6:
        return False
    try:
        red, green, blue = (int(digits[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return False
    return 0.299 * red + 0.587 * green + 0.114 * blue < 110


@dataclass
class ImageResult:
    image_bytes: bytes | None
    prompt: str
    error: str | None = None
    raw_bytes: bytes | None = None
    background_removed: bool = False


class PromptBuildError(ValueError):
    """The brief cannot be turned into an image prompt."""


def _scene_for_prompt(brief: DesignBrief) -> str | None:
    """The visual scene description of the brief, or None when it has none.

    The concept is deliberately not used as a fallback. A concept names the
    design idea - "Trick or Treat Bag with Candy Scatter" - and sending it
    to the image model draws the bag instead of the design (issue #195).

    The scene is stripped of any words it asks the model to spell: the image
    model cannot spell, so a quoted punchline comes back misspelled (issue
    #208). The text of the design is drawn on the artwork afterwards.
    """
    scene = strip_lettering((brief.scene_description or "").strip())
    return scene or None


def _feedback_section(brief: DesignBrief) -> str:
    if not brief.regeneration_feedback:
        return ""
    return f" {brief.regeneration_feedback}."


def _is_near_white(colour: str) -> bool:
    """True for a white or near-white hex colour."""
    digits = colour.lstrip("#")
    if len(digits) != 6:
        return False
    try:
        channels = [int(digits[index : index + 2], 16) for index in (0, 2, 4)]
    except ValueError:
        return False
    return min(channels) >= 200


def font_colour(brief: DesignBrief) -> str:
    """The colour the headline and the tagline are drawn in.

    White text is fine on the magenta background of a dtf_apparel brief - that
    background is removed before printing. On the white background of the
    print-through product types it would be invisible, so it is corrected here.
    Briefs written before the backgrounds changed can still carry one.

    A sellable DTF design letters in colour. Black, white, a colour name and
    an ink that disappears into the garment become the lead ink of its
    palette (issue #422).
    """
    if uses_bright_palette(brief):
        palette = palette_for(brief)
        return readable_ink(brief.font_color, palette) or palette.inks[0]
    colour = brief.font_color or DEFAULT_FONT_COLOR
    if is_dark_garment(brief.garment_color) and _is_dark_colour(colour):
        logger.warning(
            "Brief %r has a dark font colour on the dark garment %s",
            brief.concept,
            brief.garment_color,
        )
        return LIGHT_INK
    if brief.product_type in WHITE_BACKGROUND_PRODUCTS and _is_near_white(colour):
        logger.warning("Brief %r has a near-white font colour on a white background", brief.concept)
        return DEFAULT_FONT_COLOR
    return colour


def _picture_preset(brief: DesignBrief):
    """The look sent to the image model.

    Personal briefs apply the look in ``_personal_prompt`` so a house negative
    cannot forbid a lifelike subject the customer asked for.
    """
    if brief.personal_use:
        return None
    return preset_for(brief.style_preset)


def _is_dtf_scene(brief: DesignBrief) -> bool:
    """A sellable DTF brief whose scene is the whole picture."""
    return (
        brief.product_type == "dtf_apparel"
        and not brief.personal_use
        and silhouette_for(getattr(brief, "silhouette", None)) is None
    )


def artwork_retry_hint(brief: DesignBrief) -> str:
    """What the next draw is told after the artwork came back as a product."""
    return DTF_SCENE_RETRY_HINT if _is_dtf_scene(brief) else ARTWORK_RETRY_HINT


def _bright_look(brief: DesignBrief) -> str | None:
    """The linework of a sellable DTF design drawn in its bright palette."""
    if not uses_bright_palette(brief):
        return None
    silhouette = silhouette_for(getattr(brief, "silhouette", None))
    return bright_look(brief.style_preset, silhouette=silhouette is not None)


def build_flux_prompt(brief: DesignBrief) -> str:
    """Build the Flux prompt for a brief, folding the template in.

    The prompt carries the artwork only. The headline and the tagline are
    composited onto the artwork afterwards, because the model cannot spell
    (issue #187) and because a colour in a prompt is not a colour.

    The composition belongs to the template, not to this function: a template
    asks for a scene, a pattern, a tower or a roundel, and says where the text
    goes. A design whose text is the whole design is not sent to the model.
    """
    scope_reason = content_rejection(
        ("concept", brief.concept),
        ("headline", brief.headline_text),
        ("tagline", brief.tagline_text),
        ("kicker", brief.kicker_text),
        ("subtitle", brief.subtitle_text),
        ("footer", brief.footer_text),
        ("scene", brief.scene_description),
        ("audience", brief.audience),
    )
    if scope_reason is not None:
        raise PromptBuildError(scope_reason)

    product_context = PRODUCT_TYPE_CONTEXT.get(brief.product_type, "print-ready design")
    background = BACKGROUND_INSTRUCTIONS.get(brief.product_type, "plain background")
    feedback = _feedback_section(brief)
    template_id = resolve_template(
        brief.layout_type or "full_bleed", brief.headline_text, brief.tagline_text
    )
    silhouette = silhouette_for(getattr(brief, "silhouette", None))

    if template_id == "text_only":
        raise PromptBuildError("a text_only brief is drawn without the image model")

    scene = _scene_for_prompt(brief)
    if not scene:
        raise PromptBuildError("the brief has no scene_description")
    dtf_scene = _is_dtf_scene(brief)
    if dtf_scene:
        scene = without_backdrop(scene)
    if (
        brief.product_type == "dtf_apparel"
        and scene_fills_print_area(scene)
        and not brief.personal_use
    ):
        scene = isolated_motif_scene(scene)
    bright = _bright_look(brief)
    if bright is not None:
        scene = without_spot_colours(scene)
    if not brief.personal_use and not getattr(brief, "label_plates", ()):
        scene = with_plain_clock_faces(scene)

    if template_id == "full_bleed" and brief.headline_text:
        logger.warning(
            "Brief has an art-only layout but a headline (%r) - rendering without text",
            brief.headline_text,
        )

    parts: list[str] = []

    if brief.personal_use:
        parts.append(
            "Print-ready graphic of the subject only, isolated on a solid pure "
            "magenta field. No park, no sky, no ground, no backdrop, no full scene. "
            "The magenta is only the empty key."
        )
        parts.append(f"The concept stays intact: {scene}.")
    elif silhouette is not None:
        # Flux Schnell ignores the negative prompt at cfg 1, and "on the garment"
        # makes it draw a person wearing the graphic. The positive prompt has
        # to say the picture is a flat graphic on magenta.
        parts.append(
            "A single flat graphic centered on a solid pure magenta field. "
            "No person, no body, no face, no hands, no clothing, no fabric, "
            "no collar, no sleeves, no mockup, no product photo."
        )
    parts.append(f"{DTF_SCENE_OPENING if dtf_scene else DESIGN_ONLY}: {scene}.")
    if silhouette is not None and silhouette.id == "pun_frame":
        parts.append(
            "The picture is the object the words name. "
            "Draw that object. Do not draw a body or a garment."
        )
    if silhouette is not None and silhouette.id == "icon_wreath":
        parts.append("Draw the objects in a ring and leave the centre empty.")
    if silhouette is not None and scene_is_layout_only(scene):
        subject = subject_without_garment(brief.concept)
        if subject:
            parts.append(
                f"The subject is {subject}. Draw that subject. "
                "Do not draw a shirt, a hoodie, or any garment."
            )
    if silhouette is None and (
        not dtf_scene or scene_shows_people(f"{scene}. {brief.regeneration_feedback or ''}")
    ):
        # A flat graphic is told not to draw a person. A scene may include one,
        # and then the person has to be specific. Qwen reads the condition as
        # a request, so a DTF scene of objects does not get it.
        parts.append(PERSON_CONSTRAINT)
    plates = getattr(brief, "label_plates", ())
    if plates:
        count = sum(len(plate.marks) for plate in plates)
        parts.append(
            f"The picture has {count} blank controls and no readable marks on them: "
            "no digits, no letters, no symbols."
        )
    # The look of the design is a preset, not the free text of the brief: free
    # text made every design come out as the same flat vector clip-art
    # (issue #227). A brief that was written before the presets existed keeps
    # its own style.
    preset = _picture_preset(brief)
    look_parts = [text for text in (prompt_for(preset), palette_phrase(preset)) if text]
    if bright is not None:
        look_parts = [bright, colour_phrase(brief)]
    elif preset is None and brief.visual_style and not brief.personal_use:
        # The free style is only for briefs written before the presets. A
        # preset decides the look; letting the free text through made every
        # design the same flat clip-art (issue #227).
        look_parts.append(without_backdrop(brief.visual_style) if dtf_scene else brief.visual_style)
    look = ", ".join(look_parts)
    if silhouette is not None and bright is not None:
        context = "flat vector graphic, no photo"
    elif silhouette is not None and not brief.personal_use:
        context = "flat vector graphic, spot colours, no photo"
    else:
        context = product_context
    if dtf_scene:
        parts.append(f"{look}, {DTF_SCENE_CONTEXT}." if look else f"{DTF_SCENE_CONTEXT}.")
        if is_dark_garment(brief.garment_color):
            parts.append("Draw the design in bright, light colours with luminous fills.")
    else:
        parts.append(f"{look}, {context}, {NO_MOCKUP}." if look else f"{context}, {NO_MOCKUP}.")
    if brief.product_type == "dtf_apparel" and silhouette is None and not dtf_scene:
        # The magenta backdrop is a key, not printed. The design itself must
        # not paint a backdrop behind the subject (issue #288).
        parts.append(
            "Isolated on magenta: no printed background, no backdrop, no scene "
            "behind the subject; unprinted areas stay empty."
        )
        parts.append("The magenta is only the empty key backdrop, never a colour in the artwork.")
        if is_dark_garment(brief.garment_color):
            parts.append(
                "Draw the design in light cream/white highlights and lines; do not "
                "fill large areas with black. Do not paint a black or dark "
                "background: the only background is the magenta key."
            )

    if template_id == "full_bleed":
        parts.append("Do not include any text or lettering: no text, no lettering, no words.")
        if brief.copy_mode == NO_TEXT:
            parts.append("The illustration alone carries the idea; no words are needed.")
    else:
        parts.append("Print artwork without any lettering: no text, no words, no watermark.")

    parts.append(f"{CLEAN_PRINT}." if dtf_scene else CLEAN_PRINT)

    # The composition of the template, including the space the text needs. It
    # replaced the fixed "compact centered composition" that made every design
    # an object in the middle (issue #238). A commercial silhouette replaces
    # that composition with its own picture.
    if silhouette is not None and silhouette.composition:
        composition = silhouette.composition
    else:
        composition = composition_for(template_id, brief.concept)
    if dtf_scene and composition in FULL_BLEED_COMPOSITIONS:
        composition = DTF_SCENE_COMPOSITIONS[FULL_BLEED_COMPOSITIONS.index(composition)]
    elif brief.product_type == "dtf_apparel" and silhouette is None:
        # The template's "edge to edge" is a printed background on a DTF
        # shirt. Keep the subject and the text zone, not the plate (issue
        # #288).
        composition = (
            composition.replace(
                "the artwork fills the whole canvas edge to edge",
                "the subject is isolated on magenta; unprinted areas stay empty",
            )
            .replace(
                "covers the whole canvas edge to edge",
                "is isolated on magenta; unprinted areas stay empty",
            )
            .replace(
                "a wide full-bleed scene that fills the canvas edge to edge, no border and no empty margin",
                "the subject is isolated on magenta; unprinted areas stay empty",
            )
            .replace(
                "the subject cropped by the frame and filling the whole canvas, no border and no empty margin",
                "the subject is isolated on magenta; unprinted areas stay empty",
            )
            .replace(
                "an all-over repeating pattern that covers the whole canvas edge to edge, "
                "no border and no empty margin",
                "an all-over pattern of isolated motifs, with empty unprinted space between them",
            )
            .replace(
                "the motif repeated and scattered across the whole canvas edge to edge, "
                "no border and no empty margin",
                "isolated motifs scattered on magenta; unprinted areas stay empty",
            )
        )
    carrier = brief.text_plan is not None and brief.text_plan.needs_carrier
    if carrier:
        # The clear band the template reserved for type now holds the carrier
        # the brief wrote into the scene. The compositor finds that object and
        # draws the words on it (issue #246). The band is no longer empty, so
        # the composition must not call it empty.
        composition = (
            composition.replace("clear empty band", "clear band")
            .replace("clear and empty", "clear")
            .replace("plain background only", "only the blank carrier described above")
        )
        parts.append("The blank carrier is part of the illustration and has no lettering on it.")
        parts.append("Do not add any other sign, menu, billboard or label with writing.")
        surface = SURFACE_PROMPTS.get(brief.text_plan.surface if brief.text_plan else "", "")
        if surface:
            parts.append(f"The blank carrier is {surface}, one solid colour, no lettering.")
        if brief.text_plan and brief.text_plan.carrier_description:
            parts.append(f"The blank carrier: {brief.text_plan.carrier_description}.")
    parts.append(composition)

    # The background comes last so that it survives a visual style that asks
    # for something else (issue #188).
    parts.append(f"{background}.")
    if silhouette is not None:
        parts.append(
            "The frame outside the icon is the magenta key. "
            "The whole frame outside the graphic is solid pure magenta. "
            "No person, no clothing, no fabric, no collar, no sleeves."
        )

    if feedback:
        parts.append(feedback.strip())

    return " ".join(parts)


def build_negative_prompt(brief: DesignBrief) -> str:
    """What the image model is told not to draw.

    The negative prompt keeps the look of the design and keeps the paper
    clean: a texture that is painted on the background would survive the DTF
    cutout as a grey rectangle and would wreck the despill (issue #227).

    A planned carrier is a surface in the picture, so the look must not
    forbid one; the carrier is still blank, so lettering stays forbidden
    (issue #246).
    """
    allow_surface = brief.text_plan is not None and brief.text_plan.needs_carrier
    preset = _picture_preset(brief)
    if _bright_look(brief) is not None:
        preset = replace(preset, negative=BRIGHT_NEGATIVE, palette=()) if preset else None
    negative = negative_for(preset, allow_surface=allow_surface)
    if preset is None and _bright_look(brief) is not None:
        negative += f", {BRIGHT_NEGATIVE}"
    if brief.product_type == "dtf_apparel":
        negative += (
            ", no background, no backdrop, no printed background, no solid "
            "background, no sticker border, no white outline, no rectangular "
            "background"
        )
        if not palette_allows_magenta(preset):
            negative += ", no hot pink, no magenta in the artwork"
        if is_dark_garment(brief.garment_color):
            negative += ", no large black fill, no black background"
    return f"{negative}, {EXCLUDED_IMAGE_TERMS}"


def _personal_prompt(brief: DesignBrief, seed: int | None) -> str:
    """The researched graphic, arranged again for this seed."""
    from store_listing.orchestration.art_direction import forbids_lifelike

    preset = preset_for(brief.style_preset)
    style = prompt_for(preset)
    concept = f"{brief.concept or ''} {brief.scene_description or ''}".lower()
    # A flat shop look must not fight a lifelike personal subject (issue #397).
    if preset is not None and forbids_lifelike(preset) and "lifelike" in concept:
        style = ""
    if brief.design_subjects:
        # Lettering is composited later; the image model must not spell (issue #395).
        return graphic_prompt(
            subjects=brief.design_subjects,
            lettering=None,
            arrangement=arrangement_line(0 if seed is None else seed),
            facts=brief.design_facts,
            leave_text_blank=True,
            style=style,
        )
    base = (brief.scene_description or "").strip()
    if not base or not style:
        return base
    return f"{base} {style}"


def _reference_bytes(urls: tuple[str, ...]) -> list[bytes]:
    images: list[bytes] = []
    for url in urls[:6]:
        data = fetch_reference(url)
        if data is not None:
            images.append(data)
    return images


def _progress_tick(
    on_progress: Callable[[str], None] | None, phase: str
) -> Callable[[], None] | None:
    if on_progress is None:
        return None

    def tick() -> None:
        on_progress(phase)

    return tick


def generate_image(
    brief: DesignBrief,
    *,
    comfyui_client: ComfyUIClient,
    seed: int | None = None,
    extra_prompt: str = "",
    on_progress: Callable[[str], None] | None = None,
) -> ImageResult:
    """Generate an image for a brief on the DGX.

    A personal brief is drawn by Qwen-Image 2.1 by default, or by FLUX.2 dev when
    the brief asks for it, from the researched graphic (and reference photos for
    FLUX.2). A sellable DTF brief is also drawn by Qwen. Sublimation stays on
    Flux Schnell. A failed Qwen render is not sent to Schnell.

    ``dtf_apparel`` briefs get their background removed with BiRefNet on the DGX;
    the original render is kept in ``raw_bytes``. Failures never raise - they are
    reported through ``ImageResult.error``.
    """
    from store_listing.orchestration.personal_image_models import (
        FLUX2_DEV,
        normalize_personal_image_model,
    )

    try:
        if brief.personal_use:
            prompt = _personal_prompt(brief, seed)
            if not prompt:
                raise PromptBuildError("the brief has no scene_description")
        else:
            prompt = build_flux_prompt(brief)
    except PromptBuildError as error:
        logger.warning("Cannot build an image prompt for the brief: %s", error)
        return ImageResult(image_bytes=None, prompt="", error=str(error))

    if extra_prompt:
        prompt = f"{prompt} {extra_prompt}"
    negative_prompt = build_negative_prompt(brief)
    template_id = resolve_template(
        brief.layout_type or "full_bleed", brief.headline_text, brief.tagline_text
    )
    width, height = canvas_size(template_id)
    sampling = _progress_tick(on_progress, "sampling")
    if on_progress is not None:
        on_progress("sampling")
    try:
        if brief.personal_use:
            model = normalize_personal_image_model(brief.image_model)
            if model == FLUX2_DEV:
                result = comfyui_client.generate_flux2_image(
                    prompt=prompt,
                    reference_images=_reference_bytes(brief.reference_urls),
                    seed=seed,
                    on_tick=sampling,
                )
            else:
                result = comfyui_client.generate_qwen_image(
                    prompt=prompt,
                    reference_images=_reference_bytes(brief.reference_urls),
                    seed=seed,
                    width=width,
                    height=height,
                    on_tick=sampling,
                )
        elif brief.product_type == "dtf_apparel":
            # Schnell ignores the negative prompt at cfg 1, so a sellable
            # shirt icon is drawn by Qwen. There is no Schnell fallback.
            result = comfyui_client.generate_qwen_image(
                prompt=prompt,
                seed=seed,
                width=width,
                height=height,
                negative_prompt=negative_prompt,
                on_tick=sampling,
            )
        else:
            result = comfyui_client.generate_image(
                prompt=prompt,
                seed=seed,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                on_tick=sampling,
            )
    except ComfyUIError as e:
        logger.warning("ComfyUI image generation failed: %s", e)
        return ImageResult(image_bytes=None, prompt=prompt, error=str(e))

    if result.image_bytes is None:
        error = result.error or "ComfyUI returned no image"
        logger.warning("ComfyUI image generation failed: %s", error)
        return ImageResult(image_bytes=None, prompt=prompt, error=error)

    raw_bytes = result.image_bytes
    image_bytes = raw_bytes
    background_removed = False

    if brief.product_type == "dtf_apparel":
        # BiRefNet treats a worn shirt as the subject and either keeps the
        # person or throws the drawing away. A real print is mostly magenta;
        # a mockup is not. Silhouette briefs then key magenta locally.
        try:
            share = magenta_share(raw_bytes)
        except OSError as e:
            if brief.silhouette:
                logger.warning("Cannot measure the magenta backdrop: %s", e)
                return ImageResult(
                    image_bytes=None, prompt=prompt, raw_bytes=raw_bytes, error=str(e)
                )
            logger.warning("Cannot measure the magenta backdrop: %s", e)
            share = None
        if share is not None and share < 0.42:
            logger.warning(
                "DTF render is a mockup (magenta share %.2f), rejecting it",
                share,
            )
            return ImageResult(
                image_bytes=None,
                prompt=prompt,
                raw_bytes=raw_bytes,
                error=(
                    "the image is a product photo: the magenta backdrop covers "
                    f"only {share:.0%} of the frame"
                ),
            )

    if brief.silhouette and brief.product_type == "dtf_apparel":
        try:
            image_bytes = clear_edge_plate(
                key_out_background(raw_bytes, key_colour=backdrop_key_colour(raw_bytes))
            )
        except OSError as e:
            logger.warning("Magenta key failed, returning raw image: %s", e)
        else:
            background_removed = True
        return ImageResult(
            image_bytes=image_bytes,
            prompt=prompt,
            raw_bytes=raw_bytes,
            background_removed=background_removed,
        )

    if brief.product_type == "dtf_apparel":
        cutting = _progress_tick(on_progress, "cutting")
        if on_progress is not None:
            on_progress("cutting")
        try:
            transparent = comfyui_client.remove_background(raw_bytes, on_tick=cutting)
        except ComfyUIError as e:
            logger.warning("Background removal failed, returning raw image: %s", e)
        else:
            if transparent.image_bytes is not None:
                image_bytes = transparent.image_bytes
                background_removed = True
            else:
                logger.warning(
                    "Background removal returned no image, returning raw image: %s",
                    transparent.error,
                )

    return ImageResult(
        image_bytes=image_bytes,
        prompt=prompt,
        raw_bytes=raw_bytes,
        background_removed=background_removed,
    )

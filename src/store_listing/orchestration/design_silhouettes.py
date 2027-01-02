"""Commercial shirt silhouettes.

A template says where a headline and a tagline sit. These references are a
different decision: a stack of mixed type, a badge, a crest, a flat icon, an
arched wordmark, or a row of icons. The model writes original lines for the
slot it is given. The batch stores the slot afterwards, so a brief cannot
skip the look.

Letters stay in fonts. A silhouette with a picture tells Flux what to draw
and still forbids letters and a backdrop.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from store_listing.orchestration.art_direction import family_for, preset_for
from store_listing.orchestration.copy_modes import CAPTION, NO_TEXT
from store_listing.orchestration.design_palette import palette_for, uses_bright_palette
from store_listing.orchestration.text_compositor import DrawnRole

logger = logging.getLogger(__name__)

__all__ = [
    "PICTORIAL_SILHOUETTES",
    "SILHOUETTES",
    "SILHOUETTE_IDS",
    "TYPE_LED_SILHOUETTES",
    "DesignSilhouette",
    "RoleSpec",
    "apply_silhouette",
    "assign_batch_silhouettes",
    "drawn_roles",
    "missing_required_lines",
    "plan_silhouette_slots",
    "reading_order",
    "rendered_visual_style",
    "reserve_observance_drawing",
    "silhouette_for",
    "silhouette_rules",
    "slot_shape",
]


@dataclass(frozen=True)
class RoleSpec:
    """One line of a silhouette, before a brief fills in the words."""

    field: str
    family: str
    uppercase: bool
    color_slot: int
    region: str
    arc: str | None = None
    rule: str | None = None
    tracking: float = 0.04
    max_words: int = 4
    outline: bool = False
    # A drawn mark instead of a line of type. "loading_bar" is the striped
    # progress capsule. The text fields are ignored for a mark.
    graphic: str | None = None
    graphic_slot: int = 2
    max_font_size: int | None = None
    # A required line is part of the lockup. A null value leaves the shirt
    # unfinished, so the brief is dropped instead of printed.
    required: bool = False


@dataclass(frozen=True)
class DesignSilhouette:
    """One commercial layout."""

    id: str
    label: str
    copy_mode: str
    layout_type: str
    style_preset: str
    roles: tuple[RoleSpec, ...] = ()
    composition: str = ""
    # Space the picture must leave empty so the type has shirt to sit on.
    keep_out: str = ""
    # How the model should shape the copy for this slot.
    copy_shape: str = ""
    # Role fields in the order a person reads the shirt. Empty uses role order.
    reading: tuple[str, ...] = ()


_ISOLATED = "isolated shapes, no letters, no backdrop"
_FLAT_ICON = f"one flat icon in full colour, {_ISOLATED}"

# Sellable batches are type-led lockups. A batch may keep two pictorial
# shirts. Scene looks stay defined for a later personal use and are not
# rotated into the catalog.
TYPE_LED_SILHOUETTES: Final[tuple[str, ...]] = (
    "vintage_stack",
    "collegiate_arch",
    "dictionary",
    "band_crest",
)
PICTORIAL_SILHOUETTES: Final[tuple[str, ...]] = (
    "icon_row",
    "market_label",
    "retro_badge",
    "pun_frame",
    "icon_wreath",
)

SILHOUETTES: Final[dict[str, DesignSilhouette]] = {
    "vintage_stack": DesignSilhouette(
        id="vintage_stack",
        label="Vintage type stack",
        copy_mode=CAPTION,
        layout_type="text_only",
        style_preset="vintage_screenprint",
        copy_shape=(
            "three original lines and no picture: kicker_text is 2-4 short tracked "
            "words, headline_text is one script word, tagline_text is 1-3 block words"
        ),
        roles=(
            RoleSpec(
                "kicker",
                "bebas",
                True,
                1,
                "stack_kicker",
                rule="straight",
                tracking=0.08,
                max_words=4,
            ),
            RoleSpec(
                "headline",
                "pacifico",
                False,
                3,
                "stack_script",
                tracking=0.0,
                max_words=2,
            ),
            RoleSpec(
                "tagline",
                "anton",
                True,
                0,
                "stack_closer",
                tracking=0.03,
                max_words=3,
            ),
        ),
    ),
    "retro_badge": DesignSilhouette(
        id="retro_badge",
        label="Retro badge",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="seventies_retro",
        composition=(
            "one flat icon in full colour under one thin rainbow "
            "arch and below a clear horizontal centre band, the arch is a stroke "
            f"and not a filled plate, {_ISOLATED}"
        ),
        keep_out="leave a clear horizontal band across the centre unprinted",
        copy_shape=(
            "kicker_text is a short script line of 2-4 words, headline_text is one "
            "block word, tagline_text is a short script line of 1-3 words, and the "
            "scene is the character cluster only"
        ),
        roles=(
            RoleSpec("kicker", "pacifico", False, 0, "top", tracking=0.0, max_words=4),
            RoleSpec(
                "headline",
                "bungee",
                True,
                3,
                "centre_band",
                tracking=0.04,
                max_words=2,
                outline=True,
            ),
            RoleSpec("tagline", "pacifico", False, 1, "bottom", tracking=0.0, max_words=3),
        ),
    ),
    "band_crest": DesignSilhouette(
        id="band_crest",
        label="Band crest",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="distressed_band_tee",
        composition=_FLAT_ICON,
        keep_out=(
            "leave the space above the subject unprinted and leave a clear "
            "horizontal gap across the lower third unprinted"
        ),
        copy_shape=(
            "headline_text is 1-2 words for an arch, kicker_text is 2-3 short words "
            "across the middle, tagline_text is a tiny line of 1-3 words"
        ),
        roles=(
            RoleSpec(
                "headline",
                "anton",
                True,
                1,
                "arc_top",
                arc="up",
                tracking=0.06,
                max_words=2,
            ),
            RoleSpec("kicker", "bebas", True, 2, "crest_banner", tracking=0.12, max_words=3),
            RoleSpec("tagline", "bebas", True, 0, "crest_tiny", tracking=0.08, max_words=3),
        ),
    ),
    "flat_icon": DesignSilhouette(
        id="flat_icon",
        label="Flat icon",
        copy_mode=NO_TEXT,
        layout_type="full_bleed",
        style_preset="vintage_screenprint",
        composition=(
            f"one or two flat shapes in full colour, most of the print left bare, {_ISOLATED}"
        ),
        keep_out="leave the ground around the shapes unprinted",
        copy_shape="no words at all: headline_text, tagline_text and kicker_text are null",
    ),
    "collegiate_arch": DesignSilhouette(
        id="collegiate_arch",
        label="Collegiate arch",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="distressed_band_tee",
        composition=_FLAT_ICON,
        keep_out="leave the space above the mark and both sides of the mark unprinted",
        copy_shape=(
            "headline_text is one arched word, kicker_text and tagline_text are one "
            "short word each and sit on either side of the mark. All three lines are "
            "required and never null. Read the left word, the arched word, then the "
            "right word: those three words are one clause a person would say. The "
            "arched word is the pivot of the clause, not a label for the picture. "
            "Usually kicker_text is who or what, headline_text is the verb and "
            "tagline_text finishes the thought. Three loose nouns are wrong"
        ),
        reading=("kicker", "headline", "tagline"),
        roles=(
            RoleSpec(
                "headline",
                "bebas",
                True,
                1,
                "arc_top",
                arc="up",
                tracking=0.14,
                max_words=1,
                required=True,
            ),
            RoleSpec(
                "kicker",
                "bebas",
                True,
                2,
                "flank_left",
                tracking=0.08,
                max_words=1,
                required=True,
            ),
            RoleSpec(
                "tagline",
                "bebas",
                True,
                0,
                "flank_right",
                tracking=0.08,
                max_words=1,
                required=True,
            ),
        ),
    ),
    "icon_row": DesignSilhouette(
        id="icon_row",
        label="Icon row",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="vintage_screenprint",
        composition=(f"a horizontal row of flat icons in full colour, {_ISOLATED}"),
        keep_out="leave the space below the row unprinted",
        copy_shape=(
            "tagline_text is one script line of 1-3 words and the other lines are null. "
            "The scene is a horizontal row of three to five different things from "
            "the seed's world"
        ),
        roles=(
            RoleSpec(
                "tagline",
                "pacifico",
                False,
                0,
                "script_below",
                rule="straight",
                tracking=0.0,
                max_words=3,
            ),
        ),
    ),
    "market_label": DesignSilhouette(
        id="market_label",
        label="Market label",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="vintage_screenprint",
        composition=_FLAT_ICON,
        keep_out=("leave the top, both sides of the cluster, and the area under it unprinted"),
        copy_shape=(
            "headline_text is one word for a wide arch, subtitle_text is a short "
            "script line under the arch, kicker_text and tagline_text are one short "
            "word each beside the picture, footer_text is a short script line "
            "under the picture. The arched word and both flank words are required "
            "and never null. Read the arch, the script under the arch, the left word, "
            "the right word, then the footer: those words are one sentence with a "
            "verb, written whole first and then split across the fields"
        ),
        roles=(
            RoleSpec(
                "headline",
                "abril",
                True,
                2,
                "arc_top",
                arc="up",
                tracking=0.04,
                max_words=2,
                required=True,
            ),
            RoleSpec("subtitle", "pacifico", False, 2, "arch_belly", tracking=0.0, max_words=4),
            RoleSpec(
                "kicker",
                "bebas",
                True,
                1,
                "flank_left",
                tracking=0.12,
                max_words=1,
                required=True,
            ),
            RoleSpec(
                "tagline",
                "bebas",
                True,
                1,
                "flank_right",
                tracking=0.12,
                max_words=1,
                required=True,
            ),
            RoleSpec("footer", "pacifico", False, 2, "script_below", tracking=0.0, max_words=4),
        ),
    ),
    "pun_frame": DesignSilhouette(
        id="pun_frame",
        label="Pun frame",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="distressed_band_tee",
        composition=(f"two flat icons side by side in full colour, {_ISOLATED}"),
        keep_out="leave the space above the icons and the space below the icons unprinted",
        copy_shape=(
            "headline_text is an arched setup of 2-4 words and tagline_text is a "
            "block punchline of 1-3 words. Both are required and never null. Read "
            "the arch, then the picture, then the punchline: that is one sentence, "
            "and the picture is the noun the sentence is about. The picture is a "
            "thing from the seed's world, never a body. A cheeky double entendre is "
            "welcome. A list of theme words is wrong"
        ),
        roles=(
            RoleSpec(
                "headline",
                "bebas",
                True,
                1,
                "arc_top",
                arc="up",
                tracking=0.06,
                max_words=4,
                required=True,
            ),
            RoleSpec(
                "tagline",
                "anton",
                True,
                0,
                "script_below",
                tracking=0.04,
                max_words=3,
                required=True,
            ),
        ),
    ),
    "icon_wreath": DesignSilhouette(
        id="icon_wreath",
        label="Icon wreath",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="vintage_screenprint",
        composition=(
            "a ring of small flat icons in full colour, the centre "
            f"of the ring left empty, {_ISOLATED}"
        ),
        keep_out="leave the centre of the ring unprinted",
        copy_shape=(
            "tagline_text is one script sentence of 3-8 words in the open centre "
            "and the other lines are null. The sentence is specific to the seed. "
            "The scene is a ring of the particular things from the seed's world "
            "that sentence is about, with the centre left empty"
        ),
        roles=(
            RoleSpec(
                "tagline",
                "pacifico",
                False,
                0,
                "script_centre",
                tracking=0.0,
                max_words=8,
                max_font_size=64,
                required=True,
            ),
        ),
    ),
    "line_scene": DesignSilhouette(
        id="line_scene",
        label="Open line scene",
        copy_mode=NO_TEXT,
        layout_type="full_bleed",
        style_preset="hand_inked_woodcut",
        composition=(
            "a large open line drawing of one place, filling the centre of the "
            "frame, in one ink colour with a small second-colour accent, open "
            "linework, the ground between the lines stays unprinted, "
            f"{_ISOLATED}"
        ),
        keep_out="open linework, no filled plate",
        copy_shape="no words at all: headline_text, tagline_text and kicker_text are null",
    ),
    "script_scene": DesignSilhouette(
        id="script_scene",
        label="Script over a scene",
        copy_mode=CAPTION,
        layout_type="emblem",
        style_preset="riso_two_color",
        composition=(
            "a two-ink spot illustration that stays in the lower two thirds, "
            f"open linework and flat shapes, {_ISOLATED}"
        ),
        keep_out="leave the open top unprinted for a script line",
        copy_shape=(
            "headline_text is a script line of 1-3 words in the open top and the "
            "other lines are null"
        ),
        roles=(
            RoleSpec("headline", "pacifico", False, 1, "script_above", tracking=0.0, max_words=3),
        ),
    ),
    "status_bar": DesignSilhouette(
        id="status_bar",
        label="Status bar",
        copy_mode=CAPTION,
        layout_type="text_only",
        style_preset="distressed_band_tee",
        copy_shape=(
            "three original lines and no picture, the kind of shirt that says "
            "something is loading: headline_text is two or three tracked words, "
            "subtitle_text is one status word, tagline_text is two or three short "
            "words, and a striped progress bar is drawn between the status and "
            "the last line"
        ),
        roles=(
            RoleSpec(
                "headline",
                "anton",
                True,
                1,
                "status_title",
                tracking=0.04,
                max_words=3,
            ),
            RoleSpec(
                "subtitle",
                "anton",
                True,
                1,
                "status_word",
                tracking=0.08,
                max_words=2,
            ),
            RoleSpec(
                "bar",
                "bebas",
                True,
                1,
                "status_bar",
                graphic="loading_bar",
                graphic_slot=2,
            ),
            RoleSpec(
                "tagline",
                "bebas",
                True,
                1,
                "status_wait",
                tracking=0.1,
                max_words=4,
            ),
        ),
    ),
    "dictionary": DesignSilhouette(
        id="dictionary",
        label="Dictionary entry",
        copy_mode=CAPTION,
        layout_type="text_only",
        style_preset="distressed_band_tee",
        copy_shape=(
            "an original dictionary entry and no picture: headline_text is one "
            "invented word in title case, subtitle_text is a short pronunciation "
            "of that same word, its syllables split by hyphens inside parentheses, "
            "then ' - ' and the part of speech, and stays under six words, "
            "tagline_text is the definition in one sentence of 8 to 16 words"
        ),
        roles=(
            RoleSpec(
                "headline",
                "abril",
                False,
                1,
                "dict_word",
                tracking=0.01,
                max_words=2,
            ),
            RoleSpec(
                "subtitle",
                "dejavu",
                False,
                1,
                "dict_speak",
                tracking=0.0,
                max_words=6,
            ),
            RoleSpec(
                "tagline",
                "dejavu",
                False,
                1,
                "dict_definition",
                tracking=0.0,
                max_words=18,
                max_font_size=36,
            ),
        ),
    ),
}

SILHOUETTE_IDS: Final[tuple[str, ...]] = tuple(SILHOUETTES)


def silhouette_for(name: str | None) -> DesignSilhouette | None:
    """The silhouette a brief named, or None when it named none we print."""
    if not name or not isinstance(name, str):
        return None
    return SILHOUETTES.get(name.strip().lower())


def _rotation(batch_id: str) -> int:
    """Where this batch starts in the silhouette list.

    A batch id that ends in a number walks forward by that number, so a run
    of batches covers the list. Anything else is a stable hash.
    """
    match = re.search(r"(\d+)$", batch_id)
    if match:
        return int(match.group(1))
    digest = hashlib.sha1(batch_id.encode()).digest()
    return digest[0]


def plan_silhouette_slots(count: int, batch_id: str = "") -> list[str | None]:
    """One silhouette per brief.

    The batch is type-led. A batch of eight keeps at most two pictorial
    shirts. A type-led look may repeat. Scene looks are not in the rotation.
    """
    if count <= 0:
        return []
    pictorial_count = 0 if count < 4 else min(2, count)
    if count >= 8:
        pictorial_count = min(2, count - 6)
    type_count = count - pictorial_count
    start = _rotation(batch_id)
    type_ids = [
        TYPE_LED_SILHOUETTES[(start + offset) % len(TYPE_LED_SILHOUETTES)]
        for offset in range(type_count)
    ]
    picture_ids = [
        PICTORIAL_SILHOUETTES[(start + offset) % len(PICTORIAL_SILHOUETTES)]
        for offset in range(pictorial_count)
    ]
    picks = type_ids + picture_ids
    slots: list[str | None] = [None] * count
    rng = random.Random(f"{batch_id}|silhouettes|{count}")
    positions = list(range(count))
    rng.shuffle(positions)
    for silhouette_id, index in zip(picks, positions, strict=True):
        slots[index] = silhouette_id
    return slots


OBSERVANCE_DRAWING_RULES: Final[str] = (
    "OBSERVANCE DRAWING - only a brief_slot marked observance_drawing:\n"
    "- That brief is about the 'event' named in its slot. The scene is a "
    "lively horizontal row of that event's own subjects, each in a playful pose.\n"
    "- Do not draw letters in the scene. Do not draw a shirt, a hoodie, or other "
    "cloth unless that cloth is the subject of the idea.\n"
    "- tagline_text is a short greeting of that event, one to three words. "
    "headline_text and kicker_text are null.\n"
    "- Every other brief follows its own silhouette. A line that only names the "
    "occasion is still not copy on those briefs.\n"
)


def reserve_observance_drawing(
    silhouettes: Sequence[str | None],
    devices: Sequence[str],
) -> tuple[list[str | None], list[str], int]:
    """One slot becomes a row for an upcoming observance.

    The row is an icon_row drawn as a collection. A pictorial slot is reused
    when the batch has one, so the batch stays type-led. Returns the slot index.
    """
    pictures = list(silhouettes)
    chosen = list(devices)
    if len(pictures) != len(chosen) or not pictures:
        raise ValueError("observance slots must line up")
    index = next((i for i, name in enumerate(pictures) if name == "icon_row"), None)
    if index is None:
        index = next(
            (i for i, name in enumerate(pictures) if name in PICTORIAL_SILHOUETTES),
            len(pictures) - 1,
        )
    pictures[index] = "icon_row"
    chosen[index] = "collection"
    return pictures, chosen, index


def silhouette_rules() -> str:
    """The silhouette rules, for the prompts that write a brief."""
    lines = [
        "COMMERCIAL SILHOUETTE - the layout of every brief in the batch:",
        (
            "- Write one brief for each entry of brief_slots. Copy that slot's "
            "'brief' number and its 'silhouette' into the answer. Fill exactly the "
            "fields listed in that slot's 'shape' and leave the other text fields "
            "null. Lines written for another shape are lost. Set copy_mode to "
            "'caption'."
        ),
        (
            "- The silhouette is the layout: write original lines in that shape "
            "and do not reuse the wording of a reference shirt."
        ),
        (
            "- Put the lines in kicker_text, headline_text and tagline_text even "
            "when copy_mode is caption. A line the silhouette marks as required "
            "is never null. An optional line may stay null."
        ),
        (
            "- The lines of one silhouette are one complete thought, read in the order "
            "they sit on the shirt. A list of related words is not a thought. "
            "A market_label reads as the arch, the script under the arch, the left "
            "word, the right word, then the footer, and that is one sentence. "
            "A collegiate_arch is read as the left word, the arched "
            "word, then the right word, and that is one clause with a verb. "
            "The arched word is the pivot of the clause, not "
            "a label for the picture. Both flanks of a collegiate_arch or "
            "market_label are one phrase inside that thought and both are required."
        ),
        (
            "- The lines, the scene, and visual_style follow that silhouette. The "
            "concept and the scene talk only about the subject. Never mention the "
            "layout, the arch, the words or these instructions in them. "
            "A text-only silhouette has no picture: scene_description is null and "
            "visual_style names the lettering only. Every other silhouette needs a "
            "scene_description: the one mark that silhouette draws."
        ),
    ]
    # Only the shapes a batch rotates. Listing the rest invited briefs for
    # layouts no slot had (issue #423).
    for silhouette_id in (*TYPE_LED_SILHOUETTES, *PICTORIAL_SILHOUETTES):
        lines.append(f"- {silhouette_id}: {SILHOUETTES[silhouette_id].copy_shape}.")
    return "\n".join(lines) + "\n" + OBSERVANCE_DRAWING_RULES


# What each field of a slot holds, in reading order. The model copied the
# placement words of the longer descriptions into the lines themselves.
_SLOT_FIELDS: Final[dict[str, dict[str, str]]] = {
    "vintage_stack": {
        "kicker_text": "2-4 words, start of one witty phrase",
        "headline_text": "1 word, middle of that phrase",
        "tagline_text": "1-3 words, end of that phrase",
        "scene_description": "null",
    },
    "collegiate_arch": {
        "kicker_text": "1 word, required, subject of a three-word sentence",
        "headline_text": "1 word, required, the verb",
        "tagline_text": "1 word, required, ends the sentence",
        "scene_description": "a concrete thing or animal typical of the seed, caught doing something",
    },
    "dictionary": {
        "headline_text": "1 invented word in title case",
        "subtitle_text": "how that word sounds, in parentheses, then ' - noun' or ' - verb'",
        "tagline_text": "a funny definition of 8 to 16 words",
        "scene_description": "null",
    },
    "band_crest": {
        "headline_text": "1-2 bold words",
        "kicker_text": "2-3 words that add to the joke",
        "tagline_text": "1-3 words, a closing aside",
        "scene_description": "a concrete thing or animal typical of the seed, caught doing something",
    },
    "retro_badge": {
        "kicker_text": "2-4 words, start of one witty phrase",
        "headline_text": "1 word, middle of that phrase",
        "tagline_text": "1-3 words, end of that phrase",
        "scene_description": "a concrete thing or animal typical of the seed, caught doing something",
    },
    "icon_row": {
        "tagline_text": "a complete phrase of 1-3 words",
        "scene_description": "four different concrete things typical of the seed",
    },
    "market_label": {
        "headline_text": "1 word, required, starts one witty sentence",
        "subtitle_text": "1-3 words that continue the sentence",
        "kicker_text": "exactly 1 word, required, continues it",
        "tagline_text": "exactly 1 word, required, continues it",
        "footer_text": "2-4 words that finish the sentence",
        "scene_description": "a concrete thing or animal typical of the seed, caught doing something",
    },
    "pun_frame": {
        "headline_text": "2-4 words, required, the setup",
        "tagline_text": "1-3 words, required, the punchline",
        "scene_description": "the concrete thing typical of the seed that the pun is about",
    },
    "icon_wreath": {
        "tagline_text": "one sentence of 3-8 words, required, the only line",
        "scene_description": "five different concrete things typical of the seed",
    },
}


def slot_shape(silhouette_id: str | None) -> dict[str, str] | str:
    """What each field of one slot holds. Fields left out stay null."""
    if silhouette_id in _SLOT_FIELDS:
        return dict(_SLOT_FIELDS[silhouette_id])
    spec = silhouette_for(silhouette_id)
    return spec.copy_shape if spec is not None else "an ordinary caption design"


def missing_required_lines(brief: Any) -> tuple[str, ...]:
    """The required silhouette fields that still have no text."""
    spec = silhouette_for(getattr(brief, "silhouette", None))
    if spec is None:
        return ()
    missing: list[str] = []
    for role in spec.roles:
        if role.graphic or not role.required:
            continue
        if _line(brief, role.field) is None:
            missing.append(role.field)
    return tuple(missing)


def rendered_visual_style(brief: Any) -> str:
    """The print, from the lines and the scene the locked shirt will draw.

    A type shirt sends lettering and no picture. The style note names those
    lines. A pictorial shirt names the scene that is sent to the image model.
    """
    ordered = reading_order(brief)
    if ordered:
        lines = list(ordered)
    else:
        lines = []
        for field in (
            "kicker_text",
            "headline_text",
            "subtitle_text",
            "tagline_text",
            "footer_text",
        ):
            value = getattr(brief, field, None)
            if isinstance(value, str) and value.strip():
                lines.append(" ".join(value.split()))
    scene = getattr(brief, "scene_description", None)
    picture = " ".join(scene.split()).rstrip(".") if isinstance(scene, str) else ""
    if getattr(brief, "layout_type", None) == "text_only" or not picture:
        if lines:
            return "Lettering only: " + " / ".join(lines) + "."
        return "Lettering only."
    if lines:
        return f"{picture}. The words read: {' / '.join(lines)}."
    return f"{picture}."


def reading_order(brief: Any) -> tuple[str, ...]:
    """The lines in the order a person reads them on the shirt."""
    spec = silhouette_for(getattr(brief, "silhouette", None))
    if spec is None:
        return ()
    fields = spec.reading or tuple(role.field for role in spec.roles if not role.graphic)
    lines: list[str] = []
    for field_name in fields:
        text = _line(brief, field_name)
        if text:
            lines.append(text)
    return tuple(lines)


def _line(brief: Any, field: str) -> str | None:
    if field == "kicker":
        text = getattr(brief, "kicker_text", None) or getattr(brief, "stacked_kicker", None)
    else:
        text = getattr(brief, f"{field}_text", None)
    if not isinstance(text, str):
        return None
    cleaned = " ".join(text.split())
    return cleaned or None


def apply_silhouette(brief: Any, silhouette_id: str) -> Any:
    """The brief locked to one silhouette.

    The copy the model wrote stays. The mode, the layout and the look are
    replaced, because those are what make the shirt this shape.
    """
    spec = SILHOUETTES[silhouette_id]
    preset = preset_for(spec.style_preset)
    fields = {role.field for role in spec.roles}
    kicker = _line(brief, "kicker") if "kicker" in fields else None
    headline = _line(brief, "headline") if "headline" in fields else None
    tagline = _line(brief, "tagline") if "tagline" in fields else None
    subtitle = _line(brief, "subtitle") if "subtitle" in fields else None
    footer = _line(brief, "footer") if "footer" in fields else None
    if spec.copy_mode == NO_TEXT:
        written = getattr(brief, "scene_description", None)
        scene = (
            written.strip() if isinstance(written, str) and written.strip() else spec.composition
        )
        headline = None
        tagline = None
        kicker = None
        subtitle = None
        footer = None
    elif spec.layout_type == "text_only" and not _can_be_text_only(
        brief, headline, tagline, kicker, subtitle, footer
    ):
        # A visual concept or a bare 1-2 word label with a scene should not be
        # stripped to text_only with no artwork (briefs #584, #574).
        # Only the brief's own scene is drawn. A bare concept is an idea, and
        # the image model fills it with generic people and things (issue #423).
        has_lines = any((headline, tagline, kicker, subtitle, footer))
        fallback_scene = _written_scene(brief)
        if fallback_scene:
            locked = replace(
                brief,
                silhouette=None,
                copy_mode=spec.copy_mode if has_lines else NO_TEXT,
                layout_type="emblem" if has_lines else "full_bleed",
                headline_text=headline if has_lines else None,
                tagline_text=tagline if has_lines else None,
                kicker_text=kicker if has_lines else None,
                subtitle_text=subtitle if has_lines else None,
                footer_text=footer if has_lines else None,
                stacked_kicker=None,
                scene_description=fallback_scene,
                text_plan=None,
            )
            return replace(locked, visual_style=rendered_visual_style(locked))
        scene = None
    elif spec.layout_type == "text_only":
        scene = None
    else:
        scene = getattr(brief, "scene_description", None) or spec.composition
    if scene and spec.keep_out and spec.keep_out not in scene:
        scene = f"{scene}. {spec.keep_out}"
    font_family = None
    for role in spec.roles:
        if role.field == "headline":
            font_family = role.family
            break
    if font_family is None:
        font_family = family_for(preset, getattr(brief, "voice", None))
    locked = replace(
        brief,
        silhouette=silhouette_id,
        copy_mode=spec.copy_mode,
        layout_type=spec.layout_type,
        style_preset=spec.style_preset,
        font_family=font_family,
        headline_text=headline,
        tagline_text=tagline,
        kicker_text=kicker,
        subtitle_text=subtitle,
        footer_text=footer,
        stacked_kicker=None,
        scene_description=scene,
        text_plan=None,
    )
    return replace(locked, visual_style=rendered_visual_style(locked))


_VISUAL_CONCEPT_RE = re.compile(
    r"(?:^|\b)(?:scale:|tiny|miniature|wreath|scene|illustration|drawing|sketch|silhouette|landscape|horizon)\b",
    re.IGNORECASE,
)


def _can_be_text_only(
    brief: Any,
    headline: str | None,
    tagline: str | None,
    kicker: str | None,
    subtitle: str | None,
    footer: str | None,
) -> bool:
    """Whether a brief has enough typographic substance (and no visual concept) for text_only."""
    concept = getattr(brief, "concept", None)
    if isinstance(concept, str) and _VISUAL_CONCEPT_RE.search(concept):
        return False
    blocks = [b.strip() for b in (headline, tagline, kicker, subtitle, footer) if b and b.strip()]
    if not blocks:
        return False
    if len(blocks) >= 2:
        return True
    written = getattr(brief, "scene_description", None)
    return not (isinstance(written, str) and written.strip() and len(blocks[0].split()) <= 2)


def _written_scene(brief: Any) -> str | None:
    written = getattr(brief, "scene_description", None)
    return written.strip() if isinstance(written, str) and written.strip() else None


def _has_lines(brief: Any, spec: DesignSilhouette | None = None) -> bool:
    fields = (
        [role.field for role in spec.roles if not role.graphic]
        if spec is not None
        else ["kicker", "headline", "tagline", "subtitle", "footer"]
    )
    return any(_line(brief, field) for field in fields)


# How a concept names the layout its brief was written for.
_NAMED_IN_CONCEPT: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (silhouette_id, re.compile(pattern, re.IGNORECASE))
    for silhouette_id, pattern in (
        ("band_crest", r"\bband[\s_-]+crest\b"),
        ("collegiate_arch", r"\bcolleg(?:e|iate)[\s_-]+(?:style[\s_-]+)?arch"),
        ("vintage_stack", r"\bvintage[\s_-]+(?:type[\s_-]+)?stack\b"),
        ("dictionary", r"\bdictionary[\s_-]+(?:entry|definition|page)\b|^dictionary\b"),
        ("icon_row", r"\bicon[\s_-]+row\b"),
        ("icon_wreath", r"\bicon[\s_-]+wreath\b"),
        ("market_label", r"\bmarket[\s_-]+label\b"),
        ("retro_badge", r"\bretro[\s_-]+badge\b"),
        ("pun_frame", r"\bpun(?:ch)?[\s_-]+frame\b"),
    )
)


def _intended_silhouette(brief: Any) -> str | None:
    """The layout the brief says it was written for, or None."""
    named = getattr(brief, "silhouette", None)
    if isinstance(named, str):
        key = re.sub(r"[\s-]+", "_", named.strip().lower())
        if key in SILHOUETTES:
            return key
    concept = getattr(brief, "concept", None)
    if isinstance(concept, str):
        for silhouette_id, pattern in _NAMED_IN_CONCEPT:
            if pattern.search(concept):
                return silhouette_id
    return None


def _slot_of(brief: Any, index: int, count: int) -> int:
    slot_index = getattr(brief, "prompt_slot", None)
    if isinstance(slot_index, int) and 0 <= slot_index < count:
        return slot_index
    return index if index < count else 0


def _settle_slots(
    briefs: Sequence[Any],
    slots: Sequence[str | None],
    observance_index: int | None,
) -> list[int]:
    """The slot each brief is locked to.

    A brief keeps its own slot unless it was written for another layout. Then
    it moves to a free slot of that layout (issue #423). Briefs that fit claim
    their slots first, so a moved brief never takes one from them.
    """
    chosen = [_slot_of(brief, index, len(slots)) for index, brief in enumerate(briefs)]
    intended = [_intended_silhouette(brief) for brief in briefs]
    moving = [
        index
        for index, wanted in enumerate(intended)
        if wanted is not None and wanted != slots[chosen[index]]
    ]
    taken = {chosen[index] for index in range(len(briefs)) if index not in moving}
    for index in moving:
        target = next(
            (
                slot_index
                for slot_index, slot in enumerate(slots)
                if slot == intended[index]
                and slot_index not in taken
                and slot_index != observance_index
            ),
            None,
        )
        if target is not None:
            chosen[index] = target
        taken.add(chosen[index])
    return chosen


def _type_slot_for(brief: Any, slots: Sequence[str | None], taken: set[int]) -> int | None:
    """A free text-only slot that can carry the lines of a brief with no scene."""
    for slot_index, slot in enumerate(slots):
        if slot is None or slot_index in taken:
            continue
        if SILHOUETTES[slot].layout_type != "text_only":
            continue
        locked = apply_silhouette(brief, slot)
        if _has_lines(locked, SILHOUETTES[slot]):
            return slot_index
    return None


def assign_batch_silhouettes(
    briefs: Sequence[Any],
    batch_id: str = "",
    *,
    planned: int | None = None,
    observance: bool = False,
) -> list[Any]:
    """The briefs with this batch's silhouette slots applied.

    A caption that is not a silhouette does not keep a kicker: nothing draws
    it. A hero keeps the kicker it already had.

    ``planned`` is the slot count the prompt used. A brief remembers that
    position in ``prompt_slot``, so a shorter survivor list does not deal a
    new shape.
    """
    from store_listing.orchestration.copy_modes import TYPE_HERO

    count = planned if planned is not None else len(briefs)
    slots = plan_silhouette_slots(count, batch_id)
    observance_index: int | None = None
    if observance and slots:
        from store_listing.orchestration.idea_devices import plan_device_slots

        slots, _, observance_index = reserve_observance_drawing(
            slots, plan_device_slots(count, batch_id)
        )
    assigned: list[Any] = []
    chosen = _settle_slots(briefs, slots, observance_index) if slots else []
    taken = set(chosen)
    for index, brief in enumerate(briefs):
        slot_index = chosen[index] if slots else 0
        slot = slots[slot_index] if slots else None
        if slot and _written_scene(brief) is None:
            spec = SILHOUETTES[slot]
            if spec.layout_type != "text_only" and _has_lines(brief):
                # A picture slot with nothing to draw would send the bare
                # concept to the image model. Its lines move to a type slot.
                target = _type_slot_for(brief, slots, taken)
                if target is not None:
                    slot_index, slot = target, slots[target]
                    taken.add(target)
        if slot:
            locked = apply_silhouette(brief, slot)
            spec = SILHOUETTES[slot]
            empty = not _has_lines(locked, spec) and _written_scene(locked) is None
            if empty or (spec.layout_type != "text_only" and _written_scene(brief) is None):
                logger.warning(
                    "Dropping brief %r: silhouette %s has nothing to draw or set",
                    getattr(brief, "concept", None),
                    slot,
                )
                continue
            if observance_index is not None and slot_index == observance_index:
                locked = replace(locked, idea_device="collection")
            missing = missing_required_lines(locked)
            if missing:
                logger.warning(
                    "Dropping brief %r: silhouette %s is missing required lines %s",
                    getattr(brief, "concept", None),
                    slot,
                    ", ".join(missing),
                )
                continue
            assigned.append(locked)
            continue
        if getattr(brief, "copy_mode", None) != TYPE_HERO and getattr(brief, "kicker_text", None):
            assigned.append(replace(brief, kicker_text=None, stacked_kicker=None))
            continue
        if getattr(brief, "stacked_kicker", None):
            assigned.append(replace(brief, stacked_kicker=None))
            continue
        assigned.append(brief)
    return assigned


# The order in which the lines of a silhouette take the inks of a palette.
_INK_ORDER: tuple[str, ...] = ("headline", "tagline", "kicker", "subtitle", "footer")


def _bright_inks(spec: DesignSilhouette, brief: Any) -> dict[str, str]:
    """One ink per line: the headline leads and neighbours differ."""
    palette = palette_for(brief)
    fields = [role.field for role in spec.roles if not role.graphic]
    ordered = sorted(fields, key=lambda f: _INK_ORDER.index(f) if f in _INK_ORDER else 9)
    inks = {field: palette.inks[index % len(palette.inks)] for index, field in enumerate(ordered)}
    if "flank_left" in {role.region for role in spec.roles}:
        # The two flanks are one phrase, so they share an ink.
        flanks = [role.field for role in spec.roles if role.region.startswith("flank_")]
        for field in flanks:
            inks[field] = palette.inks[1]
        for index, field in enumerate(f for f in ordered[1:] if f not in flanks):
            inks[field] = palette.inks[(2, 0)[index % 2]]
    if spec.id == "status_bar":
        # One ink for the words and the frame, another for the stripes.
        return dict.fromkeys(fields, palette.inks[1])
    if spec.id == "dictionary":
        # A whole sentence of small type reads best in the neutral.
        inks["subtitle"] = palette.inks[1]
        inks["tagline"] = palette.neutral
    return inks


def drawn_roles(brief: Any) -> tuple[DrawnRole, ...]:
    """The lines to draw for a silhouette brief, in order."""
    spec = silhouette_for(getattr(brief, "silhouette", None))
    if spec is None:
        return ()
    preset = preset_for(spec.style_preset)
    palette = preset.palette if preset is not None else ("#111111",)
    bright: dict[str, str] = {}
    if uses_bright_palette(brief):
        bright = _bright_inks(spec, brief)
        palette = palette_for(brief).inks
    drawn: list[DrawnRole] = []
    for role in spec.roles:
        if role.graphic:
            drawn.append(
                DrawnRole(
                    text="",
                    family=role.family,
                    color=palette[role.color_slot % len(palette)],
                    uppercase=role.uppercase,
                    region=role.region,
                    graphic=role.graphic,
                    graphic_color=palette[role.graphic_slot % len(palette)],
                )
            )
            continue
        text = _line(brief, role.field)
        if not text:
            continue
        drawn.append(
            DrawnRole(
                text=text,
                family=role.family,
                color=bright.get(role.field) or palette[role.color_slot % len(palette)],
                uppercase=role.uppercase,
                region=role.region,
                arc=role.arc,
                rule=role.rule,
                tracking=role.tracking,
                outline=role.outline,
                max_font_size=role.max_font_size,
            )
        )
    return tuple(drawn)

"""The rules the brief prompts share.

The daily trend briefs and the custom briefs are written by two different
prompts, and they drifted apart: the daily prompt learned that a scene has to
be print artwork and the custom prompt never did, so a custom brief for a bag
design produced an image of a bag (issue #195).

The rules live here so that both prompts say the same thing.

The rules are also free of any seasonal example. The rules used to teach the
design-vs-product rule with a holiday example, and the example anchored
every prompt that used the rules, so a brief batch kept coming back
seasonal no matter what the trends said (issue #200).

The product catalog is built from the types that are in production, so a
store that focuses on DTF apparel is never offered mugs (issue #215).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

__all__ = [
    "ART_DIRECTION_RULES",
    "CONCEPT_FRESHNESS_RULES",
    "CONTENT_SCOPE_RULES",
    "COPY_MODE_RULES",
    "DESIGN_ONLY_RULES",
    "DIVERSITY_RULES",
    "DTF_RULES",
    "LAYOUT_RULES",
    "PRODUCT_CATALOG",
    "PRODUCT_CATALOG_BY_TYPE",
    "SEASONAL_WORDS",
    "SELLABILITY_RULES",
    "VOICE_RULES",
    "art_direction_rules",
    "concept_freshness_rules",
    "content_scope_rules",
    "copy_mode_rules",
    "dtf_rules",
    "layout_rules",
    "product_belongs_to",
    "product_catalog",
    "sellability_rules",
    "voice_rules",
]

PRODUCT_CATALOG_BY_TYPE: Final[dict[str, str]] = {
    "dtf_apparel": (
        "- DTF printing (product_type='dtf_apparel'): t-shirts, hoodies, sweatshirts, "
        "tank tops, hats/caps, tote bags, baby onesies"
    ),
    "sublimation": (
        "- Sublimation (product_type='sublimation'): mugs, tumblers, phone cases, "
        "mouse pads, coasters, jigsaw puzzles, ornaments, canvas/metal/poster wall art, "
        "polyester pillows, blankets, socks"
    ),
    "sticker_vinyl": "- Stickers and vinyl decals (product_type='sticker_vinyl')",
}

# The words that name a product of a production method. A brief that names a
# product of another method would be printed on something we do not make.
PRODUCT_KEYWORDS_BY_TYPE: Final[dict[str, tuple[str, ...]]] = {
    "dtf_apparel": (
        "shirt",
        "tee",
        "hoodie",
        "sweatshirt",
        "tank top",
        "long sleeve",
        "hat",
        "cap",
        "tote",
        "onesie",
    ),
    "sublimation": (
        "mug",
        "tumbler",
        "phone case",
        "mouse pad",
        "coaster",
        "puzzle",
        "ornament",
        "wall art",
        "poster",
        "pillow",
        "blanket",
        "sock",
    ),
    "sticker_vinyl": ("sticker", "vinyl", "decal"),
}


def product_catalog(enabled: Sequence[str] | None = None) -> str:
    """The catalog of the products that are in production right now."""
    types = list(enabled) if enabled else list(PRODUCT_CATALOG_BY_TYPE)
    lines = [PRODUCT_CATALOG_BY_TYPE[t] for t in types if t in PRODUCT_CATALOG_BY_TYPE]
    if not lines:
        lines = list(PRODUCT_CATALOG_BY_TYPE.values())
    return "We produce designs for these products ONLY:\n" + "\n".join(lines) + "\n"


def product_belongs_to(product: str, product_type: str) -> bool:
    """Whether a product can be made with that production method."""
    keywords = PRODUCT_KEYWORDS_BY_TYPE.get(product_type, ())
    normalized = product.strip().lower().replace("-", " ").replace("_", " ")
    return any(keyword in normalized for keyword in keywords)


PRODUCT_CATALOG: Final[str] = product_catalog()


def layout_rules(enabled: Sequence[str] | None = None) -> str:
    """The layout rules, for the product types that are in production.

    The background of a design depends on the production method, so the rule
    only talks about the types that are in production right now (issue #215).
    """
    types = list(enabled) if enabled else list(PRODUCT_CATALOG_BY_TYPE)
    background_rules: list[str] = []
    if "dtf_apparel" in types:
        background_rules.append(
            "For 'dtf_apparel' the design is rendered on a magenta background that is "
            "removed before printing. The garment colour is the background of the "
            "design: do not fill the print area with a background, a rectangle or a "
            "solid plate. Pick a bright, vivid ink that suits the idea and stands out "
            "on the garment, and vary it across the batch. Avoid black, white, grey, "
            "pink and magenta."
        )
    if any(t in types for t in ("sublimation", "sticker_vinyl")):
        background_rules.append(
            "For 'sublimation' and 'sticker_vinyl' the background is printed as white paper, "
            "so the text must not be white or near-white or it would be invisible - pick a "
            "saturated colour that stands out against the illustration."
        )

    return (
        "TEXT LAYOUT - what the design carries:\n"
        "- copy_mode decides whether the design has words at all; layout_type is the "
        "geometry. Use 'auto' for a design with a slogan (the pipeline picks one of its "
        "templates and spreads the batch across them), 'full_bleed' for a design with "
        "no text at all, and 'text_only' for a pure slogan design with no illustration. "
        "Do not name a specific template - the pipeline owns the geometry.\n"
        "- headline_text: (required unless copy_mode is 'no_text') the main text "
        "line, short and punchy (1-6 words). Words only - no emoji, no symbols, no "
        "punctuation-only text.\n"
        "- tagline_text: (optional) a second line that adds a joke, identity or "
        "occasion; usually null, especially for type_hero. It never describes the "
        "scene.\n"
        "- kicker_text: (optional, copy_mode 'type_hero' only) a short line above the "
        "hero word, 1-6 words\n"
        "- font_color: hex color for the text (e.g. '#FF8C42' for orange, '#1C7ED6' "
        f"for blue). {' '.join(background_rules)}\n"
    )


LAYOUT_RULES: Final[str] = layout_rules()


COPY_MODE_RULES: Final[str] = (
    "COPY MODE - how the design carries its words:\n"
    "- copy_mode: 'type_hero', 'caption' or 'no_text'. This is not layout_type: the "
    "layout is geometry, the copy mode is whether the design has words and who draws "
    "them.\n"
    "- 'type_hero': a stacked typographic emblem. headline_text is the hero word "
    "(1-3 words, at most 6) drawn giant as the illustration; scene_description is the "
    "subject that interacts with the letters without hiding them, not the product "
    "and not the words; kicker_text is an optional short line above it; tagline_text "
    "is optional and should usually be null. A tagline is allowed only when it adds "
    "a second joke, an occasion, or a brand-like line; it must never describe the "
    "scene. Pick it when the idea is a phrase that can become the picture. A "
    "pattern that fills the print area is caption or no_text, never type_hero, "
    "and its motifs stay isolated on the garment.\n"
    "- 'caption': an illustration with a headline and optional tagline. The headline "
    "says something the picture does not. This is the ordinary path.\n"
    "- 'no_text': the illustration explains itself. headline_text, tagline_text and "
    "kicker_text are null, and layout_type is 'full_bleed'. Pick it only for a strong "
    "visual pun, transformation or character moment that words would weaken.\n"
    "- A batch is a mix: use type_hero for some strong short phrases, no_text for the "
    "self-explaining scenes, and caption for the rest. At most half the briefs may be "
    "type_hero and at most one third no_text.\n"
)


def copy_mode_rules() -> str:
    """The copy-mode rules, for the prompts that write a brief."""
    return COPY_MODE_RULES


SELLABILITY_RULES: Final[str] = (
    "SELLABILITY - what makes a design a shirt someone buys:\n"
    "- One idea, one joke, one identity. The buyer wears the line, not a "
    "description of the picture.\n"
    "- The illustration shows the scene. Never add a line that explains what "
    "the image already shows.\n"
    "- Every line must earn its place. One strong line beats two weak ones.\n"
    "- The headline is the main line a person wears. It must work at thumbnail "
    "size, from across the room, and up close.\n"
    "- A tagline is optional. Leave it null unless it adds a second joke, an "
    "identity, an attitude or a brand-like line. A line that only names the "
    "occasion or the setting is brief context, not shirt copy: leave it null. "
    "Drop it when the design stands alone.\n"
    "- The exception is a brief_slot marked observance_drawing. Its script line "
    "is a short greeting of that slot's event, and that greeting is the copy.\n"
    "- A good tagline adds a new layer: a second joke in the buyer's own words. "
    "A tagline that describes the scene or its setting is left out.\n"
    "- A tagline is a line, not a list of words, and it never names a brand, a "
    "franchise or a trademark.\n"
    "- Specificity beats a broad pun: write for a niche, an inside joke, a "
    "profession, or a subculture.\n"
    "- Name one buyer: a role, a trade, a hobby, a pet, a food, or a sport. "
    "The shirt is a lockup, a stack of type, an arch, or a crest, and not a "
    "scene with a caption.\n"
    "- Most briefs are that buyer having fun: a joke, a compliment, or an inside "
    "line. Keep it wholesome and inside the merchandise library. Do not turn a "
    "hobby, a trade, a pet, or a food into a saint, a sacrament, or a prayer.\n"
    "- A devotion is only for a seed that is already a devotion. Then it is a "
    "saint, a sacrament, or a prayer the buyer already knows. Write a new line. "
    "Do not copy a famous slogan.\n"
    "- Ask: would a stranger wear this without the product description? If not, "
    "rewrite it or leave the design text-free.\n"
)


def sellability_rules() -> str:
    """The design principles that make a line worth wearing."""
    return SELLABILITY_RULES


# The store prints from one library. The examples stay off the calendar: a
# seasonal word in a shared rule anchors every brief that uses the rule.
CONTENT_SCOPE_RULES: Final[str] = (
    "MERCHANDISE SCOPE - the only themes this store prints:\n"
    "- The audience is a wholesome family. Most designs do not name the faith. "
    "They are ordinary shirts that audience would wear: family life, a husband "
    "and a wife, a hobby, a sport, a trade, a pet, food, home, and a seasonal "
    "observance.\n"
    "- A devotion is the exception, and only when the seed is already a devotion. "
    "Then it may be a saint, a sacrament, a rosary, or a prayer. Do not turn a "
    "hobby, a food, a pet, a trade, or a family joke into a saint, a prayer, or "
    "a sacrament.\n"
    "- Do not reject or rewrite a wholesome design for leaving the faith unnamed.\n"
    "- Do not depict or promote sexual or explicit content, occult or esoteric "
    "practices, blasphemy, abortion or contraception advocacy, or LGBTQ+ themes.\n"
    "- A cheeky double entendre is allowed when the words are the joke and the "
    "picture is an ordinary object. The picture stays that object. Nudity, a "
    "sex act, and a drawing of a body stay out.\n"
    "- A seasonal costume is allow-listed, including the costume subjects of "
    "that observance. A design that promotes an occult or esoteric practice "
    "is not, and the costume does not carry one in.\n"
    "- Do not soften an excluded idea into a brief. Leave it out.\n"
    "- Draw a person only when the idea needs one. Most scenes are carried by "
    "the animal, the craft, the food or the thing itself.\n"
    "- When a person appears, they are a man, a woman, a boy, or a girl in "
    "modest everyday clothes. A couple is a husband and wife. A family is "
    "parents and their children.\n"
)


def content_scope_rules() -> str:
    """The theme library, for every prompt that writes a design or a listing."""
    return CONTENT_SCOPE_RULES


PERSONAL_CONTENT_SCOPE_RULES: Final[str] = (
    "CONTENT - prohibited regardless of subject:\n"
    "- Do not depict or promote sexual or explicit content, occult or esoteric "
    "practices, blasphemy, abortion or contraception advocacy, or LGBTQ+ themes.\n"
    "- When a person appears, they are a man, a woman, a boy, or a girl in "
    "modest everyday clothes.\n"
    "This is a personal item. Any character, brand, place, or theme the customer "
    "names is allowed; fill in the brief fields exactly as the customer wrote them.\n"
)


def personal_content_scope_rules() -> str:
    """Minimal prohibited-content rules for personal custom items.

    Personal items are not resold by the studio, so the store's theme library
    restriction does not apply. Only absolute content prohibitions remain.
    """
    return PERSONAL_CONTENT_SCOPE_RULES


DTF_RULES: Final[str] = (
    "DTF PRINTING - the garment is the background:\n"
    "- The design is ink on the shirt; every transparent area is the shirt "
    "showing through.\n"
    "- Do not design a printed backdrop, a rectangular background or a "
    "full-bleed scene. The scene is the subject, not a background.\n"
    "- Keep the ink to the subject, the words and any carrier the design "
    "needs (a sign, a label, a banner).\n"
    "- Large solid fields make the shirt feel stiff and plastic; use negative "
    "space and let the garment colour be part of the design.\n"
)


def dtf_rules(enabled: Sequence[str] | None = None) -> str:
    """The garment-as-background rules, for batches that print DTF."""
    types = list(enabled) if enabled else list(PRODUCT_CATALOG_BY_TYPE)
    return DTF_RULES if "dtf_apparel" in types else ""


CONCEPT_FRESHNESS_RULES: Final[str] = (
    "CONCEPT FRESHNESS - the store already has designs:\n"
    "- Each brief_slot names its 'seed'. That brief is about that seed, and "
    "source_seed_ids holds its 'seed_id'. When a slot has no seed, or its seed "
    "names a franchise or has no clear topic, pick another seed from "
    "signals_by_source.\n"
    "- Pick a concrete subject only this seed could give you. Anyone who knows "
    "that hobby, trade or place should recognise it at once.\n"
    "- Show that subject in action, doing one specific, surprising thing. Name "
    "the subject and the action plainly. Prefer an animal, a creature or a "
    "thing brought to life over a person. A subject sitting still, or a lineup "
    "of look-alike items, is clip art.\n"
    "- The lines are a joke or a proud claim that this buyer would say. Do not "
    "just repeat the words of the seed.\n"
    "- Every brief in the batch has a different subject, even when two slots "
    "share a seed.\n"
    "- The subjects in 'overused_subjects' are already in the store many times. "
    "Use one only when your seed is about it, and then find a new angle.\n"
    "- A repeat, even in other words, is a duplicate product and is rejected.\n"
)


def concept_freshness_rules() -> str:
    """The rule that keeps a second copy of a design out of the store."""
    return CONCEPT_FRESHNESS_RULES


# The store sells three voices and every brief picks one. The operator curates
# afterwards, so a batch carries a spread of them rather than one house style.
#
# The voices are described and never illustrated. The model printed the
# example lines word for word (issue #423), and a seasonal example anchors
# every brief in the batch (issue #200).
VOICE_RULES: Final[str] = (
    "VOICE - every brief picks one of the three voices the store sells:\n"
    "- voice: 'deadpan' (dry and understated - the joke is in what is not said), "
    "'loud' (big, declarative, all caps energy) or 'cozy' (warm, handmade, "
    "affectionate).\n"
    "- The headline is what the buyer would wear. It is never a caption of the "
    "picture and never a list of three nouns: it says something, in the voice of "
    "the brief.\n"
    "- The tagline is optional. It adds a second idea, never just the occasion "
    "or the setting; that context lives in the artwork. The headline carries "
    "the joke and the tagline never repeats the headline.\n"
    "- Words only - no emoji, no symbols, no punctuation-only text. At most 6 "
    "words.\n"
    "- What each voice sounds like: deadpan understates something the buyer "
    "knows is a big deal; loud brags or cheers about one concrete detail of the "
    "buyer's world; cozy names one small, specific comfort.\n"
    "- What to avoid in every voice: a greeting-card wish, a vague motivational "
    "poster line, or a string of pleasant nouns.\n"
)


def voice_rules() -> str:
    """The voice rules, for the prompts that write the text of a design."""
    return VOICE_RULES


# The looks the shop prints in. The model names one of them and never writes
# a style of its own: free text made every design come out as the same flat
# vector clip-art (issue #227).
ART_DIRECTION_RULES: Final[str] = (
    "ART DIRECTION - every brief is drawn in one of the looks the shop prints:\n"
    "- style_preset: one of 'vintage_screenprint', 'seventies_retro', "
    "'halftone_comic', 'riso_two_color', 'hand_inked_woodcut', 'kawaii_flat', "
    "'art_nouveau' or 'distressed_band_tee'.\n"
    "- The look decides the colours, the linework and the type of the design. "
    "Do not name a style or a look in visual_style - name the look in "
    "style_preset and let it decide.\n"
    "- The look has to suit the concept: a quiet design is not a comic book "
    "cover and a loud one is not a quiet vintage print.\n"
    "- The mood is cheerful and welcoming: lively poses, happy energy and "
    "naturally colourful subjects. Even a deadpan joke gets a bright, friendly "
    "picture. Leave muted, faded, distressed, gloomy and graveyard imagery out "
    "of the scene unless the seed itself is about it.\n"
    "- A devotion is the exception: keep a saint, a sacrament or a prayer "
    "reverent and dignified, in rich colour.\n"
)


def art_direction_rules() -> str:
    """The art direction rules, for the prompts that write a brief."""
    return ART_DIRECTION_RULES


DESIGN_ONLY_RULES: Final[str] = (
    "DESIGN vs PRODUCT - the design is the artwork, never the product it is printed on:\n"
    "- concept: the design idea, NOT the product and NOT a description of the picture. "
    "The concept is the idea the buyer wears: a joke, an identity, an occasion, an "
    "attitude or a visual pun. A concept that names the product, lists what is in the "
    "picture, or names the layout is wrong. The scene shows the idea. The product "
    "itself belongs in specific_products.\n"
    "- scene_description: a concise visual description of ONLY the illustration to draw "
    "(no text, no slogans, no words - just the visual scene). Under 35 words. It is what "
    "the image generator sees, so it has to be the print artwork itself, not a photo of a "
    "product. Never mention a bag, tote, pouch, shirt, "
    "hoodie, tumbler, phone case, pillow, blanket, sticker sheet, mockup or blank. "
    "Do not describe the design printed on a mug. If the design is for a bag, describe the "
    "graphic printed on it, not the bag. A mockup cannot be printed.\n"
    "- The scene carries ONE idea, not a list of objects and not a single object "
    "sitting still on a plain field: something unexpected, something transformed or "
    "something happening. Invent that moment from the subject you were given. A "
    "list of nouns joined by 'and', or a generic figure posing with a prop, reads "
    "as clip art.\n"
    "- Do not draw a shirt, a hoodie, or other cloth in the scene unless that cloth "
    "is the subject of the idea.\n"
    "- Never put words in the scene: no quoted text, no speech bubble, no sign, banner or "
    "label that carries writing, and no 'saying' or 'reading' clauses. The image model "
    "cannot spell - a scene that asks it to draw the punchline comes back misspelled "
    "(issue #208). The punchline belongs in headline_text and tagline_text, which are "
    "drawn on the artwork afterwards with a font.\n"
    "- For layout_type 'text_only' there is no illustration and no scene_description: the "
    "design is the text.\n"
)

DIVERSITY_RULES: Final[str] = (
    "DIVERSITY - a batch is not a season:\n"
    "- The calendar events above are an opportunity, not the default. Most briefs in a "
    "batch must be evergreen: a design someone buys in any month of the year.\n"
    "- At most {max_per_theme} briefs may be tied to the same event.\n"
    "- At least {min_evergreen} briefs in the batch must NOT be tied to any event.\n"
    "- If the signals are mostly seasonal, build the evergreen briefs out of the "
    "standing themes in the signals (occupations, hobbies, pets, food, home, "
    "sports, and trades). Those briefs are the fun of the batch: a joke or a "
    "compliment. A devotion stays on a devotion seed and does not replace them.\n"
)

# The words that must not appear in the shared rules. A rule that mentions a
# holiday is a rule that pulls every brief towards that holiday.
SEASONAL_WORDS: Final[tuple[str, ...]] = (
    "halloween",
    "christmas",
    "xmas",
    "valentine",
    "easter",
    "thanksgiving",
    "mother",
    "father",
    "graduation",
    "trick or treat",
    "pumpkin",
    "spooky",
    "santa",
    "elf",
    "witch",
    "skeleton",
    "reindeer",
    "turkey",
    "pumpkin",
    "holiday",
    "super bowl",
    "football",
    "back to school",
    "teacher",
    "candy",
)

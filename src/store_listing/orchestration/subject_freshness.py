"""Keeping the subjects of a brief batch fresh.

The brief prompt used to carry every concept of the last thirty days as a
list to avoid. The model read that list as material: a welder's mask from
one early seed came back for weeks on seeds about grandmothers and canyons,
and the duplicate check only knew exact repeats (issue #423).

The prompt now gets a handful of overused subjects. The comparison with the
store happens here, after the answer: reworded repeats, copied prompt
examples and overused subjects that have nothing to do with the seed.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Final

__all__ = [
    "copied_example",
    "find_near_duplicate",
    "is_near_duplicate",
    "overused_subjects",
    "same_topic",
    "seed_topic",
    "stray_subject",
]

# Words of a search query that describe the listing and not its topic.
_LISTING: Final[frozenset[str]] = frozenset(
    [
        "women",
        "womens",
        "woman",
        "men",
        "mens",
        "man",
        "unisex",
        "adult",
        "adults",
        "youth",
        "toddler",
        "toddler",
        "girl",
        "boy",
        "comfort",
        "color",
        "colour",
        "colors",
        "colours",
        "sleeve",
        "long",
        "crewneck",
        "sweatshirt",
        "hoodie",
        "hoodies",
        "sticker",
        "stickers",
        "decal",
        "vinyl",
        "waterproof",
        "glossy",
        "set",
        "print",
        "prints",
        "poster",
        "posters",
        "digital",
        "download",
        "file",
        "svg",
        "png",
        "cotton",
        "ounce",
        "size",
        "small",
        "large",
        "medium",
        "matching",
        "personalized",
        "custom",
        "sarcastic",
        "humorous",
        "oversized",
        "soft",
        "national",
        "park",
    ]
)

# A subject in this many recent concepts is overused.
MIN_REPEATS: Final[int] = 4
MAX_SUBJECTS: Final[int] = 8
# Share of content words two concepts have in common before they are one idea.
NEAR_DUPLICATE: Final[float] = 0.6
_MIN_SHARED: Final[int] = 3

# Words about the design itself, and filler. They say nothing about a subject.
_FILLER: Final[frozenset[str]] = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "without",
        "from",
        "by",
        "into",
        "onto",
        "over",
        "under",
        "above",
        "below",
        "behind",
        "across",
        "around",
        "through",
        "between",
        "beside",
        "near",
        "as",
        "is",
        "are",
        "be",
        "being",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "their",
        "his",
        "her",
        "my",
        "our",
        "your",
        "we",
        "you",
        "i",
        "me",
        "us",
        "them",
        "they",
        "he",
        "she",
        "who",
        "what",
        "where",
        "when",
        "while",
        "each",
        "every",
        "all",
        "some",
        "any",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "single",
        "double",
        "pair",
        "trio",
        "set",
        "group",
        "both",
        "other",
        "another",
        "same",
        "more",
        "most",
        "very",
        "just",
        "only",
        "about",
        "against",
        "along",
        "amid",
        "among",
        "up",
        "down",
        "out",
        "off",
        "not",
        "no",
        "so",
        "than",
        "then",
        "too",
        "tiny",
        "small",
        "little",
        "big",
        "large",
        "giant",
        "huge",
        "oversized",
        "massive",
        "miniature",
        "monumental",
        "vintage",
        "retro",
        "classic",
        "modern",
        "cozy",
        "cute",
        "funny",
        "humor",
        "humour",
        "whimsical",
        "playful",
        "bold",
        "simple",
        "minimal",
        "minimalist",
        "flat",
        "graphic",
        "design",
        "designs",
        "designed",
        "style",
        "styled",
        "scene",
        "scenes",
        "visual",
        "visuals",
        "illustration",
        "illustrated",
        "drawing",
        "drawn",
        "art",
        "artwork",
        "image",
        "picture",
        "print",
        "emblem",
        "logo",
        "icon",
        "icons",
        "crest",
        "band",
        "badge",
        "arch",
        "arched",
        "arching",
        "arc",
        "college",
        "collegiate",
        "dictionary",
        "entry",
        "definition",
        "defined",
        "defining",
        "defines",
        "pronunciation",
        "guide",
        "made",
        "madeup",
        "invented",
        "word",
        "words",
        "phrase",
        "phrases",
        "line",
        "lines",
        "text",
        "headline",
        "kicker",
        "tagline",
        "subtitle",
        "footer",
        "script",
        "block",
        "stacked",
        "stack",
        "stacking",
        "tracked",
        "typographic",
        "typography",
        "lettering",
        "layout",
        "format",
        "formation",
        "cluster",
        "frame",
        "pun",
        "punch",
        "setup",
        "punchline",
        "entendre",
        "market",
        "label",
        "wreath",
        "ring",
        "row",
        "rows",
        "horizontal",
        "horizontally",
        "vertical",
        "arranged",
        "arrangement",
        "lineup",
        "collection",
        "pattern",
        "patterns",
        "repeating",
        "repeat",
        "repeated",
        "motif",
        "motifs",
        "scale",
        "transformation",
        "transforming",
        "transformed",
        "transforms",
        "transform",
        "becoming",
        "become",
        "juxtaposition",
        "juxtaposed",
        "narrative",
        "story",
        "moment",
        "action",
        "mid",
        "caught",
        "unexpected",
        "ordinary",
        "extraordinary",
        "mundane",
        "everyday",
        "object",
        "objects",
        "subject",
        "subjects",
        "item",
        "items",
        "thing",
        "things",
        "element",
        "elements",
        "symbol",
        "symbols",
        "shape",
        "shapes",
        "center",
        "centre",
        "middle",
        "side",
        "sides",
        "top",
        "bottom",
        "left",
        "right",
        "background",
        "space",
        "fill",
        "filling",
        "fills",
        "filled",
        "cover",
        "covering",
        "different",
        "distinct",
        "unique",
        "various",
        "matching",
        "related",
        "assorted",
        "several",
        "multiple",
        "featuring",
        "features",
        "showing",
        "shows",
        "show",
        "forming",
        "form",
        "forms",
        "create",
        "creating",
        "creates",
        "read",
        "reads",
        "reading",
        "clause",
        "sentence",
        "message",
        "theme",
        "themed",
        "idea",
        "concept",
        "identity",
        "pride",
        "enthusiast",
        "enthusiasts",
        "lover",
        "lovers",
        "fan",
        "fans",
        "life",
        "lifestyle",
        "vibe",
        "vibes",
        "energy",
        "spirit",
        "attitude",
        "celebration",
        "celebrate",
        "celebrating",
        "observance",
        "traditional",
        "seasonal",
        "holiday",
        "event",
        "day",
        "days",
        "week",
        "weekend",
        "night",
        "morning",
        "time",
        "year",
        "new",
        "happy",
        "merry",
        "family",
        "families",
        "home",
        "house",
        "people",
        "person",
        "shirt",
        "shirts",
        "tee",
        "activity",
        "adventure",
        "still",
        "quiet",
        "calm",
        "warm",
        "bright",
        "dark",
        "light",
        "old",
        "good",
        "best",
        "great",
        "real",
        "true",
        "short",
        "long",
        "full",
        "half",
        "open",
        "close",
        "inside",
        "outside",
        "together",
        "apart",
        "alone",
    ]
)

# Words too broad to be a subject, and the calendar. A holiday or a season
# fills a month of concepts on purpose, so it is never overused.
_BROAD: Final[frozenset[str]] = frozenset(
    [
        "tool",
        "setting",
        "face",
        "expressive",
        "expression",
        "break",
        "work",
        "worker",
        "working",
        "job",
        "hobby",
        "hobbies",
        "hobbyist",
        "trade",
        "outdoor",
        "outdoors",
        "nature",
        "landscape",
        "world",
        "place",
        "scene",
        "character",
        "christmas",
        "xmas",
        "advent",
        "nativity",
        "epiphany",
        "easter",
        "lent",
        "halloween",
        "thanksgiving",
        "valentine",
        "guadalupe",
        "immaculate",
        "conception",
        "feast",
        "saint",
        "soul",
        "souls",
        "memorial",
        "independence",
        "winter",
        "spring",
        "summer",
        "autumn",
        "fall",
        "festive",
        "gift",
        "gifts",
        "ornament",
        "ornaments",
        "snow",
        "eve",
        "midnight",
        "countdown",
        "firework",
        "fireworks",
        "party",
        "graduation",
        "birthday",
        "anniversary",
        "season",
        "seasons",
        "january",
        "february",
        "march",
        "april",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "sunday",
        "monday",
        "friday",
        "saturday",
        "mother",
        "father",
        "grandma",
        "grandpa",
        "grandmother",
        "grandfather",
        "parent",
        "parents",
        "love",
        "heart",
        "hearts",
        "smile",
        "smiling",
        "hand",
        "hands",
        "eyes",
        "head",
        "body",
        "feet",
        "twist",
        "witty",
        "clever",
        "humorous",
        "joke",
        "mask",
        "helmet",
        "shop",
        "sign",
    ]
)

# Examples that used to sit in the brief prompts and kept coming back as
# designs. Each entry is the words that together give the copy away.
_EXAMPLES: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("a goldfish in a business suit", ("goldfish", "suit")),
    ("a garden gnome driving a night train", ("gnome", "train")),
    ("a paper crane unfolding into a real crane", ("paper", "crane", "unfold")),
    ("a raincloud knitting itself into a scarf", ("raincloud", "scarf")),
    ("a teacup the size of a cathedral", ("teacup", "cathedral")),
    ("a teacup the size of a cathedral", ("tea", "cup", "cathedral")),
    ("a mountain range growing out of a matchbox", ("mountain", "matchbox")),
    ("a raccoon caught mid-heist", ("raccoon", "heist")),
    ("a tortoise crossing a finish line", ("tortoise", "finish")),
    ("five teacups in a line", ("five", "teacup")),
    ("lightning bolts and daisies", ("lightning", "dais")),
    ("tiny submarines and teacups", ("submarine", "teacup")),
    ("a raccoon where the gargoyle belongs", ("raccoon", "gargoyle")),
    ("a teapot as a lighthouse", ("teapot", "lighthouse")),
    ("a dragon made of paper cranes", ("dragon", "paper", "crane")),
    ("a bowl of mixed nuts", ("bowl", "mixed", "nut")),
)

_EXAMPLE_LINES: Final[tuple[str, ...]] = (
    "quit hogging",
    "sunday supper at home",
    "supper at home is the best meal",
    "cats sleep here",
    "the little things i love",
    "fuhn kul",
    "fuhn kl",
    "powered by coffee",
    "kitchen commute",
    "sleep is for other people",
    "i brought snacks",
    "crush the day",
    "loud and proud",
    "made with soup and patience",
    "home is where the kettle is",
    "ghosting the meeting",
)

# Words of one topic. A hiker belongs to a seed about a national park.
_TOPICS: Final[tuple[frozenset[str], ...]] = tuple(
    frozenset(topic.split())
    for topic in (
        "hike hiker hiking trail park canyon mountain summit camp camper camping outdoors",
        "coffee espresso latte cappuccino cafe barista brew caffeine",
        "kitchen cook cooking chef bake baker baking recipe food",
        "garden gardener gardening plant grow grower flower bloom",
        "workshop woodwork woodworker carpenter maker craft garage",
    )
)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "mas")):
        return word[:-1]
    return word


def _words(text: str | None) -> list[str]:
    lowered = (text or "").lower().replace("’", "'")
    lowered = re.sub(r"'s\b|s'(?=\s|$)", lambda m: "s" if m.group(0) == "s'" else "", lowered)
    return re.findall(r"[a-z]+|\d+", lowered)


def _content(text: str | None) -> frozenset[str]:
    return frozenset(
        _stem(word)
        for word in _words(text)
        if word not in _FILLER and _stem(word) not in _FILLER and (len(word) > 2 or word.isdigit())
    )


def _root(word: str) -> str:
    """A coarse root, so 'welder', 'welding' and 'weld' meet."""
    for suffix in ("ing", "ers", "er", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word.rstrip("e")[:6]


def overused_subjects(concepts: Iterable[str], limit: int = MAX_SUBJECTS) -> list[str]:
    """The few subjects that keep coming back in recent concepts."""
    counts: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    for concept in concepts:
        roots: set[str] = set()
        for word in _content(concept):
            if word.isdigit() or len(word) < 4 or word in _BROAD:
                continue
            root = _root(word)
            spellings.setdefault(root, Counter())[word] += 1
            roots.add(root)
        counts.update(roots)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        min(spellings[root].items(), key=lambda item: (-item[1], item[0]))[0]
        for root, count in ranked[:limit]
        if count >= MIN_REPEATS
    ]


def is_near_duplicate(first: str, second: str) -> bool:
    """Whether two concepts say the same thing in other words."""
    return _overlaps(_content(first), _content(second))


def find_near_duplicate(concept: str, others: Iterable[str]) -> str | None:
    """The first of the other concepts that says the same thing."""
    content = _content(concept)
    if len(content) < _MIN_SHARED:
        return None
    return next((other for other in others if _overlaps(content, _content(other))), None)


def _overlaps(first: frozenset[str], second: frozenset[str]) -> bool:
    shared = len(first & second)
    if shared < _MIN_SHARED:
        return False
    return shared / len(first | second) >= NEAR_DUPLICATE


def copied_example(text: str | None) -> str | None:
    """The old prompt example this text copies, or None."""
    words = _words(text)
    if not words:
        return None
    joined = f" {' '.join(words)} "
    for line in _EXAMPLE_LINES:
        if f" {line} " in joined:
            return line
    for example, parts in _EXAMPLES:
        if all(any(word.startswith(part) for word in words) for part in parts):
            return example
    return None


def stray_subject(text: str, overused: Sequence[str], seeds: Iterable[str]) -> str | None:
    """An overused subject in this text that none of its seeds is about.

    A concept that also names something from its seed is on topic, and the
    overused subject is only a detail of it.
    """
    if not overused:
        return None
    present = {_root(word) for word in _content(text)}
    allowed = {_root(_stem(word)) for seed in seeds for word in _words(seed)}
    for topic in _TOPICS:
        roots = {_root(word) for word in topic}
        if roots & allowed:
            allowed |= roots
    if not allowed or any(_related(root, allowed) for root in present):
        return None
    for subject in overused:
        root = _root(subject)
        if root in present:
            return subject
    return None


def _topic(query: str) -> frozenset[str]:
    head = re.split(r"[|,:]", query, maxsplit=1)[0]
    return frozenset(
        _root(word) for word in _content(head) if word not in _LISTING and not word.isdigit()
    )


# A seed about somebody else's characters cannot be pinned to a slot.
_FRANCHISE = re.compile(
    r"\b(?:anime|manga|demon slayer|hero academia|naruto|one piece|jujutsu|lyrics?|"
    r"metallica|fan ?art|cosplay|k-?pop|fandom|tv show|movie)\b",
    re.IGNORECASE,
)
# Listing words taken out of the seed a slot shows.
_PRODUCT_WORDS = re.compile(
    r"\b(?:(?:for|in)\s+)?(?:\d+%\s+)?(?:t[\s-]?shirts?|tshirts?|shirts?|tees?|hoodies?|"
    r"sweatshirts?|crewnecks?|tank tops?|long sleeve|v[\s-]?neck|comfort colors?|unisex|"
    r"wom[ae]ns?|women's|m[ae]ns?|men's|kids|boys|girls|toddlers?|youth|adults?|"
    r"stickers?|decals?|vinyl|kiss[\s-]cut|die[\s-]cut|waterproof|glossy|posters?|"
    r"wall art|framed|bella\+canvas|garment[\s-]dyed|physical|card stock|\d+x\d+|"
    r"puzzles?|ornaments?|pajamas?|pyjamas?|pjs?|mugs?|tumblers?|blankets?|socks|"
    r"digital|download|svg|png|graphic|gifts?|merch|apparel|clothing|cotton|"
    r"funny|cute|trendy|vintage|retro|matching|custom|personalized|oversized)\b",
    re.IGNORECASE,
)
_EMPTY_TOPIC = frozenset(
    [
        "set",
        "sheet",
        "pack",
        "bundle",
        "last",
        "season",
        "style",
        "design",
        "designs",
        "art",
        "print",
        "prints",
        "bedroom",
        "room",
        "decor",
        "novelty",
        "quirky",
        "names",
        "name",
        "sayings",
        "phrases",
        "ideas",
        "idea",
        "best",
        "new",
        "old",
        "the",
        "and",
        "for",
        "with",
        "of",
        "in",
        "on",
        "a",
        "an",
        "or",
        "to",
        "small",
        "large",
        "original",
        "handmade",
    ]
)


def seed_topic(query: str) -> str | None:
    """The topic of a search query without its listing words, or None.

    None means the query has no topic worth pinning a brief to: a franchise,
    or nothing but product words.
    """
    text = query.replace("_", " ").replace("&quot;", " ").replace("&amp;", "&")
    if _FRANCHISE.search(text):
        return None
    parts: list[str] = []
    for part in re.split(r"[|,:;()]|\s[-–—]\s", text):
        cleaned = _PRODUCT_WORDS.sub(" ", part).replace('"', " ")
        cleaned = " ".join(re.sub(r"(?<!\w)'|'(?!\w)", " ", cleaned).split())
        cleaned = re.sub(
            r"(?:\s+(?:for|in|with|and|or|the|of|on|&))+$", "", cleaned, flags=re.IGNORECASE
        )
        cleaned = re.sub(r"^(?:(?:for|in|with|and|or|&)\s+)+", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip(" -&'.")
        if any(word not in _EMPTY_TOPIC and len(word) > 2 for word in _words(cleaned)):
            parts.append(cleaned)
        if len(parts) == 2:
            break
    if not parts:
        return None
    return " ".join(", ".join(parts).split()[:12]).rstrip(",")


def same_topic(first: str, second: str) -> bool:
    """Whether two search queries are about the same thing."""
    one, other = _topic(first), _topic(second)
    if not one or not other:
        return first.strip().lower() == second.strip().lower()
    return len(one & other) / min(len(one), len(other)) >= 0.5


def _related(root: str, allowed: set[str]) -> bool:
    """Whether a word of the concept comes from the seeds: 'camp', 'campfire'."""
    if root in allowed:
        return True
    return len(root) >= 4 and any(
        len(other) >= 4 and (root.startswith(other) or other.startswith(root)) for other in allowed
    )

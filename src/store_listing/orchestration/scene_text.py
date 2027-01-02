"""Keep words out of the scene description.

The image model cannot spell. A scene that says "a grinning pumpkin with a
speech bubble saying 'To get to the other side!'" asks it to draw words, and
it draws them wrong: the image of brief #100 carried a bubble that read "To
get to the onthe sid!" (issue #208).

The scene is sanitised before it reaches the image model, so a scene that
describes lettering loses the lettering and keeps the picture.
"""

from __future__ import annotations

import re

__all__ = [
    "has_lettering",
    "lettering_cues",
    "readable_mark_cues",
    "strip_lettering",
    "with_plain_clock_faces",
]

# A quoted span is a word the image model has to spell.
_QUOTE_CHARS = r"[‘’“”\"']"

_QUOTED_SOURCE = rf"{_QUOTE_CHARS}[^‘’“”\"']{{0,120}}{_QUOTE_CHARS}"

_QUOTED = re.compile(_QUOTED_SOURCE)

# The things in a picture that hold words. They always do.
_STRONG_NOUNS = r"speech\s+bubbles?|bubbles?|lettering|slogans?|captions?|handwriting|watermarks?"

# The things that hold words only when they are said to hold words. A book
# title is a word in a sentence, not a word in the picture.
_WEAK_NOUNS = r"signboards?|signs?|banners?|placards?|labels?|titles?|text|words?"

# The verb that says the thing holds words.
_CUE = (
    r"(?:that\s+|which\s+|who\s+)?"
    r"(?:says?|say|saying|reads?|reading|states?|state|inscribes?|inscribing|"
    r"emblazoned|spells?|spelling)"
)

# The connector that belongs to the thing that is removed with it.
_CONNECTOR = r"(?:(?:with|and|or|plus|featuring|holding)\s+(?:the|a|an)\s+)?"

# A weak noun with words in it: "a sign that says 'OPEN'".
_WEAK_WITH_WORDS = re.compile(
    rf"{_CONNECTOR}(?:\b{_WEAK_NOUNS}\b)(?:\s+{_CUE}\b)?\s*[:\-]?\s*{_QUOTED_SOURCE}",
    re.IGNORECASE,
)

# A weak noun with a verb: "a sign that says".
_WEAK_WITH_CUE = re.compile(rf"(?:\b{_WEAK_NOUNS}\b)\s+{_CUE}\b", re.IGNORECASE)

# A strong noun, with its verb and its words: "a speech bubble saying 'hi'".
_STRONG_WITH_WORDS = re.compile(
    rf"{_CONNECTOR}(?:\b{_STRONG_NOUNS}\b)(?:\s+{_CUE}\b)?(?:\s*{_QUOTED_SOURCE})?",
    re.IGNORECASE,
)

# The words that are left over when the picture is taken away.
_FILLER_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "read",
        "reads",
        "saying",
        "says",
        "that",
        "the",
        "to",
        "which",
        "with",
    }
)


def _tidy(text: str) -> str:
    """Tidy up what is left after the lettering is taken out."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\s*([,.;:!?])", r"\2", cleaned)
    # A connector that lost its noun: "with with".
    cleaned = re.sub(r"\b(\w+)\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" ,;:.!?-")

    words = re.findall(r"[A-Za-z0-9]+", cleaned)
    if words and all(word.lower() in _FILLER_WORDS for word in words):
        # Nothing is left to draw.
        return ""
    return cleaned


def lettering_cues(text: str) -> list[str]:
    """The parts of the scene that ask for words in the picture."""
    if not text:
        return []

    cues: list[str] = []
    for pattern in (_WEAK_WITH_WORDS, _WEAK_WITH_CUE, _STRONG_WITH_WORDS, _QUOTED):
        cues.extend(match.group(0) for match in pattern.finditer(text))
    return cues


def has_lettering(text: str) -> bool:
    """Whether the scene asks for words in the picture."""
    return bool(lettering_cues(text))


def strip_lettering(text: str) -> str:
    """The scene without the words it asks the image model to spell."""
    if not text or not text.strip():
        return text

    cleaned = text
    for pattern in (_WEAK_WITH_WORDS, _WEAK_WITH_CUE, _STRONG_WITH_WORDS, _QUOTED):
        cleaned = pattern.sub(" ", cleaned)
    return _tidy(cleaned)


# Words that name something a person would read (issue #430).
_MARK_NOUN = (
    r"(?:text|texts|words?|wording|wordmarks?|letters|lettering|numerals?|numbers?|numbered|"
    r"digits?|typography|typographic|typefaces?|fonts?|script|calligraphy|cursive|"
    r"inscriptions?|inscribed|monograms?|headlines?|phrases?|labell?ed|writing|handwriting|"
    r"slogans?|captions?)"
)

_READABLE_MARK = re.compile(
    rf"\b{_MARK_NOUN}\b|\b\d{{1,2}}:\d{{2}}\b|(?<![\w#.$-])(?:19|20)\d{{2}}(?![\w%-])",
    re.IGNORECASE,
)

# Phrases that use those words without asking for them to be drawn.
_HARMLESS_MARK = re.compile(
    rf"\b(?:{_MARK_NOUN}|sign|label)[- ]free\b"
    r"|\b(?:a|any|the|large|small|limited|even|odd)\s+number\s+of\b"
    r"|\b(?:unprinted|empty|blank|open|clear|space|room|gap|band|area|reserved?|left)"
    r"(?:\s+\w+){0,3}?\s+for\s+(?:\w+\s+){0,3}?" + _MARK_NOUN + r"\b(?:\s+\w+)?",
    re.IGNORECASE,
)

_NEGATION = re.compile(
    r"\b(?:no|without|zero|avoid(?:ing)?|omit(?:ting)?|exclud(?:e|ing)|instead\s+of|"
    r"rather\s+than|in\s+place\s+of|free\s+(?:of|from)|devoid\s+of|absence\s+of|"
    r"lack(?:ing)?|replac(?:e|ing)|remov(?:e|ing)|never|not|nor|neither)\b",
    re.IGNORECASE,
)
_SCOPE_END = re.compile(
    r"[.;:!?\n]|\b(?:with|featuring|showing|displaying|but|except|while|beside|around|above|"
    r"below|beneath|under|over|surrounded|flanked)\b",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(
    r"^\s*(?:(?:or|nor|and|any)\s+)*(?:[\w-]+\s+){0,2}[\w-]+\s*$", re.IGNORECASE
)


def _is_negated(text: str, start: int) -> bool:
    """Whether the word at ``start`` is one the scene says to leave out."""
    before = _SCOPE_END.split(text[:start])[-1]
    negations = list(_NEGATION.finditer(before))
    if not negations:
        return False
    items = before[negations[-1].end() :].split(",")
    if len(items[0].split()) > 6:
        return False
    # "without words, letters, or numbers" carries on over short list items.
    if len(items) == 1:
        return True
    rest = _SCOPE_END.split(text[start:])[0]
    joined = re.search(r"\b(?:or|nor|and)\b", items[-1] + rest, re.IGNORECASE)
    return (
        bool(joined)
        and len(items[-1].split()) <= 3
        and all(_LIST_ITEM.match(item) for item in items[1:-1])
    )


def readable_mark_cues(text: str) -> list[str]:
    """The words of a scene that ask for text or numbers in the picture.

    Wider than ``lettering_cues``: "floating numerals" and "decorative script"
    quote nothing, and the image model still draws them (issue #430).
    """
    cleaned = _HARMLESS_MARK.sub(" ", text or "")
    return [
        match.group(0)
        for match in _READABLE_MARK.finditer(cleaned)
        if not _is_negated(cleaned, match.start())
    ]


_CLOCK = re.compile(
    r"\b(?:clocks?|clockfaces?|clock\s*faces?|timepieces?|stopwatch(?:es)?|wristwatch(?:es)?|"
    r"pocket\s*watch(?:es)?|watch\s*faces?)\b",
    re.IGNORECASE,
)
_PLAIN_FACE = re.compile(
    r"\b(?:blank|empty|unmarked|tick\s+marks?|(?:numeral|number|digit)[- ]free|"
    r"digital)\b",
    re.IGNORECASE,
)
_CLOCK_NUMERALS = re.compile(
    r"(?:\s*,)?(?:\s+(?:with|featuring|showing|displaying|bearing|having|and))?"
    r"(?:\s+(?:the|its|their|a|large|big|bold|stylized|floating|dynamic|golden|gold|black|"
    r"white|classic|ornate|glowing|oversized|visible|prominent|roman|arabic))*"
    r"\s+(?:numerals?|numbers|digits)\b",
    re.IGNORECASE,
)
_CLOCK_TIME = re.compile(
    r"\s+(?:showing|displaying|reading|set\s+(?:to|at)|at)\s+\d{1,2}:\d{2}"
    r"(?:\s*(?:,|and|or)\s*\d{1,2}:\d{2})*",
    re.IGNORECASE,
)

CLOCK_FACE_HINT = "each clock face marked only with simple short tick marks"


def with_plain_clock_faces(scene: str) -> str:
    """Ask for tick marks on the clocks of a scene.

    A clock comes back with numerals unless the prompt says what goes in
    their place, and numerals fail the lettering check (issue #430).
    """
    if not scene or not _CLOCK.search(scene):
        return scene
    cleaned = _CLOCK_TIME.sub("", scene)

    def drop(match: re.Match[str]) -> str:
        start = match.start() + match.group(0).rfind(match.group(0).split()[-1])
        if _is_negated(match.string, start) or re.match(
            r"[- ]free", match.string[match.end() :], re.IGNORECASE
        ):
            return match.group(0)
        return ""

    cleaned = _CLOCK_NUMERALS.sub(drop, cleaned)
    if _PLAIN_FACE.search(cleaned):
        return cleaned
    return f"{cleaned.rstrip(' .,;')}, {CLOCK_FACE_HINT}"

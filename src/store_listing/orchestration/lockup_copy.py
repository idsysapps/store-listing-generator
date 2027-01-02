"""The words of a commercial lockup, written as one phrase.

A lockup spreads one phrase over several short lines. Asked for each line on
its own, the model filled them with loose nouns ("trail / hike / crunch"),
and the line-by-line editor then judged every piece as a fragment (issue
#423). Here the model writes whole phrases, best first, and the code splits
the first one that fits across the lines of the layout.
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from store_listing.orchestration.brand_guard import licensed_brand
from store_listing.orchestration.brief_mix import is_devotion_text
from store_listing.orchestration.content_scope import content_rejection
from store_listing.orchestration.design_silhouettes import (
    reading_order,
    rendered_visual_style,
    silhouette_for,
)
from store_listing.orchestration.guiding_trends import canonical_guiding_phrase
from store_listing.orchestration.headline_voice import LIST_SEPARATOR
from store_listing.orchestration.json_response import extract_json_objects, merge_items
from store_listing.orchestration.llm_client import create_answer
from store_listing.orchestration.subject_freshness import (
    copied_example,
    find_near_duplicate,
    seed_topic,
)

logger = logging.getLogger(__name__)

__all__ = ["split_phrase", "write_lockup_copy", "writes_lockup_copy"]

_FIELDS: Final[tuple[str, ...]] = ("kicker", "headline", "subtitle", "tagline", "footer")


@dataclass(frozen=True)
class _Shape:
    """How many words a phrase has, and how they are shared out."""

    fewest: int
    most: int
    # (field, fewest words, most words, preferred words), in reading order.
    lines: tuple[tuple[str, int, int, int], ...]
    kind: str = "a joke, a proud claim or a warm thought"


_STACK: Final = (("kicker", 1, 4, 2), ("headline", 1, 2, 1), ("tagline", 1, 3, 2))

_SHAPES: Final[dict[str, _Shape]] = {
    "collegiate_arch": _Shape(
        3,
        3,
        (("kicker", 1, 1, 1), ("headline", 1, 1, 1), ("tagline", 1, 1, 1)),
        "a catchy motto",
    ),
    "vintage_stack": _Shape(4, 7, _STACK),
    "retro_badge": _Shape(4, 7, _STACK),
    "band_crest": _Shape(4, 7, (("headline", 1, 2, 2), ("kicker", 1, 3, 2), ("tagline", 1, 3, 2))),
    "market_label": _Shape(
        5,
        10,
        (
            ("headline", 1, 2, 1),
            ("subtitle", 1, 3, 2),
            ("kicker", 1, 1, 1),
            ("tagline", 1, 1, 1),
            ("footer", 1, 4, 2),
        ),
    ),
    "pun_frame": _Shape(
        3,
        7,
        (("headline", 2, 4, 3), ("tagline", 1, 3, 2)),
        "a pun or a cheeky joke about the thing in the picture, with the payoff at the end",
    ),
    "icon_row": _Shape(1, 4, (("tagline", 1, 4, 3),)),
    "icon_wreath": _Shape(3, 8, (("tagline", 3, 8, 5),), "a warm or witty thought"),
}

# Words that lean on the next one. A line should not end on them, and the
# biggest word of a layout should not be one of them.
_LEANING: Final[frozenset[str]] = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "my",
        "your",
        "our",
        "is",
        "are",
        "i",
        "i'm",
        "it's",
        "than",
        "that",
        "over",
        "under",
        "into",
        "as",
        "this",
        "your",
        "be",
    ]
)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_UNPRINTABLE = re.compile(r"[;/()\[\]\"“”#*_<>|{}=+~^]|\.\.|[^\x20-\x7e’]")


def writes_lockup_copy(brief: Any) -> bool:
    """Whether the words of this brief are written here."""
    spec = silhouette_for(getattr(brief, "silhouette", None))
    return spec is not None and (spec.id in _SHAPES or spec.id == "dictionary")


def _bare(word: str) -> str:
    return word.lower().strip(",.!?;")


def _clean(text: str) -> str:
    text = re.sub(r"\s*[:—–]\s*|\s+-\s+", ", ", text.replace("’", "'"))
    text = " ".join(text.split()).strip(" .,\"'")
    if text.isupper():
        text = text.lower()
        text = re.sub(r"\bi\b", "I", text)
    return text


def split_phrase(phrase: str, silhouette: str) -> dict[str, str] | None:
    """The phrase shared out over the lines of a layout, or None if it won't fit."""
    shape = _SHAPES.get(silhouette)
    if shape is None:
        return None
    words = _clean(phrase).split()
    if not shape.fewest <= len(words) <= shape.most:
        return None
    if len(shape.lines) == 1:
        return {shape.lines[0][0]: " ".join(words)}

    best: tuple[float, list[list[str]]] | None = None
    ranges = [range(low, high + 1) for _, low, high, _ in shape.lines]
    for sizes in itertools.product(*ranges):
        if sum(sizes) != len(words):
            continue
        cost = 0.0
        parts: list[list[str]] = []
        start = 0
        for (name, _, _, preferred), size in zip(shape.lines, sizes, strict=True):
            part = words[start : start + size]
            start += size
            parts.append(part)
            cost += abs(size - preferred)
            # A pause inside a line reads worse than a pause between lines.
            cost += 4 * sum(word[-1] in ",.!?;" for word in part[:-1])
            if start < len(words):
                if part[-1][-1] in ",.!?;":
                    cost -= 3
                elif _bare(part[-1]) in _LEANING:
                    cost += 2
            if name == "headline" and size == 1 and _bare(part[0]) in _LEANING:
                cost += 2
        if best is None or cost < best[0]:
            best = (cost, parts)
    if best is None:
        return None
    return {
        name: " ".join(part).rstrip(",.;")
        for (name, *_), part in zip(shape.lines, best[1], strict=True)
    }


def _entry(option: Any) -> dict[str, str] | None:
    """A dictionary entry from the model, or None when a part is unusable."""
    if not isinstance(option, dict):
        return None
    word, sound, meaning = (
        " ".join(str(option.get(key) or "").split())
        for key in ("word", "pronunciation", "definition")
    )
    word = word.strip(" .\"'")
    if not re.fullmatch(r"[A-Za-z][A-Za-z'-]{2,17}", word):
        return None
    if not 5 <= len(meaning.split()) <= 18:
        return None
    match = re.search(r"\(([^)]{2,40})\)", sound)
    spoken = (match.group(1) if match else re.split(r"\s[-–—]\s", sound)[0]).strip(" /.")
    if not spoken or len(spoken.split()) > 2:
        return None
    speech = re.search(r"\b(noun|verb|adjective|adverb|interjection)\b", sound.lower())
    return {
        "headline": word[0].upper() + word[1:],
        "subtitle": f"({spoken}) - {speech.group(1) if speech else 'noun'}",
        "tagline": meaning,
    }


def _picture(brief: Any) -> str:
    spec = silhouette_for(brief.silhouette)
    scene = brief.scene_description or ""
    if spec is not None and spec.keep_out:
        scene = scene.replace(spec.keep_out, "")
    return scene.strip(" .")


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("'", "")))


def _carries(text: str, trend: str) -> bool:
    phrase = _plain(trend)
    if not phrase:
        return False
    return f" {phrase} " in f" {_plain(text)} " or canonical_guiding_phrase(text) == trend


def _merged_trend(brief: Any, topic: str, trends: Sequence[str]) -> str | None:
    """The live phrase this brief merged into its idea, if any (issue #421)."""
    source = f"{brief.concept or ''}. {' '.join(reading_order(brief))}"
    for trend in trends:
        if _carries(source, trend) and not _carries(topic, trend):
            return trend
    return None


def _facts(brief: Any, topic: str) -> str:
    facts = [f"Topic: {topic or brief.concept}"]
    if topic:
        facts.append(f"Rough idea (optional): {brief.concept}")
    if brief.audience:
        facts.append(f"Who wears it: {brief.audience}")
    picture = _picture(brief)
    if picture:
        facts.append(f"Picture on the shirt: {picture}")
    return "\n".join(facts)


def _is_greeting(brief: Any) -> bool:
    return brief.silhouette == "icon_row" and brief.idea_device == "collection"


def _prompt(
    brief: Any, topic: str, used: Sequence[str], *, retry: bool, trend: str | None = None
) -> list[dict[str, str]]:
    rules = (
        "Keep it wholesome and family friendly. No brand names, famous slogans, song "
        "lyrics or years, and never mention the shirt itself.\n"
        "Only if the topic itself cannot be sold (it is explicit, occult or "
        "blasphemous, it is a licensed character or brand, or it turns a hobby, food, "
        "pet or trade into a saint or a prayer), set 'reject' to a short reason. "
        "Otherwise 'reject' is null.\n"
    )
    if trend:
        rules += f"Keep the trending phrase '{trend}' word for word in every option.\n"
    if used:
        rules += "Other shirts already say this, so say something else: " + "; ".join(used)
        rules += "\n"
    if brief.silhouette == "dictionary":
        task = (
            "Invent 5 funny dictionary entries for this t-shirt, the best first. 'word' "
            "is one made-up word that blends two real words from this topic. "
            "'pronunciation' is how it sounds, in plain letters. 'definition' is one "
            "short, funny sentence of about 10 words.\n"
        )
        answer = (
            '{"reject": null, "options": [{"word": "...", '
            '"pronunciation": "(syl-la-bles) - noun", "definition": "..."}]}'
        )
    else:
        shape = _SHAPES[brief.silhouette]
        if _is_greeting(brief):
            task = "Write 6 short greetings for this occasion, 2 or 3 words each.\n"
        else:
            length = (
                f"exactly {shape.most} words"
                if shape.fewest == shape.most
                else f"{shape.fewest} to {shape.most} words"
            )
            task = (
                f"Think of 10 things a fan of this topic would say. Turn each into a "
                f"t-shirt slogan of {length}: {shape.kind} in the wearer's own voice. "
                "Use plain, natural English that sounds right when spoken. Do not "
                "describe the picture.\n"
            )
            if retry:
                task += f"Count the words carefully: only slogans of {length} fit.\n"
        sample = " ".join(["word"] * shape.most) if shape.fewest == shape.most else "..."
        answer = f'{{"reject": null, "options": ["{sample}"]}}'
    return [
        {
            "role": "user",
            "content": f"{_facts(brief, topic)}\n\n{task}{rules}Return only JSON: {answer}",
        }
    ]


def _pick_prompt(brief: Any, topic: str, choices: Sequence[str]) -> list[dict[str, str]]:
    listed = "\n".join(f"{number}. {choice}" for number, choice in enumerate(choices, 1))
    return [
        {
            "role": "user",
            "content": f"{_facts(brief, topic)}\n\nWhich of these would sell best on a "
            "t-shirt? Pick the one that is funniest or proudest and sounds like natural, "
            "grammatical English. Avoid awkward word order, loose nouns and anything "
            f'crude.\n{listed}\n\nReturn only JSON: {{"best": 1}}',
        }
    ]


def _usable(text: str, brief: Any, topic: str, used: Sequence[str]) -> bool:
    if licensed_brand(text) or content_rejection(("copy", text)) or copied_example(text):
        return False
    if any(year not in topic for year in _YEAR.findall(text)):
        return False
    source = " ".join([topic, brief.concept or "", _picture(brief), *reading_order(brief)])
    if is_devotion_text(text) and not is_devotion_text(source):
        return False
    key = _bare(text)
    return key not in {_bare(other) for other in used} and not find_near_duplicate(text, used)


def _candidates(
    options: Sequence[Any], brief: Any, topic: str, used: Sequence[str]
) -> dict[str, dict[str, str]]:
    """The options that fit the layout and may be printed, by their text."""
    found: dict[str, dict[str, str]] = {}
    for option in options:
        if brief.silhouette == "dictionary":
            lines = _entry(option)
            text = f"{lines['headline']}: {lines['tagline']}" if lines else ""
        else:
            if isinstance(option, list):
                option = " ".join(str(word) for word in option)
            if not isinstance(option, str):
                continue
            text = _clean(option)
            if _UNPRINTABLE.search(text) or len(LIST_SEPARATOR.findall(text)) >= 3:
                continue
            lines = split_phrase(text, brief.silhouette)
        if lines and _usable(text, brief, topic, used):
            found.setdefault(text, lines)
    return found


def _ask(
    llm_completions: Any, model: str, messages: list[dict[str, str]], temperature: float
) -> list[dict[str, Any]]:
    raw, error = create_answer(
        llm_completions, model, messages, "copy_review", temperature=temperature
    )
    if error is not None:
        return []
    try:
        return extract_json_objects(raw.parse().choices[0].message.content or "")
    except Exception as failure:  # noqa: BLE001 - the draft is still usable
        logger.info("Lockup copy could not be read: %s", failure)
        return []


def _best(
    llm_completions: Any,
    model: str,
    brief: Any,
    topic: str,
    found: dict[str, dict[str, str]],
) -> dict[str, str]:
    choices = list(found)
    if len(choices) > 1:
        for answer in _ask(llm_completions, model, _pick_prompt(brief, topic, choices), 0):
            number = str(answer.get("best", "")).strip()
            if number.isdigit() and 1 <= int(number) <= len(choices):
                return found[choices[int(number) - 1]]
    return found[choices[0]]


def write_lockup_copy(
    llm_completions: Any,
    model: str,
    brief: Any,
    *,
    seeds: Mapping[int, str] | None = None,
    used: Sequence[str] = (),
    attempts: int = 2,
    trends: Sequence[str] = (),
) -> Any | None:
    """The brief with fresh words, the unchanged brief, or None to drop it.

    The model offers several phrases and then picks among those that fit. A
    call that fails or offers nothing usable leaves the draft in place.
    """
    topics = [seed_topic((seeds or {}).get(seed_id, "")) for seed_id in brief.source_seed_ids]
    topic = " and ".join(dict.fromkeys(t for t in topics if t))
    draft = " ".join(reading_order(brief))
    trend = _merged_trend(brief, topic, trends)
    for attempt in range(attempts):
        messages = _prompt(brief, topic, used, retry=attempt > 0, trend=trend)
        objects = _ask(llm_completions, model, messages, 0.7)
        reason = next((o["reject"] for o in objects if o.get("reject")), None)
        if (
            isinstance(reason, str)
            and reason.strip().lower() not in ("", "null", "none", "no", "n/a", "false")
            and not _is_greeting(brief)
        ):
            logger.info("Dropping brief %r: %s", brief.concept, reason)
            return None
        options = merge_items(objects, "options")
        if options and _is_greeting(brief):
            # The greeting written with the row is often the right one.
            options = [draft, *options]
        found = _candidates(options, brief, topic, used)
        if trend:
            found = {text: lines for text, lines in found.items() if _carries(text, trend)}
        if found:
            lines = _best(llm_completions, model, brief, topic, found)
            changes: dict[str, Any] = {f"{name}_text": lines.get(name) for name in _FIELDS}
            updated = replace(brief, stacked_kicker=None, **changes)
            logger.info(
                "Lockup copy for %r: %s -> %s",
                brief.concept,
                draft,
                " / ".join(reading_order(updated)),
            )
            return replace(updated, visual_style=rendered_visual_style(updated))
    logger.info("Keeping the draft words of %r: no usable phrase came back", brief.concept)
    return brief

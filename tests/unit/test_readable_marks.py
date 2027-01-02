"""Scenes that ask the image model for words or numbers (issue #430)."""

import pytest

from store_listing.orchestration.scene_text import readable_mark_cues, with_plain_clock_faces


@pytest.mark.parametrize(
    "scene",
    [
        "two timepieces with stylized cracks, floating dynamic numerals, ink splatter",
        "Two bold, simplified numerals 6 and 7",
        "wrench and hammer arranged in an arc, decorative script across center",
        "a badge with pine icons, swirling winter adventure text around curved edge",
        "a large script word in the center, flanked by smaller block text lines",
        "a balloon forming the number 2027",
        "bold typography over a mountain",
        "a clock showing 6:00",
        "a fox, no background, bold text above",
    ],
)
def test_a_request_for_readable_marks_is_found(scene: str) -> None:
    assert readable_mark_cues(scene)


@pytest.mark.parametrize(
    "scene",
    [
        "two retro timers side by side, blank faces with no numbers, hands pointing to 6 and 7",
        "a clock with blank, numeral-free faces with no digits or numbers",
        "one flat icon in two or three spot colours, isolated shapes, no letters, no backdrop",
        "a 1990s flip phone in 3D style with distressed texture",
        "an open book with blank pages, no writing",
        "a number of small birds on a wire",
        "a mug, no text on carrier",
        "a scene free of any text or numbers",
        "a cat without words, letters, or numbers",
        "a text-free banner above a fox",
    ],
)
def test_a_clean_scene_has_no_cues(scene: str) -> None:
    assert readable_mark_cues(scene) == []


def test_clock_numerals_become_tick_marks() -> None:
    scene = with_plain_clock_faces("a stylized clock face with Roman numerals, stars around it")

    assert "numerals" not in scene
    assert "a stylized clock face, stars around it" in scene
    assert "tick marks" in scene


def test_a_plain_clock_scene_is_left_alone() -> None:
    scene = "a wall clock with a blank face"
    assert with_plain_clock_faces(scene) == scene


def test_other_scenes_are_left_alone() -> None:
    assert with_plain_clock_faces("a clockwise swirl of leaves") == "a clockwise swirl of leaves"

"""Commercial silhouettes: batch slots, the type stack, and the picture prompts."""

from __future__ import annotations

import json
from datetime import date
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from store_listing.orchestration.design_briefs import DesignBrief, build_brief_prompt
from store_listing.orchestration.design_silhouettes import (
    PICTORIAL_SILHOUETTES,
    SILHOUETTE_IDS,
    TYPE_LED_SILHOUETTES,
    apply_silhouette,
    assign_batch_silhouettes,
    drawn_roles,
    missing_required_lines,
    plan_silhouette_slots,
    silhouette_for,
)
from store_listing.orchestration.image_generation import build_flux_prompt
from store_listing.orchestration.image_pipeline import generate_images_for_briefs
from store_listing.orchestration.text_compositor import (
    ROLE_BOXES,
    DrawnRole,
    LayoutSpec,
    blank_canvas,
    composite_text,
)
from store_listing.orchestration.text_validation import TextValidationResult

_PICTURES = (
    "retro_badge",
    "band_crest",
    "flat_icon",
    "collegiate_arch",
    "icon_row",
    "market_label",
    "pun_frame",
    "icon_wreath",
    "line_scene",
    "script_scene",
)


def _brief(concept: str, **overrides: Any) -> DesignBrief:
    defaults: dict[str, Any] = {
        "concept": concept,
        "product_type": "dtf_apparel",
        "specific_products": ["t-shirt"],
        "audience": "everyone",
        "visual_style": "bold",
        "confidence": 50,
        "reasoning": "trending",
        "source_seed_ids": [1],
        "layout_type": "auto",
        "headline_text": "Sunday",
        "tagline_text": "Club",
        "copy_mode": "caption",
        "stacked_kicker": "Off duty",
    }
    defaults.update(overrides)
    return DesignBrief(**defaults)


def _candidate() -> Any:
    from store_listing.orchestration.design_briefs import BriefableCandidate

    return BriefableCandidate(
        active_seed_id=1,
        query="dad jokes shirt",
        source="google",
        query_type="seed",
        score=10,
        delta=1,
        promotion_score=10,
        product_tags=["dtf_apparel"],
    )


class TestSilhouetteSlots:
    def test_a_batch_of_eight_is_type_led_with_at_most_two_pictures(self) -> None:
        slots = plan_silhouette_slots(8, "run-0")
        chosen = [slot for slot in slots if slot]
        type_led = [slot for slot in chosen if slot in TYPE_LED_SILHOUETTES]
        pictorial = [slot for slot in chosen if slot in PICTORIAL_SILHOUETTES]

        assert len(chosen) == 8
        assert len(type_led) >= 6
        assert len(pictorial) <= 2
        assert "line_scene" not in chosen
        assert "flat_icon" not in chosen
        assert "script_scene" not in chosen
        assert "status_bar" not in chosen

    def test_a_single_brief_is_a_type_led_lockup(self) -> None:
        slots = plan_silhouette_slots(1, "run-0")

        assert slots[0] in TYPE_LED_SILHOUETTES

    def test_a_run_of_batches_covers_the_sellable_looks(self) -> None:
        seen: set[str] = set()
        for index in range(len(SILHOUETTE_IDS)):
            seen.update(slot for slot in plan_silhouette_slots(8, f"run-{index}") if slot)

        assert seen == set(TYPE_LED_SILHOUETTES) | set(PICTORIAL_SILHOUETTES)
        assert "line_scene" not in seen
        assert "flat_icon" not in seen

    def test_the_prompt_names_every_rotated_silhouette_and_slots_the_batch(self) -> None:
        messages = build_brief_prompt([_candidate()], [], date(2026, 10, 22))
        system = messages[0]["content"]
        payload = json.loads(messages[1]["content"])
        slots = [slot["silhouette"] for slot in payload["brief_slots"]]
        chosen = [slot for slot in slots if slot]

        rotated = {*TYPE_LED_SILHOUETTES, *PICTORIAL_SILHOUETTES}
        for silhouette_id in rotated:
            assert silhouette_id in system
        for silhouette_id in set(SILHOUETTE_IDS) - rotated:
            assert silhouette_id not in system
        assert "one phrase" in system
        assert "one complete thought" in system
        assert "list of related words" in system
        assert "double entendre" in system.lower()
        assert len(slots) == payload["max_briefs"]
        assert None not in slots
        assert sum(slot in TYPE_LED_SILHOUETTES for slot in chosen) >= 6
        assert all("observance_drawing" not in slot for slot in payload["brief_slots"])

    def test_an_upcoming_event_reserves_one_row(self) -> None:
        messages = build_brief_prompt(
            [_candidate()],
            [{"name": "Christmas", "days_until": 10, "theme": "Christmas"}],
            date(2026, 12, 15),
        )
        system = messages[0]["content"].lower()
        payload = json.loads(messages[1]["content"])
        marked = [slot for slot in payload["brief_slots"] if slot.get("observance_drawing")]
        chosen = [slot["silhouette"] for slot in payload["brief_slots"]]

        assert len(marked) == 1
        assert marked[0]["silhouette"] == "icon_row"
        assert marked[0]["idea_device"] == "collection"
        assert "observance_drawing" in system
        assert "horizontal row of that event's own subjects" in system
        assert "short greeting" in system
        assert "unless that cloth is the subject" in system
        assert sum(slot in TYPE_LED_SILHOUETTES for slot in chosen) >= 6
        for word in ("christmas", "santa", "holiday"):
            assert word not in system

    def test_an_observance_slot_is_still_a_row_after_assignment(self) -> None:
        from store_listing.orchestration.design_briefs import assign_batch_devices
        from store_listing.orchestration.design_silhouettes import reserve_observance_drawing
        from store_listing.orchestration.idea_devices import plan_device_slots

        batch = "2026-12-15"
        _pictures, _devices, index = reserve_observance_drawing(
            plan_silhouette_slots(8, batch),
            plan_device_slots(8, batch),
        )
        brief = _brief(
            "A row of trees",
            headline_text=None,
            tagline_text="Warm Wishes",
            stacked_kicker=None,
            kicker_text=None,
            prompt_slot=index,
            scene_description="a row of three trees",
        )

        assigned = assign_batch_devices([brief], batch, observance=True, planned=8)
        assigned = assign_batch_silhouettes(assigned, batch, planned=8, observance=True)

        assert assigned[0].silhouette == "icon_row"
        assert assigned[0].idea_device == "collection"
        assert assigned[0].tagline_text == "Warm Wishes"
        assert assigned[0].scene_description is not None
        assert "trees" in assigned[0].scene_description

    def test_a_wordless_type_stack_is_drawn_as_its_scene(self) -> None:
        scene = "A tortoise crossing a finish line that is still being painted by a worker."
        brief = apply_silhouette(
            _brief(
                "Early to the finish",
                scene_description=scene,
                headline_text=None,
                tagline_text=None,
                stacked_kicker=None,
                kicker_text=None,
            ),
            "vintage_stack",
        )

        assert brief.silhouette is None
        assert brief.layout_type == "full_bleed"
        assert brief.copy_mode == "no_text"
        assert brief.headline_text is None
        assert brief.scene_description == scene
        prompt = build_flux_prompt(brief).lower()
        assert "tortoise crossing a finish line" in prompt
        assert "painted by a worker" in prompt
        assert "horizontal row of flat icons" not in prompt
        assert "no person, no body" not in prompt

    def test_a_text_shirt_names_the_lines_and_drops_an_invented_picture(self) -> None:
        brief = apply_silhouette(
            _brief(
                "The Sibling Bond",
                headline_text="Siblings",
                tagline_text="Always",
                stacked_kicker=None,
                kicker_text=None,
                visual_style=(
                    "Two stylized figures, a boy and a girl, leaning on each other, "
                    "holding a single oversized lollipop."
                ),
            ),
            "dictionary",
        )

        assert brief.layout_type == "text_only"
        assert brief.scene_description is None
        assert "Siblings" in brief.visual_style
        assert "Always" in brief.visual_style
        assert "lollipop" not in brief.visual_style.lower()
        assert "boy" not in brief.visual_style.lower()

    def test_a_dropped_brief_keeps_the_slot_it_was_written_for(self) -> None:
        slots = plan_silhouette_slots(8, "2026-11-30")
        briefs = [
            _brief("First", prompt_slot=0, scene_description="a heron in flight"),
            _brief("Third", prompt_slot=2, scene_description="a heron in flight"),
        ]

        assigned = assign_batch_silhouettes(briefs, "2026-11-30", planned=8)

        assert assigned[0].silhouette == slots[0]
        assert assigned[1].silhouette == slots[2]

    def test_a_collegiate_arch_needs_both_flanks(self) -> None:
        brief = apply_silhouette(
            _brief(
                "Softball identity as a casual weekend sport",
                headline_text="SOFTBALL",
                tagline_text=None,
                stacked_kicker=None,
                kicker_text="WEEKEND",
            ),
            "collegiate_arch",
        )

        assert brief.silhouette == "collegiate_arch"
        assert missing_required_lines(brief) == ("tagline",)

    def test_a_complete_collegiate_arch_keeps_the_phrase(self) -> None:
        brief = apply_silhouette(
            _brief(
                "Softball weekend warrior",
                headline_text="SOFTBALL",
                tagline_text="WARRIOR",
                stacked_kicker=None,
                kicker_text="WEEKEND",
            ),
            "collegiate_arch",
        )

        assert missing_required_lines(brief) == ()
        assert brief.kicker_text == "WEEKEND"
        assert brief.tagline_text == "WARRIOR"

    def test_an_incomplete_lockup_is_dropped_from_the_batch(self) -> None:
        from unittest.mock import patch

        briefs = [
            _brief(
                "Softball weekend",
                headline_text="SOFTBALL",
                tagline_text=None,
                stacked_kicker=None,
                kicker_text="WEEKEND",
                prompt_slot=0,
            )
        ]
        with patch(
            "store_listing.orchestration.design_silhouettes.plan_silhouette_slots",
            return_value=["collegiate_arch"],
        ):
            assigned = assign_batch_silhouettes(briefs, "run-force", planned=1)

        assert assigned == []

    def test_the_prompt_requires_both_flanks_on_a_collegiate_arch(self) -> None:
        system = build_brief_prompt([_candidate()], [], date(2026, 10, 22))[0]["content"]

        assert "collegiate_arch" in system
        assert "required" in system.lower()
        assert "never null" in system.lower()

    def test_a_vintage_stack_keeps_the_kicker_and_drops_the_picture(self) -> None:
        brief = apply_silhouette(_brief("Sunday club"), "vintage_stack")

        assert brief.silhouette == "vintage_stack"
        assert brief.layout_type == "text_only"
        assert brief.copy_mode == "caption"
        assert brief.style_preset == "vintage_screenprint"
        assert brief.kicker_text == "Off duty"
        assert brief.headline_text == "Sunday"
        assert brief.tagline_text == "Club"
        assert brief.scene_description is None
        assert brief.text_plan is None

    def test_a_flat_icon_has_no_words(self) -> None:
        brief = apply_silhouette(_brief("A palm"), "flat_icon")

        assert brief.copy_mode == "no_text"
        assert brief.layout_type == "full_bleed"
        assert brief.headline_text is None
        assert brief.tagline_text is None
        assert brief.kicker_text is None
        assert brief.scene_description is not None
        assert "isolated shapes" in brief.scene_description

    def test_assignment_fills_the_batch_with_sellable_lockups(self) -> None:
        briefs = [
            _brief(f"concept {index}", scene_description="a heron in flight") for index in range(8)
        ]

        assigned = assign_batch_silhouettes(briefs, "run-4")
        chosen = [brief.silhouette for brief in assigned]

        assert all(chosen)
        assert sum(slot in TYPE_LED_SILHOUETTES for slot in chosen) >= 6
        assert "line_scene" not in chosen
        assert "flat_icon" not in chosen


class TestPicturePrompts:
    def test_picture_silhouettes_ask_for_isolated_shapes_without_letters_or_a_backdrop(
        self,
    ) -> None:
        for silhouette_id in _PICTURES:
            brief = apply_silhouette(
                _brief("Original", scene_description="a small original subject"),
                silhouette_id,
            )

            prompt = build_flux_prompt(brief).lower()

            assert "isolated shapes" in prompt
            assert "no letters" in prompt
            assert "no backdrop" in prompt
            assert "unprinted" in prompt
            assert "a shirt" not in prompt
            assert "the shirt" not in prompt
            assert "no person" in prompt
            assert "solid pure magenta" in prompt
            assert "on the garment" not in prompt

    def test_a_pun_frame_draws_the_object_the_joke_names(self) -> None:
        brief = apply_silhouette(
            _brief(
                "The nut bowl",
                headline_text="Quit hogging",
                tagline_text="the nuts",
                scene_description="a bowl of mixed nuts",
            ),
            "pun_frame",
        )
        prompt = build_flux_prompt(brief).lower()

        assert "pun_frame" in PICTORIAL_SILHOUETTES
        assert brief.headline_text == "Quit hogging"
        assert brief.tagline_text == "the nuts"
        assert brief.kicker_text is None
        assert "unprinted" in (brief.scene_description or "")
        assert "the object the words name" in prompt
        assert "do not draw a body" in prompt
        assert "a shirt" not in prompt

    def test_an_icon_wreath_leaves_the_centre_open(self) -> None:
        brief = apply_silhouette(
            _brief(
                "Favorite snacks",
                headline_text=None,
                tagline_text="the little things I love",
                kicker_text=None,
                scene_description="a ring of snacks",
            ),
            "icon_wreath",
        )
        prompt = build_flux_prompt(brief).lower()

        assert "icon_wreath" in PICTORIAL_SILHOUETTES
        assert brief.headline_text is None
        assert brief.tagline_text == "the little things I love"
        assert "centre" in (brief.scene_description or "").lower()
        assert "ring" in prompt
        assert "centre empty" in prompt
        assert "flat icon" in prompt

    def test_a_sellable_picture_is_one_flat_icon(self) -> None:
        for silhouette_id in (*PICTORIAL_SILHOUETTES, "band_crest", "collegiate_arch"):
            brief = apply_silhouette(
                _brief("Original", scene_description="a small original subject"),
                silhouette_id,
            )
            prompt = build_flux_prompt(brief).lower()

            assert "flat icon" in prompt
            assert "full colour" in prompt
            assert "character" not in prompt
            assert " place" not in prompt
            preset = brief.style_preset
            assert preset in {"vintage_screenprint", "distressed_band_tee", "seventies_retro"}
            if silhouette_id != "retro_badge":
                assert preset != "seventies_retro"

    def test_a_no_text_silhouette_keeps_the_subject_it_was_given(self) -> None:
        brief = apply_silhouette(
            _brief(
                "A shore",
                scene_description="a path between two trees toward the water",
            ),
            "line_scene",
        )

        assert brief.scene_description is not None
        assert "path between two trees" in brief.scene_description
        assert "open line" in build_flux_prompt(brief).lower()

    def test_a_line_scene_asks_for_open_linework(self) -> None:
        brief = apply_silhouette(_brief("A quiet shore"), "line_scene")

        prompt = build_flux_prompt(brief).lower()

        assert "open line" in prompt
        assert brief.scene_description is not None
        assert "shirt" not in brief.scene_description.lower()


def _near(pixel: np.ndarray, colour: str, tolerance: int = 36) -> bool:
    digits = colour.lstrip("#")
    target = np.array([int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)])
    return bool(np.abs(pixel.astype(int) - target).sum() <= tolerance)


def _png(image_bytes: bytes) -> np.ndarray:
    with Image.open(BytesIO(image_bytes)) as image:
        return np.asarray(image.convert("RGBA"))


def _colour_mask(pixels: np.ndarray, colour: str, tolerance: int = 36) -> np.ndarray:
    opaque = pixels[:, :, 3] > 16
    matched = np.zeros(opaque.shape, dtype=bool)
    matched[opaque] = [_near(pixel, colour, tolerance) for pixel in pixels[opaque][:, :3]]
    return matched


def _row_clusters(rows: np.ndarray) -> list[tuple[int, int]]:
    clusters: list[tuple[int, int]] = []
    start: int | None = None
    for index, hit in enumerate(rows):
        if hit and start is None:
            start = index
        elif not hit and start is not None:
            clusters.append((start, index))
            start = None
    if start is not None:
        clusters.append((start, len(rows)))
    return clusters


class TestStatusAndDictionaryShirts:
    def test_a_status_shirt_is_three_lines_and_a_partial_striped_bar(self) -> None:
        brief = apply_silhouette(
            _brief(
                "A sarcastic wait",
                headline_text="Sarcastic comment",
                subtitle_text="Loading",
                tagline_text="Please wait",
            ),
            "status_bar",
        )

        assert brief.layout_type == "text_only"
        assert brief.scene_description is None
        assert brief.headline_text == "Sarcastic comment"
        assert brief.subtitle_text == "Loading"
        assert brief.tagline_text == "Please wait"
        image_bytes = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(layout_type="text_only", roles=drawn_roles(brief)),
            transparent=True,
        )
        pixels = _png(image_bytes)
        roles = drawn_roles(brief)
        bar = next(role for role in roles if role.graphic)
        assert bar.graphic_color is not None and bar.graphic_color != bar.color
        red = _colour_mask(pixels, bar.graphic_color)
        cream = _colour_mask(pixels, bar.color)
        assert int(red.sum()) > 80
        assert int(cream.sum()) > 80
        red_rows, red_cols = np.where(red)
        _height, width = red.shape
        assert red_cols.max() < width * 0.85
        band = red[red_rows.min() : red_rows.max() + 1, red_cols.min() : red_cols.max() + 1]
        assert band.mean() < 0.75
        assert int(cream[: red_rows.min()].sum()) > 40
        assert int(cream[red_rows.max() + 1 :].sum()) > 40
        beside = cream[red_rows.min() : red_rows.max() + 1, red_cols.max() + 1 :]
        assert int(beside.sum()) > 20

    def test_a_dictionary_shirt_stacks_the_word_the_pronunciation_and_the_definition(
        self,
    ) -> None:
        definition = "like an uncle, only funner and also handsome and awesome"
        brief = apply_silhouette(
            _brief(
                "Funcle",
                headline_text="Funcle",
                subtitle_text="(fuhng-kuhl) - noun",
                tagline_text=definition,
            ),
            "dictionary",
        )

        assert brief.layout_type == "text_only"
        assert brief.scene_description is None
        assert brief.headline_text == "Funcle"
        assert brief.subtitle_text == "(fuhng-kuhl) - noun"
        assert brief.tagline_text == definition
        roles = drawn_roles(brief)
        assert [role.uppercase for role in roles] == [False, False, False]
        image_bytes = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(layout_type="text_only", roles=roles),
            transparent=True,
        )
        pixels = _png(image_bytes)
        ink = np.zeros(pixels.shape[:2], dtype=bool)
        for colour in {role.color for role in roles}:
            ink |= _colour_mask(pixels, colour)
        clusters = _row_clusters(ink.any(axis=1))

        assert len(clusters) >= 3
        word_height = clusters[0][1] - clusters[0][0]
        pronunciation_height = clusters[1][1] - clusters[1][0]
        definition_height = sum(end - start for start, end in clusters[2:])
        assert word_height > pronunciation_height
        assert definition_height > pronunciation_height


class TestTheTypeStack:
    def test_a_vintage_stack_is_three_colours_with_a_thin_rule_and_no_plate(self) -> None:
        spec = silhouette_for("vintage_stack")
        assert spec is not None
        brief = apply_silhouette(_brief("Sunday club"), "vintage_stack")
        from store_listing.orchestration.design_silhouettes import drawn_roles

        colours = [role.color for role in drawn_roles(brief)]
        assert len(set(colours)) == 3

        image_bytes = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(
                layout_type="text_only",
                headline_text=brief.headline_text,
                tagline_text=brief.tagline_text,
                roles=drawn_roles(brief),
            ),
            transparent=True,
        )
        pixels = _png(image_bytes)
        opaque = pixels[:, :, 3] > 16
        assert opaque.mean() < 0.5

        present = []
        for colour in colours:
            count = sum(1 for pixel in pixels[opaque][:, :3] if _near(pixel, colour))
            present.append(count > 40)
        assert present == [True, True, True]

        rule_colour = colours[0]
        rule_rows = []
        for y in range(pixels.shape[0]):
            row = pixels[y, :, :3]
            hits = sum(1 for pixel in row if _near(pixel, rule_colour))
            rule_rows.append(hits > 80)
        clusters: list[int] = []
        length = 0
        for hit in rule_rows:
            if hit:
                length += 1
            elif length:
                clusters.append(length)
                length = 0
        if length:
            clusters.append(length)
        assert any(cluster <= 8 for cluster in clusters)
        assert any(cluster > 8 for cluster in clusters)

        ys, xs = np.where(opaque)
        box = opaque[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        assert box.mean() < 0.65
        assert (ys.max() - ys.min()) / pixels.shape[0] < 0.62

        # The three lines sit one under the other without touching.
        bands = [np.where(_colour_mask(pixels, colour, 0).any(axis=1))[0] for colour in colours]
        assert bands[0].max() < bands[1].min()
        assert bands[1].max() < bands[2].min()

    def test_an_upward_arc_keeps_full_glyph_height(self) -> None:
        """Arched Anton letters must not be flat-cut at the bottom (issue #398)."""
        arched = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(
                layout_type="text_only",
                roles=(
                    DrawnRole(
                        text="MID-HEIST",
                        family="anton",
                        color="#F5F0E6",
                        uppercase=True,
                        region="arc_top",
                        arc="up",
                        tracking=0.06,
                        outline=True,
                    ),
                ),
            ),
            transparent=True,
        )
        straight = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(
                layout_type="text_only",
                roles=(
                    DrawnRole(
                        text="MID-HEIST",
                        family="anton",
                        color="#F5F0E6",
                        uppercase=True,
                        region="crest_banner",
                        tracking=0.06,
                        outline=True,
                    ),
                ),
            ),
            transparent=True,
        )
        arched_ink = np.asarray(Image.open(BytesIO(arched)).convert("RGBA"))[:, :, 3] > 16
        straight_ink = np.asarray(Image.open(BytesIO(straight)).convert("RGBA"))[:, :, 3] > 16
        arched_ys = np.where(arched_ink)[0]
        straight_ys = np.where(straight_ink)[0]
        assert len(arched_ys) > 0
        arched_height = int(arched_ys.max() - arched_ys.min()) + 1
        straight_height = int(straight_ys.max() - straight_ys.min()) + 1
        assert arched_height >= int(straight_height * 0.85)

    def test_an_arched_hyphen_sits_at_mid_height(self) -> None:
        """A hyphen on the arch stays between the letters, not at the cap line."""
        arched = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(
                layout_type="text_only",
                roles=(
                    DrawnRole(
                        text="H-H",
                        family="anton",
                        color="#F5F0E6",
                        uppercase=True,
                        region="arc_top",
                        arc="up",
                        tracking=0.3,
                    ),
                ),
            ),
            transparent=True,
        )
        ink = np.asarray(Image.open(BytesIO(arched)).convert("RGBA"))[:, :, 3] > 16
        columns = np.where(ink.any(axis=0))[0]
        breaks = np.where(np.diff(columns) > 1)[0]
        runs = np.split(columns, breaks + 1)
        assert len(runs) == 3, f"expected H, hyphen, H; got {len(runs)} runs"

        def vertical_span(run: np.ndarray) -> tuple[float, float]:
            ys = np.where(ink[:, run.min() : run.max() + 1].any(axis=1))[0]
            return float(ys.min()), float(ys.max())

        left_top, left_bottom = vertical_span(runs[0])
        dash_top, dash_bottom = vertical_span(runs[1])
        letter_height = left_bottom - left_top
        dash_centre = (dash_top + dash_bottom) / 2
        letter_centre = (left_top + left_bottom) / 2
        assert letter_centre - dash_centre < letter_height * 0.35, (
            "the hyphen rose to the cap line instead of sitting at mid-height"
        )

    def test_an_upward_arc_stays_inside_its_box(self) -> None:
        image_bytes = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(
                layout_type="text_only",
                roles=(
                    DrawnRole(
                        text="NORTH",
                        family="bebas",
                        color="#1F3050",
                        uppercase=True,
                        region="arc_top",
                        arc="up",
                        tracking=0.08,
                    ),
                ),
            ),
            transparent=True,
        )
        pixels = _png(image_bytes)
        height, width = pixels.shape[:2]
        x, y, box_width, box_height = ROLE_BOXES["arc_top"]
        left = int(x * width) - 2
        top = int(y * height) - 2
        right = int((x + box_width) * width) + 2
        bottom = int((y + box_height) * height) + 2
        ys, xs = np.where(pixels[:, :, 3] > 16)

        assert len(xs) > 0
        assert xs.min() >= left
        assert xs.max() <= right
        assert ys.min() >= top
        assert ys.max() <= bottom

    def test_a_long_serif_arch_is_separated_and_rises_in_the_middle(self) -> None:
        image_bytes = composite_text(
            blank_canvas("dtf_apparel", transparent=True),
            LayoutSpec(
                layout_type="text_only",
                roles=(
                    DrawnRole(
                        text="HARBORLIGHT",
                        family="abril",
                        color="#1F3050",
                        uppercase=True,
                        region="arc_top",
                        arc="up",
                        tracking=0.06,
                    ),
                ),
            ),
            transparent=True,
        )
        pixels = _png(image_bytes)
        height, width = pixels.shape[:2]
        x, y, box_width, box_height = ROLE_BOXES["arc_top"]
        left = int(x * width) - 2
        top = int(y * height) - 2
        right = int((x + box_width) * width) + 2
        bottom = int((y + box_height) * height) + 2
        ink = pixels[:, :, 3] > 16
        ys, xs = np.where(ink)

        assert len(xs) > 0
        assert xs.min() >= left
        assert xs.max() <= right
        assert ys.min() >= top
        assert ys.max() <= bottom

        columns = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].any(axis=0)
        gaps = 0
        in_gap = False
        for filled in columns:
            if not filled and not in_gap:
                gaps += 1
                in_gap = True
            elif filled:
                in_gap = False
        assert gaps >= 4

        span = xs.max() - xs.min()
        left_top = ys[xs < xs.min() + span / 6].min()
        middle_top = ys[(xs > xs.min() + span * 0.4) & (xs < xs.min() + span * 0.6)].min()
        assert middle_top < left_top - 4

    def test_a_covered_line_moves_into_open_shirt(self) -> None:
        covered = _covered("middle")
        moved = _role_rows(
            covered,
            DrawnRole(
                text="BLOOM",
                family="bungee",
                color="#2244CC",
                uppercase=True,
                region="middle",
                tracking=0.04,
            ),
        )
        _assert_outside(moved, covered, "middle")

        flank = _covered("flank_left")
        flank_rows = _role_rows(
            flank,
            DrawnRole(
                text="NORTH",
                family="bebas",
                color="#2244CC",
                uppercase=True,
                region="flank_left",
                tracking=0.08,
            ),
        )
        _assert_outside(flank_rows, flank, "flank_left")

        sky = _covered("script_above")
        sky_rows = _role_rows(
            sky,
            DrawnRole(
                text="easy tide",
                family="pacifico",
                color="#2244CC",
                uppercase=False,
                region="script_above",
                tracking=0.0,
            ),
        )
        _assert_outside(sky_rows, sky, "script_above")


def _covered(region: str) -> bytes:
    canvas = Image.open(BytesIO(blank_canvas("dtf_apparel", transparent=True))).convert("RGBA")
    width, height = canvas.size
    x, y, box_width, box_height = ROLE_BOXES[region]
    left, top = int(x * width), int(y * height)
    right = int((x + box_width) * width)
    bottom = int((y + box_height) * height)
    paint = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    block = Image.new("RGBA", (max(1, right - left), max(1, bottom - top)), (180, 40, 40, 255))
    paint.paste(block, (left, top))
    canvas.alpha_composite(paint)
    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def _role_rows(image_bytes: bytes, role: DrawnRole) -> np.ndarray:
    rendered = composite_text(
        image_bytes,
        LayoutSpec(layout_type="emblem", roles=(role,)),
        transparent=True,
    )
    pixels = _png(rendered)
    return np.where((pixels[:, :, 0] < 80) & (pixels[:, :, 2] > 140) & (pixels[:, :, 3] > 16))[0]


def _assert_outside(rows: np.ndarray, image_bytes: bytes, region: str) -> None:
    assert len(rows) > 0
    height = _png(image_bytes).shape[0]
    _, y, _, box_height = ROLE_BOXES[region]
    top = int(y * height)
    bottom = int((y + box_height) * height)
    median = float(np.median(rows))
    assert median < top or median > bottom


class TestTypeOnlyUpload:
    def test_a_vintage_stack_uploads_words_that_match_in_clean_ink(self) -> None:
        from store_listing.orchestration.design_silhouettes import drawn_roles

        row = {
            "id": 7,
            "concept": "Sunday club",
            "product_type": "dtf_apparel",
            "audience": "everyone",
            "visual_style": "vintage",
            "layout_type": "text_only",
            "copy_mode": "caption",
            "headline_text": "Sunday",
            "tagline_text": "Club",
            "kicker_text": "Off duty",
            "font_color": "#C1502E",
            "scene_description": None,
            "style_preset": "vintage_screenprint",
            "silhouette": "vintage_stack",
            "voice": "deadpan",
        }
        validator = MagicMock()
        validator.validate.return_value = TextValidationResult(
            matched=True, expected=["Sunday", "Club"], observed="Sunday Club", score=1.0
        )
        db = MagicMock()
        db.list_briefs_without_images.return_value = [row]
        comfyui = MagicMock()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
            text_validator=validator,
        )

        assert result["images_generated"] == 1
        comfyui.generate_image.assert_not_called()
        assert validator.validate.call_args.kwargs["headline"] == "Sunday"
        assert validator.validate.call_args.kwargs["tagline"] == "Club"
        transparent = s3.put_object.call_args_list[1].kwargs["Body"]
        uploaded = _png(transparent)
        plain = _png(
            composite_text(
                blank_canvas("dtf_apparel", transparent=True),
                LayoutSpec(
                    layout_type="text_only",
                    headline_text="Sunday",
                    tagline_text="Club",
                    roles=drawn_roles(
                        _brief(
                            "Sunday club",
                            silhouette="vintage_stack",
                            layout_type="text_only",
                            kicker_text="Off duty",
                            stacked_kicker=None,
                        )
                    ),
                ),
                transparent=True,
            )
        )
        assert np.array_equal(uploaded[:, :, 3] == 0, plain[:, :, 3] == 0)
        clear = uploaded[:, :, 3] == 0
        assert np.all(uploaded[clear][:, :3] == 0)
        ink = uploaded[:, :, 3] > 16
        assert np.array_equal(uploaded[ink][:, :3], plain[ink][:, :3])


class TestVintageStackTextOnlyGuards:
    def test_visual_concept_is_not_stripped_to_text_only(self) -> None:
        brief = _brief(
            "scale: tiny tea cup the size of a cathedral with a gardener at the rim",
            headline_text="Sip Your World",
            tagline_text=None,
            kicker_text=None,
            scene_description="a tiny teacup the size of a cathedral with a gardener",
        )
        locked = apply_silhouette(brief, "vintage_stack")
        assert locked.layout_type != "text_only"
        assert locked.scene_description is not None

    def test_bare_two_word_headline_is_not_stripped_to_text_only(self) -> None:
        brief = _brief(
            "garden humor for the everyday grower",
            headline_text="Plant Parent",
            tagline_text=None,
            kicker_text=None,
            stacked_kicker=None,
            subtitle_text=None,
            footer_text=None,
            scene_description="potted monstera plant with gardening trowel",
        )
        locked = apply_silhouette(brief, "vintage_stack")
        assert locked.layout_type != "text_only"
        assert locked.scene_description is not None

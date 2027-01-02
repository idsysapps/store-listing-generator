"""Tests for ComfyUI/Flux image generation from design briefs."""

from __future__ import annotations

import io
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from store_listing.orchestration.comfyui_client import ComfyUIError, ComfyUIResult
from store_listing.orchestration.design_briefs import DesignBrief
from store_listing.orchestration.design_palette import palette_for
from store_listing.orchestration.design_templates import (
    ART_TEMPLATE_IDS,
    FULL_BLEED_COMPOSITIONS,
    TEMPLATES,
)
from store_listing.orchestration.image_generation import (
    ARTWORK_RETRY_HINT,
    PromptBuildError,
    build_flux_prompt,
    build_negative_prompt,
    font_colour,
    generate_image,
)


def _make_brief(**overrides: Any) -> DesignBrief:
    defaults: dict[str, Any] = {
        "concept": "Skeleton doing yoga poses",
        "product_type": "dtf_apparel",
        "specific_products": ["t-shirt", "hoodie"],
        "audience": "Yoga enthusiasts who love dark humor",
        "visual_style": "Retro vintage, distressed texture, orange and teal on dark background",
        "confidence": 85,
        "reasoning": "Skeleton yoga trending on social media",
        "source_seed_ids": [1, 2],
        "scene_description": "a skeleton doing yoga poses on a beach towel",
    }
    defaults.update(overrides)
    return DesignBrief(**defaults)


def _client(image_bytes: bytes | None = b"\x89PNG\r\n\x1a\n", **kwargs: Any) -> MagicMock:
    client = MagicMock()
    drawn = ComfyUIResult(image_bytes=image_bytes, prompt_id="p1")
    client.generate_image.return_value = drawn
    client.generate_qwen_image.return_value = drawn
    client.remove_background.return_value = ComfyUIResult(
        image_bytes=b"transparent", prompt_id="p2"
    )
    for key, value in kwargs.items():
        setattr(client, key, value)
    return client


class TestTheGarmentMaterial:
    def test_a_dark_font_on_a_dark_garment_falls_back_to_light(self) -> None:
        brief = _make_brief(
            font_color="#111111",
            recommended_materials=[{"external_id": "shirt-jet-black-m", "color": "Jet Black"}],
        )

        assert font_colour(brief) == palette_for(brief).inks[0]

    def test_a_light_font_on_a_dark_garment_is_kept(self) -> None:
        brief = _make_brief(
            font_color="#F2C14E",
            recommended_materials=[{"external_id": "shirt-jet-black-m", "color": "Jet Black"}],
        )

        assert font_colour(brief) == "#F2C14E"

    def test_a_dark_font_on_a_light_garment_is_kept(self) -> None:
        brief = _make_brief(
            font_color="#1A4FD0",
            recommended_materials=[{"external_id": "shirt-white-m", "color": "White"}],
        )

        assert font_colour(brief) == "#1A4FD0"


class TestBuildFluxPrompt:
    def test_full_bleed_includes_the_scene_style_and_product_context(self) -> None:
        brief = _make_brief(
            layout_type="full_bleed",
            headline_text=None,
            tagline_text=None,
            scene_description="a skeleton doing yoga on a beach towel",
        )
        prompt = build_flux_prompt(brief)

        assert "a skeleton doing yoga on a beach towel" in prompt
        assert "Retro vintage" in prompt
        assert "bold outlines, flat colors" in prompt

    def test_full_bleed_explicitly_excludes_lettering(self) -> None:
        brief = _make_brief(layout_type="full_bleed", headline_text=None, tagline_text=None)
        prompt = build_flux_prompt(brief)

        assert "do not include any text or lettering" in prompt.lower()

    def test_a_label_plate_asks_for_blank_controls_and_hides_the_marks(self) -> None:
        from store_listing.orchestration.label_plates import LabelPlate

        brief = _make_brief(
            layout_type="full_bleed",
            headline_text=None,
            tagline_text=None,
            label_plates=(LabelPlate(marks=("QX", "Z9"), region="center"),),
        )

        prompt = build_flux_prompt(brief).lower()

        assert "blank control" in prompt
        assert "qx" not in prompt
        assert "z9" not in prompt

    def test_a_fill_scene_is_rewritten_as_isolated_motifs(self) -> None:
        prompt = build_flux_prompt(
            _make_brief(
                scene_description=(
                    "A seamless pattern of tangled ribbon bows and tilted "
                    "champagne flutes filling the design area"
                ),
            )
        ).lower()

        assert "isolated motifs" in prompt
        assert "ribbon bows" in prompt
        assert "champagne flutes" in prompt
        assert "seamless pattern" not in prompt
        assert "filling the design area" not in prompt

    def test_a_dtf_prompt_keeps_the_garment_as_the_background(self) -> None:
        prompt = build_flux_prompt(_make_brief()).lower()

        assert "standalone illustration" in prompt.lower()
        assert "garment colour is the background" not in prompt
        assert "isolated on the garment" not in prompt
        assert "magenta" in prompt

    def test_a_dtf_prompt_does_not_ask_for_a_sticker_or_a_full_bleed_plate(self) -> None:
        prompt = build_flux_prompt(
            _make_brief(layout_type="mid_ribbon", headline_text="POWERED BY COFFEE")
        )

        assert "sticker illustration" not in prompt
        assert "the subject is isolated on the garment" not in prompt
        assert "fills the whole canvas edge to edge" not in prompt
        assert "isolated on magenta" in prompt.lower()

    def test_an_art_only_dtf_prompt_is_not_a_full_bleed_plate(self) -> None:
        prompt = build_flux_prompt(
            _make_brief(
                layout_type="full_bleed",
                copy_mode="no_text",
                headline_text=None,
                tagline_text=None,
            )
        )

        assert "full-bleed" not in prompt.lower()
        assert "edge to edge" not in prompt.lower()
        assert "garment colour around it" not in prompt
        assert "empty magenta on every side" in prompt.lower()

    def test_a_no_silhouette_dtf_prompt_keeps_the_scene_as_an_illustration(self) -> None:
        scene = (
            "a family with pour-over coffee gear, a woman, a man, and a boy "
            "standing beside glass carafes"
        )
        prompt = build_flux_prompt(
            _make_brief(
                layout_type="full_bleed",
                copy_mode="no_text",
                headline_text=None,
                tagline_text=None,
                scene_description=scene,
            )
        ).lower()

        assert scene in prompt
        assert "standalone illustration" in prompt
        assert "magenta" in prompt
        for forbidden in (
            "isolated on the garment",
            "garment colour is the background",
            "garment colour around it",
        ):
            assert forbidden not in prompt
        assert "no person" not in prompt
        assert "no face" not in prompt
        assert "no hands" not in prompt

    def test_the_product_retry_hint_keeps_the_pictured_objects(self) -> None:
        hint = ARTWORK_RETRY_HINT.lower()

        assert "no garment" in hint
        assert "no tote" in hint
        assert "no mockup" in hint
        assert "no object" not in hint
        assert "keep the same" in hint
        assert "people" in hint
        assert "objects" in hint
        assert "no person" not in hint

    def test_a_dtf_negative_keeps_the_background_and_sticker_border_out(self) -> None:
        negative = build_negative_prompt(_make_brief())

        assert "no background" in negative
        assert "no sticker border" in negative

    def test_the_preset_palette_reaches_the_prompt(self) -> None:
        brief = _make_brief(
            product_type="sublimation",
            style_preset="hand_inked_woodcut",
            visual_style="dark green and amber",
        )

        prompt = build_flux_prompt(brief)

        assert "forest green" in prompt

    def test_a_dtf_prompt_says_the_magenta_is_only_the_backdrop(self) -> None:
        prompt = build_flux_prompt(_make_brief())

        assert "floating on a solid pure magenta field" in prompt

    def test_a_dtf_negative_forbids_magenta_when_the_palette_has_none(self) -> None:
        brief = _make_brief(style_preset="hand_inked_woodcut")

        assert "no hot pink" in build_negative_prompt(brief)

    def test_a_pink_palette_keeps_its_pink(self) -> None:
        brief = _make_brief(style_preset="kawaii_flat")

        assert "no hot pink" not in build_negative_prompt(brief)

    def test_a_dark_garment_prompt_asks_for_light_highlights_without_a_black_background(
        self,
    ) -> None:
        # The old rule said "the black areas are the shirt", and Flux painted a
        # black half-canvas next to the magenta key (briefs 205, 206). The dark
        # ink is removed after keying instead.
        brief = _make_brief(
            recommended_materials=[
                {
                    "external_id": "shirt-jet-black-m",
                    "name": "Core Adult",
                    "color": "Jet Black",
                }
            ]
        )

        prompt = build_flux_prompt(brief)

        assert "bright, light colours" in prompt
        assert "black areas are the shirt" not in prompt
        assert "the print is for a jet black garment" not in prompt.lower()
        assert "draw a shirt" not in prompt.lower()

    def test_a_light_garment_does_not_get_the_dark_rule(self) -> None:
        brief = _make_brief(
            recommended_materials=[
                {"external_id": "shirt-white-m", "name": "Core Adult", "color": "White"}
            ]
        )

        assert "black areas are the shirt" not in build_flux_prompt(brief)

    def test_a_dark_garment_negative_forbids_a_black_fill(self) -> None:
        brief = _make_brief(
            recommended_materials=[{"external_id": "shirt-jet-black-m", "color": "Jet Black"}]
        )

        assert "no large black fill" in build_negative_prompt(brief)

    def test_a_no_text_brief_says_the_illustration_carries_the_idea(self) -> None:
        brief = _make_brief(
            copy_mode="no_text",
            layout_type="full_bleed",
            headline_text=None,
            tagline_text=None,
        )
        prompt = build_flux_prompt(brief)

        assert "do not include any text or lettering" in prompt.lower()
        assert "illustration alone carries the idea" in prompt

    def test_full_bleed_does_not_contain_the_headline(self) -> None:
        brief = _make_brief(
            layout_type="full_bleed",
            headline_text="SPOOKY SEASON",
            tagline_text="TRICK OR TREAT",
        )
        prompt = build_flux_prompt(brief)

        assert "SPOOKY SEASON" not in prompt
        assert "TRICK OR TREAT" not in prompt

    def test_the_prompt_never_contains_the_headline_or_the_tagline(self) -> None:
        # The text is composited onto the artwork, so the model must not be
        # asked to spell it (issue #187).
        for layout in ("full_bleed", "text_top", "text_top_bottom"):
            brief = _make_brief(
                layout_type=layout,
                headline_text="SPOOKY SEASON",
                tagline_text="TRICK OR TREAT",
            )
            prompt = build_flux_prompt(brief)

            assert "SPOOKY SEASON" not in prompt, layout
            assert "TRICK OR TREAT" not in prompt, layout

    def test_the_prompt_asks_for_artwork_without_lettering(self) -> None:
        brief = _make_brief(layout_type="text_top", headline_text="SPOOKY SEASON")
        prompt = build_flux_prompt(brief)

        assert "without any lettering" in prompt.lower()

    def test_the_prompt_never_carries_the_words_of_the_scene(self) -> None:
        # The image model cannot spell: a scene that quotes a punchline makes it
        # draw the words wrong (issue #208).
        brief = _make_brief(
            scene_description=(
                "A grinning pumpkin with a speech bubble saying "
                "'To get to the other side!' with a small ghost peeking out"
            )
        )
        prompt = build_flux_prompt(brief)

        assert "other side" not in prompt
        assert "speech bubble" not in prompt
        assert "pumpkin" in prompt

    def test_the_prompt_asks_for_clear_space_where_the_text_goes(self) -> None:
        brief = _make_brief(
            layout_type="text_top_bottom",
            headline_text="SPOOKY SEASON",
            tagline_text="TRICK OR TREAT",
        )
        prompt = build_flux_prompt(brief).lower()

        assert "top" in prompt
        assert "bottom" in prompt
        assert "empty" in prompt

    def test_the_background_instruction_comes_last(self) -> None:
        # A visual style that asks for a black background must not win over the
        # white paper background of a print-through product (issue #188).
        brief = _make_brief(
            product_type="sublimation",
            layout_type="full_bleed",
            headline_text=None,
            visual_style="High-contrast black and orange palette",
        )
        prompt = build_flux_prompt(brief)

        assert prompt.index("white background") > prompt.index("print artwork only")

    def test_the_prompt_forbids_a_product_mockup(self) -> None:
        brief = _make_brief(product_type="sublimation", layout_type="full_bleed")
        prompt = build_flux_prompt(brief).lower()

        assert "mockup" in prompt

    def test_the_prompt_says_the_artwork_is_not_the_object_it_is_printed_on(self) -> None:
        # A scene that names the product makes the model draw the product
        # (issue #195).
        brief = _make_brief(product_type="sublimation", layout_type="full_bleed")
        prompt = build_flux_prompt(brief).lower()

        assert "print artwork" in prompt
        assert "not the object it is printed on" in prompt

    def test_the_prompt_names_the_products_that_must_not_be_drawn(self) -> None:
        brief = _make_brief(product_type="sublimation", layout_type="full_bleed")
        prompt = build_flux_prompt(brief).lower()

        for product in ("bag", "tote", "mug", "shirt"):
            assert f"no {product}" in prompt

    def test_a_brief_without_a_scene_does_not_fall_back_to_the_concept(self) -> None:
        # The concept names the design idea - "Trick or Treat Bag with Candy
        # Scatter" - and sending it to the model draws the bag (issue #195).
        brief = _make_brief(
            concept="Trick or Treat Bag with Candy Scatter",
            scene_description=None,
            layout_type="text_top",
            headline_text="Trick or Treat",
        )

        with pytest.raises(PromptBuildError):
            build_flux_prompt(brief)

    def test_a_text_only_brief_is_not_sent_to_the_image_model(self) -> None:
        brief = _make_brief(layout_type="text_only", headline_text="SPOOKY SEASON")

        with pytest.raises(PromptBuildError):
            build_flux_prompt(brief)

    def test_a_brief_without_a_scene_reports_an_error_instead_of_raising(self) -> None:
        client = _client()
        brief = _make_brief(scene_description=None, layout_type="full_bleed")

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes is None
        assert result.error is not None
        assert "scene" in result.error
        client.generate_image.assert_not_called()

    def test_font_colour_defaults_to_black(self) -> None:
        brief = _make_brief(
            product_type="sublimation",
            layout_type="text_top",
            headline_text="SPOOKY SEASON",
            font_color=None,
        )

        assert font_colour(brief) == "#000000"

    def test_a_white_font_colour_is_kept_for_personal_dtf_apparel(self) -> None:
        # The dtf background is magenta and is removed before printing, so
        # white text is visible.
        brief = _make_brief(
            personal_use=True,
            product_type="dtf_apparel",
            layout_type="text_top",
            headline_text="SPOOKY SEASON",
            font_color="#FFFFFF",
        )

        assert font_colour(brief) == "#FFFFFF"

    def test_a_white_font_colour_falls_back_to_black_on_a_white_background(self) -> None:
        # The print-through product types keep their white background, so
        # white text on it would be invisible.
        brief = _make_brief(
            product_type="sublimation",
            layout_type="text_top",
            headline_text="SPOOKY SEASON",
            font_color="#FFFFFF",
        )

        assert font_colour(brief) == "#000000"

    def test_a_near_white_font_colour_falls_back_to_black(self) -> None:
        brief = _make_brief(
            product_type="sublimation",
            layout_type="text_top",
            headline_text="SPOOKY SEASON",
            font_color="#F5F5F0",
        )

        assert font_colour(brief) == "#000000"

    def test_regeneration_feedback_is_appended(self) -> None:
        brief = _make_brief(
            layout_type="full_bleed",
            headline_text=None,
            regeneration_feedback="more vibrant colors please",
        )
        prompt = build_flux_prompt(brief)

        assert "more vibrant colors please" in prompt

    def test_the_prompt_does_not_tell_the_model_to_stop(self) -> None:
        # "Do not draw anything else" was the last thing the model read, and
        # every design came back as one small centred object (issue #238).
        brief = _make_brief(layout_type="full_bleed", headline_text=None)
        prompt = build_flux_prompt(brief)

        assert "Do not draw anything else." not in prompt


def _art_only(scene: str, **overrides: Any) -> DesignBrief:
    return _make_brief(
        layout_type="full_bleed",
        copy_mode="no_text",
        headline_text=None,
        tagline_text=None,
        scene_description=scene,
        style_preset="vintage_screenprint",
        **overrides,
    )


class TestDtfScenePrompt:
    @pytest.mark.parametrize(
        "scene",
        [
            "coffee mugs and tools arranged on a wooden shelf",
            "a stylized mountain peak in muted earth tones",
            "a row of ordinary objects that a person loves: a mug and a key",
            "a dictionary entry for a welder's tool",
            "three ceramic mugs, each with a small expressive face",
            "a sourdough loaf with a detective hat",
            "a mason jar of sourdough starter",
        ],
    )
    def test_an_object_scene_gets_no_person_guidance(self, scene: str) -> None:
        prompt = build_flux_prompt(_art_only(scene)).lower()

        assert "if a person appears" not in prompt
        assert "husband and wife" not in prompt
        assert "family" not in prompt

    @pytest.mark.parametrize(
        "scene",
        [
            "a family silhouette watching fireworks",
            "an elderly couple kneeling beside a cross",
            "a tiny plumber fixing a giant pipe",
            "a barista standing beside a coffee bean",
            "a running figure with a cross on the chest",
            "two hikers on a ridge",
            "a saint holding a lily",
            "a traditional nativity scene",
            "a group of friends around a campfire",
        ],
    )
    def test_a_scene_with_people_keeps_the_person_guidance(self, scene: str) -> None:
        prompt = build_flux_prompt(_art_only(scene)).lower()

        assert "modest everyday clothes" in prompt
        assert "husband and wife" in prompt

    def test_feedback_that_adds_a_person_brings_the_guidance(self) -> None:
        brief = _art_only("a mountain peak", regeneration_feedback="add a family in front")

        assert "husband and wife" in build_flux_prompt(brief).lower()

    def test_the_prompt_names_no_apparel_or_products(self) -> None:
        prompt = build_flux_prompt(_art_only("a mountain peak")).lower()

        for word in ("apparel", "dtf", "shirt", "garment", "tote", "mockup", "mug", "printed on"):
            assert word not in prompt

    def test_a_garment_named_in_the_style_is_left_out(self) -> None:
        prompt = build_flux_prompt(_art_only("a mountain peak, distressed band tee style")).lower()

        assert "a mountain peak" in prompt
        assert "tee" not in prompt

    @pytest.mark.parametrize(
        ("scene", "kept", "gone"),
        [
            (
                "Vintage clocks showing 6:00 and 7:00, bold lines against dark navy background",
                "vintage clocks, bold lines",
                "dark navy",
            ),
            (
                "a clock face fading into a patterned background, with scattered stars",
                "a clock face, with scattered stars",
                "patterned",
            ),
            (
                "Fireworks burst in deep navy sky with gold sparklers",
                "fireworks burst with gold sparklers",
                "sky",
            ),
            ("a dove under a starry night sky", "a dove", "starry"),
            ("a loaf of bread, with a cream backdrop", "a loaf of bread", "cream backdrop"),
            ("a paper crane. No background color", "a paper crane", "no background color"),
            (
                "a grandma with confetti in the background",
                "a grandma with confetti",
                "in the background",
            ),
        ],
    )
    def test_a_backdrop_in_the_scene_is_left_out(self, scene: str, kept: str, gone: str) -> None:
        prompt = build_flux_prompt(_art_only(scene)).lower()

        assert kept in prompt
        assert gone not in prompt

    def test_a_sky_that_is_the_subject_stays(self) -> None:
        scene = "horizon line where ocean meets sky with a tiny sailboat"

        assert scene in build_flux_prompt(_art_only(scene)).lower()

    def test_a_scene_that_is_only_a_backdrop_is_still_drawn(self) -> None:
        assert "starry night sky" in build_flux_prompt(_art_only("starry night sky")).lower()

    def test_a_single_subject_is_not_repeated_as_a_pattern(self) -> None:
        for index in range(20):
            prompt = build_flux_prompt(
                _art_only("a mountain peak", concept=f"concept {index}")
            ).lower()

            assert "pattern" not in prompt
            assert "repeated" not in prompt

    def test_sublimation_keeps_its_backdrop(self) -> None:
        brief = _make_brief(
            product_type="sublimation", scene_description="a dove against a navy background"
        )

        assert "against a navy background" in build_flux_prompt(brief)


class TestGenerateImage:
    def test_calls_the_client_with_the_folded_prompt(self) -> None:
        client = _client()
        brief = _make_brief(
            product_type="sublimation",
            layout_type="text_top",
            headline_text="SPOOKY SEASON",
            font_color="#FF0000",
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.error is None
        assert result.image_bytes == b"\x89PNG\r\n\x1a\n"
        prompt = client.generate_image.call_args.kwargs["prompt"]
        assert "SPOOKY SEASON" not in prompt
        assert "without any lettering" in prompt.lower()

    def test_a_client_error_becomes_an_error_result_instead_of_raising(self) -> None:
        client = _client()
        client.generate_qwen_image.side_effect = ComfyUIError("ComfyUI rejected the workflow")
        brief = _make_brief(layout_type="full_bleed", headline_text=None)

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes is None
        assert result.error is not None
        assert "ComfyUI rejected the workflow" in result.error

    def test_dtf_brief_returns_the_raw_and_transparent_bytes(self) -> None:
        client = _client(image_bytes=b"raw-bytes")
        brief = _make_brief(
            product_type="dtf_apparel", layout_type="full_bleed", headline_text=None
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.raw_bytes == b"raw-bytes"
        assert result.image_bytes == b"transparent"
        client.remove_background.assert_called_once_with(b"raw-bytes", on_tick=None)

    def test_non_dtf_brief_does_not_remove_the_background(self) -> None:
        client = _client(image_bytes=b"raw-bytes")
        brief = _make_brief(
            product_type="sublimation", layout_type="full_bleed", headline_text=None
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes == b"raw-bytes"
        client.remove_background.assert_not_called()

    def test_a_background_removal_failure_falls_back_to_the_raw_image(self) -> None:
        client = _client(image_bytes=b"raw-bytes")
        client.remove_background.side_effect = ComfyUIError("BiRefNet exploded")
        brief = _make_brief(
            product_type="dtf_apparel", layout_type="full_bleed", headline_text=None
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes == b"raw-bytes"
        assert result.raw_bytes == b"raw-bytes"

    def test_a_no_silhouette_mockup_is_rejected_before_the_cutout(self) -> None:
        shirt = Image.new("RGB", (40, 40), (180, 90, 40))
        buffer = io.BytesIO()
        shirt.save(buffer, format="PNG")
        client = _client(image_bytes=buffer.getvalue())
        brief = _make_brief(
            product_type="dtf_apparel",
            layout_type="full_bleed",
            headline_text=None,
            tagline_text=None,
            copy_mode="no_text",
            scene_description="a family looking at mountains",
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes is None
        assert result.error is not None
        assert "product photo" in result.error
        client.remove_background.assert_not_called()

    def test_a_silhouette_mockup_is_rejected_before_the_cutout(self) -> None:
        shirt = Image.new("RGB", (40, 40), (180, 90, 40))
        buffer = io.BytesIO()
        shirt.save(buffer, format="PNG")
        client = _client(image_bytes=buffer.getvalue())
        brief = _make_brief(
            product_type="dtf_apparel",
            layout_type="emblem",
            silhouette="retro_badge",
            scene_description="three small birds under a rainbow",
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes is None
        assert result.error is not None
        assert "product photo" in result.error
        client.remove_background.assert_not_called()

    def test_a_silhouette_on_magenta_is_keyed_without_birefnet(self) -> None:
        graphic = Image.new("RGB", (40, 40), (255, 0, 255))
        graphic.paste(Image.new("RGB", (10, 10), (20, 40, 80)), (15, 15))
        buffer = io.BytesIO()
        graphic.save(buffer, format="PNG")
        client = _client(image_bytes=buffer.getvalue())
        brief = _make_brief(
            product_type="dtf_apparel",
            layout_type="emblem",
            silhouette="flat_icon",
            scene_description="one flat sun",
        )

        result = generate_image(brief, comfyui_client=client)

        assert result.error is None
        assert result.background_removed is True
        assert result.raw_bytes == buffer.getvalue()
        keyed = Image.open(io.BytesIO(result.image_bytes or b"")).convert("RGBA")
        alpha = keyed.getchannel("A")
        assert alpha.crop((0, 0, 1, 1)).tobytes()[0] == 0
        assert alpha.crop((20, 20, 21, 21)).tobytes()[0] > 200
        client.remove_background.assert_not_called()


class TestPersonalImageModel:
    def test_a_personal_brief_defaults_to_qwen_image_21(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client()
        client.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"raw", prompt_id="q")
        monkeypatch.setattr(
            "store_listing.orchestration.image_generation.fetch_reference",
            lambda _url: b"ref-bytes",
        )
        brief = _make_brief(
            personal_use=True,
            product_type="sublimation",
            design_subjects="a tall Gungan beside a round freighter",
            design_lettering="Mesa so very, very thankful!",
            design_facts=("Jar Jar speaks in a Gungan voice.",),
            reference_urls=("https://example.com/jar.jpg",),
        )

        generate_image(brief, comfyui_client=client, seed=2)

        client.generate_image.assert_not_called()
        client.generate_flux2_image.assert_not_called()
        call = client.generate_qwen_image.call_args.kwargs
        assert call["seed"] == 2
        assert "solid pure magenta" in call["prompt"]
        assert "Mesa so very, very thankful!" not in call["prompt"]
        assert "No lettering" in call["prompt"]
        assert "Jar Jar speaks in a Gungan voice." in call["prompt"]
        assert call["reference_images"] == [b"ref-bytes"]

    def test_a_personal_style_preset_is_in_the_qwen_prompt(self) -> None:
        client = _client()
        client.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"raw", prompt_id="q")
        brief = _make_brief(
            personal_use=True,
            product_type="sublimation",
            style_preset="photorealistic",
            design_subjects="Mickey Mouse",
            design_facts=("Magic Kingdom is known for Mickey Mouse.",),
        )

        generate_image(brief, comfyui_client=client, seed=1)

        prompt = client.generate_qwen_image.call_args.kwargs["prompt"]
        assert "solid pure magenta" in prompt
        assert "lifelike photographic" in prompt
        assert "Mickey Mouse" in prompt

    def test_a_personal_brief_can_choose_flux2_dev(self) -> None:
        client = _client()
        client.generate_flux2_image.return_value = ComfyUIResult(image_bytes=b"raw", prompt_id="f")
        brief = _make_brief(
            personal_use=True,
            image_model="flux2_dev",
            product_type="sublimation",
            design_subjects="a tall Gungan beside a round freighter",
            design_lettering="Mesa so very, very thankful!",
            design_facts=("Jar Jar speaks in a Gungan voice.",),
        )

        generate_image(brief, comfyui_client=client, seed=2)

        client.generate_qwen_image.assert_not_called()
        call = client.generate_flux2_image.call_args.kwargs
        assert call["seed"] == 2
        assert "solid pure magenta" in call["prompt"]

    def test_a_quoted_personal_line_is_left_for_the_compositor(self) -> None:
        client = _client()
        client.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"raw", prompt_id="q")
        brief = _make_brief(
            personal_use=True,
            product_type="sublimation",
            design_subjects="Judy Hopps, drawn as that character and not a substitute.",
            design_lettering="Get There Eventually",
            customer_lettering=True,
        )

        generate_image(brief, comfyui_client=client, seed=2)

        prompt = client.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Get There Eventually" not in prompt
        assert "No lettering" in prompt
        assert "Judy Hopps" in prompt

    def test_a_sellable_dtf_brief_is_drawn_by_qwen(self) -> None:
        client = _client()
        brief = _make_brief(
            silhouette="collegiate_arch",
            layout_type="emblem",
            scene_description="one flat icon in two or three spot colours",
        )

        generate_image(brief, comfyui_client=client, seed=1)

        client.generate_image.assert_not_called()
        client.generate_flux2_image.assert_not_called()
        prompt = client.generate_qwen_image.call_args.kwargs["prompt"].lower()
        assert "flat icon" in prompt
        assert "full colour" in prompt
        assert "character" not in prompt
        assert "skeleton doing yoga poses" in prompt
        assert "do not draw a shirt" in prompt

    def test_a_failed_qwen_render_does_not_fall_back_to_schnell(self) -> None:
        client = _client()
        client.generate_qwen_image.side_effect = ComfyUIError("Qwen is down")

        result = generate_image(_make_brief(), comfyui_client=client, seed=1)

        assert result.image_bytes is None
        assert result.error is not None
        client.generate_image.assert_not_called()

    def test_a_personal_dtf_graphic_is_cut_out(self) -> None:
        client = _client()
        client.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"raw", prompt_id="q")
        brief = _make_brief(personal_use=True, scene_description="a tall Gungan on magenta")

        result = generate_image(brief, comfyui_client=client)

        client.remove_background.assert_called_once()
        assert result.background_removed is True

    def test_progress_names_sampling_and_then_the_cut(self) -> None:
        client = _client()
        phases: list[str] = []

        def draw(**kwargs: object) -> ComfyUIResult:
            tick = kwargs["on_tick"]
            assert callable(tick)
            tick()
            return ComfyUIResult(image_bytes=b"raw", prompt_id="q")

        def cut(image_bytes: bytes, **kwargs: object) -> ComfyUIResult:
            tick = kwargs["on_tick"]
            assert callable(tick)
            tick()
            return ComfyUIResult(image_bytes=b"cut", prompt_id="c")

        client.generate_qwen_image.side_effect = draw
        client.remove_background.side_effect = cut
        brief = _make_brief(personal_use=True, scene_description="a tall Gungan on magenta")

        generate_image(brief, comfyui_client=client, on_progress=phases.append)

        assert phases == ["sampling", "sampling", "cutting", "cutting"]

    def test_the_seed_is_passed_through(self) -> None:
        client = _client()
        brief = _make_brief(layout_type="full_bleed", headline_text=None)

        generate_image(brief, comfyui_client=client, seed=1234)

        assert client.generate_qwen_image.call_args.kwargs["seed"] == 1234
        client.generate_image.assert_not_called()

    def test_an_extra_prompt_is_appended_for_retries(self) -> None:
        client = _client()
        brief = _make_brief(layout_type="full_bleed", headline_text=None)

        generate_image(
            brief,
            comfyui_client=client,
            extra_prompt='The text must read exactly "SPOOKY SEASON".',
        )

        prompt = client.generate_qwen_image.call_args.kwargs["prompt"]
        assert 'The text must read exactly "SPOOKY SEASON".' in prompt
        client.generate_image.assert_not_called()


class TestTheLookOfTheDesign:
    def test_the_look_of_the_preset_is_in_the_prompt(self) -> None:
        brief = _make_brief(
            layout_type="full_bleed",
            style_preset="halftone_comic",
            visual_style="retro vintage, orange and teal",
        )

        prompt = build_flux_prompt(brief)

        assert "comic book illustration" in prompt.lower()
        assert "halftone dot shading" not in prompt.lower(), "the hard screen read as squares"
        assert "no halftone dots" in prompt.lower()

    def test_every_design_asks_for_crisp_art_without_a_halftone(self) -> None:
        brief = _make_brief(layout_type="hero_bottom", headline_text="SLOW DOWN")

        prompt = build_flux_prompt(brief)

        assert "no halftone dots" in prompt.lower()
        assert "no dot screen" in prompt.lower()

    def test_a_personal_lifelike_brief_is_drawn_as_written(self) -> None:
        brief = _make_brief(
            personal_use=True,
            style_preset="kawaii_flat",
            silhouette="flat_icon",
            concept="lifelike Disney Zootopia characters",
            headline_text="lifelike Disney Zootopia characters",
            scene_description=(
                "Isolated print artwork of lifelike Disney Zootopia characters. "
                "Subject only: no park, no sky, no ground, no backdrop."
            ),
        )

        prompt = build_flux_prompt(brief)
        negative = build_negative_prompt(brief)

        assert "The concept stays intact" in prompt
        assert "lifelike Disney Zootopia characters" in prompt
        assert "no backdrop" in prompt.lower()
        assert "no park" in prompt.lower()
        assert "kawaii" not in prompt.lower()
        assert "spot colours, no photo" not in prompt.lower()
        assert "no face" not in prompt.lower()
        assert "realistic" not in negative.lower()

    def test_the_free_style_of_the_brief_does_not_fight_the_look(self) -> None:
        # Free text made every design come out as the same flat vector
        # clip-art (issue #227).
        brief = _make_brief(
            layout_type="full_bleed",
            style_preset="kawaii_flat",
            visual_style="photorealistic 3d render, glossy gradient",
        )

        prompt = build_flux_prompt(brief)

        assert "kawaii" in prompt.lower()
        assert "glossy gradient" not in prompt.lower()

    def test_a_brief_without_a_look_keeps_its_own_style(self) -> None:
        # The briefs that were written before the looks existed still render.
        brief = _make_brief(
            layout_type="full_bleed",
            style_preset=None,
            visual_style="retro vintage, orange and teal",
        )

        prompt = build_flux_prompt(brief)

        assert "orange and teal" in prompt.lower()

    def test_the_negative_prompt_keeps_the_paper_clean(self) -> None:
        brief = _make_brief(style_preset="riso_two_color")

        negative = build_negative_prompt(brief)

        assert "paper texture" in negative
        assert "photorealistic" in negative

    def test_the_negative_prompt_reaches_the_model(self) -> None:
        client = _client()

        generate_image(_make_brief(style_preset="vintage_screenprint"), comfyui_client=client)

        negative = client.generate_qwen_image.call_args.kwargs["negative_prompt"]
        client.generate_image.assert_not_called()
        assert "paper texture" in negative

    def test_the_background_stays_the_last_word(self) -> None:
        # The background comes last so that a look cannot win over it
        # (issue #188).
        brief = _make_brief(
            layout_type="full_bleed",
            style_preset="distressed_band_tee",
        )

        prompt = build_flux_prompt(brief)

        assert (
            prompt.lower()
            .rstrip(".")
            .endswith("plain magenta backdrop, chroma key background, uniform flat magenta color")
        )


class TestTheNewLayouts:
    def test_a_banner_reserves_the_middle_of_the_canvas(self) -> None:
        brief = _make_brief(layout_type="banner", headline_text="GOBBLE")

        prompt = build_flux_prompt(brief).lower()

        assert "across the middle" in prompt

    def test_a_stack_side_reserves_the_right_of_the_canvas(self) -> None:
        brief = _make_brief(layout_type="stack_side", headline_text="GOBBLE")

        prompt = build_flux_prompt(brief).lower()

        assert "right side" in prompt

    def test_a_badge_is_drawn_as_a_roundel(self) -> None:
        brief = _make_brief(layout_type="badge", headline_text="GOBBLE")

        prompt = build_flux_prompt(brief).lower()

        assert "bold circle" in prompt


class TestTheTemplates:
    def test_no_template_asks_for_a_centred_composition(self) -> None:
        # "compact centered composition" was in every prompt, which is why
        # every design was an object in the middle of the canvas (issue #238).
        for template_id in ART_TEMPLATE_IDS:
            brief = _make_brief(
                layout_type=template_id,
                headline_text="GOBBLE",
                tagline_text="TILL THE BELL",
            )

            prompt = build_flux_prompt(brief).lower()

            assert "centered composition" not in prompt, template_id
            assert "centred composition" not in prompt, template_id

    def test_the_composition_of_the_template_is_in_the_prompt(self) -> None:
        for template_id in ART_TEMPLATE_IDS:
            # DTF replaces the edge-to-edge composition with an isolated
            # subject, so this test uses a print-through product.
            brief = _make_brief(
                product_type="sublimation",
                layout_type=template_id,
                headline_text="GOBBLE",
                tagline_text="TILL THE BELL",
            )

            prompt = build_flux_prompt(brief)

            assert TEMPLATES[template_id].composition in prompt, template_id

    def test_an_art_only_design_gets_a_full_bleed_composition(self) -> None:
        brief = _make_brief(
            product_type="sublimation",
            layout_type="full_bleed",
            headline_text=None,
            tagline_text=None,
            concept="a raccoon king",
        )

        prompt = build_flux_prompt(brief)

        assert any(composition in prompt for composition in FULL_BLEED_COMPOSITIONS)

    def test_two_art_only_designs_can_get_different_compositions(self) -> None:
        prompts = {
            build_flux_prompt(
                _make_brief(
                    concept=f"concept {index}",
                    layout_type="full_bleed",
                    headline_text=None,
                    tagline_text=None,
                )
            )
            for index in range(20)
        }

        assert len(prompts) > 1

    def test_the_template_size_reaches_the_model(self) -> None:
        client = _client()

        generate_image(
            _make_brief(layout_type="wide_scene", headline_text="GOBBLE"),
            comfyui_client=client,
        )

        assert client.generate_qwen_image.call_args.kwargs["width"] == 1216
        assert client.generate_qwen_image.call_args.kwargs["height"] == 832

    def test_a_square_template_is_rendered_square(self) -> None:
        client = _client()

        generate_image(
            _make_brief(layout_type="roundel", headline_text="GOBBLE"),
            comfyui_client=client,
        )

        assert client.generate_qwen_image.call_args.kwargs["width"] == 1024
        assert client.generate_qwen_image.call_args.kwargs["height"] == 1024


class TestMerchandiseScope:
    def test_a_halloween_scene_is_sent_with_a_person_constraint(self) -> None:
        prompt = build_flux_prompt(_make_brief(scene_description="a smiling witch on a broomstick"))

        assert "witch" in prompt.lower()
        assert "husband and wife" in prompt.lower()

    def test_an_occult_scene_is_not_sent_to_the_model(self) -> None:
        client = _client()
        brief = _make_brief(scene_description="a tarot card spread on a table")

        result = generate_image(brief, comfyui_client=client)

        assert result.image_bytes is None
        assert result.error is not None
        assert "occult" in result.error
        client.generate_image.assert_not_called()

    def test_a_silhouette_is_not_asked_to_draw_a_person(self) -> None:
        prompt = build_flux_prompt(
            _make_brief(
                silhouette="retro_badge",
                scene_description="a smiling witch on a broomstick",
            )
        )

        assert "husband and wife" not in prompt.lower()


class TestClockFaces:
    def test_a_clock_is_drawn_with_tick_marks(self) -> None:
        prompt = build_flux_prompt(
            _art_only("a stylized clock face with Roman numerals, with scattered stars")
        ).lower()

        assert "roman numerals" not in prompt
        assert "tick marks" in prompt
        assert "scattered stars" in prompt

    def test_a_scene_without_a_clock_gets_no_tick_marks(self) -> None:
        assert "tick marks" not in build_flux_prompt(_art_only("a mountain peak")).lower()

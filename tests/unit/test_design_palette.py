"""Bright, varied colours for sellable DTF designs (issue #422)."""

from __future__ import annotations

from io import BytesIO
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from store_listing.orchestration.brief_prompts import layout_rules
from store_listing.orchestration.design_briefs import DesignBrief
from store_listing.orchestration.design_palette import palette_for
from store_listing.orchestration.design_quality import (
    MIN_TEXT_CONTRAST,
    contrast_ratio,
    garment_hex,
    image_metrics,
)
from store_listing.orchestration.design_silhouettes import (
    PICTORIAL_SILHOUETTES,
    TYPE_LED_SILHOUETTES,
    apply_silhouette,
    drawn_roles,
)
from store_listing.orchestration.image_generation import build_flux_prompt, font_colour
from store_listing.orchestration.image_pipeline import generate_images_for_briefs
from store_listing.orchestration.text_validation import TextValidationResult
from store_listing.orchestration.typographic_hero import hero_copy_from_brief

GARMENTS = ("Jet Black", "Dark Heather", "White", "Carolina Blue Mist", "True Celadon")
CONCEPTS = tuple(f"Sunday garden club {index}" for index in range(40))
ROTATED = (*TYPE_LED_SILHOUETTES, *PICTORIAL_SILHOUETTES)
PICTURES = (*PICTORIAL_SILHOUETTES, "band_crest", "collegiate_arch")


def _materials(garment: str | None) -> list[dict[str, Any]] | None:
    return [{"external_id": "shirt-m", "color": garment}] if garment else None


def _brief(concept: str = "Sunday garden club", garment: str | None = "Jet Black", **kw: Any):
    fields: dict[str, Any] = {
        "concept": concept,
        "product_type": "dtf_apparel",
        "specific_products": ["t-shirt"],
        "audience": "gardeners",
        "visual_style": "bold",
        "confidence": 80,
        "reasoning": "trending",
        "source_seed_ids": [1],
        "layout_type": "emblem",
        "copy_mode": "caption",
        "headline_text": "Grow",
        "kicker_text": "Just",
        "tagline_text": "More",
        "subtitle_text": "every day",
        "footer_text": "at home",
        "scene_description": "a basket of apples and carrots",
        "font_color": "#000000",
        "recommended_materials": _materials(garment),
    }
    fields.update(kw)
    return DesignBrief(**fields)


def _rgb(colour: str) -> tuple[int, int, int]:
    digits = colour.lstrip("#")
    return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)


def _chroma(colour: str) -> int:
    channels = _rgb(colour)
    return max(channels) - min(channels)


def _png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _pixels(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGBA")).astype(int)


def _count(pixels: np.ndarray, colour: str) -> int:
    close = np.abs(pixels[..., :3] - np.array(_rgb(colour))).sum(axis=2) < 12
    return int((close & (pixels[..., 3] > 200)).sum())


class TestThePalette:
    def test_the_same_brief_keeps_its_palette(self) -> None:
        assert palette_for(_brief()) == palette_for(_brief())

    def test_different_briefs_get_different_palettes(self) -> None:
        palettes = {palette_for(_brief(concept)).inks for concept in CONCEPTS}

        assert len(palettes) >= 5

    @pytest.mark.parametrize("garment", GARMENTS)
    def test_every_ink_is_colourful_and_readable_on_the_garment(self, garment: str) -> None:
        for concept in CONCEPTS:
            palette = palette_for(_brief(concept, garment))
            assert len(set(palette.inks)) == 3
            for ink in palette.inks:
                assert _chroma(ink) >= 90, ink
                assert contrast_ratio(ink, garment_hex(garment)) >= MIN_TEXT_CONTRAST, ink
            assert contrast_ratio(palette.neutral, garment_hex(garment)) >= MIN_TEXT_CONTRAST

    def test_a_brief_without_a_garment_reads_on_light_and_dark(self) -> None:
        for concept in CONCEPTS:
            for ink in palette_for(_brief(concept, None)).inks:
                assert contrast_ratio(ink, "#FFFFFF") >= MIN_TEXT_CONTRAST, ink
                assert contrast_ratio(ink, garment_hex("Jet Black")) >= MIN_TEXT_CONTRAST, ink

    @pytest.mark.parametrize("garment", (*GARMENTS, None))
    def test_no_ink_is_mistaken_for_key_residue(self, garment: str | None) -> None:
        inks = {ink for concept in CONCEPTS for ink in palette_for(_brief(concept, garment)).inks}
        for ink in inks:
            swatch = _png(Image.new("RGBA", (8, 8), (*_rgb(ink), 255)))
            assert image_metrics(swatch).magenta_fraction == 0.0, ink


class TestSilhouetteColours:
    @pytest.mark.parametrize("silhouette", ROTATED)
    @pytest.mark.parametrize("garment", ("Jet Black", "Dark Heather", "White"))
    def test_every_line_is_readable_and_the_main_line_is_colourful(
        self, silhouette: str, garment: str
    ) -> None:
        brief = apply_silhouette(_brief(garment=garment), silhouette)
        roles = drawn_roles(brief)

        assert roles
        for role in roles:
            assert contrast_ratio(role.color, garment_hex(garment)) >= MIN_TEXT_CONTRAST
        assert roles[0].color in palette_for(brief).inks
        if len(roles) > 1:
            assert len({role.color for role in roles}) > 1

    @pytest.mark.parametrize("silhouette", PICTURES)
    def test_the_picture_is_asked_for_in_full_colour(self, silhouette: str) -> None:
        brief = apply_silhouette(_brief(), silhouette)
        prompt = build_flux_prompt(brief).lower()

        assert "full colour" in prompt
        assert "spot colours" not in prompt
        assert "faded" not in prompt
        assert "heavy wear" not in prompt
        # A named colour repaints the subject, so the palette stays on the type.
        for name in palette_for(brief).names:
            assert name not in prompt

    def test_a_stored_spot_colour_scene_is_drawn_in_full_colour(self) -> None:
        brief = _brief(
            silhouette="band_crest",
            style_preset="distressed_band_tee",
            scene_description="one flat icon in two or three spot colours, isolated shapes",
        )

        assert "spot colours" not in build_flux_prompt(brief)


class TestOrdinaryDesignColours:
    @pytest.mark.parametrize(
        "preset",
        ("vintage_screenprint", "distressed_band_tee", "hand_inked_woodcut", "halftone_comic"),
    )
    def test_a_muted_look_is_drawn_in_full_colour(self, preset: str) -> None:
        brief = _brief(style_preset=preset)
        prompt = build_flux_prompt(brief)

        assert "full colour" in prompt
        assert "spot colours" not in prompt
        assert "faded ink" not in prompt
        assert "heavy wear" not in prompt

    def test_a_dark_garment_asks_for_bright_colour(self) -> None:
        prompt = build_flux_prompt(_brief(style_preset="seventies_retro"))

        assert "cream/white" not in prompt
        assert "bright" in prompt

    def test_a_hero_letters_in_the_bright_palette(self) -> None:
        brief = _brief(copy_mode="type_hero", style_preset="distressed_band_tee")

        assert hero_copy_from_brief(brief).palette[:3] == palette_for(brief).names

    @pytest.mark.parametrize("stored", (None, "#000000", "#FFFFFF", "orange", "#1F3050"))
    def test_neutral_or_unreadable_lettering_becomes_colourful(self, stored: str | None) -> None:
        brief = _brief(font_color=stored)

        assert font_colour(brief) == palette_for(brief).inks[0]

    def test_a_readable_colour_the_brief_chose_is_kept(self) -> None:
        assert font_colour(_brief(font_color="#F2C14E")) == "#F2C14E"

    def test_personal_lettering_is_left_alone(self) -> None:
        brief = _brief(garment=None, font_color="#FFFFFF", personal_use=True)

        assert font_colour(brief) == "#FFFFFF"

    def test_the_brief_writer_is_asked_for_a_colourful_ink(self) -> None:
        rules = layout_rules(["dtf_apparel"])

        assert "'#000000' for black" not in rules
        assert "vivid" in rules


def _render(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    db = MagicMock()
    db.list_briefs_without_images.return_value = [row]
    s3 = MagicMock()
    validator = MagicMock()
    validator.validate.return_value = TextValidationResult(
        matched=True, expected=["Grow"], observed="Grow", score=1.0
    )
    result = generate_images_for_briefs(
        db_client=db,
        comfyui_client=MagicMock(),
        s3_client=s3,
        bucket="test-bucket",
        text_validator=validator,
    )
    assert result["images_generated"] == 1
    return _pixels(s3.put_object.call_args_list[1].kwargs["Body"]), _pixels(
        validator.validate.call_args.args[0]
    )


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": 9,
        "concept": "Sunday garden club",
        "product_type": "dtf_apparel",
        "audience": "gardeners",
        "visual_style": "bold",
        "layout_type": "text_only",
        "copy_mode": "caption",
        "headline_text": "Grow",
        "tagline_text": "More",
        "font_color": "#000000",
        "scene_description": None,
        "voice": "deadpan",
        "recommended_materials": _materials("Jet Black"),
    }
    row.update(overrides)
    return row


class TestTheRenderedPrint:
    def test_headline_and_tagline_use_two_inks_of_the_palette(self) -> None:
        inks = palette_for(_brief()).inks
        printed, _ = _render(_row())

        assert _count(printed, inks[0]) > 500
        assert _count(printed, inks[1]) > 500

    def test_a_type_stack_prints_clean_bright_ink(self) -> None:
        inks = palette_for(_brief()).inks
        printed, _ = _render(
            _row(
                silhouette="vintage_stack",
                style_preset="vintage_screenprint",
                kicker_text="Just",
            )
        )

        for ink in inks:
            assert _count(printed, ink) > 500

    def test_the_text_check_reads_the_print_on_its_garment(self) -> None:
        _, checked = _render(_row())

        assert tuple(checked[0, 0, :3]) == _rgb(garment_hex("Jet Black"))

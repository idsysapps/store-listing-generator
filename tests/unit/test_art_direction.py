"""Tests for the art direction of a design.

Every brief came out as the same flat vector clip-art, because the prompt
bolted a fixed tail onto whatever the model wrote in `visual_style`. The art
direction is a closed vocabulary now (issue #227).
"""

from __future__ import annotations

from store_listing.orchestration.art_direction import (
    PRESET_IDS,
    PRESETS,
    family_for,
    forbids_lifelike,
    negative_for,
    preset_for,
    prompt_for,
    tagline_family_for,
)
from store_listing.orchestration.typography import FONTS


class TestTheVocabulary:
    def test_there_are_twelve_looks(self) -> None:
        assert len(PRESETS) == 12

    def test_the_looks_are_the_ones_we_chose(self) -> None:
        assert set(PRESET_IDS) == {
            "vintage_screenprint",
            "seventies_retro",
            "halftone_comic",
            "riso_two_color",
            "hand_inked_woodcut",
            "kawaii_flat",
            "art_nouveau",
            "distressed_band_tee",
            "photorealistic",
            "3d",
            "2d",
            "flat_3d",
        }

    def test_the_catalog_lists_every_look(self) -> None:
        from store_listing.orchestration.art_direction import preset_catalog

        catalog = preset_catalog()
        assert len(catalog) == len(PRESETS)
        assert {row["id"] for row in catalog} == set(PRESET_IDS)

    def test_photorealistic_does_not_forbid_lifelike(self) -> None:
        assert forbids_lifelike(preset_for("photorealistic")) is False
        assert forbids_lifelike(preset_for("2d")) is True

    def test_every_look_has_a_prompt_and_a_negative(self) -> None:
        for preset in PRESETS.values():
            assert preset.prompt
            assert preset.negative

    def test_every_look_has_a_palette(self) -> None:
        for preset in PRESETS.values():
            assert len(preset.palette) >= 3
            for colour in preset.palette:
                assert colour.startswith("#")
                assert len(colour) == 7

    def test_every_look_has_a_type_that_exists(self) -> None:
        for preset in PRESETS.values():
            assert preset.headline_family in FONTS
            assert preset.tagline_family in FONTS

    def test_every_look_is_despeckled(self) -> None:
        # The image model can draw a dot screen under any look; a 5 x 5
        # median removes it before the type goes on.
        assert all(preset.despeckle for preset in PRESETS.values())

    def test_a_flat_look_forbids_a_lifelike_picture(self) -> None:
        assert forbids_lifelike(preset_for("kawaii_flat")) is True

    def test_a_look_that_is_not_sold_is_not_found(self) -> None:
        assert preset_for("cubism") is None
        assert preset_for(None) is None
        assert preset_for("") is None


class TestTheLookCannotPaintTheBackground:
    def test_no_look_asks_for_a_paper(self) -> None:
        # A paper texture would survive the DTF cutout as a grey rectangle.
        for preset in PRESETS.values():
            lowered = preset.prompt.lower()
            for word in ("paper", "surface", "background", "texture"):
                assert word not in lowered, f"{preset.id} asks for {word}"

    def test_the_comic_look_does_not_use_a_halftone_screen(self) -> None:
        # The hard dot grid read as little squares all over the art.
        preset = preset_for("halftone_comic")
        assert preset is not None

        assert "halftone" not in preset.prompt.lower()
        assert preset.texture != "halftone"
        assert preset.texture is None, "the look adds no screen of its own"
        assert preset.despeckle, "the generated art is despeckled before the type"

    def test_the_negative_keeps_the_background_out(self) -> None:
        negative = negative_for(preset_for("riso_two_color"))

        assert "paper texture" in negative
        assert "background texture" in negative

    def test_no_look_asks_the_image_model_for_a_garment(self) -> None:
        """A look named after a tee made the model draw the tee itself."""
        garments = ("tee", "t-shirt", "shirt", "hoodie", "sweatshirt")
        for preset in PRESETS.values():
            words = preset.prompt.lower().replace(",", " ").split()
            named = [word for word in words if word in garments]
            assert not named, f"{preset.id} prompt names a garment: {named}"

    def test_the_negative_keeps_the_garment_out(self) -> None:
        negative = negative_for(preset_for("distressed_band_tee"))

        assert "no t-shirt" in negative
        assert "no garment" in negative
        assert "no mockup" in negative

    def test_the_negative_of_an_unknown_look_is_still_a_negative(self) -> None:
        negative = negative_for(None)

        assert "lettering" in negative


class TestTheTypeOfTheLook:
    def test_the_look_decides_the_family(self) -> None:
        preset = preset_for("halftone_comic")
        assert preset is not None

        assert family_for(preset, "deadpan") == preset.headline_family
        assert tagline_family_for(preset, "deadpan") == preset.tagline_family

    def test_the_voice_decides_the_family_without_a_look(self) -> None:
        assert family_for(None, "loud") != family_for(None, "cozy")

    def test_the_prompt_of_an_unknown_look_is_empty(self) -> None:
        assert prompt_for(None) == ""

"""Tests for the design image generation pipeline (ComfyUI + OCR gate)."""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Any, cast
from unittest.mock import ANY, MagicMock, call

import pytest
from PIL import Image, ImageDraw

from store_listing.orchestration.artwork_validation import (
    ArtworkTextResult,
    ArtworkValidationResult,
    NoTextResult,
)
from store_listing.orchestration.comfyui_client import ComfyUIError, ComfyUIResult
from store_listing.orchestration.image_pipeline import (
    _brief_for_render,
    _brief_from_row,
    _text_embed_profile,
    generate_image_for_brief,
    generate_images_for_briefs,
)
from store_listing.orchestration.text_validation import StrictTextResult, TextValidationResult


def _real_png(
    width: int = 64,
    height: int = 64,
    color: str | tuple[int, int, int, int] = "white",
) -> bytes:
    img = Image.new("RGBA", (width, height), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _magenta_mark(color: str) -> bytes:
    """A DTF raw render: magenta key with a small subject in the centre."""
    image = Image.new("RGB", (64, 64), (255, 0, 255))
    ImageDraw.Draw(image).rectangle((24, 24, 40, 40), fill=color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _isolated_mark() -> bytes:
    """A small dark mark. Most of the canvas is the garment, so the print gate passes."""
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((24, 24, 40, 40), fill=(20, 20, 80, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _png_center(body: bytes) -> tuple[int, ...] | None:
    try:
        with Image.open(BytesIO(body)) as image:
            pixel = image.convert("RGBA").getpixel((32, 32))
    except OSError:
        return None
    if not isinstance(pixel, tuple):
        return None
    return tuple(int(channel) for channel in pixel)


class TestTextEmbedProfileFlag:
    def test_the_profile_comes_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEXT_EMBED_PROFILE", "v13")
        assert _text_embed_profile() == "v13"

    def test_off_is_the_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TEXT_EMBED_PROFILE", raising=False)
        assert _text_embed_profile() is None

    def test_an_unknown_profile_fails_safe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEXT_EMBED_PROFILE", "typo")
        assert _text_embed_profile() is None


class TestRenderPolicy:
    def _row(self) -> dict[str, Any]:
        return _brief(
            text_plan={
                "method": "printed",
                "carrier": "headstone",
                "carrier_description": "a blank granite headstone",
                "region": "bottom_center",
                "surface": "stone",
                "ink": "light",
            }
        )

    def test_the_stored_text_plan_is_ignored_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEXT_PLAN_RENDERING_ENABLED", raising=False)

        assert _brief_for_render(self._row()).text_plan is None

    def test_the_stored_text_plan_can_be_reenabled_for_an_experiment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEXT_PLAN_RENDERING_ENABLED", "1")

        plan = _brief_for_render(self._row()).text_plan

        assert plan is not None
        assert plan.carrier == "headstone"


def _artwork_with_bottom_subject(size: int = 256) -> bytes:
    """A keyed DTF render whose subject reaches into the caption zone."""
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(size * 0.55), size, size), fill=(120, 120, 120, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _raw_with_bottom_subject(size: int = 256) -> bytes:
    """The same render before the key, on the magenta DTF background."""
    image = Image.new("RGB", (size, size), (255, 0, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(size * 0.55), size, size), fill=(120, 120, 120))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _mock_db_client(briefs: list[dict[str, Any]] | None = None) -> MagicMock:
    client = MagicMock()
    client.list_briefs_without_images.return_value = briefs or []
    return client


def _comfyui_client(raw: bytes = b"raw-bytes", transparent: bytes = b"transparent") -> MagicMock:
    client = MagicMock()
    drawn = ComfyUIResult(image_bytes=raw, prompt_id="p1")
    client.generate_image.return_value = drawn
    client.generate_qwen_image.return_value = drawn
    client.remove_background.return_value = ComfyUIResult(image_bytes=transparent, prompt_id="p2")
    return client


def _validator(*verdicts: bool) -> MagicMock:
    validator = MagicMock()
    validator.validate.side_effect = [
        TextValidationResult(
            matched=verdict,
            expected=["SPOOKY SEASON"],
            observed="SPOOKY SEASON" if verdict else "SOMETHING ELSE",
            score=1.0 if verdict else 0.2,
        )
        for verdict in verdicts
    ]
    return validator


def _validator_with_missing(*missing: list[str]) -> MagicMock:
    """A validator that accepts the image but reports text it could not read back."""
    validator = MagicMock()
    validator.validate.side_effect = [
        TextValidationResult(
            matched=True,
            expected=["SPOOKY SEASON", "TRICK OR TREAT"],
            observed="SPOOKY SEASON",
            score=1.0,
            missing=dropped,
        )
        for dropped in missing
    ]
    return validator


def _distinct_colours(image: Image.Image) -> set[tuple[int, int, int]]:
    """The colours that occur in the image."""
    colours = image.getcolors(maxcolors=1_000_000) or []
    return {
        (int(colour[0]), int(colour[1]), int(colour[2]))
        for _count, colour in colours
        if isinstance(colour, tuple) and len(colour) == 3
    }


def _brief(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": 42,
        "concept": "Skeleton yoga",
        "product_type": "sublimation",
        "audience": "yoga fans",
        "visual_style": "retro vintage",
        "layout_type": "full_bleed",
        "headline_text": None,
        "tagline_text": None,
        "font_color": None,
        "scene_description": "a skeleton doing yoga on a beach towel",
    }
    row.update(overrides)
    return row


class TestGenerateImagesForBriefs:
    def test_skips_when_no_briefs_need_images(self) -> None:
        db = _mock_db_client(briefs=[])
        result = generate_images_for_briefs(
            db_client=db, comfyui_client=_comfyui_client(), s3_client=MagicMock()
        )
        assert result["images_generated"] == 0

    def test_the_sweep_only_takes_the_briefs_of_the_types_in_production(self) -> None:
        # A store that focuses on DTF apparel does not spend GPU time on the
        # old sublimation briefs (issue #215).
        db = _mock_db_client(briefs=[])

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            product_types=["dtf_apparel"],
        )

        db.list_briefs_without_images.assert_called_once_with(20, ["dtf_apparel"])

    def test_generates_and_stores_the_image(self) -> None:
        db = _mock_db_client(briefs=[_brief()])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db, comfyui_client=_comfyui_client(), s3_client=s3, bucket="test-bucket"
        )

        assert result["images_generated"] == 1
        assert result["errors"] == 0
        db.update_brief_image_keys.assert_called_once()
        call_kwargs = db.update_brief_image_keys.call_args.kwargs
        assert call_kwargs["brief_id"] == 42
        assert "raw" in call_kwargs["image_key_raw"]

    def test_a_wordless_type_stack_is_drawn_as_its_scene(self) -> None:
        image = Image.new("RGB", (64, 64), (255, 0, 255))
        ImageDraw.Draw(image).rectangle((28, 28, 36, 36), fill=(20, 20, 80))
        raw = BytesIO()
        image.save(raw, format="PNG")
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    concept="Early to the finish",
                    silhouette="vintage_stack",
                    layout_type="text_only",
                    headline_text=None,
                    tagline_text=None,
                    scene_description=(
                        "A tortoise crossing a finish line that is still being painted by a worker."
                    ),
                    copy_mode="caption",
                    style_preset="vintage_screenprint",
                )
            ]
        )
        comfyui = _comfyui_client()
        comfyui.generate_qwen_image.return_value = ComfyUIResult(
            image_bytes=raw.getvalue(), prompt_id="q"
        )

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        assert result["errors"] == 0
        prompt = comfyui.generate_qwen_image.call_args.kwargs["prompt"].lower()
        assert "tortoise crossing a finish line" in prompt
        assert "painted by a worker" in prompt
        assert "horizontal row of flat icons" not in prompt
        assert "no person, no body" not in prompt

    def test_a_failed_dtf_icon_is_rendered_as_a_type_stack(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="emblem",
                    silhouette="collegiate_arch",
                    headline_text="Sunday",
                    tagline_text="Club",
                    kicker_text="Off duty",
                    scene_description="one flat icon",
                    style_preset="distressed_band_tee",
                )
            ]
        )
        comfyui = _comfyui_client()
        comfyui.generate_qwen_image.side_effect = ComfyUIError("Qwen is down")

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=_validator(True),
        )

        assert result["images_generated"] == 1
        assert result["errors"] == 0
        comfyui.generate_image.assert_not_called()
        comfyui.remove_background.assert_not_called()
        db.update_brief_image_keys.assert_called_once()

    def test_dtf_brief_uploads_the_transparent_png(self) -> None:
        db = _mock_db_client(briefs=[_brief(product_type="dtf_apparel")])
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db, comfyui_client=comfyui, s3_client=s3, bucket="test-bucket"
        )

        assert result["images_generated"] == 1
        comfyui.remove_background.assert_called_once()
        assert s3.put_object.call_count == 2
        call_kwargs = db.update_brief_image_keys.call_args.kwargs
        assert "transparent" in call_kwargs["image_key_transparent"]

    def test_a_personal_brief_is_drawn_by_qwen_with_its_line(self) -> None:
        from io import BytesIO

        from PIL import Image

        blank = BytesIO()
        Image.new("RGB", (64, 80), (255, 0, 255)).save(blank, format="PNG")
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    personal_use=True,
                    copy_mode="caption",
                    layout_type="text_top",
                    headline_text="Mesa so very, very thankful!",
                    scene_description="a tall Gungan, isolated on magenta.",
                    text_plan={
                        "subjects": "a tall Gungan",
                        "facts": ["Jar Jar speaks in a Gungan voice."],
                        "lettering": "Mesa so very, very thankful!",
                        "customer_lettering": True,
                        "reference_urls": [],
                    },
                )
            ]
        )
        comfyui = _comfyui_client()
        comfyui.generate_qwen_image.return_value = ComfyUIResult(
            image_bytes=blank.getvalue(), prompt_id="q"
        )
        lettering = _artwork_text_validator(False)
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=lettering,
        )

        assert result["images_generated"] == 1
        comfyui.generate_image.assert_not_called()
        comfyui.generate_flux2_image.assert_not_called()
        prompt = comfyui.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Mesa so very, very thankful!" not in prompt
        assert "No lettering" in prompt
        lettering.validate.assert_called()
        raw = s3.put_object.call_args_list[0].kwargs["Body"]
        assert raw != blank.getvalue()

    def test_a_quoted_personal_line_is_composited_and_not_asked_of_the_model(self) -> None:
        from io import BytesIO

        from PIL import Image

        blank = BytesIO()
        Image.new("RGB", (64, 80), (255, 0, 255)).save(blank, format="PNG")
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    personal_use=True,
                    copy_mode="caption",
                    layout_type="text_top",
                    headline_text="Get There Eventually",
                    scene_description="Judy Hopps, isolated on magenta.",
                    text_plan={
                        "subjects": "Judy Hopps, drawn as that character.",
                        "facts": [],
                        "lettering": "Get There Eventually",
                        "customer_lettering": True,
                        "reference_urls": [],
                    },
                )
            ]
        )
        comfyui = _comfyui_client()
        comfyui.generate_qwen_image.return_value = ComfyUIResult(
            image_bytes=blank.getvalue(), prompt_id="q"
        )
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        prompt = comfyui.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Get There Eventually" not in prompt
        assert "Judy Hopps" in prompt
        raw = s3.put_object.call_args_list[0].kwargs["Body"]
        assert raw != blank.getvalue()
        with Image.open(BytesIO(raw)) as opened:
            assert opened.size == (64, 80)

    def test_a_background_removal_failure_still_uploads_the_raw_image(self) -> None:
        db = _mock_db_client(briefs=[_brief(product_type="dtf_apparel")])
        comfyui = _comfyui_client()
        comfyui.remove_background.side_effect = ComfyUIError("BiRefNet exploded")
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db, comfyui_client=comfyui, s3_client=s3, bucket="test-bucket"
        )

        assert result["images_generated"] == 1
        assert s3.put_object.call_count == 1
        call_kwargs = db.update_brief_image_keys.call_args.kwargs
        assert call_kwargs["image_key_transparent"] is None

    def test_continues_on_generation_failure(self) -> None:
        db = _mock_db_client(briefs=[_brief(id=1), _brief(id=2)])
        comfyui = _comfyui_client()
        comfyui.generate_image.side_effect = [
            ComfyUIError("ComfyUI is down"),
            ComfyUIResult(image_bytes=b"raw-bytes", prompt_id="p1"),
        ]
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db, comfyui_client=comfyui, s3_client=s3, bucket="test-bucket"
        )

        assert result["images_generated"] == 1
        assert result["errors"] == 1

    def test_a_personal_dtf_brief_is_rendered_exactly_once_even_with_candidate_count_two(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    personal_use=True,
                    copy_mode="no_text",
                    scene_description="Mickey Mouse beside Cinderella Castle.",
                )
            ]
        )
        magenta = _real_png(color=(255, 0, 255, 255))
        comfyui = _comfyui_client(raw=magenta, transparent=_real_png())
        comfyui.generate_qwen_image.return_value = ComfyUIResult(image_bytes=magenta, prompt_id="q")

        generate_images_for_briefs(db_client=db, comfyui_client=comfyui, s3_client=MagicMock())

        assert comfyui.generate_qwen_image.call_count == 1


class TestCaptionPlacement:
    def test_the_caption_is_moved_off_the_artwork_in_both_files(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="emblem",
                    tagline_text="POWERED BY COFFEE",
                    font_color="#FF0000",
                )
            ]
        )
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(
                raw=_raw_with_bottom_subject(),
                transparent=_artwork_with_bottom_subject(),
            ),
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        assert s3.put_object.call_count == 2
        for put in s3.put_object.call_args_list:
            image = Image.open(BytesIO(put.kwargs["Body"])).convert("RGBA")
            rows = []
            for y in range(image.height):
                for x in range(image.width):
                    red, green, blue, _alpha = cast(
                        tuple[int, int, int, int], image.getpixel((x, y))
                    )
                    if red > 150 and red - max(green, blue) > 60:
                        rows.append(y)
                        break
            assert rows, "the caption should be drawn"
            assert max(rows) < int(image.height * 0.55), (
                "the caption should stay above the artwork in the raw and the print file"
            )


class TestTextValidationGate:
    def test_a_matching_verdict_uploads_normally(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _validator(True)
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            text_validator=validator,
        )

        assert result["images_generated"] == 1
        validator.validate.assert_called_once()

    def test_a_persistent_mismatch_uploads_nothing(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _validator(False, False, False)
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            text_validator=validator,
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        db.update_brief_image_keys.assert_not_called()

    def test_a_mismatch_then_a_match_uploads_the_second_image(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _validator(False, True)
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
            text_validator=validator,
        )

        assert result["images_generated"] == 1
        assert comfyui.generate_image.call_count == 2
        db.update_brief_image_keys.assert_called_once()

    def test_each_retry_uses_a_different_seed(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _validator(False, True)
        comfyui = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=validator,
        )

        seeds = [call.kwargs["seed"] for call in comfyui.generate_image.call_args_list]
        assert len(seeds) == 2
        assert seeds[0] != seeds[1]

    def test_a_retry_asks_for_clear_space_where_the_text_goes(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _validator(False, True)
        comfyui = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=validator,
        )

        second_prompt = comfyui.generate_image.call_args_list[1].kwargs["prompt"]
        # The text is composited onto the artwork, so a retry asks for a
        # clearer area for it instead of asking the model to spell it.
        assert "clear" in second_prompt.lower()
        assert "must read exactly" not in second_prompt

    def test_a_retry_does_not_ask_the_model_to_spell(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    layout_type="text_top_bottom",
                    headline_text="SPOOKY SEASON",
                    tagline_text="TRICK OR TREAT",
                )
            ]
        )
        validator = _validator(False, True)
        comfyui = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=validator,
        )

        second_prompt = comfyui.generate_image.call_args_list[1].kwargs["prompt"]
        assert "SPOOKY SEASON" not in second_prompt
        assert "TRICK OR TREAT" not in second_prompt

    def test_a_dropped_tagline_is_uploaded_and_reported(self, caplog) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    layout_type="text_top_bottom",
                    headline_text="SPOOKY SEASON",
                    tagline_text="TRICK OR TREAT",
                )
            ]
        )
        validator = _validator_with_missing(["TRICK OR TREAT"])
        s3 = MagicMock()

        with caplog.at_level(logging.WARNING):
            result = generate_images_for_briefs(
                db_client=db,
                comfyui_client=_comfyui_client(),
                s3_client=s3,
                bucket="test-bucket",
                text_validator=validator,
            )

        assert result["images_generated"] == 1
        s3.put_object.assert_called_once()
        assert "TRICK OR TREAT" in caplog.text

    def test_briefs_without_text_never_reach_the_validator(self) -> None:
        db = _mock_db_client(briefs=[_brief()])
        validator = _validator()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=validator,
        )

        validator.validate.assert_not_called()

    def test_the_composited_text_is_uploaded(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png()),
            s3_client=s3,
            bucket="test-bucket",
        )

        body = s3.put_object.call_args.kwargs["Body"]
        image = Image.open(BytesIO(body)).convert("RGB")
        width, height = image.size
        top_zone = image.crop((0, 0, width, int(height * 0.15)))
        colours = _distinct_colours(top_zone)
        assert colours != {(255, 255, 255)}, "the headline should have been drawn on the artwork"

    def test_the_validator_sees_the_composited_image(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _validator(True)

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png()),
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=validator,
        )

        validated = validator.validate.call_args.args[0]
        image = Image.open(BytesIO(validated)).convert("RGB")
        width, height = image.size
        top_zone = image.crop((0, 0, width, int(height * 0.15)))
        colours = _distinct_colours(top_zone)
        assert colours != {(255, 255, 255)}, "the validated image should carry the headline"

    def test_the_transparent_image_carries_the_text_too(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="text_top",
                    headline_text="SPOOKY SEASON",
                )
            ]
        )
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png(), transparent=_real_png()),
            s3_client=s3,
            bucket="test-bucket",
        )

        transparent_body = s3.put_object.call_args_list[1].kwargs["Body"]
        image = Image.open(BytesIO(transparent_body)).convert("RGB")
        width, height = image.size
        top_zone = image.crop((0, 0, width, int(height * 0.15)))
        colours = _distinct_colours(top_zone)
        assert colours != {(255, 255, 255)}, "the print file should carry the headline"

    def test_no_validator_skips_the_gate(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1


class TestGenerateImageForBrief:
    def test_returns_error_when_brief_not_found(self) -> None:
        db = MagicMock()
        db.get_brief_by_id.return_value = None

        result = generate_image_for_brief(
            brief_id=999,
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
        )

        assert result["status"] == "error"
        assert "999" in result["error"]

    def test_generates_image_for_specific_brief(self) -> None:
        db = MagicMock()
        db.get_brief_by_id.return_value = _brief(id=7)

        result = generate_image_for_brief(
            brief_id=7,
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
        )

        assert result["status"] == "success"
        assert result["brief_id"] == 7
        db.update_brief_image_keys.assert_called_once()

    def test_a_failed_text_validation_reports_an_error(self) -> None:
        db = MagicMock()
        db.get_brief_by_id.return_value = _brief(
            id=8, layout_type="text_top", headline_text="SPOOKY SEASON"
        )
        s3 = MagicMock()

        result = generate_image_for_brief(
            brief_id=8,
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            text_validator=_validator(False, False, False),
        )

        assert result["status"] == "error"
        s3.put_object.assert_not_called()
        db.update_brief_image_keys.assert_not_called()

    def test_the_prompt_carries_the_regeneration_feedback(self) -> None:
        db = MagicMock()
        db.get_brief_by_id.return_value = _brief(id=7, regeneration_feedback="more vibrant colors")
        comfyui = _comfyui_client()

        generate_image_for_brief(
            brief_id=7,
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
        )

        prompt = comfyui.generate_image.call_args.kwargs["prompt"]
        assert "more vibrant colors" in prompt


class TestTypographyOnlyDesigns:
    def test_a_typography_only_brief_never_reaches_the_image_model(self) -> None:
        db = _mock_db_client(
            briefs=[_brief(layout_type="text_only", headline_text="SPOOKY SEASON")]
        )
        comfyui = _comfyui_client()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        comfyui.generate_image.assert_not_called()

    def test_a_finished_print_rewrites_the_listing_from_the_image(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="text_only",
                    silhouette="dictionary",
                    headline_text="Siblings",
                    tagline_text="Always",
                )
            ]
        )
        writer = MagicMock()
        writer.describe.return_value = (
            "For siblings: the words Siblings and Always. Wear it when the family "
            "is together or give it to a brother or a sister."
        )

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            listing_writer=writer,
        )

        assert result["images_generated"] == 1
        image_bytes, brief_row = writer.describe.call_args.args
        assert isinstance(image_bytes, bytes)
        assert brief_row["headline_text"] == "Siblings"
        db.update_listing_description.assert_called_once()
        _brief_id, stored, style = db.update_listing_description.call_args.args
        assert "Siblings" in stored
        assert "lollipop" not in stored.lower()
        assert "Siblings" in style
        assert "lollipop" not in style.lower()

    def test_a_typography_only_dtf_design_uploads_a_raw_and_a_transparent_file(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="text_only",
                    headline_text="SPOOKY SEASON",
                )
            ]
        )
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        assert s3.put_object.call_count == 2
        call_kwargs = db.update_brief_image_keys.call_args.kwargs
        assert "transparent" in call_kwargs["image_key_transparent"]

    def test_the_typography_only_dtf_raw_is_the_key_colour(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="text_only",
                    headline_text="SPOOKY SEASON",
                )
            ]
        )
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
        )

        body = s3.put_object.call_args_list[0].kwargs["Body"]
        image = Image.open(BytesIO(body)).convert("RGB")
        assert image.getpixel((0, 0)) == (255, 0, 255)

    def test_the_typography_only_print_file_carries_the_headline(self) -> None:
        db = _mock_db_client(
            briefs=[_brief(layout_type="text_only", headline_text="SPOOKY SEASON")]
        )
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
        )

        body = s3.put_object.call_args.kwargs["Body"]
        image = Image.open(BytesIO(body)).convert("RGB")
        width, height = image.size
        drawn = [
            (x, y)
            for y in range(height)
            for x in range(width)
            if image.getpixel((x, y)) != (255, 255, 255)
        ]
        assert drawn, "the headline should have been drawn on the canvas"

    def test_a_typography_only_design_still_goes_through_the_text_gate(self) -> None:
        db = _mock_db_client(
            briefs=[_brief(layout_type="text_only", headline_text="SPOOKY SEASON")]
        )
        validator = _validator(True)

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=validator,
        )

        validator.validate.assert_called_once()

    def test_a_typography_only_design_that_fails_the_text_gate_is_not_uploaded(self) -> None:
        db = _mock_db_client(
            briefs=[_brief(layout_type="text_only", headline_text="SPOOKY SEASON")]
        )
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            text_validator=_validator(False),
        )

        assert result["images_generated"] == 0
        s3.put_object.assert_not_called()

    def test_a_brief_without_a_scene_is_rendered_as_typography_only(self) -> None:
        # The concept may name the product, so it is never used as the visual
        # prompt. Without a scene the brief has no artwork - the typography is
        # still worth printing (issue #195).
        db = _mock_db_client(
            briefs=[
                _brief(
                    concept="Trick or Treat Bag with Candy Scatter",
                    scene_description=None,
                    layout_type="text_top",
                    headline_text="Trick or Treat",
                )
            ]
        )
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        comfyui.generate_image.assert_not_called()
        s3.put_object.assert_called()

    def test_a_brief_whose_scene_is_only_words_is_rendered_as_typography_only(self) -> None:
        # A scene that only asks the image model to spell something leaves no
        # picture to draw (issue #208).
        db = _mock_db_client(
            briefs=[
                _brief(
                    scene_description="a speech bubble saying 'To get to the other side!'",
                    layout_type="text_top",
                    headline_text="Why Did the Pumpkin",
                )
            ]
        )
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        comfyui.generate_image.assert_not_called()
        s3.put_object.assert_called()

    def test_a_full_bleed_brief_without_a_scene_is_left_pending(self) -> None:
        db = _mock_db_client(briefs=[_brief(scene_description=None)])
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        comfyui.generate_image.assert_not_called()
        s3.put_object.assert_not_called()


def _artwork_validator(*verdicts: str) -> MagicMock:
    """A validator that reports the given artwork verdicts in order."""
    validator = MagicMock()
    validator.validate.side_effect = [
        ArtworkValidationResult(is_product=verdict == "product", verdict=verdict)
        for verdict in verdicts
    ]
    return validator


def _artwork_text_validator(*verdicts: bool) -> MagicMock:
    """A validator that reports lettering in the artwork, in order."""
    validator = MagicMock()
    validator.validate.side_effect = [
        ArtworkTextResult(has_text=verdict, verdict="text" if verdict else "nolettering")
        for verdict in verdicts
    ]
    return validator


def _no_text_validator(*results: NoTextResult) -> MagicMock:
    """A validator that reports the inverted no-text verdicts, in order."""
    validator = MagicMock()
    validator.validate_no_text.side_effect = list(results)
    return validator


class TestArtworkLetteringGate:
    """The artwork must not carry words: the image model cannot spell.

    Brief #100 drew a speech bubble that read "To get to the onthe sid"
    (issue #208).
    """

    def _caption_brief(self, **overrides: Any) -> dict[str, Any]:
        return _brief(
            layout_type="text_top",
            headline_text="SKELETON YOGA",
            **overrides,
        )

    def test_artwork_with_lettering_is_retried(self) -> None:
        db = _mock_db_client(briefs=[self._caption_brief()])
        comfyui = _comfyui_client()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, False),
        )

        assert result["images_generated"] == 1
        assert comfyui.generate_image.call_count == 2

    def test_the_retry_asks_for_no_lettering(self) -> None:
        db = _mock_db_client(briefs=[self._caption_brief()])
        comfyui = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, False),
        )

        second_prompt = comfyui.generate_image.call_args_list[1].kwargs["prompt"].lower()
        assert "no lettering" in second_prompt
        assert "no digits" in second_prompt

    def test_rejected_lettering_marks_the_brief_for_attention(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, True, True),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        db.update_brief_image_status.assert_called_once()
        call = db.update_brief_image_status.call_args.kwargs
        assert call["status"] == "needs_attention"
        assert "lettering" in (call["error"] or "").lower()

    def test_lettering_rewrites_the_brief_and_then_renders_the_new_scene(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        comfy = _comfyui_client()
        s3 = MagicMock()
        rewritten = "a skeleton holding a yoga pose under a palm tree"
        reasons: list[str] = []

        def rewrite(row: dict[str, Any], reason: str) -> str:
            reasons.append(reason)
            assert row["id"] == 42
            return rewritten

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, True, False),
            brief_rewriter=rewrite,
        )

        assert result["images_generated"] == 1
        assert result["errors"] == 0
        assert len(reasons) == 1
        assert "lettering" in reasons[0].lower()
        assert "signs" in reasons[0].lower()
        assert comfy.generate_image.call_count == 3
        third_prompt = comfy.generate_image.call_args_list[2].kwargs["prompt"].lower()
        assert "palm tree" in third_prompt
        db.update_brief_scene.assert_called_once_with(brief_id=42, scene_description=rewritten)
        db.update_brief_image_status.assert_not_called()
        s3.put_object.assert_called()

    def test_a_rewrite_that_still_has_lettering_is_marked_for_attention(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        comfy = _comfyui_client()
        calls: list[str] = []

        def rewrite(_row: dict[str, Any], reason: str) -> str:
            calls.append(reason)
            return "a skeleton holding a yoga pose under a palm tree"

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, True, True, True),
            brief_rewriter=rewrite,
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        assert calls == [calls[0]]
        assert comfy.generate_image.call_count == 4
        db.update_brief_scene.assert_called_once()
        call = db.update_brief_image_status.call_args.kwargs
        assert call["status"] == "needs_attention"
        assert "lettering" in (call["error"] or "").lower()

    def test_a_rewriter_that_cannot_change_the_scene_marks_the_brief(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        comfy = _comfyui_client()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, True),
            brief_rewriter=lambda _row, _reason: None,
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        assert comfy.generate_image.call_count == 2
        db.update_brief_scene.assert_not_called()
        assert db.update_brief_image_status.call_args.kwargs["status"] == "needs_attention"

    def test_the_gate_is_not_run_for_a_typography_only_design(self) -> None:
        db = _mock_db_client(
            briefs=[_brief(layout_type="text_only", headline_text="SPOOKY SEASON")]
        )
        validator = _artwork_text_validator()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=validator,
        )

        validator.validate.assert_not_called()

    def test_the_gate_reads_the_artwork_before_the_text_is_drawn_on_it(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        validator = _artwork_text_validator(False)

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=validator,
        )

        checked = validator.validate.call_args.args[0]
        assert checked == b"raw-bytes"


def _control_png(centers: list[tuple[int, int]]) -> bytes:
    image = Image.new("RGBA", (220, 160), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for x, y in centers:
        draw.ellipse(
            (x - 16, y - 12, x + 16, y + 12),
            fill=(250, 244, 224, 255),
            outline=(15, 15, 15, 255),
            width=3,
        )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class TestLabelPlateRendering:
    """Declared labels are drawn after the lettering gate, or the brief is held."""

    def test_a_brief_without_a_plate_does_not_need_blank_shapes(self) -> None:
        picture = _real_png()
        db = _mock_db_client(briefs=[_brief()])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=picture),
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(False),
        )

        assert result["images_generated"] == 1
        s3.put_object.assert_called()

    def test_the_wrong_number_of_shapes_is_not_uploaded(self) -> None:
        picture = _control_png([(40, 50), (110, 50), (70, 110)])
        db = _mock_db_client(
            briefs=[
                _brief(
                    label_plates=[{"region": "any", "marks": ["1", "2"]}],
                )
            ]
        )
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=picture),
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(False),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        call = db.update_brief_image_status.call_args.kwargs
        assert call["status"] == "needs_attention"
        assert "label" in (call["error"] or "").lower()

    def test_matching_shapes_are_labeled_before_upload(self) -> None:
        picture = _control_png([(50, 70), (130, 70)])
        db = _mock_db_client(briefs=[_brief(label_plates=[{"region": "any", "marks": ["A", "B"]}])])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=picture),
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(False),
        )

        assert result["images_generated"] == 1
        uploaded = s3.put_object.call_args.kwargs["Body"]
        with Image.open(BytesIO(uploaded)) as image:
            pixels = image.convert("RGBA").load()
        assert pixels is not None
        dark = 0
        for y in range(58, 82):
            for x in range(38, 62):
                raw = pixels[x, y]
                if not isinstance(raw, tuple) or len(raw) < 4:
                    continue
                red, green, blue, alpha = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
                if alpha > 200 and red < 80 and green < 80 and blue < 80:
                    dark += 1
        assert dark > 0


class TestNoTextDesigns:
    """A no-text design is the illustration and nothing else.

    The text compositor never runs, the text OCR gate is never asked, and the
    inverted lettering gate is the only thing standing between the render and
    the shop. It fails closed: an unreadable answer is not proof that the
    design is free of words.
    """

    def _no_text_brief(self, **overrides: Any) -> dict[str, Any]:
        row = _brief(
            copy_mode="no_text",
            layout_type="full_bleed",
            headline_text=None,
            tagline_text=None,
            scene_description="a ghost hiding inside a pumpkin",
        )
        row.update(overrides)
        return row

    def _passed(self) -> NoTextResult:
        return NoTextResult(matched=True, verdict="nolettering")

    def _lettered(self) -> NoTextResult:
        return NoTextResult(matched=False, verdict="text")

    def _unreadable(self) -> NoTextResult:
        return NoTextResult(matched=False, verdict="unknown", error="vision is down")

    def test_a_no_text_design_never_reaches_the_text_compositor_or_ocr(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        comfy = _comfyui_client()
        text_validator = _validator()
        lettering = _no_text_validator(self._passed())
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            bucket="test-bucket",
            text_validator=text_validator,
            artwork_text_validator=lettering,
        )

        assert result["images_generated"] == 1
        text_validator.validate.assert_not_called()
        lettering.validate.assert_not_called()
        lettering.validate_no_text.assert_called_once()
        assert s3.put_object.call_args.kwargs["Body"] == b"raw-bytes"

    def test_the_prompt_asks_for_an_illustration_with_no_words(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        comfy = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_no_text_validator(self._passed()),
        )

        prompt = comfy.generate_image.call_args.kwargs["prompt"].lower()
        assert "no text" in prompt
        assert "no lettering" in prompt
        assert "illustration alone carries the idea" in prompt

    def test_lettering_is_retried_and_then_the_design_is_rejected(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        comfy = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_no_text_validator(self._lettered(), self._lettered()),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        assert comfy.generate_image.call_count == 2
        s3.put_object.assert_not_called()
        db.update_brief_image_keys.assert_not_called()

    def test_lettering_rewrites_the_scene_and_then_the_design_is_uploaded(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        comfy = _comfyui_client()
        s3 = MagicMock()
        rewritten = "a ghost tucked inside a pumpkin"

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_no_text_validator(
                self._lettered(), self._lettered(), self._passed()
            ),
            brief_rewriter=lambda _row, _reason: rewritten,
        )

        assert result["images_generated"] == 1
        assert comfy.generate_image.call_count == 3
        third_prompt = comfy.generate_image.call_args_list[2].kwargs["prompt"].lower()
        assert "pumpkin" in third_prompt
        db.update_brief_scene.assert_called_once_with(brief_id=42, scene_description=rewritten)
        s3.put_object.assert_called()

    def test_the_retry_asks_for_no_words_at_all(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        comfy = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_no_text_validator(self._lettered(), self._lettered()),
        )

        second_prompt = comfy.generate_image.call_args_list[1].kwargs["prompt"].lower()
        assert "no words" in second_prompt

    def test_an_unreadable_no_text_verdict_fails_closed(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_no_text_validator(self._unreadable(), self._unreadable()),
        )

        assert result["images_generated"] == 0
        s3.put_object.assert_not_called()

    def test_a_no_text_design_never_falls_back_to_typography(self) -> None:
        # There is no copy to fall back to, and a lettered illustration is not
        # the design that was asked for.
        db = _mock_db_client(briefs=[self._no_text_brief()])
        comfy = _comfyui_client()
        text_validator = _validator()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            bucket="test-bucket",
            text_validator=text_validator,
            artwork_text_validator=_no_text_validator(self._lettered(), self._lettered()),
        )

        assert result["errors"] == 1
        comfy.generate_image.assert_called()
        text_validator.validate.assert_not_called()
        s3.put_object.assert_not_called()
        db.update_brief_image_status.assert_called_once()
        assert db.update_brief_image_status.call_args.kwargs["status"] == "needs_attention"

    def test_a_dtf_no_text_design_uploads_the_keyed_artwork(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief(product_type="dtf_apparel")])
        comfy = _comfyui_client(raw=b"raw", transparent=b"transparent")
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_no_text_validator(self._passed()),
        )

        assert result["images_generated"] == 1
        bodies = [upload.kwargs["Body"] for upload in s3.put_object.call_args_list]
        assert bodies == [b"raw", b"transparent"]

    def test_a_no_text_design_without_a_validator_still_renders(self) -> None:
        db = _mock_db_client(briefs=[self._no_text_brief()])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
        )

        assert result["images_generated"] == 1
        s3.put_object.assert_called_once()

    def test_a_stale_headline_on_a_no_text_row_is_ignored(self) -> None:
        db = _mock_db_client(
            briefs=[
                self._no_text_brief(
                    layout_type="text_top",
                    headline_text="BOO JEE",
                    tagline_text="A GHOST",
                )
            ]
        )
        text_validator = _validator()
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            text_validator=text_validator,
            artwork_text_validator=_no_text_validator(self._passed()),
        )

        text_validator.validate.assert_not_called()
        assert s3.put_object.call_args.kwargs["Body"] == b"raw-bytes"


class TestBrief100Regression:
    """Brief #100 is the image with the bubble that read "To get to the onthe sid"."""

    SCENE = (
        "A grinning pumpkin with a speech bubble saying 'To get to the other side!' "
        "with a small ghost peeking out"
    )

    def _brief_100(self) -> dict[str, Any]:
        return _brief(
            id=100,
            concept="Why Did the Pumpkin Cross the Road",
            layout_type="text_top_bottom",
            headline_text="Why Did the Pumpkin",
            tagline_text="Cross the Road?",
            scene_description=self.SCENE,
        )

    def test_the_model_is_never_asked_to_spell_the_punchline(self) -> None:
        db = _mock_db_client(briefs=[self._brief_100()])
        comfyui = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(False),
        )

        prompt = comfyui.generate_image.call_args.kwargs["prompt"]
        assert "other side" not in prompt
        assert "speech bubble" not in prompt
        assert "pumpkin" in prompt

    def test_the_artwork_with_the_bubble_is_not_published(self) -> None:
        db = _mock_db_client(briefs=[self._brief_100()])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            artwork_text_validator=_artwork_text_validator(True, True, True),
        )

        # The artwork with the misspelled bubble is never uploaded, and the
        # brief is marked for attention instead of silently shipping text-only.
        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        db.update_brief_image_status.assert_called_once()
        assert db.update_brief_image_status.call_args.kwargs["status"] == "needs_attention"


class TestArtworkGate:
    def test_a_product_artwork_is_retried(self) -> None:
        db = _mock_db_client(briefs=[_brief()])
        comfyui = _comfyui_client()
        validator = _artwork_validator("product", "artwork")

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_validator=validator,
        )

        assert result["images_generated"] == 1
        assert comfyui.generate_image.call_count == 2

    def test_the_retry_asks_for_the_flat_graphic_only(self) -> None:
        db = _mock_db_client(briefs=[_brief()])
        comfyui = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_validator=_artwork_validator("product", "artwork"),
        )

        second_prompt = comfyui.generate_image.call_args_list[1].kwargs["prompt"]
        assert "no bag" in second_prompt.lower()
        assert "no object" not in second_prompt.lower()
        assert "keep the same" in second_prompt.lower()
        assert "people" in second_prompt.lower()
        assert "no person" not in second_prompt.lower()
        assert "a skeleton doing yoga on a beach towel" in second_prompt.lower()

    def test_a_dtf_retry_adds_no_people_or_products_to_an_object_scene(self) -> None:
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    copy_mode="no_text",
                    scene_description="a mountain peak",
                )
            ]
        )
        comfyui = _comfyui_client(raw=_magenta_mark("navy"), transparent=_isolated_mark())

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_validator=_artwork_validator("product", "artwork"),
        )

        second_prompt = comfyui.generate_qwen_image.call_args_list[1].kwargs["prompt"].lower()
        assert "keep the same" in second_prompt
        for word in ("people", "person", "shirt", "tote", "mockup"):
            assert word not in second_prompt

    def test_a_worn_shirt_retry_keeps_the_pictured_people(self) -> None:
        shirt = Image.new("RGB", (64, 64), (20, 20, 20))
        shirt_buf = BytesIO()
        shirt.save(shirt_buf, format="PNG")
        magenta = _magenta_mark("navy")
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="full_bleed",
                    copy_mode="no_text",
                    headline_text=None,
                    tagline_text=None,
                    scene_description="a family looking at mountains",
                )
            ]
        )
        comfyui = _comfyui_client(raw=magenta, transparent=_isolated_mark())
        comfyui.generate_qwen_image.side_effect = [
            ComfyUIResult(image_bytes=shirt_buf.getvalue(), prompt_id="q1"),
            ComfyUIResult(image_bytes=magenta, prompt_id="q2"),
        ]

        result = generate_images_for_briefs(
            db_client=db, comfyui_client=comfyui, s3_client=MagicMock(), bucket="test-bucket"
        )

        assert result["images_generated"] == 1
        assert comfyui.generate_qwen_image.call_count == 2
        second_prompt = comfyui.generate_qwen_image.call_args_list[1].kwargs["prompt"].lower()
        assert "a family looking at mountains" in second_prompt
        assert "keep the same" in second_prompt
        assert "no person" not in second_prompt
        assert "no body" not in second_prompt
        assert "modest everyday clothes" in second_prompt

    def test_a_product_artwork_is_never_uploaded(self) -> None:
        db = _mock_db_client(briefs=[_brief()])
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
            artwork_validator=_artwork_validator("product", "product", "product"),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        db.update_brief_image_status.assert_called_once()
        assert db.update_brief_image_status.call_args.kwargs["status"] == "needs_attention"

    def test_a_product_artwork_marks_the_brief_for_attention(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        comfyui = _comfyui_client()
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=s3,
            bucket="test-bucket",
            artwork_validator=_artwork_validator("product", "product", "product"),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        db.update_brief_image_status.assert_called_once()
        call = db.update_brief_image_status.call_args.kwargs
        assert call["status"] == "needs_attention"
        assert "product" in (call["error"] or "").lower()

    def test_a_product_rewrite_keeps_the_same_subject(self) -> None:
        db = _mock_db_client(briefs=[_brief(layout_type="text_top", headline_text="SPOOKY SEASON")])
        reasons: list[str] = []

        def rewrite(_row: dict[str, Any], reason: str) -> str:
            reasons.append(reason)
            return "a skeleton doing yoga beside a jack-o-lantern"

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_validator=_artwork_validator("product", "product", "artwork"),
            brief_rewriter=rewrite,
        )

        assert len(reasons) == 1
        lowered = reasons[0].lower()
        assert "same subject" in lowered
        assert "mockup" in lowered
        assert "update the scene" not in lowered

    def test_an_unknown_verdict_keeps_the_image(self) -> None:
        db = _mock_db_client(briefs=[_brief()])
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=s3,
            bucket="test-bucket",
            artwork_validator=_artwork_validator("unknown"),
        )

        assert result["images_generated"] == 1
        s3.put_object.assert_called()

    def test_an_incomplete_collegiate_arch_is_not_printed(self) -> None:
        # WEEKEND + SOFTBALL with no right flank must not ship.
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="emblem",
                    silhouette="collegiate_arch",
                    headline_text="SOFTBALL",
                    kicker_text="WEEKEND",
                    tagline_text=None,
                    scene_description="one flat icon",
                    style_preset="distressed_band_tee",
                )
            ]
        )
        comfyui = _comfyui_client()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            text_validator=_validator(True),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        comfyui.generate_qwen_image.assert_not_called()
        comfyui.generate_image.assert_not_called()
        db.update_brief_image_status.assert_called()
        status = db.update_brief_image_status.call_args.kwargs
        assert status["status"] == "needs_attention"
        assert "tagline" in status["error"]

    def test_a_drawn_garment_on_a_lockup_is_not_uploaded(self) -> None:
        image = Image.new("RGB", (64, 64), (255, 0, 255))
        ImageDraw.Draw(image).rectangle((28, 28, 36, 36), fill=(20, 20, 80))
        raw = BytesIO()
        image.save(raw, format="PNG")
        db = _mock_db_client(
            briefs=[
                _brief(
                    product_type="dtf_apparel",
                    layout_type="emblem",
                    silhouette="collegiate_arch",
                    headline_text="SNOZZLE",
                    kicker_text="WEEKEND",
                    tagline_text="WARRIOR",
                    scene_description="one flat icon in two or three spot colours",
                    style_preset="distressed_band_tee",
                )
            ]
        )
        comfyui = _comfyui_client()
        comfyui.generate_qwen_image.return_value = ComfyUIResult(
            image_bytes=raw.getvalue(), prompt_id="q"
        )
        validator = _artwork_validator("product", "product")

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfyui,
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_validator=validator,
            text_validator=_validator(True),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        validator.validate.assert_called()
        status = db.update_brief_image_status.call_args.kwargs
        assert status["status"] == "needs_attention"
        assert "product" in (status["error"] or "").lower()

    def test_the_artwork_gate_is_not_run_for_a_typography_only_design(self) -> None:
        db = _mock_db_client(
            briefs=[_brief(layout_type="text_only", headline_text="SPOOKY SEASON")]
        )
        validator = _artwork_validator()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(),
            s3_client=MagicMock(),
            bucket="test-bucket",
            artwork_validator=validator,
        )

        validator.validate.assert_not_called()


class TestTheTypeOfTheDesign:
    def _rendered(self, **overrides: Any) -> bytes:
        db = _mock_db_client(briefs=[_brief(**overrides)])
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png()),
            s3_client=s3,
            bucket="test-bucket",
        )

        return s3.put_object.call_args.kwargs["Body"]

    def test_the_font_family_of_the_brief_is_used(self) -> None:
        # The family of the brief decides the type, so the whole shop does not
        # look like one shop (issue #226).
        one = self._rendered(
            layout_type="text_top",
            headline_text="GOBBLE TIL THE BELL",
            font_family="rye",
        )
        other = self._rendered(
            layout_type="text_top",
            headline_text="GOBBLE TIL THE BELL",
            font_family="bebas",
        )

        assert one != other

    def test_a_brief_without_a_family_still_gets_a_headline(self) -> None:
        # The briefs that were written before the column existed have no
        # family, and they still have to be rendered.
        body = self._rendered(
            layout_type="text_top",
            headline_text="GOBBLE TIL THE BELL",
            font_family=None,
        )

        image = Image.open(BytesIO(body)).convert("RGB")
        width, height = image.size
        top_zone = image.crop((0, 0, width, int(height * 0.15)))
        assert _distinct_colours(top_zone) != {(255, 255, 255)}


class TestTheTextureOfTheDesign:
    def _render(self, style_preset: str) -> Image.Image:
        db = _mock_db_client(
            briefs=[
                _brief(
                    layout_type="text_top",
                    headline_text="GOBBLE TIL THE BELL",
                    style_preset=style_preset,
                )
            ]
        )
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png()),
            s3_client=s3,
            bucket="test-bucket",
        )

        body = s3.put_object.call_args.kwargs["Body"]
        return Image.open(BytesIO(body)).convert("RGB")

    def test_a_look_with_a_texture_gets_one(self) -> None:
        # The grain, the halftone and the cracked ink are what make a flat
        # vector read as a print, and they cannot be asked of the model: a
        # texture it paints lands on the background too (issue #227).
        textured = self._render("vintage_screenprint")
        plain = self._render("kawaii_flat")

        textured_colours = textured.getcolors(maxcolors=1_000_000) or []
        plain_colours = plain.getcolors(maxcolors=1_000_000) or []
        assert len(textured_colours) > len(plain_colours) * 2

    def test_a_look_without_a_texture_is_left_alone(self) -> None:
        # The look without a texture keeps the flat colour of the render.
        plain = self._render("kawaii_flat")

        colours = plain.getcolors(maxcolors=1_000_000) or []
        white = sum(count for count, colour in colours if colour == (255, 255, 255))
        assert white > 0


class TestTheLookOfARender:
    def test_the_type_follows_the_look(self) -> None:
        # The operator can render the same design in another look, and the
        # type follows the look (issue #228).
        db = _mock_db_client(
            briefs=[
                _brief(
                    layout_type="text_top",
                    headline_text="GOBBLE TIL THE BELL",
                    style_preset="halftone_comic",
                )
            ]
        )
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png()),
            s3_client=s3,
            bucket="test-bucket",
        )

        body = s3.put_object.call_args.kwargs["Body"]
        comic = Image.open(BytesIO(body)).convert("RGB")

        db = _mock_db_client(
            briefs=[
                _brief(
                    layout_type="text_top",
                    headline_text="GOBBLE TIL THE BELL",
                    style_preset="art_nouveau",
                )
            ]
        )
        s3 = MagicMock()
        generate_images_for_briefs(
            db_client=db,
            comfyui_client=_comfyui_client(raw=_real_png()),
            s3_client=s3,
            bucket="test-bucket",
        )
        body = s3.put_object.call_args.kwargs["Body"]
        nouveau = Image.open(BytesIO(body)).convert("RGB")

        assert comic.tobytes() != nouveau.tobytes()


class TestTypographicHeroPath:
    """The Qwen wordmark path is opt-in and only draws the copy it can spell."""

    def _hero_brief(self, **overrides: Any) -> dict[str, Any]:
        row = _brief(
            id=254,
            product_type="sublimation",
            layout_type="type_hero",
            headline_text="GROOVY",
            tagline_text="GROOVY GHOST VIBES",
            scene_description="a cute groovy ghost",
        )
        row.update(overrides)
        return row

    def _hero_validator(self, *, matched: bool = True) -> MagicMock:
        validator = MagicMock()
        validator.validate.return_value = StrictTextResult(
            matched=matched,
            expected=["GROOVY"],
            observed="GROOVY" if matched else "CROOVY",
            score=1.0 if matched else 0.0,
        )
        return validator

    def test_a_hero_brief_is_drawn_by_qwen_and_uploaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        db = _mock_db_client(briefs=[self._hero_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero", seed=1)

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._hero_validator(),
        )

        assert result == {"status": "success", "images_generated": 1, "errors": 0}
        comfy.generate_qwen_image.assert_called_once()
        comfy.generate_image.assert_not_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "GROOVY" in prompt
        assert "GROOVY GHOST VIBES" not in prompt
        assert "plain white background" in prompt
        db.update_brief_image_keys.assert_called_once()
        keys = db.update_brief_image_keys.call_args.kwargs
        assert keys["image_key_raw"].endswith("_raw.png")
        assert keys["image_key_transparent"] is None

    def test_the_dtf_hero_is_keyed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        brief = self._hero_brief(product_type="dtf_apparel")
        db = _mock_db_client(briefs=[brief])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=b"keyed")

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._hero_validator(),
        )

        comfy.remove_background.assert_called_once_with(b"hero")
        keys = db.update_brief_image_keys.call_args.kwargs
        assert keys["image_key_transparent"].endswith("_transparent.png")

    def test_the_dtf_hero_prompt_uses_a_keyable_background(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        db = _mock_db_client(briefs=[self._hero_brief(product_type="dtf_apparel")])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=b"keyed")

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._hero_validator(),
        )

        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "solid pure magenta background" in prompt
        assert "plain white background" not in prompt

    def test_the_path_is_off_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TYPOGRAPHIC_HERO_ENABLED", raising=False)
        db = _mock_db_client(briefs=[self._hero_brief()])
        comfy = _comfyui_client()
        comfy.generate_image.return_value = ComfyUIResult(image_bytes=_real_png())

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
            hero_validator=self._hero_validator(),
        )

        assert result["images_generated"] == 1
        comfy.generate_image.assert_called_once()
        comfy.generate_qwen_image.assert_not_called()

    def test_a_copy_mode_hero_uses_qwen_even_with_a_normal_template(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        db = _mock_db_client(
            briefs=[
                self._hero_brief(
                    layout_type="text_top",
                    copy_mode="type_hero",
                    headline_text="BOO JEE",
                    kicker_text="IN MY SPOOKY ERA",
                )
            ]
        )
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._hero_validator(),
        )

        assert result["images_generated"] == 1
        comfy.generate_qwen_image.assert_called_once()
        comfy.generate_image.assert_not_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "BOO JEE" in prompt
        assert "IN MY SPOOKY ERA" in prompt

    def test_a_copy_mode_hero_falls_back_to_a_caption_when_the_path_is_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TYPOGRAPHIC_HERO_ENABLED", raising=False)
        db = _mock_db_client(
            briefs=[
                self._hero_brief(
                    layout_type="text_top",
                    copy_mode="type_hero",
                    headline_text="BOO JEE",
                )
            ]
        )
        comfy = _comfyui_client()
        comfy.generate_image.return_value = ComfyUIResult(image_bytes=_real_png())

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
            hero_validator=self._hero_validator(),
        )

        assert result["images_generated"] == 1
        comfy.generate_image.assert_called_once()
        comfy.generate_qwen_image.assert_not_called()

    def test_a_hero_that_fails_the_gate_is_not_uploaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_CANDIDATES", "2")
        db = _mock_db_client(briefs=[self._hero_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._hero_validator(matched=False),
        )

        assert result["errors"] == 1
        assert comfy.generate_qwen_image.call_count == 2
        comfy.generate_image.assert_not_called()
        db.update_brief_image_keys.assert_not_called()

    def test_the_descriptor_is_composited_into_the_raw_image(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        monkeypatch.delenv("TYPOGRAPHIC_HERO_DESCRIPTOR", raising=False)
        composed = MagicMock(return_value=b"composed")
        monkeypatch.setattr(
            "store_listing.orchestration.image_pipeline.compose_hero_descriptor", composed
        )
        db = _mock_db_client(briefs=[self._hero_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._hero_validator(),
        )

        composed.assert_called_once_with(b"hero", "GROOVY GHOST VIBES", transparent=False)
        bodies = [upload.kwargs["Body"] for upload in s3.put_object.call_args_list]
        assert b"composed" in bodies

    def test_the_descriptor_can_be_switched_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_DESCRIPTOR", "0")
        composed = MagicMock(return_value=b"composed")
        monkeypatch.setattr(
            "store_listing.orchestration.image_pipeline.compose_hero_descriptor", composed
        )
        db = _mock_db_client(briefs=[self._hero_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._hero_validator(),
        )

        composed.assert_not_called()
        bodies = [upload.kwargs["Body"] for upload in s3.put_object.call_args_list]
        assert bodies == [b"hero"]

    def test_the_dtf_descriptor_is_composited_on_the_keyed_artwork(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        monkeypatch.delenv("TYPOGRAPHIC_HERO_DESCRIPTOR", raising=False)
        composed = MagicMock(side_effect=[b"composed-raw", b"composed-keyed"])
        monkeypatch.setattr(
            "store_listing.orchestration.image_pipeline.compose_hero_descriptor", composed
        )
        db = _mock_db_client(briefs=[self._hero_brief(product_type="dtf_apparel")])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=b"keyed")
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._hero_validator(),
        )

        assert composed.call_args_list == [
            call(b"hero", "GROOVY GHOST VIBES", transparent=False, ink=ANY, outline=ANY),
            call(b"keyed", "GROOVY GHOST VIBES", transparent=True, ink=ANY, outline=ANY),
        ]
        bodies = [upload.kwargs["Body"] for upload in s3.put_object.call_args_list]
        assert b"composed-raw" in bodies
        assert b"composed-keyed" in bodies

    def test_a_dtf_hero_uploads_the_candidate_that_passes_the_print_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_DESCRIPTOR", "0")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_CANDIDATES", "1")
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        db = _mock_db_client(
            briefs=[self._hero_brief(product_type="dtf_apparel", tagline_text=None)]
        )
        comfy = _comfyui_client()
        comfy.generate_qwen_image.side_effect = [
            ComfyUIResult(image_bytes=b"sheet"),
            ComfyUIResult(image_bytes=b"mark"),
        ]
        comfy.remove_background.side_effect = [
            ComfyUIResult(image_bytes=_real_png(color=(255, 80, 160, 255))),
            ComfyUIResult(image_bytes=_isolated_mark()),
        ]
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._hero_validator(),
        )

        assert result == {"status": "success", "images_generated": 1, "errors": 0}
        assert comfy.generate_qwen_image.call_count == 2
        db.update_brief_image_status.assert_not_called()
        centers = [_png_center(upload.kwargs["Body"]) for upload in s3.put_object.call_args_list]
        assert (20, 20, 80, 255) in centers
        assert (255, 80, 160, 255) not in centers

    def test_a_dtf_hero_that_fails_the_print_gate_is_not_uploaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_DESCRIPTOR", "0")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_CANDIDATES", "1")
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        db = _mock_db_client(
            briefs=[self._hero_brief(product_type="dtf_apparel", tagline_text=None)]
        )
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"sheet")
        comfy.remove_background.return_value = ComfyUIResult(
            image_bytes=_real_png(color=(255, 80, 160, 255))
        )

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._hero_validator(),
        )

        assert result["errors"] == 1
        assert comfy.generate_qwen_image.call_count == 2
        db.update_brief_image_keys.assert_not_called()
        db.update_brief_image_status.assert_called_once()
        status = db.update_brief_image_status.call_args.kwargs
        assert status["brief_id"] == 254
        assert status["status"] == "needs_attention"
        assert "opaque" in status["error"]

    def test_a_fill_scene_renders_as_a_caption_of_isolated_motifs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        scene = (
            "A seamless pattern of tangled ribbon bows and tilted champagne "
            "flutes filling the design area"
        )
        db = _mock_db_client(
            briefs=[
                self._hero_brief(
                    product_type="dtf_apparel",
                    copy_mode="type_hero",
                    layout_type="type_hero",
                    scene_description=scene,
                    tagline_text=None,
                )
            ]
        )
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=_real_png())
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=_isolated_mark())

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
            hero_validator=self._hero_validator(),
        )

        assert result["images_generated"] == 1
        comfy.generate_image.assert_not_called()
        comfy.generate_qwen_image.assert_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"].lower()
        assert "isolated motifs" in prompt
        assert "ribbon bows" in prompt
        assert "champagne flutes" in prompt
        assert "seamless pattern" not in prompt
        assert "filling the design area" not in prompt

    def test_a_hero_without_a_descriptor_skips_the_compositor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPOGRAPHIC_HERO_ENABLED", "1")
        composed = MagicMock(return_value=b"composed")
        monkeypatch.setattr(
            "store_listing.orchestration.image_pipeline.compose_hero_descriptor", composed
        )
        db = _mock_db_client(briefs=[self._hero_brief(tagline_text=None)])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"hero")
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._hero_validator(),
        )

        composed.assert_not_called()
        bodies = [upload.kwargs["Body"] for upload in s3.put_object.call_args_list]
        assert bodies == [b"hero"]


class TestTheGarmentMaterial:
    def test_the_row_material_becomes_the_garment_color(self) -> None:
        row = _brief(
            recommended_materials=[{"external_id": "shirt-jet-black-m", "color": "Jet Black"}]
        )

        assert _brief_from_row(row).garment_color == "Jet Black"

    def test_a_json_string_material_is_parsed(self) -> None:
        row = _brief(
            recommended_materials='[{"external_id": "shirt-dark-heather-m", "color": "Dark Heather"}]'
        )

        assert _brief_from_row(row).garment_color == "Dark Heather"


class TestModelTextPath:
    def _painted_brief(self, **overrides: Any) -> dict[str, Any]:
        row = _brief(
            id=195,
            product_type="dtf_apparel",
            copy_mode="caption",
            layout_type="mid_ribbon",
            headline_text="Forever In My Heart",
            tagline_text="All Souls Day",
            scene_description=("a black labrador silhouette dissolving into soft, glowing smoke"),
            voice="cozy",
            visual_style="vintage screenprint",
        )
        row["text_plan"] = {
            "method": "painted",
            "carrier": "none",
            "region": "center",
            "surface": "none",
            "ink": "light",
            "reason": "painted into the soft, glowing smoke",
        }
        row.update(overrides)
        return row

    def _text_validator(self, *, matched: bool = True) -> MagicMock:
        validator = MagicMock()
        validator.validate.return_value = StrictTextResult(
            matched=matched,
            expected=["Forever In My Heart"],
            observed="Forever In My Heart" if matched else "Forevr In My Hart",
            score=1.0 if matched else 0.0,
        )
        return validator

    def test_a_painted_brief_is_drawn_by_qwen_and_uploaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODEL_TEXT_ENABLED", "1")
        monkeypatch.setenv("MODEL_TEXT_CAPTION_ENABLED", "1")
        monkeypatch.setenv("TEXT_PLAN_RENDERING_ENABLED", "1")
        db = _mock_db_client(briefs=[self._painted_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"painted")
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=b"keyed")

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=self._text_validator(),
        )

        assert result == {"status": "success", "images_generated": 1, "errors": 0}
        comfy.generate_qwen_image.assert_called_once()
        comfy.generate_image.assert_not_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Forever In My Heart" in prompt
        assert "All Souls Day" not in prompt
        assert "painted into the soft, glowing smoke" in prompt
        assert "solid pure magenta background" in prompt
        db.update_brief_image_keys.assert_called_once()
        keys = db.update_brief_image_keys.call_args.kwargs
        assert keys["image_key_raw"].endswith("_raw.png")
        assert keys["image_key_transparent"].endswith("_transparent.png")

    def test_a_caption_does_not_use_qwen_even_when_model_text_is_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The icon is drawn by Qwen. The headline stays with the compositor:
        # painting the line into the picture lost it (issue #307).
        monkeypatch.setenv("MODEL_TEXT_ENABLED", "1")
        monkeypatch.delenv("MODEL_TEXT_CAPTION_ENABLED", raising=False)
        db = _mock_db_client(briefs=[self._painted_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=_real_png())

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
            hero_validator=self._text_validator(),
        )

        comfy.generate_image.assert_not_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Forever In My Heart" not in prompt
        assert "no text" in prompt.lower() or "without any lettering" in prompt.lower()

    def test_the_path_is_off_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MODEL_TEXT_ENABLED", raising=False)
        db = _mock_db_client(briefs=[self._painted_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=_real_png())

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
            hero_validator=self._text_validator(),
        )

        comfy.generate_image.assert_not_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Forever In My Heart" not in prompt

    def test_a_carrier_keeps_the_compositor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODEL_TEXT_ENABLED", "1")
        monkeypatch.setenv("MODEL_TEXT_CAPTION_ENABLED", "1")
        monkeypatch.setenv("TEXT_PLAN_RENDERING_ENABLED", "1")
        brief = self._painted_brief()
        brief["text_plan"] = {
            **brief["text_plan"],
            "carrier": "headstone",
            "carrier_description": "a blank granite headstone",
        }
        db = _mock_db_client(briefs=[brief])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=_real_png())

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
            hero_validator=self._text_validator(),
        )

        comfy.generate_image.assert_not_called()
        prompt = comfy.generate_qwen_image.call_args.kwargs["prompt"]
        assert "Forever In My Heart" not in prompt

    def test_a_failed_text_gate_does_not_upload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODEL_TEXT_ENABLED", "1")
        monkeypatch.setenv("MODEL_TEXT_CAPTION_ENABLED", "1")
        monkeypatch.setenv("TEXT_PLAN_RENDERING_ENABLED", "1")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_CANDIDATES", "1")
        db = _mock_db_client(briefs=[self._painted_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"painted")
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._text_validator(matched=False),
        )

        assert result["images_generated"] == 0
        assert result["errors"] == 1
        s3.put_object.assert_not_called()
        db.update_brief_image_keys.assert_not_called()

    def test_a_keyed_render_that_lost_the_text_is_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODEL_TEXT_ENABLED", "1")
        monkeypatch.setenv("MODEL_TEXT_CAPTION_ENABLED", "1")
        monkeypatch.setenv("TEXT_PLAN_RENDERING_ENABLED", "1")
        db = _mock_db_client(briefs=[self._painted_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=_real_png())
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=_real_png())
        validator = MagicMock()
        validator.validate.side_effect = [
            StrictTextResult(
                matched=True,
                expected=["Forever In My Heart"],
                observed="Forever In My Heart",
                score=1.0,
            ),
            StrictTextResult(
                matched=False,
                expected=["Forever In My Heart"],
                observed="",
                score=0.0,
            ),
            StrictTextResult(
                matched=True,
                expected=["Forever In My Heart"],
                observed="Forever In My Heart",
                score=1.0,
            ),
            StrictTextResult(
                matched=True,
                expected=["Forever In My Heart"],
                observed="Forever In My Heart",
                score=1.0,
            ),
        ]

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            hero_validator=validator,
        )

        assert result["images_generated"] == 1
        assert comfy.generate_qwen_image.call_count == 2
        db.update_brief_image_keys.assert_called_once()

    def test_the_tagline_is_composited_after_the_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODEL_TEXT_ENABLED", "1")
        monkeypatch.setenv("MODEL_TEXT_CAPTION_ENABLED", "1")
        monkeypatch.setenv("TEXT_PLAN_RENDERING_ENABLED", "1")
        monkeypatch.setenv("TYPOGRAPHIC_HERO_DESCRIPTOR", "1")
        composed = MagicMock(return_value=b"composed")
        monkeypatch.setattr(
            "store_listing.orchestration.image_pipeline.compose_hero_descriptor", composed
        )
        db = _mock_db_client(briefs=[self._painted_brief()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.return_value = ComfyUIResult(image_bytes=b"painted")
        comfy.remove_background.return_value = ComfyUIResult(image_bytes=b"keyed")
        s3 = MagicMock()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            hero_validator=self._text_validator(),
        )

        assert composed.call_args_list == [
            call(b"painted", "All Souls Day", transparent=False),
            call(b"keyed", "All Souls Day", transparent=True),
        ]
        bodies = [upload.kwargs["Body"] for upload in s3.put_object.call_args_list]
        assert b"composed" in bodies


class TestCandidateSelection:
    def _row(self) -> dict[str, Any]:
        return _brief(
            product_type="dtf_apparel",
            copy_mode="caption",
            layout_type="auto",
            headline_text="SPOOKY SEASON",
            scene_description="a skeleton doing yoga on a beach towel",
            style_preset="vintage_screenprint",
            recommended_materials=[{"external_id": "shirt-jet-black-m", "color": "Jet Black"}],
        )

    def test_two_candidates_upload_the_one_the_gate_chooses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        monkeypatch.setattr(
            "store_listing.orchestration.image_pipeline.choose_best",
            lambda candidates: candidates[1],
        )
        db = _mock_db_client(briefs=[self._row()])
        comfy = _comfyui_client()
        comfy.generate_qwen_image.side_effect = [
            ComfyUIResult(image_bytes=_magenta_mark("red")),
            ComfyUIResult(image_bytes=_magenta_mark("blue")),
        ]
        comfy.remove_background.side_effect = [
            ComfyUIResult(image_bytes=_real_png()),
            ComfyUIResult(image_bytes=_real_png()),
        ]
        s3 = MagicMock()

        result = generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=s3,
            text_validator=_validator(True, True),
        )

        assert result == {"status": "success", "images_generated": 1, "errors": 0}
        assert comfy.generate_qwen_image.call_count == 2
        comfy.generate_image.assert_not_called()
        db.update_brief_image_keys.assert_called_once()

        # The raw upload is the first put_object call. The second candidate was
        # blue, so the uploaded artwork must be blue, not red.
        body = s3.put_object.call_args_list[0].kwargs["Body"]
        with Image.open(BytesIO(body)) as uploaded:
            pixel = uploaded.convert("RGB").getpixel((32, 32))
        assert isinstance(pixel, tuple)
        red, green, blue = pixel
        assert blue > red
        assert blue > green

    def test_candidate_selection_is_dtf_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        row = self._row()
        row["product_type"] = "sublimation"
        db = _mock_db_client(briefs=[row])
        comfy = _comfyui_client()
        comfy.generate_image.return_value = ComfyUIResult(image_bytes=_real_png())

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
        )

        comfy.generate_image.assert_called_once()

    def test_candidate_selection_is_skipped_without_a_scene(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        row = self._row()
        row["scene_description"] = ""
        db = _mock_db_client(briefs=[row])
        comfy = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
        )

        comfy.generate_image.assert_not_called()
        db.update_brief_image_keys.assert_called_once()

    def test_candidate_selection_is_skipped_for_a_text_only_brief(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("IMAGE_CANDIDATE_COUNT", "2")
        row = self._row()
        row["layout_type"] = "text_only"
        db = _mock_db_client(briefs=[row])
        comfy = _comfyui_client()

        generate_images_for_briefs(
            db_client=db,
            comfyui_client=comfy,
            s3_client=MagicMock(),
            text_validator=_validator(True),
        )

        comfy.generate_image.assert_not_called()
        db.update_brief_image_keys.assert_called_once()

"""Tests for the artwork gate.

The text gate reads the words back out of an image. Nothing checked the
picture itself, so a brief whose scene mentioned a bag produced an image of a
bag, and that bag was uploaded as the print file (issue #195).
"""

from __future__ import annotations

import io
import logging
from unittest.mock import MagicMock

import pytest
from PIL import Image

from store_listing.orchestration.artwork_validation import (
    ARTWORK,
    HAS_TEXT,
    NO_LETTERING,
    PRODUCT,
    UNKNOWN,
    ArtworkTextValidator,
    ArtworkValidator,
    parse_text_verdict,
    parse_verdict,
)


def _image_bytes() -> bytes:
    image = Image.new("RGBA", (32, 32), (255, 0, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _client(answer: str) -> MagicMock:
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = answer
    response = MagicMock()
    response.choices = [choice]
    client.chat.completions.create.return_value = response
    return client


class TestParseVerdict:
    def test_artwork_is_recognised(self) -> None:
        assert parse_verdict("ARTWORK") == ARTWORK

    def test_product_is_recognised(self) -> None:
        assert parse_verdict("PRODUCT") == PRODUCT

    def test_the_answer_is_case_insensitive(self) -> None:
        assert parse_verdict("artwork") == ARTWORK
        assert parse_verdict("product") == PRODUCT

    def test_the_first_word_wins(self) -> None:
        assert parse_verdict("ARTWORK, not a product") == ARTWORK
        assert parse_verdict("PRODUCT, not artwork") == PRODUCT

    def test_an_answer_with_the_keyword_later_is_read(self) -> None:
        assert parse_verdict("The image is ARTWORK") == ARTWORK

    def test_an_unreadable_answer_is_unknown(self) -> None:
        assert parse_verdict("I cannot tell") == UNKNOWN

    def test_an_empty_answer_is_unknown(self) -> None:
        assert parse_verdict("") == UNKNOWN


class TestArtworkValidator:
    def test_an_artwork_image_is_accepted(self) -> None:
        validator = ArtworkValidator(client=_client("ARTWORK"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == ARTWORK
        assert result.is_product is False
        assert result.error is None

    def test_a_product_image_is_reported(self) -> None:
        validator = ArtworkValidator(client=_client("PRODUCT"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == PRODUCT
        assert result.is_product is True

    def test_an_unreadable_answer_is_unknown_and_not_a_product(self) -> None:
        validator = ArtworkValidator(client=_client("hmm"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == UNKNOWN
        assert result.is_product is False

    def test_a_client_error_is_reported_and_never_raises(self) -> None:
        client = _client("ARTWORK")
        client.chat.completions.create.side_effect = RuntimeError("vision is down")
        validator = ArtworkValidator(client=client, model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == UNKNOWN
        assert result.is_product is False
        assert result.error is not None

    def test_the_image_is_sent_to_the_vision_model(self) -> None:
        client = _client("ARTWORK")
        validator = ArtworkValidator(client=client, model="my-vl")

        validator.validate(_image_bytes())

        call_kwargs = client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "my-vl"
        content = call_kwargs["messages"][0]["content"]
        image_parts = [part for part in content if part["type"] == "image_url"]
        assert len(image_parts) == 1
        assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_the_prompt_asks_for_one_word(self) -> None:
        client = _client("ARTWORK")
        validator = ArtworkValidator(client=client, model="vl")

        validator.validate(_image_bytes())

        call_kwargs = client.chat.completions.create.call_args.kwargs
        text = call_kwargs["messages"][0]["content"][0]["text"]
        assert "ARTWORK" in text
        assert "PRODUCT" in text

    def test_the_prompt_distinguishes_a_flat_depiction_from_a_product(self) -> None:
        client = _client("ARTWORK")
        validator = ArtworkValidator(client=client, model="vl")

        validator.validate(_image_bytes())

        call_kwargs = client.chat.completions.create.call_args.kwargs
        text = call_kwargs["messages"][0]["content"][0]["text"].lower()
        assert "flat print illustration" in text
        assert "coffee cup" in text
        assert "product photo" in text
        assert "blank garment" in text
        assert "drawing of a shirt" in text


class TestParseTextVerdict:
    def test_text_is_recognised(self) -> None:
        assert parse_text_verdict("TEXT") == HAS_TEXT

    def test_no_text_is_recognised(self) -> None:
        assert parse_text_verdict("NOTEXT") == NO_LETTERING

    def test_the_answer_is_case_insensitive(self) -> None:
        assert parse_text_verdict("text") == HAS_TEXT
        assert parse_text_verdict("No Text") == NO_LETTERING

    def test_an_unreadable_answer_is_unknown(self) -> None:
        assert parse_text_verdict("I cannot tell") == UNKNOWN

    def test_an_empty_answer_is_unknown(self) -> None:
        assert parse_text_verdict("") == UNKNOWN


class TestCharacterIdentityValidator:
    def test_match_keeps_the_named_character(self) -> None:
        from store_listing.orchestration.artwork_validation import CharacterIdentityValidator

        validator = CharacterIdentityValidator(client=_client("MATCH"), model="vl")
        result = validator.validate(_image_bytes(), characters=("Judy Hopps",))
        assert result.matched is True
        assert result.verdict == "match"

    def test_mismatch_rejects_a_generic_substitute(self) -> None:
        from store_listing.orchestration.artwork_validation import CharacterIdentityValidator

        validator = CharacterIdentityValidator(client=_client("MISMATCH"), model="vl")
        result = validator.validate(_image_bytes(), characters=("Judy Hopps",))
        assert result.matched is False
        assert result.verdict == "mismatch"

    def test_unknown_keeps_the_image(self) -> None:
        from store_listing.orchestration.artwork_validation import CharacterIdentityValidator

        validator = CharacterIdentityValidator(client=_client("hmm"), model="vl")
        result = validator.validate(_image_bytes(), characters=("Judy Hopps",))
        assert result.matched is True
        assert result.verdict == "unknown"


class TestArtworkTextValidator:
    """The artwork must not carry words: the image model cannot spell.

    The bubble on the image of brief #100 read "To get to the onthe sid"
    (issue #208).
    """

    def test_artwork_without_lettering_is_accepted(self) -> None:
        validator = ArtworkTextValidator(client=_client("NOTEXT"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == NO_LETTERING
        assert result.has_text is False
        assert result.error is None

    def test_artwork_with_lettering_is_reported(self) -> None:
        validator = ArtworkTextValidator(client=_client("TEXT"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == HAS_TEXT
        assert result.has_text is True

    def test_an_unreadable_answer_never_reports_lettering(self) -> None:
        validator = ArtworkTextValidator(client=_client("hmm"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == UNKNOWN
        assert result.has_text is False

    def test_a_client_error_is_reported_and_never_raises(self) -> None:
        client = _client("NOTEXT")
        client.chat.completions.create.side_effect = RuntimeError("vision is down")
        validator = ArtworkTextValidator(client=client, model="vl")

        result = validator.validate(_image_bytes())

        assert result.verdict == UNKNOWN
        assert result.has_text is False
        assert result.error is not None

    def test_the_image_is_sent_to_the_vision_model(self) -> None:
        client = _client("NOTEXT")
        validator = ArtworkTextValidator(client=client, model="my-vl")

        validator.validate(_image_bytes())

        call_kwargs = client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "my-vl"
        content = call_kwargs["messages"][0]["content"]
        image_parts = [part for part in content if part["type"] == "image_url"]
        assert len(image_parts) == 1
        assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_the_prompt_asks_for_one_word(self) -> None:
        client = _client("NOTEXT")
        validator = ArtworkTextValidator(client=client, model="vl")

        validator.validate(_image_bytes())

        call_kwargs = client.chat.completions.create.call_args.kwargs
        text = call_kwargs["messages"][0]["content"][0]["text"]
        assert "TEXT" in text
        assert "NOTEXT" in text

    def test_readable_marks_are_lettering_on_every_scene(self) -> None:
        client = _client("NOTEXT")
        validator = ArtworkTextValidator(client=client, model="vl")

        validator.validate(
            _image_bytes(),
            scene="a 1990s flip phone tangled in a smartwatch strap",
        )

        text = client.chat.completions.create.call_args.kwargs["messages"][0]["content"][0][
            "text"
        ].lower()
        assert "digits" in text
        assert "flip phone" in text
        assert "keypad" not in text
        assert "part of the object" not in text

    def test_a_quoted_digit_is_lettering(self) -> None:
        validator = ArtworkTextValidator(client=_client("NOTEXT 5"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.has_text is True
        assert result.verdict == HAS_TEXT

    def test_a_quoted_key_label_is_lettering(self) -> None:
        validator = ArtworkTextValidator(client=_client("NOTEXT OK"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.has_text is True
        assert result.verdict == HAS_TEXT

    def test_a_misspelled_key_label_is_lettering(self) -> None:
        validator = ArtworkTextValidator(client=_client("NOTEXT 0K"), model="vl")

        result = validator.validate(_image_bytes())

        assert result.has_text is True
        assert result.verdict == HAS_TEXT


class TestNoTextGate:
    """A no-text design is only valid when the artwork carries no words.

    The normal artwork gate keeps an unreadable answer (the compositor will add
    the copy anyway). A no-text design has no compositor pass, so an unreadable
    answer is not proof that it is safe to print: the gate fails closed.
    """

    def test_a_design_without_lettering_passes(self) -> None:
        validator = ArtworkTextValidator(client=_client("NOTEXT"), model="vl")

        result = validator.validate_no_text(_image_bytes())

        assert result.matched is True
        assert result.verdict == NO_LETTERING

    def test_a_design_with_lettering_fails(self) -> None:
        validator = ArtworkTextValidator(client=_client("TEXT"), model="vl")

        result = validator.validate_no_text(_image_bytes())

        assert result.matched is False
        assert result.verdict == HAS_TEXT

    def test_an_unreadable_answer_fails_closed(self) -> None:
        validator = ArtworkTextValidator(client=_client("maybe?"), model="vl")

        result = validator.validate_no_text(_image_bytes())

        assert result.matched is False
        assert result.verdict == UNKNOWN

    def test_a_client_error_fails_closed(self) -> None:
        client = _client("NOTEXT")
        client.chat.completions.create.side_effect = RuntimeError("vision is down")
        validator = ArtworkTextValidator(client=client, model="vl")

        result = validator.validate_no_text(_image_bytes())

        assert result.matched is False
        assert result.error is not None


class TestArtworkClassificationPrompt:
    def test_flat_icon_rows_and_grids_are_classified_as_artwork(self) -> None:
        from store_listing.orchestration.artwork_validation import ARTWORK_CLASSIFICATION_PROMPT

        assert "isolated icons" in ARTWORK_CLASSIFICATION_PROMPT
        assert "physical sticker sheet" in ARTWORK_CLASSIFICATION_PROMPT

    def test_embedded_garment_in_illustration_is_classified_as_product(self) -> None:
        from store_listing.orchestration.artwork_validation import ARTWORK_CLASSIFICATION_PROMPT

        assert "in the middle of or surrounded by an illustration" in ARTWORK_CLASSIFICATION_PROMPT

    def test_shirt_shaped_wreath_is_classified_as_product(self) -> None:
        from store_listing.orchestration.artwork_validation import ARTWORK_CLASSIFICATION_PROMPT

        assert "arranged in the outline or shape of a shirt" in ARTWORK_CLASSIFICATION_PROMPT


def _answers(*answers: str) -> MagicMock:
    client = _client(answers[0])
    client.chat.completions.create.side_effect = [
        _client(answer).chat.completions.create.return_value for answer in answers
    ]
    return client


class TestSteadyVerdicts:
    def test_the_lettering_verdict_is_one_fixed_choice(self) -> None:
        client = _client("NOTEXT")

        ArtworkTextValidator(client=client, model="vl").validate(_image_bytes())

        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["temperature"] == 0
        assert kwargs["max_tokens"] <= 16
        assert set(kwargs["extra_body"]["structured_outputs"]["choice"]) == {"TEXT", "NOTEXT"}

    def test_the_artwork_verdict_is_one_fixed_choice(self) -> None:
        client = _client("ARTWORK")

        ArtworkValidator(client=client, model="vl").validate(_image_bytes())

        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["temperature"] == 0
        assert set(kwargs["extra_body"]["structured_outputs"]["choice"]) == {
            "ARTWORK",
            "PRODUCT",
        }

    def test_an_endpoint_without_fixed_choices_is_asked_plainly(self) -> None:
        client = _client("NOTEXT")
        refused = RuntimeError("unknown field structured_outputs")
        refused.status_code = 400  # type: ignore[attr-defined]
        client.chat.completions.create.side_effect = [
            refused,
            client.chat.completions.create.return_value,
        ]

        result = ArtworkTextValidator(client=client, model="vl").validate(_image_bytes())

        assert result.verdict == NO_LETTERING
        assert "extra_body" not in client.chat.completions.create.call_args.kwargs

    def test_an_unreadable_lettering_answer_is_asked_again(self) -> None:
        client = _answers("Screenshot_Slash", "NOTEXT")

        result = ArtworkTextValidator(client=client, model="vl").validate_no_text(_image_bytes())

        assert result.matched is True

    def test_an_unreadable_artwork_answer_is_asked_again(self) -> None:
        client = _answers("FLAST PRINT GRAPHIC", "PRODUCT")

        assert ArtworkValidator(client=client, model="vl").validate(_image_bytes()).is_product

    @pytest.mark.parametrize(
        "answer",
        [
            "NOTEXT. The picture does not contain any readable words or digits.",
            "No, the picture does not include text.",
            "The image does not contain any readable marks such as words or text.",
            "There are no readable marks: words, digits, labels, or text in the image.",
            "The image is an illustration with no discernible text or handwriting.",
        ],
    )
    def test_an_explained_no_is_not_lettering(self, answer: str) -> None:
        validator = ArtworkTextValidator(client=_client(answer), model="vl")

        assert validator.validate(_image_bytes()).verdict == NO_LETTERING

    @pytest.mark.parametrize("answer", ["Ntext", "a rough texture", "the context is unclear"])
    def test_text_inside_another_word_is_not_a_verdict(self, answer: str) -> None:
        assert parse_text_verdict(answer) == UNKNOWN

    def test_a_quoted_label_in_an_explanation_is_lettering(self) -> None:
        validator = ArtworkTextValidator(
            client=_client('NOTEXT. There is only a small "OPEN" on the door.'), model="vl"
        )

        assert validator.validate(_image_bytes()).has_text is True

    def test_a_lettering_verdict_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO):
            ArtworkTextValidator(client=_client("TEXT"), model="vl").validate(_image_bytes())

        assert "'TEXT'" in caplog.text

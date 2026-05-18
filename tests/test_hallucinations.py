"""Tests for the post-Whisper hallucination filter."""

from __future__ import annotations

import pytest
from chronicle_transcription.hallucinations import (
    KNOWN_HALLUCINATIONS,
    filter_hallucinations,
)


class TestPassThrough:
    def test_none_passes_through(self) -> None:
        # given / when
        result = filter_hallucinations(None)

        # then
        assert result == (None, None)

    def test_empty_string_passes_through(self) -> None:
        # given / when
        result = filter_hallucinations("")

        # then
        assert result == ("", None)

    def test_whitespace_only_passes_through(self) -> None:
        # given
        text = "   \n  "

        # when
        result = filter_hallucinations(text)

        # then
        assert result == (text, None)

    def test_clean_text_passes_through(self) -> None:
        # given
        text = "Hallo Anna, kommst du heute Abend?"

        # when
        result = filter_hallucinations(text)

        # then
        assert result == (text, None)

    def test_short_repetition_passes_through(self) -> None:
        # given — "ja, ja, ja" is a 1-gram repetition, NOT a 3-gram loop;
        # must NOT trip the detector.
        text = "Ja, ja, ja, sehr gerne!"

        # when
        result = filter_hallucinations(text)

        # then
        assert result == (text, None)


class TestBlocklist:
    @pytest.mark.parametrize("marker", KNOWN_HALLUCINATIONS)
    def test_each_known_hallucination_is_filtered(self, marker: str) -> None:
        # given / when
        clean, reason = filter_hallucinations(marker)

        # then
        assert clean is None
        assert reason == "blocklist"

    def test_case_insensitive_match(self) -> None:
        # given
        text = "UNTERTITEL VON STEPHANIE GEIGES"

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is None
        assert reason == "blocklist"

    def test_whitespace_normalised(self) -> None:
        # given
        text = "Untertitel\n\nvon  Stephanie\tGeiges"

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is None
        assert reason == "blocklist"

    def test_substring_match_filters_longer_text(self) -> None:
        # given — real-world: Whisper sometimes prefixes the artefact with a
        # tiny fragment of legit speech. Better to filter than to keep.
        text = "Hallo. Vielen Dank fürs Zuschauen und bis zum nächsten Video."

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is None
        assert reason == "blocklist"


class TestRepetitionLoop:
    def test_3gram_repeated_four_times_is_filtered(self) -> None:
        # given
        text = "das ist gut " * 5

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is None
        assert reason == "repetition"

    def test_3gram_repeated_three_times_passes(self) -> None:
        # given — threshold is 4; 3 repeats stay on the right side.
        text = "das ist gut " * 3

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is not None
        assert reason is None

    def test_non_consecutive_repetition_passes(self) -> None:
        # given — interleaved speech between repeats shouldn't trip the detector.
        text = "Das ist gut. Aber das ist auch wichtig. Das ist gut. Doch das war anders."

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is not None
        assert reason is None

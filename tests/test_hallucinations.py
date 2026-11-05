"""Tests for the post-Whisper hallucination filter."""

from __future__ import annotations

import pytest

from whisper_sidecar.hallucinations import (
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
        # given — a repeated single word is not a 3-gram loop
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
        # given — so little text next to the artefact that it is not worth keeping
        text = "Hallo. Vielen Dank fürs Zuschauen und bis zum nächsten Video."

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is None
        assert reason == "blocklist"

    def test_artefact_is_cut_out_of_a_longer_transcript(self) -> None:
        # given — a real recording with a subtitle credit hallucinated
        # over the silence at its end
        speech = (
            "Ich wollte dir nur kurz sagen, dass wir morgen um neun am Bahnhof sind "
            "und dann zusammen weiterfahren."
        )
        text = f"{speech} Untertitel der Amara.org-Community"

        # when
        clean, reason = filter_hallucinations(text)

        # then — the recording survives, the credit does not
        assert clean == speech
        assert reason is None

    def test_artefact_in_the_middle_of_a_longer_transcript_is_cut_out(self) -> None:
        # given
        before = "Wir treffen uns morgen um neun am Bahnhof und fahren dann weiter."
        after = "Sag bitte Bescheid, ob das für dich passt."

        # when
        clean, reason = filter_hallucinations(f"{before} Vielen Dank fürs Zuschauen! {after}")

        # then
        assert clean == f"{before} {after}"
        assert reason is None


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

    def test_loop_inside_a_longer_transcript_is_collapsed(self) -> None:
        # given — Whisper got stuck for a moment in an otherwise fine recording
        speech = (
            "Wir treffen uns morgen um neun am Bahnhof und fahren dann zusammen weiter nach Kiel."
        )
        text = f"{speech} {'Das ist gut. ' * 5}Bis dann."

        # when
        clean, reason = filter_hallucinations(text)

        # then — the loop shrinks to one occurrence, the rest stays
        assert clean == f"{speech} Das ist gut. Bis dann."
        assert reason is None

    def test_loop_that_makes_up_half_the_text_is_filtered(self) -> None:
        # given — 4 words of speech against 15 words of loop
        text = f"Hallo, hier ist Anna. {'das ist gut ' * 5}"

        # when
        clean, reason = filter_hallucinations(text)

        # then
        assert clean is None
        assert reason == "repetition"

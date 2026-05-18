"""Tests for per-backend bias formatting."""

from __future__ import annotations

from chronicle_pipeline.transcription.base import BiasHints
from chronicle_transcription.backends.bias import (
    format_faster_whisper_hotwords,
    format_openai_prompt,
)


class TestFormatOpenAIPrompt:
    def test_empty_bias_returns_none(self) -> None:
        # given
        bias = BiasHints()

        # when
        prompt = format_openai_prompt(bias)

        # then
        assert prompt is None

    def test_names_only_renders_names_label(self) -> None:
        # given
        bias = BiasHints(names=("Anna", "Ben"))

        # when
        prompt = format_openai_prompt(bias)

        # then
        assert prompt == "Names: Anna, Ben."

    def test_words_only_renders_words_label(self) -> None:
        # given
        bias = BiasHints(words=("Tagebuch",))

        # when
        prompt = format_openai_prompt(bias)

        # then
        assert prompt == "Words: Tagebuch."

    def test_names_and_words_are_space_joined(self) -> None:
        # given
        bias = BiasHints(names=("Anna",), words=("Tagebuch", "Kalifornien"))

        # when
        prompt = format_openai_prompt(bias)

        # then
        assert prompt == "Names: Anna. Words: Tagebuch, Kalifornien."

    def test_name_insertion_order_is_preserved(self) -> None:
        # given — the order is the caller's and must not be sorted
        bias = BiasHints(names=("Zoe", "Alice"))

        # when
        prompt = format_openai_prompt(bias)

        # then
        assert prompt == "Names: Zoe, Alice."


class TestFormatFasterWhisperHotwords:
    def test_empty_bias_returns_none(self) -> None:
        # given
        bias = BiasHints()

        # when
        hotwords = format_faster_whisper_hotwords(bias)

        # then
        assert hotwords is None

    def test_names_and_words_are_space_joined_names_first(self) -> None:
        # given
        bias = BiasHints(names=("Anna", "Ben"), words=("Tagebuch",))

        # when
        hotwords = format_faster_whisper_hotwords(bias)

        # then
        assert hotwords == "Anna Ben Tagebuch"

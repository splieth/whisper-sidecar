"""Render bias hints the way each backend takes them: faster-whisper as
``hotwords``, OpenAI and MLX as part of the prompt."""

from __future__ import annotations

from ..types import BiasHints


def format_openai_prompt(bias: BiasHints) -> str | None:
    """Build an OpenAI Whisper prompt string from bias hints, or None if empty."""
    if bias.is_empty():
        return None
    parts: list[str] = []
    if bias.names:
        parts.append("Names: " + ", ".join(bias.names) + ".")
    if bias.words:
        parts.append("Words: " + ", ".join(bias.words) + ".")
    return " ".join(parts)


def format_faster_whisper_hotwords(bias: BiasHints) -> str | None:
    """Return space-separated hotwords for faster-whisper, or None if empty."""
    if bias.is_empty():
        return None
    tokens = list(bias.names) + list(bias.words)
    return " ".join(tokens)

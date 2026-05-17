"""Per-backend bias formatting.

Each Whisper backend takes bias hints (names / domain words) via its
own API: faster-whisper has ``hotwords``, OpenAI / MLX use the model's
``prompt`` / ``initial_prompt``. These helpers render the shared
``BiasHints`` dataclass into each backend's expected string shape.

(The cache key for ``message_transcriptions`` is a hash of the same
hints — see ``chronicle_pipeline.transcription.cache``. Kept on the
pipeline side because the cache lives there.)
"""

from __future__ import annotations

from chronicle_pipeline.transcription.base import BiasHints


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

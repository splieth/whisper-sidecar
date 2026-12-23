"""Whisper backends and the function that builds the configured one."""

from __future__ import annotations

import os

from ..types import TranscriptionBackend

__all__ = ["OPENAI", "build_inner_backend", "build_openai_backend", "openai_available"]

# The backend a request can pick with ``backend=openai``, whatever the
# config names.
OPENAI = "openai"


def openai_available(config) -> bool:
    """Whether there is an API key to call OpenAI with: in the config, or
    in ``OPENAI_API_KEY``, which the OpenAI client reads by itself."""
    return bool(config.transcription.openai.api_key or os.getenv("OPENAI_API_KEY"))


def build_openai_backend(config) -> TranscriptionBackend:
    """The OpenAI backend from the ``openai`` block. It holds no model, so
    building one for a single request costs nothing."""
    from .openai_whisper import OpenAIWhisperBackend

    openai = config.transcription.openai
    backend: TranscriptionBackend = OpenAIWhisperBackend(api_key=openai.api_key, model=openai.model)
    return backend


def build_inner_backend(config) -> TranscriptionBackend | None:
    """Build the configured backend, or return ``None`` when it is ``disabled``."""
    tc = config.transcription

    if tc.backend == "disabled":
        return None

    # Annotated so mypy checks each backend against the protocol.
    backend: TranscriptionBackend
    if tc.backend == OPENAI:
        return build_openai_backend(config)
    if tc.backend == "faster-whisper":
        from .faster_whisper import FasterWhisperBackend

        backend = FasterWhisperBackend(
            model=tc.faster_whisper.model,
            device=tc.faster_whisper.device,
            compute_type=tc.faster_whisper.compute_type,
            language=tc.faster_whisper.language,
        )
        return backend
    if tc.backend == "mlx-whisper":
        from .mlx_whisper_backend import MLXWhisperBackend

        mlx_backend = MLXWhisperBackend(
            model=tc.mlx_whisper.model,
            language=tc.mlx_whisper.language,
        )
        mlx_backend.load()
        backend = mlx_backend
        return backend
    raise ValueError(f"Unknown transcription backend: {tc.backend}")

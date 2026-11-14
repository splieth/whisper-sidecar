"""Whisper backends and the function that builds the configured one."""

from __future__ import annotations

from ..types import TranscriptionBackend

__all__ = ["build_inner_backend"]


def build_inner_backend(config) -> TranscriptionBackend | None:
    """Build the configured backend, or return ``None`` when it is ``disabled``."""
    tc = config.transcription

    if tc.backend == "disabled":
        return None

    # Annotated so mypy checks each backend against the protocol.
    backend: TranscriptionBackend
    if tc.backend == "openai":
        from .openai_whisper import OpenAIWhisperBackend

        backend = OpenAIWhisperBackend(api_key=tc.openai.api_key, model=tc.openai.model)
        return backend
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

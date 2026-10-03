"""Whisper backends + dispatcher. Lives in the sidecar package because
the sidecar is the *only* place Whisper actually runs — the pipeline
talks to the sidecar over HTTP via
``chronicle_pipeline.transcription.sidecar.SidecarBackend``.

The dispatcher reads ``config.transcription.backend`` and instantiates
the corresponding backend class. The pipeline's
``config.transcription_server.url`` points at the sidecar, while
``config.transcription.backend`` (and the per-backend sub-blocks) are
sidecar-only knobs.
"""

from __future__ import annotations

from chronicle_pipeline.transcription.base import TranscriptionBackend

__all__ = ["build_inner_backend"]


def build_inner_backend(config) -> TranscriptionBackend | None:
    """Build the configured Whisper backend.

    Returns ``None`` when transcription is disabled in config. The
    returned object satisfies ``TranscriptionBackend`` (a Protocol
    defined in ``chronicle_pipeline.transcription.base``) so callers
    can treat the backends interchangeably.
    """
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

        backend = MLXWhisperBackend(
            model=tc.mlx_whisper.model,
            language=tc.mlx_whisper.language,
        )
        return backend
    raise ValueError(f"Unknown transcription backend: {tc.backend}")

"""Response models of the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness + identity probe. Cheap; does NOT load the Whisper model."""

    status: Literal["ok"] = Field(
        "ok",
        description="Always ``ok`` when the process is reachable.",
    )
    backend: str | None = Field(
        None,
        description=(
            "Identifier of the loaded Whisper backend. ``null`` until the "
            "first transcription request lazy-loads the model."
        ),
        examples=["faster-whisper"],
    )
    model: str | None = Field(
        None,
        description="Loaded model id.",
        examples=["large-v3"],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"status": "ok", "backend": "faster-whisper", "model": "large-v3"},
                {"status": "ok", "backend": None, "model": None},
            ]
        }
    }


class BiasConfig(BaseModel):
    """Bias-hint pair (proper names + domain words) for Whisper prompting."""

    names: list[str] = Field(
        default_factory=list,
        description="Proper nouns to bias the recogniser toward.",
        examples=[["Anna", "Ben"]],
    )
    words: list[str] = Field(
        default_factory=list,
        description="Domain-specific words / jargon to bias toward.",
        examples=[["Tagebuch", "Kalifornien"]],
    )


class InfoResponse(BaseModel):
    """Full sidecar identity + uptime + config snapshot."""

    backend: str | None = Field(
        None,
        description=(
            "Name of the **currently-loaded** backend. ``null`` if no "
            "transcription request has lazy-loaded the model yet."
        ),
        examples=["faster-whisper"],
    )
    configured_backend: str = Field(
        ...,
        description=(
            "Backend identifier requested by ``config.yaml`` "
            "(``faster-whisper`` / ``mlx-whisper`` / ``openai`` / ``disabled``)."
        ),
        examples=["faster-whisper"],
    )
    model: str | None = Field(
        None,
        description="Loaded model id, ``null`` when no backend is loaded.",
        examples=["large-v3"],
    )
    language: str | None = Field(
        None,
        description=("Forced language code, or ``null`` for auto-detect."),
        examples=["de"],
    )
    bias: BiasConfig
    uptime_seconds: int = Field(
        ...,
        ge=0,
        description="Process uptime since sidecar start.",
        examples=[3712],
    )
    request_count: int = Field(
        ...,
        ge=0,
        description="Cumulative successful ``/v1/transcribe`` requests served.",
        examples=[42],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "backend": "faster-whisper",
                    "configured_backend": "faster-whisper",
                    "model": "large-v3",
                    "language": "de",
                    "bias": {"names": ["Anna", "Ben"], "words": []},
                    "uptime_seconds": 3712,
                    "request_count": 42,
                }
            ]
        }
    }


class TranscribeResponse(BaseModel):
    """Whisper output for a single audio file."""

    text: str | None = Field(
        None,
        description=(
            "Recognised text, whitespace-trimmed. ``null`` when the audio "
            "produced no usable transcription (silence / unintelligible) "
            "OR when the sidecar's post-hoc filter rejected the output as "
            "a known Whisper hallucination (e.g. German YouTube-subtitle "
            "artefacts, looping phrases). Callers should treat ``null`` as "
            "\"no transcription available\" rather than as an error."
        ),
        examples=["Hallo Anna, wie geht's?"],
    )
    backend: str | None = Field(
        None,
        description="Backend that produced this transcription.",
        examples=["faster-whisper"],
    )
    model: str | None = Field(
        None,
        description="Model id that produced this transcription.",
        examples=["large-v3"],
    )
    duration_ms: int = Field(
        ...,
        ge=0,
        description=("Wall-clock inference time in milliseconds, without the upload."),
        examples=[1854],
    )
    filtered_reason: str | None = Field(
        None,
        description=(
            "When ``text`` is ``null`` because the hallucination filter "
            "rejected the output, this is the rule that fired "
            "(``blocklist`` or ``repetition``). ``null`` otherwise."
        ),
        examples=["blocklist"],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Hallo Anna, wie geht's?",
                    "backend": "faster-whisper",
                    "model": "large-v3",
                    "duration_ms": 1854,
                    "filtered_reason": None,
                },
                {
                    "text": None,
                    "backend": "mlx-whisper",
                    "model": "large-v3",
                    "duration_ms": 412,
                    "filtered_reason": "blocklist",
                },
            ]
        }
    }


class ErrorResponse(BaseModel):
    """FastAPI's error envelope, declared so errors have a shape in the OpenAPI schema."""

    detail: str = Field(
        ...,
        description="Human-readable explanation of the failure.",
        examples=["Empty upload"],
    )

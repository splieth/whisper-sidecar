"""The three HTTP endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from pathlib import Path

from chronicle_pipeline.transcription.base import BiasHints
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from . import state
from .config import load_config
from .hallucinations import filter_hallucinations
from .schemas import (
    BiasConfig,
    ErrorResponse,
    HealthResponse,
    InfoResponse,
    TranscribeResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Route-internal helpers ──────────────────────────────────────────────────


def _suffix_from_filename(name: str | None) -> str:
    if not name:
        return ".bin"
    suffix = Path(name).suffix.lower()
    return suffix or ".bin"


def _transcribe_blocking(
    backend: object,
    audio_path: Path,
    bias_override: BiasHints | None,
    initial_prompt: str | None,
) -> str | None:
    """Run the backend, with the bias from the config unless the request brought its own."""
    if bias_override is None:
        config = load_config()
        bias_override = BiasHints(
            names=tuple(config.transcription.bias.names),
            words=tuple(config.transcription.bias.words),
        )
    return backend.transcribe(  # type: ignore[attr-defined]
        audio_path, bias_override, initial_prompt=initial_prompt
    )


# ── Routes ──────────────────────────────────────────────────────────────────


@router.get(
    "/healthz",
    response_model=HealthResponse,
    summary="Liveness + identity probe",
    description=(
        "Cheap probe used by the chronicle backend's status dashboard.\n\n"
        "**Does NOT load the Whisper model.** Before the first transcription "
        "request, ``backend`` and ``model`` are ``null``; after lazy-load, "
        "they reflect the in-memory backend identity. Use this to confirm "
        "the process is reachable; use ``/v1/info`` to see full state."
    ),
    tags=["health"],
)
async def healthz() -> HealthResponse:
    return HealthResponse(
        status="ok",
        backend=state.backend_meta.name,
        model=state.backend_meta.model,
    )


@router.get(
    "/v1/info",
    response_model=InfoResponse,
    summary="Sidecar identity, configuration, and uptime metrics",
    description=(
        "Full snapshot of the sidecar's state — the loaded backend + model "
        "(or ``null`` if not warmed up), the configured-but-not-yet-loaded "
        "backend, the default bias hints from ``config.yaml``, process "
        "uptime in seconds, and a successful-request counter.\n\n"
        "The pipeline's ``SidecarBackend`` reads this to derive the "
        "transcription cache key, so changes to the loaded backend/model "
        "automatically partition the ``message_transcriptions`` cache."
    ),
    tags=["transcription"],
)
async def info() -> InfoResponse:
    config = load_config()
    bias = config.transcription.bias
    return InfoResponse(
        backend=state.backend_meta.name,
        configured_backend=config.transcription.backend,
        model=state.backend_meta.model,
        language=state.backend_meta.language,
        bias=BiasConfig(names=list(bias.names), words=list(bias.words)),
        uptime_seconds=int(time.time() - state.started_at),
        request_count=state.request_count,
    )


@router.post(
    "/v1/transcribe",
    response_model=TranscribeResponse,
    summary="Transcribe one audio file (multipart upload)",
    description=(
        "Transcribe one audio file with the configured Whisper backend.\n\n"
        "**Form fields**\n\n"
        "- ``file`` *(required)* — the audio. Any container the inner backend "
        "  accepts (``opus`` / ``m4a`` / ``wav`` / ``mp3`` / ``webm`` / …). "
        "  No hard size cap on the wire; inference time scales with audio "
        "  length.\n"
        "- ``bias`` *(optional)* — JSON string overriding the bias hints "
        "  from ``config.yaml`` for **this request only**. Shape: "
        "  ``{\"names\": [...], \"words\": [...]}``. Useful when callers "
        "  know about names that aren't in the global config (e.g. journal "
        "  entries about new people).\n"
        "- ``initial_prompt`` *(optional)* — short text snippet (≤ ~200 "
        "  chars) passed as Whisper's ``initial_prompt`` to bias the "
        "  recogniser toward its vocabulary/style. The pipeline uses this "
        "  to forward prior-message chat context per conversation, which "
        "  helps proper nouns and topical jargon get transcribed "
        "  consistently.\n\n"
        "**Hallucination filter**: after inference, the sidecar runs the "
        "output through a small filter that detects known Whisper failure "
        "modes (German YouTube-subtitle artefacts, looping phrases). When "
        "it fires, ``text`` is ``null`` and ``filtered_reason`` names the "
        "rule. Callers should treat ``null`` text as \"no transcription "
        "available\" — same shape as silent audio.\n\n"
        "**Example**\n\n"
        "```\n"
        "curl -X POST http://127.0.0.1:7702/v1/transcribe \\\n"
        "  -F file=@voicenote.opus \\\n"
        "  -F 'bias={\"names\": [\"Anna\"]}'\n"
        "```\n\n"
        "Requests are transcribed one at a time; concurrent uploads queue."
    ),
    tags=["transcription"],
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Empty upload or malformed ``bias`` JSON.",
        },
        503: {
            "model": ErrorResponse,
            "description": (
                "Backend is set to ``disabled`` in ``config.yaml`` — the "
                "sidecar is reachable but won't transcribe."
            ),
        },
    },
)
async def transcribe(
    file: UploadFile = File(
        ...,
        description=(
            "Audio file to transcribe. Container/codec must be one the "
            "configured backend accepts."
        ),
    ),
    bias: str | None = Form(
        None,
        description=(
            "Optional bias-hint override as a JSON string, e.g. "
            '``{"names": ["Anna", "Ben"], "words": []}``. When omitted, '
            "the bias from ``config.yaml`` applies."
        ),
        examples=['{"names": ["Anna", "Ben"], "words": []}'],
    ),
    initial_prompt: str | None = Form(
        None,
        description=(
            "Whisper ``initial_prompt`` — a short text snippet (≤ ~200 "
            "chars) that biases the recogniser toward its vocabulary and "
            "style. The chronicle pipeline uses this to pass the previous "
            "few messages of the same chat as context, so names that "
            "already appeared in-thread get spelled correctly without "
            "editing the global bias list."
        ),
        examples=["Hallo Anna, kommst du morgen mit nach Hamburg?"],
    ),
) -> TranscribeResponse:
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty upload")

    bias_hints: BiasHints | None = None
    if bias:
        try:
            data = json.loads(bias)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid bias JSON: {e}")
        bias_hints = BiasHints(
            names=tuple(data.get("names", []) or ()),
            words=tuple(data.get("words", []) or ()),
        )

    # Ensure backend is loaded (serialize first-load too). If the user
    # has disabled transcription in config, surface 503 — the sidecar
    # is reachable but deliberately can't serve.
    async with state.lock:
        try:
            backend = state.get_backend()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

    # Persist the upload to a tempfile because every backend takes a Path.
    suffix = _suffix_from_filename(file.filename)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)

        async with state.inference_semaphore:
            started = time.time()
            raw_text = await asyncio.to_thread(
                _transcribe_blocking,
                backend,
                tmp_path,
                bias_hints,
                initial_prompt,
            )
            duration_ms = int((time.time() - started) * 1000)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    config = load_config()
    text: str | None
    filtered_reason: str | None = None
    if config.transcription.filter_hallucinations:
        text, filtered_reason = filter_hallucinations(raw_text)
    else:
        text = raw_text

    if filtered_reason is not None:
        snippet = (raw_text or "")[:80].replace("\n", " ")
        logger.warning(
            "Filtered hallucination (reason=%s) on %s: %r",
            filtered_reason,
            file.filename or "<upload>",
            snippet,
        )

    state.request_count += 1
    return TranscribeResponse(
        text=(text.strip() if text else None) or None,
        backend=state.backend_meta.name,
        model=state.backend_meta.model,
        duration_ms=duration_ms,
        filtered_reason=filtered_reason,
    )

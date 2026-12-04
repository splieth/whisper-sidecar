"""The three HTTP endpoints."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from . import state
from .config import load_config
from .hallucinations import filter_hallucinations
from .preprocess import trim_silence
from .schemas import (
    BiasConfig,
    ErrorResponse,
    HealthResponse,
    InfoResponse,
    TranscribeResponse,
)
from .types import BiasHints, TranscriptionBackend, TranscriptionError

logger = logging.getLogger(__name__)

router = APIRouter()

# Uploads are copied to the tempfile in pieces of this size, so memory
# use does not grow with the size of the audio.
_UPLOAD_CHUNK_BYTES = 1024 * 1024


# ── Route-internal helpers ──────────────────────────────────────────────────


def _suffix_from_filename(name: str | None) -> str:
    if not name:
        return ".bin"
    suffix = Path(name).suffix.lower()
    return suffix or ".bin"


def max_upload_mb() -> int:
    """Request-body limit in MiB from the current config."""
    return load_config().transcription_server.max_upload_mb


def _transcribe_blocking(
    backend: TranscriptionBackend,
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
    return backend.transcribe(audio_path, bias_override, initial_prompt=initial_prompt)


def _shorten(message: str, limit: int = 600) -> str:
    """Cut the middle out of a long error message: the backend's name is
    at its start, the cause (after a whole ffmpeg log, say) at its end."""
    if len(message) <= limit:
        return message
    head = limit // 3
    return f"{message[:head].rstrip()} … {message[-(limit - head) :].lstrip()}"


# ── Routes ──────────────────────────────────────────────────────────────────


@router.get(
    "/healthz",
    response_model=HealthResponse,
    summary="Liveness + identity probe",
    description=(
        "Cheap probe for status dashboards and service monitors.\n\n"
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
        "Clients that cache transcriptions can key the cache on the "
        "reported backend and model, so a change of either partitions "
        "the cache automatically."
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
        "  The request body may be at most "
        "  ``transcription_server.max_upload_mb`` MiB (default 100); a "
        "  larger one is answered with ``413``. Inference time scales "
        "  with audio length.\n"
        "- ``bias`` *(optional)* — JSON string overriding the bias hints "
        "  from ``config.yaml`` for **this request only**. Shape: "
        '  ``{"names": [...], "words": [...]}``. Useful when callers '
        "  know about names that aren't in the global config (e.g. journal "
        "  entries about new people).\n"
        "- ``initial_prompt`` *(optional)* — short text snippet (≤ ~200 "
        "  chars) passed as Whisper's ``initial_prompt`` to bias the "
        "  recogniser toward its vocabulary/style. Useful for forwarding "
        "  the preceding messages of a conversation as context, which "
        "  helps proper nouns and topical jargon get transcribed "
        "  consistently.\n\n"
        "**Hallucination filter**: after inference, the sidecar runs the "
        "output through a small filter that detects known Whisper failure "
        "modes (German YouTube-subtitle artefacts, looping phrases). An "
        "artefact inside a longer transcript is cut out. When nothing "
        "worth keeping is left, ``text`` is ``null`` and "
        "``filtered_reason`` names the rule. Callers should treat "
        '``null`` text as "no transcription available" — same shape as '
        "silent audio.\n\n"
        "**Errors**: a transcription that fails is answered with ``502``, "
        "never with ``null`` text.\n\n"
        "**Example**\n\n"
        "```\n"
        "curl -X POST http://127.0.0.1:7702/v1/transcribe \\\n"
        "  -F file=@voicenote.opus \\\n"
        '  -F \'bias={"names": ["Anna"]}\'\n'
        "```\n\n"
        "Requests are transcribed one at a time; concurrent uploads queue."
    ),
    tags=["transcription"],
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Empty upload or malformed ``bias``.",
        },
        413: {
            "model": ErrorResponse,
            "description": ("Request body larger than ``transcription_server.max_upload_mb``."),
        },
        502: {
            "model": ErrorResponse,
            "description": "The backend failed to transcribe the audio.",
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
            "Audio file to transcribe. Container/codec must be one the configured backend accepts."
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
            "Short text (about 200 characters) passed to Whisper as "
            "context, for example the preceding messages of a conversation, "
            "so names that already came up are spelled the same way."
        ),
        examples=["Hallo Anna, kommst du morgen mit nach Hamburg?"],
    ),
) -> TranscribeResponse:
    first_chunk = await file.read(_UPLOAD_CHUNK_BYTES)
    if not first_chunk:
        raise HTTPException(status_code=400, detail="Empty upload")

    bias_hints: BiasHints | None = None
    if bias:
        try:
            parsed = BiasConfig.model_validate_json(bias)
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or 'bias'}: {error['msg']}"
                for error in e.errors()
            )
            raise HTTPException(status_code=400, detail=f"Invalid bias: {problems}") from e
        bias_hints = BiasHints(names=tuple(parsed.names), words=tuple(parsed.words))

    # Ensure backend is loaded (serialize first-load too). If the user
    # has disabled transcription in config, surface 503 — the sidecar
    # is reachable but deliberately can't serve.
    async with state.lock:
        try:
            backend = state.get_backend()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

    # Persist the upload to a tempfile because every backend takes a Path.
    config = load_config()
    suffix = _suffix_from_filename(file.filename)
    tmp_path: Path | None = None
    vad_path: Path | None = None
    vad_trimmed_ms: int | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            chunk = first_chunk
            while chunk:
                tmp.write(chunk)
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)

        # One request at a time from here on. The VAD pre-pass is inside
        # the semaphore as well: the Silero model keeps state between
        # calls and is shared by all requests, and each pass holds the
        # whole decoded clip in memory.
        async with state.inference_semaphore:
            # VAD pre-pass: trim silence/non-speech BEFORE Whisper.
            # All-silence short-circuits Whisper entirely. VAD failure is
            # non-fatal — fall through and transcribe the raw audio with
            # a warning.
            inference_input = tmp_path
            if config.transcription.vad.enabled:
                try:
                    vad_result = await asyncio.to_thread(
                        trim_silence, tmp_path, config.transcription.vad
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "VAD pre-pass failed on %s (%s); falling through to raw audio",
                        file.filename or "<upload>",
                        e,
                    )
                    vad_result = (tmp_path, 0)
                if vad_result is None:
                    state.request_count += 1
                    return TranscribeResponse(
                        text=None,
                        backend=state.backend_meta.name,
                        model=state.backend_meta.model,
                        duration_ms=0,
                        filtered_reason="silence",
                        vad_trimmed_ms=None,
                    )
                candidate_path, vad_trimmed_ms = vad_result
                if candidate_path is not tmp_path:
                    vad_path = candidate_path
                    inference_input = candidate_path

            started = time.time()
            try:
                raw_text = await asyncio.to_thread(
                    _transcribe_blocking,
                    backend,
                    inference_input,
                    bias_hints,
                    initial_prompt,
                )
            except TranscriptionError as e:
                logger.error("Transcription of %s failed: %s", file.filename or "<upload>", e)
                raise HTTPException(status_code=502, detail=_shorten(str(e))) from e
            duration_ms = int((time.time() - started) * 1000)
    finally:
        for path in (tmp_path, vad_path):
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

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
        vad_trimmed_ms=vad_trimmed_ms,
    )

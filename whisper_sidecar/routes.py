"""The three HTTP endpoints."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.security import HTTPBearer
from pydantic import ValidationError

from . import state
from .backends import OPENAI, build_openai_backend, openai_available
from .config import load_config
from .hallucinations import filter_hallucinations
from .preprocess import trim_silence
from .schemas import (
    BiasConfig,
    ErrorResponse,
    HealthResponse,
    InfoResponse,
    OpenAIInfo,
    TranscribeResponse,
)
from .types import BiasHints, TranscriptionBackend, TranscriptionError

logger = logging.getLogger(__name__)

router = APIRouter()

# The token is checked in ``app.AuthMiddleware``. This only puts it into
# the OpenAPI schema, so ``/docs`` offers a field for it.
_token_in_docs = Depends(
    HTTPBearer(
        auto_error=False,
        description=(
            "The shared secret from ``transcription_server.api_token``. Only "
            "checked when one is configured; without it the endpoints are open."
        ),
    )
)

# Uploads are written to the tempfile in pieces of this size.
_UPLOAD_CHUNK_BYTES = 1024 * 1024


# ── Route-internal helpers ──────────────────────────────────────────────────


def _suffix_from_filename(name: str | None) -> str:
    if not name:
        return ".bin"
    suffix = Path(name).suffix.lower()
    return suffix or ".bin"


def api_token() -> str:
    """Token the ``/v1`` endpoints require, from the current config."""
    return load_config().transcription_server.effective_api_token()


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
        "Confirms the process is reachable. ``backend`` and ``model`` name "
        "what is loaded; they are ``null`` when the backend is disabled or "
        "could not be loaded."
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
        "The loaded backend and model (``null`` if none is loaded), the "
        "backend named in the config, the default bias hints, uptime, the "
        "number of successful requests and how many are waiting. If the "
        "backend could not be loaded, ``load_error`` says why. Backend and "
        "model stay set while the model is unloaded for being idle. "
        "``openai`` says whether a request may pick OpenAI with "
        "``backend=openai`` and which model it then gets.\n\n"
        "Clients that cache transcriptions can key the cache on backend "
        "and model."
    ),
    tags=["transcription"],
    dependencies=[_token_in_docs],
    responses={401: {"model": ErrorResponse, "description": "Missing or wrong API token."}},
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
        openai=OpenAIInfo(
            available=openai_available(config), model=config.transcription.openai.model
        ),
        uptime_seconds=int(time.time() - state.started_at),
        request_count=state.request_count,
        pending_requests=state.pending_requests,
        load_error=_shorten(state.load_error) if state.load_error else None,
    )


@router.post(
    "/v1/transcribe",
    response_model=TranscribeResponse,
    summary="Transcribe one audio file (multipart upload)",
    description=(
        "Transcribe one audio file with the configured Whisper backend.\n\n"
        "**Form fields**\n\n"
        "- ``file`` *(required)* — the audio, in any format ffmpeg can "
        "  decode. The request body may be at most "
        "  ``transcription_server.max_upload_mb`` MiB (default 100).\n"
        "- ``bias`` *(optional)* — JSON string that replaces the bias hints "
        "  from the config for this request: "
        '  ``{"names": [...], "words": [...]}``.\n'
        "- ``initial_prompt`` *(optional)* — short text (about 200 "
        "  characters) passed to Whisper as context, for example the "
        "  preceding messages of a conversation.\n"
        "- ``backend`` *(optional)* — ``openai`` sends this one request to "
        "  OpenAI's API, whatever backend is configured: the local model "
        "  is not loaded and the request does not wait for local "
        "  inference. The audio leaves the machine. It needs an API key "
        "  (``/v1/info`` says whether there is one). The name of the "
        "  configured backend is accepted and changes nothing.\n\n"
        "**Result**: ``text`` is ``null`` when there is nothing usable, and "
        "``filtered_reason`` says why: the VAD found no speech, or the "
        "hallucination filter rejected the output. An artefact inside a "
        "longer transcript is only cut out. A transcription that fails is "
        "answered with ``502``, never with ``null`` text.\n\n"
        "**Example**\n\n"
        "```\n"
        "curl -X POST http://127.0.0.1:7702/v1/transcribe \\\n"
        "  -F file=@voicenote.opus \\\n"
        '  -F \'bias={"names": ["Anna"]}\'\n'
        "```\n\n"
        "Requests are transcribed one at a time; concurrent uploads queue. "
        "A request that picks OpenAI only queues for the VAD."
    ),
    tags=["transcription"],
    dependencies=[_token_in_docs],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or wrong API token."},
        400: {
            "model": ErrorResponse,
            "description": (
                "Empty upload, malformed ``bias``, or a ``backend`` the sidecar does not offer."
            ),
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
                "Backend is set to ``disabled`` in ``config.yaml`` or could "
                "not be loaded — the sidecar is reachable but won't "
                "transcribe. Or the request picked OpenAI and there is no "
                "API key."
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
    backend: str | None = Form(
        None,
        description=(
            "``openai`` transcribes this request with OpenAI's API, "
            "whatever backend is configured. When omitted, or when it names "
            "the configured backend, that one is used."
        ),
        examples=["openai"],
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

    config = load_config()
    configured = config.transcription.backend
    requested = (backend or "").strip().lower() or configured
    if requested not in (configured, OPENAI):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown backend {requested!r}: this sidecar runs {configured}, "
                f"and a request can pick {OPENAI} instead."
            ),
        )
    # A request for OpenAI on a sidecar that runs something else. It
    # leaves the local backend alone: not loaded, not kept from unloading.
    via_openai = requested == OPENAI and configured != OPENAI

    engine: TranscriptionBackend
    if via_openai:
        if not openai_available(config):
            raise HTTPException(
                status_code=503,
                detail=(
                    "OpenAI is not available on this sidecar: set "
                    "transcription.openai.api_key or OPENAI_API_KEY."
                ),
            )
        engine = build_openai_backend(config)
        used = state.BackendMeta(name=OPENAI, model=engine.model_id)
    else:
        # A disabled backend or one that cannot be loaded is a 503.
        async with state.lock:
            try:
                engine = state.get_backend()
            except state.BackendDisabledError as e:
                raise HTTPException(status_code=503, detail=str(e)) from e
            except Exception as e:
                logger.exception("Backend could not be loaded")
                raise HTTPException(
                    status_code=503, detail=f"Backend could not be loaded: {e}"
                ) from e
        used = state.backend_meta

    async def run_engine(audio: Path) -> tuple[str | None, int]:
        """The text and how long the engine took, or a 502."""
        started = time.time()
        try:
            text = await asyncio.to_thread(
                _transcribe_blocking, engine, audio, bias_hints, initial_prompt
            )
        except TranscriptionError as e:
            logger.error("Transcription of %s failed: %s", file.filename or "<upload>", e)
            raise HTTPException(status_code=502, detail=_shorten(str(e))) from e
        return text, int((time.time() - started) * 1000)

    # Persist the upload to a tempfile because every backend takes a Path.
    suffix = _suffix_from_filename(file.filename)
    tmp_path: Path | None = None
    vad_path: Path | None = None
    vad_trimmed_ms: int | None = None
    state.pending_requests += 1
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            chunk = first_chunk
            while chunk:
                tmp.write(chunk)
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)

        inference_input = tmp_path
        silent = False
        raw_text: str | None = None
        duration_ms = 0
        if via_openai and not config.transcription.vad.enabled:
            raw_text, duration_ms = await run_engine(inference_input)
        else:
            # One request at a time from here on, VAD included: the Silero
            # model is shared and keeps state between calls, and each pass
            # holds the whole decoded clip in memory.
            async with state.inference_semaphore:
                # No speech at all skips Whisper. A VAD failure is not
                # fatal: the raw audio is transcribed instead.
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
                        silent = True
                    else:
                        candidate_path, vad_trimmed_ms = vad_result
                        if candidate_path is not tmp_path:
                            vad_path = candidate_path
                            inference_input = candidate_path

                if not silent and not via_openai:
                    raw_text, duration_ms = await run_engine(inference_input)
            # The upload to OpenAI is not local inference, so it does not
            # hold up the requests that wait for the local model.
            if not silent and via_openai:
                raw_text, duration_ms = await run_engine(inference_input)
        if silent:
            state.request_count += 1
            return TranscribeResponse(
                text=None,
                backend=used.name,
                model=used.model,
                duration_ms=0,
                filtered_reason="silence",
                vad_trimmed_ms=None,
            )
    finally:
        state.pending_requests -= 1
        if not via_openai:
            state.last_used = time.monotonic()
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
        backend=used.name,
        model=used.model,
        duration_ms=duration_ms,
        filtered_reason=filtered_reason,
        vad_trimmed_ms=vad_trimmed_ms,
    )

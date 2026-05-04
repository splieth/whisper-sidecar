"""FastAPI application for the transcription sidecar.

Single endpoint: POST /v1/transcribe (multipart audio upload). Loads the
configured Whisper backend lazily on first request and reuses it across
calls. Concurrency is serialized through an ``asyncio.Semaphore(1)`` —
Whisper inference is CPU/GPU-bound and not thread-safe in some backends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from pathlib import Path

from chronicle_pipeline.transcription import build_inner_backend
from chronicle_pipeline.transcription.base import BiasHints
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .config import load_config

logger = logging.getLogger(__name__)


_started_at = time.time()
_request_count = 0
_lock = asyncio.Lock()
_inference_semaphore = asyncio.Semaphore(1)
_backend: object | None = None
_backend_meta: dict[str, str | None] = {"name": None, "model": None, "language": None}


def _get_backend() -> object:
    """Lazy-load the configured transcription backend (process singleton)."""
    global _backend
    if _backend is not None:
        return _backend

    config = load_config()
    backend = build_inner_backend(config)
    if backend is None:
        raise RuntimeError(
            "Transcription is disabled in config.yaml (transcription.backend: disabled)."
        )

    _backend = backend
    _backend_meta["name"] = getattr(backend, "name", "unknown")
    _backend_meta["model"] = getattr(backend, "model_id", None)
    _backend_meta["language"] = getattr(backend, "_language", None) or getattr(
        backend, "language", None
    )
    logger.info(
        "Loaded transcription backend: %s (model=%s, language=%s)",
        _backend_meta["name"],
        _backend_meta["model"],
        _backend_meta["language"],
    )
    return backend


def _suffix_from_filename(name: str | None) -> str:
    if not name:
        return ".bin"
    suffix = Path(name).suffix.lower()
    return suffix or ".bin"


app = FastAPI(
    title="Chronicle Transcription Server",
    description=(
        "Localhost HTTP wrapper around the chronicle_pipeline transcription "
        "factory. Used by the chronicle backend for diary voicenote uploads."
    ),
    version="0.1.0",
)


@app.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str | None]:
    # Healthz must not load the model — it's used by the backend's status probe
    # and we don't want a cold start to mark the service as healthy only after
    # the first transcription.
    return {
        "status": "ok",
        "backend": _backend_meta["name"],
        "model": _backend_meta["model"],
    }


@app.get("/v1/info")
async def info() -> dict:
    config = load_config()
    bias = config.transcription.bias
    return {
        "backend": _backend_meta["name"],
        "configured_backend": config.transcription.backend,
        "model": _backend_meta["model"],
        "language": _backend_meta["language"],
        "bias": {"names": list(bias.names), "words": list(bias.words)},
        "uptime_seconds": int(time.time() - _started_at),
        "request_count": _request_count,
    }


@app.post("/v1/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    bias: str | None = Form(None),
) -> dict:
    """Transcribe a single audio file.

    `bias` is an optional JSON-encoded form field overriding the config bias
    hints, e.g. `{"names": ["Anna"], "words": []}`. When omitted, the bias
    hints from config.yaml are used.
    """
    global _request_count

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

    # Ensure backend is loaded (serialize first-load too).
    async with _lock:
        backend = _get_backend()

    # Persist the upload to a tempfile because every backend takes a Path.
    suffix = _suffix_from_filename(file.filename)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)

        async with _inference_semaphore:
            started = time.time()
            text = await asyncio.to_thread(
                _transcribe_blocking, backend, tmp_path, bias_hints
            )
            duration_ms = int((time.time() - started) * 1000)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    _request_count += 1
    text = (text or "").strip()
    return {
        "text": text,
        "model": _backend_meta["model"],
        "backend": _backend_meta["name"],
        "duration_ms": duration_ms,
    }


def _transcribe_blocking(
    backend: object, audio_path: Path, bias_override: BiasHints | None
) -> str | None:
    """Call the inner backend's transcribe(audio_path, bias). Bias defaults
    to the global config but can be overridden per request."""
    if bias_override is None:
        config = load_config()
        bias_override = BiasHints(
            names=tuple(config.transcription.bias.names),
            words=tuple(config.transcription.bias.words),
        )
    return backend.transcribe(audio_path, bias_override)  # type: ignore[attr-defined]

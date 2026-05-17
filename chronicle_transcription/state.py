"""Singleton lifecycle state for the sidecar.

The Whisper backend is loaded **once per process** on first
transcription request and reused across calls — loading a large-v3
model takes seconds. This module holds the singletons and the
lazy-loader; routes import from here.

Module-level mutable globals are deliberate: there's one ``app`` per
process, and Whisper inference is CPU/GPU-bound enough that the
serialisation via ``inference_semaphore`` is the actual concurrency
contract — turning these into instance attributes on a class would add
indirection without adding any per-request isolation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from chronicle_pipeline.transcription.base import TranscriptionBackend

from .backends import build_inner_backend
from .config import load_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BackendMeta:
    """Identity of the loaded backend, as reported by the API."""

    name: str | None = None
    model: str | None = None
    language: str | None = None


# ── Singletons ──────────────────────────────────────────────────────────────

started_at: float = time.time()
request_count: int = 0
lock: asyncio.Lock = asyncio.Lock()
inference_semaphore: asyncio.Semaphore = asyncio.Semaphore(1)
backend: TranscriptionBackend | None = None
backend_meta: BackendMeta = BackendMeta()


# ── Lazy loader ─────────────────────────────────────────────────────────────


def get_backend() -> TranscriptionBackend:
    """Return the backend, loading it on first use.

    Raises ``RuntimeError`` when transcription is set to ``disabled`` in
    config.yaml — the route handler surfaces that as a 503.
    """
    global backend, backend_meta
    if backend is not None:
        return backend

    config = load_config()
    loaded = build_inner_backend(config)
    if loaded is None:
        raise RuntimeError(
            "Transcription is disabled in config.yaml (transcription.backend: disabled)."
        )

    backend = loaded
    backend_meta = BackendMeta(
        name=getattr(loaded, "name", "unknown"),
        model=getattr(loaded, "model_id", None),
        language=getattr(loaded, "_language", None)
        or getattr(loaded, "language", None),
    )
    logger.info(
        "Loaded transcription backend: %s (model=%s, language=%s)",
        backend_meta.name,
        backend_meta.model,
        backend_meta.language,
    )
    return backend

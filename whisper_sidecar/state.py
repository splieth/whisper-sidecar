"""The loaded backend and the locks around it, one of each per process."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from .backends import build_inner_backend
from .config import load_config
from .types import TranscriptionBackend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BackendMeta:
    """Identity of the loaded backend, as reported by the API."""

    name: str | None = None
    model: str | None = None
    language: str | None = None


class BackendDisabledError(RuntimeError):
    """``transcription.backend`` is set to ``disabled``."""


# ── Singletons ──────────────────────────────────────────────────────────────

started_at: float = time.time()
request_count: int = 0
# Requests that are being transcribed or wait for their turn.
pending_requests: int = 0
# Why the last attempt to load the backend failed; None once it is loaded.
load_error: str | None = None
lock: asyncio.Lock = asyncio.Lock()
inference_semaphore: asyncio.Semaphore = asyncio.Semaphore(1)
backend: TranscriptionBackend | None = None
backend_meta: BackendMeta = BackendMeta()


# ── Lazy loader ─────────────────────────────────────────────────────────────


def get_backend() -> TranscriptionBackend:
    """Return the backend, loading it on first use.

    Raises ``BackendDisabledError`` when the config says ``disabled``,
    and whatever the backend raises when it cannot be loaded.
    """
    global backend, backend_meta, load_error
    if backend is not None:
        return backend

    config = load_config()
    try:
        loaded = build_inner_backend(config)
    except Exception as e:
        load_error = str(e) or type(e).__name__
        raise
    load_error = None
    if loaded is None:
        raise BackendDisabledError(
            "Transcription is disabled in config.yaml (transcription.backend: disabled)."
        )

    backend = loaded
    backend_meta = BackendMeta(
        name=getattr(loaded, "name", "unknown"),
        model=getattr(loaded, "model_id", None),
        language=getattr(loaded, "_language", None) or getattr(loaded, "language", None),
    )
    logger.info(
        "Loaded transcription backend: %s (model=%s, language=%s)",
        backend_meta.name,
        backend_meta.model,
        backend_meta.language,
    )
    return backend

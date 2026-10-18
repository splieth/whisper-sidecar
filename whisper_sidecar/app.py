"""The FastAPI app: middlewares, startup and router."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import state
from .routes import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Pre-warm the transcription backend on startup so ``/v1/info``
    reports its real identity from the first request rather than after
    the first ``/v1/transcribe``.

    Without this, a client that probes ``/v1/info`` on a freshly-booted
    sidecar before any transcribe call has run sees ``backend=None``
    and ``model=None``. A client that keys a transcription cache on
    those values would then file every result under an "unknown" key
    that no later lookup matches. Moving the model load from
    request-time to startup-time also turns "first transcribe hangs for
    minutes" into "launchd takes minutes to mark the service ready",
    which is the right shape for an unattended service.
    """
    try:
        state.get_backend()
        logger.info(
            "Backend pre-warmed at startup: %s (model=%s, language=%s)",
            state.backend_meta.name,
            state.backend_meta.model,
            state.backend_meta.language,
        )
    except RuntimeError as e:
        # transcription.backend == "disabled" in config.yaml — fine to
        # skip warmup; /v1/transcribe will return 503 as today.
        logger.warning("Backend pre-warm skipped: %s", e)
    yield
    # No teardown — the backend lives until the process exits.


app = FastAPI(
    title="Whisper Sidecar",
    description=(
        "HTTP sidecar that owns all Whisper inference on a machine. "
        "Every client that needs speech-to-text calls this service, so "
        "the Whisper model is loaded exactly once per machine."
    ),
    version="0.1.0",
    openapi_tags=[
        {
            "name": "health",
            "description": ("Liveness probe. Cheap; never loads the Whisper model."),
        },
        {
            "name": "transcription",
            "description": (
                "Audio-to-text via the configured Whisper backend, plus an "
                "introspection endpoint for monitoring + cache-key derivation."
            ),
        },
    ],
    lifespan=lifespan,
)

app.include_router(router)

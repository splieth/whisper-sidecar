"""The FastAPI app: middlewares, startup and router."""

from __future__ import annotations

import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import routes, state

logger = logging.getLogger(__name__)


class AuthMiddleware:
    """Require the configured API token on the ``/v1`` endpoints.

    Clients send it as ``Authorization: Bearer <token>``. With no token
    configured, every request passes. ``/healthz`` and the API docs stay
    open either way. The check runs before the request body is read, so
    an upload without the token is refused without being received.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            await self.app(scope, receive, send)
            return

        expected = routes.api_token()
        if expected:
            scheme, _, presented = Headers(scope=scope).get("authorization", "").partition(" ")
            authorised = scheme.lower() == "bearer" and hmac.compare_digest(
                presented.strip().encode(), expected.encode()
            )
            if not authorised:
                response = JSONResponse(
                    {"detail": "Missing or wrong API token"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


class UploadLimitMiddleware:
    """Refuse request bodies above ``transcription_server.max_upload_mb``.

    The check runs before the multipart body is parsed: a request that
    announces too large a ``Content-Length`` is answered with 413 without
    reading it, and a chunked upload is cut off once it crosses the
    limit. The limit is looked up per request, like the rest of the
    config, so a change takes effect without a restart.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return

        limit_mb = routes.max_upload_mb()
        limit = limit_mb * 1024 * 1024
        detail = f"Upload exceeds the {limit_mb} MiB limit (transcription_server.max_upload_mb)"

        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            response = JSONResponse({"detail": detail}, status_code=413)
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Raised into FastAPI's body parsing, which passes
                    # HTTPExceptions through to the regular error handler.
                    raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited_receive, send)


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
        "the Whisper model is loaded exactly once per machine.\n\n"
        "If ``transcription_server.api_token`` is set, the ``/v1`` endpoints "
        "require it as ``Authorization: Bearer <token>``. ``/healthz`` is "
        "always open."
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

app.add_middleware(UploadLimitMiddleware)
# Added last, so it runs first: no token, no look at the upload.
app.add_middleware(AuthMiddleware)
app.include_router(routes.router)

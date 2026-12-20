"""The FastAPI app: middlewares, startup and router."""

from __future__ import annotations

import asyncio
import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import routes, state

logger = logging.getLogger(__name__)

# Seconds between two checks for an idle model.
IDLE_CHECK_SECONDS = 30.0


class AuthMiddleware:
    """Require the API token on the ``/v1`` endpoints, if one is configured.

    Runs before the request body is read, so an upload without the
    token is refused without being received.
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

    A too large ``Content-Length`` is refused without reading the body;
    a chunked upload is cut off once it crosses the limit.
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


async def _unload_when_idle() -> None:
    while True:
        await asyncio.sleep(IDLE_CHECK_SECONDS)
        try:
            state.unload_if_idle()
        except Exception:
            logger.exception("Idle model could not be unloaded")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load the backend at startup, so the first request finds it ready
    and ``/v1/info`` reports it from the start. While the app runs, a
    task unloads the model when it has been idle for too long."""
    try:
        state.get_backend()
        logger.info(
            "Backend pre-warmed at startup: %s (model=%s, language=%s)",
            state.backend_meta.name,
            state.backend_meta.model,
            state.backend_meta.language,
        )
    except state.BackendDisabledError as e:
        logger.warning("Backend pre-warm skipped: %s", e)
    except Exception:
        # Stay up: dying here is a restart loop under launchd. Every
        # /v1/transcribe retries the load and answers 503 until it works.
        logger.exception("Backend could not be loaded at startup")

    idle_watch = asyncio.create_task(_unload_when_idle())
    try:
        yield
    finally:
        idle_watch.cancel()
        with suppress(asyncio.CancelledError):
            await idle_watch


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

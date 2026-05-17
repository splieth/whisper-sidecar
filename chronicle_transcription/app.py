"""The FastAPI app: middlewares, startup and router."""

from __future__ import annotations

from fastapi import FastAPI

from .routes import router

app = FastAPI(
    title="Chronicle Transcription Server",
    description=(
        "HTTP sidecar that owns all Whisper inference for the Chronicle "
        "workspace. Both the chat-archive pipeline (`chronicle_pipeline`) "
        "and the journal-voicenote flow in the chronicle backend call this "
        "service so the Whisper model is loaded exactly once per machine."
    ),
    version="0.1.0",
    openapi_tags=[
        {
            "name": "health",
            "description": (
                "Liveness probe. Cheap; never loads the Whisper model."
            ),
        },
        {
            "name": "transcription",
            "description": (
                "Audio-to-text via the configured Whisper backend, plus an "
                "introspection endpoint for monitoring + cache-key derivation."
            ),
        },
    ],
)

app.include_router(router)

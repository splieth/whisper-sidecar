"""Shared fixtures for the sidecar test suite.

Note: we deliberately do NOT add an ``__init__.py`` next to this file —
pipeline/tests/ already has one, and adding a second would collide on the
``tests`` package name during pytest collection. As a consequence, tests
cannot ``from tests.conftest import …``; instead, helpers are exposed as
fixtures (factory callables) and tests inject them via parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from chronicle_pipeline.config import (
    BiasConfig,
    Config,
    ContextPromptConfig,
    TranscriptionConfig,
    VadConfig,
)
from chronicle_pipeline.transcription.base import BiasHints
from chronicle_transcription import state
from chronicle_transcription.state import BackendMeta


@dataclass
class FakeBackend:
    """In-memory backend that records its calls."""

    name: str = "fake-backend"
    model_id: str = "fake-v1"
    language: str | None = None
    result: str | None = "transcribed text"
    calls: list[tuple[Path, BiasHints, str | None]] = field(default_factory=list)

    def transcribe(
        self,
        audio_path: Path,
        bias: BiasHints,
        initial_prompt: str | None = None,
    ) -> str | None:
        self.calls.append((audio_path, bias, initial_prompt))
        return self.result


@pytest.fixture
def make_config():
    """Factory for a test ``Config``."""

    def _factory(
        *,
        backend: str = "mlx-whisper",
        bias_names: tuple[str, ...] = (),
        bias_words: tuple[str, ...] = (),
        filter_hallucinations: bool = True,
        context_prompt_enabled: bool = True,
        # Default-OFF for tests so existing route tests don't need VAD mocks;
        # the VAD-specific tests opt in explicitly via wire_backend(..., vad_enabled=True).
        vad_enabled: bool = False,
    ) -> Config:
        return Config(
            transcription=TranscriptionConfig(
                backend=backend,
                bias=BiasConfig(names=list(bias_names), words=list(bias_words)),
                filter_hallucinations=filter_hallucinations,
                context_prompt=ContextPromptConfig(enabled=context_prompt_enabled),
                vad=VadConfig(enabled=vad_enabled),
            ),
        )

    return _factory


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def make_fake_backend():

    def _factory(
        *,
        name: str = "fake-backend",
        model_id: str = "fake-v1",
        language: str | None = None,
        result: str | None = "transcribed text",
    ) -> FakeBackend:
        return FakeBackend(name=name, model_id=model_id, language=language, result=result)

    return _factory


@pytest.fixture(autouse=True)
def reset_state() -> None:
    """The sidecar uses module-level singletons for the backend, its meta,
    and the request counter. Without this autouse reset, tests would leak
    state into one another in collection order."""
    state.backend = None
    state.backend_meta = BackendMeta()
    state.request_count = 0


@pytest.fixture
def temp_audio(tmp_path: Path):
    """Factory: writes a tiny payload to a tempfile and returns its path."""

    def _make(name: str = "audio.opus", payload: bytes = b"\x00\x01\x02") -> Path:
        p = tmp_path / name
        p.write_bytes(payload)
        return p

    return _make

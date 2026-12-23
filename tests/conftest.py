"""Shared fixtures. The tests are plain modules, so helpers come as fixtures."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from whisper_sidecar import config as config_module
from whisper_sidecar import state
from whisper_sidecar.config import (
    BiasConfig,
    Config,
    OpenAIConfig,
    ServerConfig,
    TranscriptionConfig,
    VadConfig,
)
from whisper_sidecar.state import BackendMeta
from whisper_sidecar.types import BiasHints


def _mlx_unavailable(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("mlx-whisper is not available on this platform")


# mlx-whisper only exists for Apple Silicon. Its tests fake
# ``mlx_whisper.transcribe`` anyway, so a stub module is enough elsewhere.
try:
    import mlx_whisper  # noqa: F401
except Exception:  # noqa: BLE001 — ImportError, or a missing native library
    _stub = types.ModuleType("mlx_whisper")
    _stub.transcribe = _mlx_unavailable  # type: ignore[attr-defined]
    sys.modules["mlx_whisper"] = _stub


@dataclass
class FakeBackend:
    """In-memory backend that records its calls."""

    name: str = "fake-backend"
    model_id: str = "fake-v1"
    language: str | None = None
    result: str | None = "transcribed text"
    calls: list[tuple[Path, BiasHints, str | None]] = field(default_factory=list)
    unloaded: bool = False

    def unload(self) -> None:
        self.unloaded = True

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
        # Off by default, so route tests need no VAD mocks.
        vad_enabled: bool = False,
        max_upload_mb: int = 100,
        api_token: str = "",
        idle_unload_minutes: float = 0,
        openai_api_key: str = "",
        openai_model: str = "whisper-1",
    ) -> Config:
        return Config(
            transcription=TranscriptionConfig(
                backend=backend,
                bias=BiasConfig(names=list(bias_names), words=list(bias_words)),
                openai=OpenAIConfig(api_key=openai_api_key, model=openai_model),
                filter_hallucinations=filter_hallucinations,
                vad=VadConfig(enabled=vad_enabled),
            ),
            transcription_server=ServerConfig(
                max_upload_mb=max_upload_mb,
                api_token=api_token,
                idle_unload_minutes=idle_unload_minutes,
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
def reset_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the module-level state the sidecar and its config loader keep."""
    state.backend = None
    state.backend_meta = BackendMeta()
    state.request_count = 0
    state.pending_requests = 0
    state.load_error = None
    config_module._cached = None
    config_module._cached_version = None
    config_module._logged_failure = None
    # A token in the developer's shell must not lock the tests out, and a
    # key there must not make OpenAI look available.
    monkeypatch.delenv(config_module.TOKEN_ENV_VAR, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def temp_audio(tmp_path: Path):
    """Factory: writes a tiny payload to a tempfile and returns its path."""

    def _make(name: str = "audio.opus", payload: bytes = b"\x00\x01\x02") -> Path:
        p = tmp_path / name
        p.write_bytes(payload)
        return p

    return _make

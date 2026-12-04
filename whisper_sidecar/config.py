"""Configuration models and the config.yaml locator.

Only the ``transcription:`` and ``transcription_server:`` blocks are
read. Every other key is ignored, so the file can be shared with the
application the sidecar serves.

- ``transcription:`` — which Whisper backend to run and how (model,
  bias hints, VAD pre-pass, hallucination filter).
- ``transcription_server:`` — the address to bind to.

Every other key is ignored. That is deliberate: the file may be shared
with an application that keeps its own settings next to these blocks
(the sidecar started life inside such an application), so one
config.yaml can stay the single source of truth for both.

Path resolution honours ``WHISPER_SIDECAR_CONFIG`` (env), then walks up
from the current working directory looking for a ``config.yaml`` so the
sidecar can be launched from anywhere inside a checkout.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

CONFIG_ENV_VAR = "WHISPER_SIDECAR_CONFIG"
TOKEN_ENV_VAR = "WHISPER_SIDECAR_TOKEN"


class BiasConfig(BaseModel):
    names: list[str] = Field(default_factory=list)
    words: list[str] = Field(default_factory=list)


class OpenAIConfig(BaseModel):
    api_key: str = Field(default="")
    model: str = Field(default="whisper-1")


class FasterWhisperConfig(BaseModel):
    model: str = Field(default="base")
    device: str = Field(default="auto")
    compute_type: str = Field(default="auto")
    language: str | None = Field(default=None)


class MLXWhisperConfig(BaseModel):
    model: str = Field(default="large-v3-turbo")
    language: str | None = Field(default=None)


class VadConfig(BaseModel):
    """Silero VAD pre-pass. Defaults are Silero's recommended values."""

    enabled: bool = Field(default=True)
    threshold: float = Field(default=0.5)
    min_speech_ms: int = Field(default=250)
    min_silence_ms: int = Field(default=500)
    speech_pad_ms: int = Field(default=30)


class TranscriptionConfig(BaseModel):
    # Clients may keep their own settings in the same block.
    model_config = ConfigDict(extra="ignore")

    backend: str = Field(
        default="faster-whisper",
    )  # openai | faster-whisper | mlx-whisper | disabled
    bias: BiasConfig = Field(default_factory=BiasConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    faster_whisper: FasterWhisperConfig = Field(default_factory=FasterWhisperConfig)
    mlx_whisper: MLXWhisperConfig = Field(default_factory=MLXWhisperConfig)
    filter_hallucinations: bool = Field(default=True)
    vad: VadConfig = Field(default_factory=VadConfig)


class ServerConfig(BaseModel):
    # ``url`` and ``request_timeout`` in this block belong to clients.
    model_config = ConfigDict(extra="ignore")

    bind_host: str = Field(default="127.0.0.1")
    bind_port: int = Field(default=7702)
    # In MiB, counted over the whole multipart body.
    max_upload_mb: int = Field(default=100, gt=0)
    # Sent by clients as ``Authorization: Bearer <token>``. Empty: taken
    # from WHISPER_SIDECAR_TOKEN; if that is empty too, no token is required.
    api_token: str = Field(default="")

    def effective_api_token(self) -> str:
        """The token requests must carry, or ``""`` when none is required."""
        return self.api_token or os.getenv(TOKEN_ENV_VAR, "")


class Config(BaseModel):
    """The slice of config.yaml the sidecar reads."""

    model_config = ConfigDict(extra="ignore")

    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    transcription_server: ServerConfig = Field(default_factory=ServerConfig)

    @classmethod
    def load(cls, config_path: Path) -> Config:
        with open(config_path, encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}
        return cls(**data)


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    env = os.getenv(CONFIG_ENV_VAR)
    if env:
        paths.append(Path(env))
    cwd = Path.cwd()
    paths.append(cwd / "config.yaml")
    for parent in cwd.parents:
        paths.append(parent / "config.yaml")
        if (parent / ".git").is_dir():
            break
    return paths


def load_config() -> Config:
    for path in _candidate_paths():
        if path.is_file():
            logger.info("Loaded config from %s", path)
            return Config.load(path)
    raise FileNotFoundError(
        f"config.yaml not found. Set {CONFIG_ENV_VAR} or run from a "
        "directory containing config.yaml (see config.example.yaml)."
    )

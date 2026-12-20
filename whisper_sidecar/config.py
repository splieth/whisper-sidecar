"""Configuration models and the config.yaml locator.

Only the ``transcription:`` and ``transcription_server:`` blocks are
read. Every other key is ignored, so the file can be shared with the
application the sidecar serves.

``load_config()`` runs on every request. The parsed file is cached until
it changes, and when it cannot be read mid-edit the last good config
stays in use.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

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

    backend: Literal["openai", "faster-whisper", "mlx-whisper", "disabled"] = Field(
        default="faster-whisper",
    )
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
    # Minutes without a request before the model is unloaded. 0: never.
    idle_unload_minutes: float = Field(default=0, ge=0)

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
            data: Any = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{config_path} must hold a mapping at the top level")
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


# What load_config() last parsed, the file version it came from, and the
# last reload failure that was logged (so each one is logged once).
_cached: Config | None = None
_cached_version: tuple[Path, int, int] | None = None
_logged_failure: str | None = None


def _read_config() -> Config:
    """Parse the config file, or return the cached result if it is unchanged."""
    global _cached, _cached_version, _logged_failure
    for path in _candidate_paths():
        if path.is_file():
            stat = path.stat()
            version = (path, stat.st_mtime_ns, stat.st_size)
            if _cached is None or version != _cached_version:
                _cached = Config.load(path)
                _cached_version = version
                _logged_failure = None
                logger.info("Loaded config from %s", path)
            return _cached
    raise FileNotFoundError(
        f"config.yaml not found. Set {CONFIG_ENV_VAR} or run from a "
        "directory containing config.yaml (see config.example.yaml)."
    )


def load_config() -> Config:
    """Return the current config.

    Raises when there is no usable config file and none was loaded
    before. After that, failures are logged and the last good config is
    returned.
    """
    global _logged_failure
    try:
        return _read_config()
    except (OSError, ValueError, yaml.YAMLError) as e:
        if _cached is None:
            raise
        if str(e) != _logged_failure:
            _logged_failure = str(e)
            logger.warning("Config could not be reloaded, keeping the last good one: %s", e)
        return _cached

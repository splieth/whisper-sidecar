"""Locate and load the project-level config.yaml.

The same file the pipeline uses; we just import its loader. Path resolution
honours ``CHRONICLE_CONFIG_PATH`` (env), then walks up from the current
working directory looking for a ``config.yaml`` so the sidecar can be
launched from anywhere (foreground from the repo root, or by launchd from
``$HOME``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from chronicle_pipeline.config import Config

logger = logging.getLogger(__name__)


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    env = os.getenv("CHRONICLE_CONFIG_PATH")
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
        "config.yaml not found. Set CHRONICLE_CONFIG_PATH or run from a "
        "directory containing config.yaml."
    )

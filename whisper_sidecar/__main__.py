"""Entry point: ``python -m whisper_sidecar``."""

from __future__ import annotations

import logging
import os
import stat
import sys
from typing import TextIO

import uvicorn
import yaml

from .config import load_config

# launchd appends to its log files forever and never rotates them.
MAX_LOG_BYTES = 10 * 1024 * 1024


def _empty_oversized_log(stream: TextIO) -> None:
    """Empty the log file behind ``stream`` once it is past ``MAX_LOG_BYTES``."""
    try:
        fd = stream.fileno()
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode) and info.st_size > MAX_LOG_BYTES:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
    except OSError, ValueError:
        pass


def main() -> None:
    _empty_oversized_log(sys.stdout)
    _empty_oversized_log(sys.stderr)
    logging.basicConfig(
        level=os.getenv("WHISPER_SIDECAR_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        config = load_config()
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
    except (ValueError, yaml.YAMLError) as e:
        print(f"Invalid config: {e}", file=sys.stderr)
        sys.exit(2)

    server = config.transcription_server
    uvicorn.run(
        "whisper_sidecar.app:app",
        host=server.bind_host,
        port=server.bind_port,
        log_level=os.getenv("WHISPER_SIDECAR_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()

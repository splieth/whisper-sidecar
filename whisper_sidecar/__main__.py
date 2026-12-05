"""Entry point: ``python -m whisper_sidecar``."""

from __future__ import annotations

import logging
import os
import sys

import uvicorn
import yaml

from .config import load_config


def main() -> None:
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

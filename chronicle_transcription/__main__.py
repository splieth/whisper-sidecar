"""Entry point: ``python -m chronicle_transcription``.

Reads bind host/port from config.yaml's `transcription_server:` block.
Defaults to 127.0.0.1:7702 if absent.
"""

from __future__ import annotations

import logging
import os
import sys

import uvicorn

from .config import load_config


def main() -> None:
    logging.basicConfig(
        level=os.getenv("CHRONICLE_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        config = load_config()
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)

    server = config.transcription_server
    uvicorn.run(
        "chronicle_transcription.app:app",
        host=server.bind_host,
        port=server.bind_port,
        log_level=os.getenv("CHRONICLE_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()

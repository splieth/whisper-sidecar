"""Transcription backend protocol and shared types."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class BiasHints:
    """Hints for improving transcription accuracy (names, domain words)."""

    names: tuple[str, ...] = ()
    words: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not self.names and not self.words


class TranscriptionBackend(Protocol):
    """Protocol that every transcription backend must satisfy."""

    # Properties, so a backend may implement them as plain attributes or
    # as read-only properties; mypy rejects the latter otherwise.
    @property
    def name(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    def transcribe(
        self,
        audio_path: Path,
        bias: BiasHints,
        initial_prompt: str | None = None,
    ) -> str | None: ...

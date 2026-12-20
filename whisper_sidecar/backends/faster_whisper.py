"""Faster-whisper local transcription backend."""

import logging
from pathlib import Path

from faster_whisper import WhisperModel

from ..types import BiasHints, TranscriptionError
from .bias import format_faster_whisper_hotwords

logger = logging.getLogger(__name__)


class FasterWhisperBackend:
    name = "faster-whisper"

    def __init__(
        self,
        model: str = "base",
        device: str = "auto",
        compute_type: str = "auto",
        language: str | None = None,
    ) -> None:
        self._model_name = model
        self.language = language
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    @property
    def model_id(self) -> str:
        return self._model_name

    def unload(self) -> None:
        """Free the model weights."""
        self.model.model.unload_model()

    def transcribe(
        self,
        audio_path: Path,
        bias: BiasHints,
        initial_prompt: str | None = None,
    ) -> str | None:
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        try:
            hotwords = format_faster_whisper_hotwords(bias)
            kwargs: dict = {}
            if hotwords:
                kwargs["hotwords"] = hotwords
            # Bias goes into ``hotwords``, per-request context into ``initial_prompt``.
            if initial_prompt:
                kwargs["initial_prompt"] = initial_prompt
            if self.language:
                kwargs["language"] = self.language

            segments, _info = self.model.transcribe(str(audio_path), **kwargs)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return text or None
        except Exception as e:
            raise TranscriptionError(f"faster-whisper failed: {e}") from e

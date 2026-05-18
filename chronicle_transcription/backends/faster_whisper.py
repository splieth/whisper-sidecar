"""Faster-whisper local transcription backend."""

import logging
from pathlib import Path

from chronicle_pipeline.transcription.base import BiasHints
from faster_whisper import WhisperModel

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

    def transcribe(
        self,
        audio_path: Path,
        bias: BiasHints,
        initial_prompt: str | None = None,
    ) -> str | None:
        if not audio_path.exists():
            logger.warning(f"Audio file not found for transcription: {audio_path}")
            return None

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
            logger.error(f"faster-whisper transcription failed for {audio_path.name}: {e}")
            return None

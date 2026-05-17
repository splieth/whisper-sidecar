"""MLX-Whisper transcription backend — Apple Silicon native inference via MLX."""

import logging
from pathlib import Path

import mlx_whisper
from chronicle_pipeline.transcription.base import BiasHints

from .bias import format_openai_prompt

logger = logging.getLogger(__name__)

# MLX-community model repos on Hugging Face
_MODEL_MAP = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class MLXWhisperBackend:
    name = "mlx-whisper"

    def __init__(
        self,
        model: str = "large-v3-turbo",
        language: str | None = None,
    ) -> None:
        # Resolve model shorthand to HF repo, or use as-is if it looks like a repo path
        self.model_id = model
        self._repo = _MODEL_MAP.get(model, model)
        self._language = language
        logger.info(f"MLX-Whisper backend: model={self._repo}, language={self._language or 'auto'}")

    def transcribe(self, audio_path: Path, bias: BiasHints) -> str | None:
        if not audio_path.exists():
            logger.warning(f"Audio file not found: {audio_path}")
            return None

        kwargs: dict = {
            "path_or_hf_repo": self._repo,
        }

        if self._language:
            kwargs["language"] = self._language

        # MLX-Whisper uses initial_prompt for biasing (same mechanism as OpenAI API)
        prompt = format_openai_prompt(bias)
        if prompt:
            kwargs["initial_prompt"] = prompt

        try:
            result = mlx_whisper.transcribe(str(audio_path), **kwargs)
            text = result.get("text", "").strip()
            return text or None
        except Exception as e:
            logger.error(f"MLX-Whisper transcription failed for {audio_path.name}: {e}")
            return None

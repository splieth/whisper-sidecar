"""MLX-Whisper transcription backend — Apple Silicon native inference via MLX."""

import gc
import logging
from pathlib import Path

import mlx_whisper
import numpy as np

from ..types import BiasHints, TranscriptionError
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

    def load(self) -> None:
        """Load the model now. mlx-whisper only loads it when it first
        transcribes, so transcribe one second of silence."""
        kwargs: dict = {"path_or_hf_repo": self._repo}
        if self._language:
            kwargs["language"] = self._language
        mlx_whisper.transcribe(np.zeros(16_000, dtype=np.float32), **kwargs)

    def unload(self) -> None:
        """Free the model. mlx-whisper caches it in ``ModelHolder``, and
        MLX keeps the freed buffers until its own cache is cleared."""
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        ModelHolder.model = None
        ModelHolder.model_path = None
        gc.collect()
        mx.clear_cache()

    def transcribe(
        self,
        audio_path: Path,
        bias: BiasHints,
        initial_prompt: str | None = None,
    ) -> str | None:
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        kwargs: dict = {
            "path_or_hf_repo": self._repo,
        }

        if self._language:
            kwargs["language"] = self._language

        # The bias prompt goes first, so the per-request context sits
        # closer to the audio.
        bias_prompt = format_openai_prompt(bias)
        prompt = "\n\n".join(p for p in (bias_prompt, initial_prompt) if p)
        if prompt:
            kwargs["initial_prompt"] = prompt

        try:
            result = mlx_whisper.transcribe(str(audio_path), **kwargs)
            text = result.get("text", "").strip()
            return text or None
        except Exception as e:
            raise TranscriptionError(f"mlx-whisper failed: {e}") from e

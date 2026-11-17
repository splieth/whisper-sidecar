"""OpenAI Whisper transcription backend."""

import logging
from pathlib import Path

from ..types import BiasHints, TranscriptionError
from .bias import format_openai_prompt
from .ffmpeg import to_wav

logger = logging.getLogger(__name__)


class OpenAIWhisperBackend:
    name = "openai"

    def __init__(self, api_key: str = "", model: str = "whisper-1") -> None:
        self._api_key = api_key
        self.model = model

    @property
    def model_id(self) -> str:
        return self.model

    def transcribe(
        self,
        audio_path: Path,
        bias: BiasHints,
        initial_prompt: str | None = None,
    ) -> str | None:
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        wav_path = to_wav(audio_path)
        upload_path = wav_path if wav_path else audio_path
        fallback_name = audio_path.with_suffix(".ogg").name

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self._api_key or None)
            bias_prompt = format_openai_prompt(bias)
            # The API has one ``prompt`` field for both.
            prompt = "\n\n".join(p for p in (bias_prompt, initial_prompt) if p)

            with open(upload_path, "rb") as f:
                kwargs: dict = {"model": self.model, "file": f}
                if not wav_path:
                    kwargs["file"] = (fallback_name, f, "audio/ogg")
                if prompt:
                    kwargs["prompt"] = prompt
                result = client.audio.transcriptions.create(**kwargs)

            text = result.text.strip()
            return text or None
        except Exception as e:
            raise TranscriptionError(f"OpenAI transcription failed: {e}") from e
        finally:
            if wav_path:
                wav_path.unlink(missing_ok=True)

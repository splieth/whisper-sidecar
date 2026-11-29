"""OpenAI Whisper transcription backend."""

import logging
from pathlib import Path

from ..types import BiasHints, TranscriptionError
from .bias import format_openai_prompt
from .ffmpeg import to_ogg_opus, to_wav

logger = logging.getLogger(__name__)

# The API refuses request bodies above 25 MiB. Leave room for the
# multipart framing and the prompt.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024 - 64 * 1024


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

        converted: list[Path] = []
        try:
            # WAV is the format the API handles most reliably, but at
            # 16 kHz mono it reaches the size limit after about 13
            # minutes. Longer audio goes up as Opus instead.
            wav_path = to_wav(audio_path)
            if wav_path:
                converted.append(wav_path)
            upload_path = wav_path or audio_path
            if upload_path.stat().st_size > MAX_UPLOAD_BYTES:
                ogg_path = to_ogg_opus(audio_path)
                if ogg_path:
                    converted.append(ogg_path)
                    upload_path = ogg_path
            if upload_path.stat().st_size > MAX_UPLOAD_BYTES:
                raise TranscriptionError(
                    "Audio is too large for the OpenAI API (25 MB per request), "
                    "even compressed. Split it or use a local backend."
                )

            from openai import OpenAI

            client = OpenAI(api_key=self._api_key or None)
            bias_prompt = format_openai_prompt(bias)
            # The API has one ``prompt`` field for both.
            prompt = "\n\n".join(p for p in (bias_prompt, initial_prompt) if p)

            with open(upload_path, "rb") as f:
                kwargs: dict = {"model": self.model, "file": f}
                if upload_path is audio_path:
                    # Unconverted upload: the API picks the decoder by
                    # file name, and voice notes are Opus in Ogg whatever
                    # their extension says.
                    kwargs["file"] = (audio_path.with_suffix(".ogg").name, f, "audio/ogg")
                if prompt:
                    kwargs["prompt"] = prompt
                result = client.audio.transcriptions.create(**kwargs)

            text = result.text.strip()
            return text or None
        except TranscriptionError:
            raise
        except Exception as e:
            raise TranscriptionError(f"OpenAI transcription failed: {e}") from e
        finally:
            for path in converted:
                path.unlink(missing_ok=True)

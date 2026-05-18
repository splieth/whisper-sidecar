"""Silero VAD pre-pass: cut silence out of the audio before Whisper sees it.

Trims silence and non-speech segments from the uploaded audio BEFORE the
configured Whisper backend ever sees it. Two payoffs:

- Less inference time on long clips with pre/post silence.
- Far fewer silence-induced German Whisper hallucinations
  (``"Vielen Dank fürs Zuschauen"``, ``"Untertitel von …"``); the
  existing blocklist filter becomes a second line of defence rather
  than the only one.

Mirrors ``backend/chronicle_api/services/vad.py``: ffmpeg-decodes to
16 kHz mono float32 PCM, runs Silero, and concatenates the speech
segments back into a tiny WAV tempfile via Python's stdlib ``wave``
(no second ffmpeg invocation).
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
from chronicle_pipeline.config import VadConfig

logger = logging.getLogger(__name__)

# Silero VAD expects 16 kHz mono.
SAMPLE_RATE = 16_000

_model_lock = threading.Lock()
_model: object | None = None


def _get_model():
    """Lazy-load the Silero VAD model once per process. Thread-safe."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from silero_vad import load_silero_vad

                logger.info("Loading Silero VAD model...")
                _model = load_silero_vad()
                logger.info("Silero VAD model ready")
    return _model


def _decode_to_pcm(audio_path: Path) -> np.ndarray:
    """Decode arbitrary audio to a float32 mono PCM array at 16 kHz."""
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg binary not found on PATH. The sidecar host must have ffmpeg installed."
        ) from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
        raise RuntimeError(f"ffmpeg failed to decode {audio_path}: {stderr}") from exc

    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    if pcm.size == 0:
        raise RuntimeError(f"ffmpeg produced 0 samples for {audio_path}")
    return pcm


def _write_wav(samples: np.ndarray, out_path: Path) -> None:
    """Write float32 PCM samples as a 16-bit mono WAV."""
    int16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())


def trim_silence(audio_path: Path, vad_config: VadConfig) -> tuple[Path, int] | None:
    """Return ``(trimmed_wav_path, trimmed_ms)``, or ``None`` if there is no speech.

    The WAV is a new tempfile the caller has to delete. Raises
    ``RuntimeError`` when ffmpeg or Silero fails.
    """
    from silero_vad import get_speech_timestamps

    pcm = _decode_to_pcm(audio_path)
    model = _get_model()

    # `pcm` is a view over the immutable subprocess buffer; .copy() avoids
    # silero's "non-writable storage" torch warning.
    segments = get_speech_timestamps(
        pcm.copy(),
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=vad_config.threshold,
        min_speech_duration_ms=vad_config.min_speech_ms,
        min_silence_duration_ms=vad_config.min_silence_ms,
        speech_pad_ms=vad_config.speech_pad_ms,
    )

    if not segments:
        logger.info(
            "VAD: %s — no speech detected (duration=%.1fs)",
            audio_path.name,
            pcm.size / SAMPLE_RATE,
        )
        return None

    speech = np.concatenate([pcm[seg["start"] : seg["end"]] for seg in segments])
    trimmed_ms = max(0, (pcm.size - speech.size) * 1000 // SAMPLE_RATE)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    _write_wav(speech, tmp_path)

    logger.info(
        "VAD: %s duration=%.1fs segments=%d trimmed_ms=%d",
        audio_path.name,
        pcm.size / SAMPLE_RATE,
        len(segments),
        trimmed_ms,
    )
    return tmp_path, int(trimmed_ms)

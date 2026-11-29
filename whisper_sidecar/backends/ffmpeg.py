"""FFmpeg audio conversion helpers."""

import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Decoding is far faster than real time; this only catches an ffmpeg that hangs.
FFMPEG_TIMEOUT_S = 120.0


def _convert(audio_path: Path, suffix: str, codec_args: list[str]) -> Path | None:
    """Run ffmpeg into a new tempfile with ``suffix``.

    Returns the tempfile path, or None if ffmpeg is unavailable, fails or
    does not finish within ``FFMPEG_TIMEOUT_S``. The caller is
    responsible for deleting the file.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                *codec_args,
                "-ar",
                "16000",  # 16 kHz -- Whisper's native rate
                "-ac",
                "1",  # mono
                str(tmp_path),
            ],
            check=True,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_S,
        )
        return tmp_path
    except FileNotFoundError:
        logger.warning("ffmpeg not found; sending audio file to Whisper without conversion")
        tmp_path.unlink(missing_ok=True)
        return None
    except subprocess.TimeoutExpired:
        logger.warning(
            "ffmpeg conversion of %s timed out after %.0fs", audio_path.name, FFMPEG_TIMEOUT_S
        )
        tmp_path.unlink(missing_ok=True)
        return None
    except subprocess.CalledProcessError as e:
        logger.warning(f"ffmpeg conversion failed for {audio_path.name}: {e.stderr.decode()[:200]}")
        tmp_path.unlink(missing_ok=True)
        return None


def to_wav(audio_path: Path) -> Path | None:
    """Convert to 16 kHz mono WAV. See ``_convert`` for the return value."""
    return _convert(audio_path, ".wav", [])


def to_ogg_opus(audio_path: Path) -> Path | None:
    """Convert to 16 kHz mono Opus in Ogg: about 11 MB per hour, against 115 MB as WAV."""
    return _convert(audio_path, ".ogg", ["-c:a", "libopus", "-b:a", "24k"])

"""FFmpeg audio conversion helper."""

import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def to_wav(audio_path: Path) -> Path | None:
    """
    Convert an audio file to 16 kHz mono WAV via ffmpeg.

    Returns the temporary WAV path, or None if ffmpeg is unavailable or fails.
    The caller is responsible for deleting the file.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-ar",
                "16000",  # 16 kHz -- Whisper's native rate
                "-ac",
                "1",  # mono
                str(tmp_path),
            ],
            check=True,
            capture_output=True,
        )
        return tmp_path
    except FileNotFoundError:
        logger.warning("ffmpeg not found; sending audio file to Whisper without conversion")
        tmp_path.unlink(missing_ok=True)
        return None
    except subprocess.CalledProcessError as e:
        logger.warning(f"ffmpeg conversion failed for {audio_path.name}: {e.stderr.decode()[:200]}")
        tmp_path.unlink(missing_ok=True)
        return None

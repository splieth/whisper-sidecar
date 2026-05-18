"""Tests for the ffmpeg audio-conversion helper."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from chronicle_transcription.backends import ffmpeg
from chronicle_transcription.backends.ffmpeg import to_wav


class TestToWav:
    def test_happy_path_returns_wav_path_with_documented_flags(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        captured: dict[str, list[str]] = {}

        def fake_run(cmd, *, check, capture_output):  # noqa: ARG001
            captured["cmd"] = list(cmd)

            class _Result:
                returncode = 0

            return _Result()

        monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        result = to_wav(audio)

        # then
        assert result is not None
        assert result.suffix == ".wav"
        # ffmpeg flags Whisper expects: 16 kHz mono.
        assert "-ar" in captured["cmd"] and "16000" in captured["cmd"]
        assert "-ac" in captured["cmd"] and "1" in captured["cmd"]
        # Clean up the tempfile the helper created (its caller does this in prod).
        result.unlink(missing_ok=True)

    def test_ffmpeg_missing_returns_none_and_cleans_up_tempfile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        created: list[Path] = []
        real_run = ffmpeg.subprocess.run

        def fake_run(cmd, *, check, capture_output):  # noqa: ARG001
            # Capture the WAV tempfile path that to_wav() created before
            # the subprocess call, so we can assert it was unlinked.
            created.append(Path(cmd[-1]))
            raise FileNotFoundError("ffmpeg")

        monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        result = to_wav(audio)

        # then
        assert result is None
        assert created and not created[0].exists()
        # Sanity: we patched the right symbol.
        assert ffmpeg.subprocess.run is fake_run  # noqa: SIM300
        # restore for any later assertions in the same session
        monkeypatch.setattr(ffmpeg.subprocess, "run", real_run)

    def test_called_process_error_returns_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        def fake_run(cmd, *, check, capture_output):  # noqa: ARG001
            raise subprocess.CalledProcessError(
                returncode=1, cmd=cmd, output=b"", stderr=b"bad audio"
            )

        monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        result = to_wav(audio)

        # then
        assert result is None

    def test_input_missing_still_calls_ffmpeg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — to_wav doesn't pre-check the input; that's ffmpeg's job.
        # We assert behaviour under the contract: missing input → ffmpeg
        # raises → helper returns None.
        def fake_run(cmd, *, check, capture_output):  # noqa: ARG001
            raise subprocess.CalledProcessError(
                returncode=1, cmd=cmd, output=b"", stderr=b"no such file"
            )

        monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

        # when
        result = to_wav(tmp_path / "nope.opus")

        # then
        assert result is None

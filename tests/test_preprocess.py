"""Tests for the Silero VAD pre-pass.

Silero is faked; ffmpeg runs for real against a small synthetic WAV.
"""

from __future__ import annotations

import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from whisper_sidecar import preprocess
from whisper_sidecar.config import VadConfig


def _make_wav(path: Path, *, duration_s: float = 1.0, sample_rate: int = 16_000) -> None:
    """Write a tiny silent WAV file (so ffmpeg has something to decode)."""
    n_samples = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_samples, *([0] * n_samples)))


@pytest.fixture
def stub_silero(monkeypatch: pytest.MonkeyPatch):
    """Fake the Silero model; returns a setter for the segments it "finds"."""
    captured_kwargs: dict[str, Any] = {}
    state: dict[str, Any] = {"segments": []}

    monkeypatch.setattr(preprocess, "_get_model", lambda: "fake-silero-model")

    def fake_get_speech_timestamps(pcm, model, *, sampling_rate: int, **kwargs: Any):
        captured_kwargs.update(kwargs)
        captured_kwargs["sampling_rate"] = sampling_rate
        captured_kwargs["pcm_len"] = pcm.size
        return state["segments"]

    # Patch on the silero_vad module since trim_silence does a local import.
    import silero_vad

    monkeypatch.setattr(silero_vad, "get_speech_timestamps", fake_get_speech_timestamps)

    def _set_segments(segments: list[dict[str, int]]) -> None:
        state["segments"] = segments

    _set_segments.captured = captured_kwargs  # type: ignore[attr-defined]
    return _set_segments


class TestTrimSilence:
    def test_no_speech_returns_none(self, tmp_path: Path, stub_silero) -> None:
        # given — a real wav so ffmpeg decode succeeds, but silero says "no speech"
        wav = tmp_path / "all_silence.wav"
        _make_wav(wav, duration_s=2.0)
        stub_silero([])

        # when
        result = preprocess.trim_silence(wav, VadConfig())

        # then
        assert result is None

    def test_single_segment_returns_path_and_trimmed_ms(self, tmp_path: Path, stub_silero) -> None:
        # given — silero "finds" 0.5s of speech inside a 1s clip → 500 ms trimmed
        wav = tmp_path / "voice.wav"
        _make_wav(wav, duration_s=1.0)
        stub_silero([{"start": 0, "end": 8000}])  # 8000 samples @ 16 kHz = 0.5 s

        # when
        result = preprocess.trim_silence(wav, VadConfig())

        # then
        assert result is not None
        out_path, trimmed_ms = result
        assert out_path.is_file()
        assert out_path.suffix == ".wav"
        assert trimmed_ms == 500
        # Sanity-check the trimmed WAV: half-second of mono 16 kHz = 8000 frames.
        with wave.open(str(out_path), "rb") as wf:
            assert wf.getnframes() == 8000
            assert wf.getframerate() == 16_000
            assert wf.getnchannels() == 1
        out_path.unlink(missing_ok=True)

    def test_multiple_segments_concatenate(self, tmp_path: Path, stub_silero) -> None:
        # given — silero "finds" two 0.25s segments inside a 1s clip
        wav = tmp_path / "voice.wav"
        _make_wav(wav, duration_s=1.0)
        stub_silero(
            [
                {"start": 0, "end": 4000},  # 0.25 s
                {"start": 8000, "end": 12_000},  # 0.25 s
            ]
        )

        # when
        result = preprocess.trim_silence(wav, VadConfig())

        # then
        assert result is not None
        out_path, trimmed_ms = result
        # 1.0 s in, 0.5 s out → 500 ms trimmed.
        assert trimmed_ms == 500
        with wave.open(str(out_path), "rb") as wf:
            assert wf.getnframes() == 8000  # 0.5 s @ 16 kHz
        out_path.unlink(missing_ok=True)

    def test_vad_config_passed_to_silero(self, tmp_path: Path, stub_silero) -> None:
        # given
        wav = tmp_path / "voice.wav"
        _make_wav(wav, duration_s=1.0)
        stub_silero([{"start": 0, "end": 16_000}])
        cfg = VadConfig(
            threshold=0.7,
            min_speech_ms=300,
            min_silence_ms=700,
            speech_pad_ms=50,
        )

        # when
        preprocess.trim_silence(wav, cfg)

        # then
        captured = stub_silero.captured
        assert captured["threshold"] == 0.7
        assert captured["min_speech_duration_ms"] == 300
        assert captured["min_silence_duration_ms"] == 700
        assert captured["speech_pad_ms"] == 50
        assert captured["sampling_rate"] == 16_000

    def test_missing_input_raises_runtime_error(self, tmp_path: Path, stub_silero) -> None:
        # given — file doesn't exist; ffmpeg fails decode
        stub_silero([])

        # when / then
        with pytest.raises(RuntimeError, match="ffmpeg"):
            preprocess.trim_silence(tmp_path / "nope.wav", VadConfig())

    def test_ffmpeg_timeout_raises_runtime_error(
        self, tmp_path: Path, stub_silero, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — an ffmpeg that hangs on the input
        stub_silero([])
        seen: dict[str, float] = {}

        def hanging_run(cmd, **kwargs):
            seen["timeout"] = kwargs["timeout"]
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

        monkeypatch.setattr(preprocess.subprocess, "run", hanging_run)
        wav = tmp_path / "a.wav"
        _make_wav(wav)

        # when / then — the route layer treats RuntimeError as "VAD failed,
        # use the raw audio", so a hang must surface as one.
        with pytest.raises(RuntimeError, match="did not finish"):
            preprocess.trim_silence(wav, VadConfig())
        assert seen["timeout"] == preprocess.FFMPEG_TIMEOUT_S

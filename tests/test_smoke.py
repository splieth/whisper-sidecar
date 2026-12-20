"""Smoke test: the real app with a real model and real audio.

Not part of the normal test run. ``make smoke`` loads the ``tiny`` models
(downloading them the first time) and transcribes a clip made with the
machine's speech synthesiser.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from whisper_sidecar import state
from whisper_sidecar.app import app

pytestmark = pytest.mark.smoke

SENTENCE = "The quick brown fox jumps over the lazy dog."


def _speak(text: str, directory: Path) -> Path:
    """Synthesise ``text`` with ``say`` (macOS) or ``espeak-ng``; skip if neither exists."""
    if shutil.which("say"):
        clip = directory / "speech.aiff"
        # The default voice follows the system language. Ask for an English
        # one and fall back to the default if it is not installed.
        for voice in (["-v", "Samantha"], []):
            if subprocess.run(["say", *voice, "-o", str(clip), text]).returncode == 0:
                return clip
    for tool in ("espeak-ng", "espeak"):
        if shutil.which(tool):
            clip = directory / "speech.wav"
            subprocess.run([tool, "-w", str(clip), text], check=True)
            return clip
    pytest.skip("needs a speech synthesiser: `say` (macOS) or `espeak-ng`")


def _silence(directory: Path, seconds: int = 2) -> Path:
    clip = directory / "silence.wav"
    with wave.open(str(clip), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x00\x00" * 16_000 * seconds)
    return clip


def _words(text: str) -> str:
    return " ".join("".join(c if c.isalpha() else " " for c in text.lower()).split())


@pytest.fixture(params=["faster-whisper", "mlx-whisper"])
def client(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The app, started the way uvicorn starts it, with one real backend loaded."""
    backend = request.param
    if backend == "mlx-whisper" and (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        pytest.skip("mlx-whisper only runs on Apple Silicon")

    config = tmp_path / "config.yaml"
    config.write_text(
        "transcription:\n"
        f"  backend: {backend}\n"
        "  faster_whisper:\n"
        "    model: tiny\n"
        "    language: en\n"
        "  mlx_whisper:\n"
        "    model: tiny\n"
        "    language: en\n"
        "transcription_server:\n"
        "  idle_unload_minutes: 10\n"
    )
    monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(config))
    with TestClient(app) as test_client:
        yield test_client


def _transcribe(client: TestClient, clip: Path) -> dict:
    with clip.open("rb") as audio:
        response = client.post("/v1/transcribe", files={"file": (clip.name, audio)})
    assert response.status_code == 200, response.text
    return response.json()


def test_model_is_loaded_at_startup(client: TestClient) -> None:
    # when
    info = client.get("/v1/info").json()

    # then
    assert info["backend"] == info["configured_backend"]
    assert info["model"] == "tiny"
    assert info["language"] == "en"


def test_speech_is_transcribed(client: TestClient, tmp_path: Path) -> None:
    # given
    clip = _speak(SENTENCE, tmp_path)

    # when
    body = _transcribe(client, clip)

    # then — the tiny model may get a word wrong, but not this many
    assert body["text"] is not None
    heard = _words(body["text"])
    assert "quick brown fox" in heard and "lazy dog" in heard, body["text"]
    assert body["filtered_reason"] is None
    # The VAD ran on the real audio instead of falling back to the raw file.
    assert body["vad_trimmed_ms"] is not None
    assert body["model"] == "tiny"


def test_silence_never_reaches_the_model(client: TestClient, tmp_path: Path) -> None:
    # given
    clip = _silence(tmp_path)

    # when
    body = _transcribe(client, clip)

    # then
    assert body["text"] is None
    assert body["filtered_reason"] == "silence"


def test_unloaded_model_is_loaded_again_for_the_next_request(
    client: TestClient, tmp_path: Path
) -> None:
    # given — the model has been idle for longer than the limit
    clip = _speak(SENTENCE, tmp_path)
    state.last_used -= 11 * 60

    # when
    unloaded = state.unload_if_idle()
    info = client.get("/v1/info").json()
    body = _transcribe(client, clip)

    # then
    assert unloaded is True
    assert info["model"] == "tiny"
    assert body["text"] is not None
    assert "quick brown fox" in _words(body["text"])

"""Tests for the backend dispatcher and the three concrete backends.

The heavy Whisper libraries are imported lazily by the dispatcher and
eagerly by ``mlx_whisper_backend`` / ``faster_whisper``. We patch at
the library boundary (``mlx_whisper.transcribe``, ``WhisperModel``, the
lazy ``OpenAI`` symbol inside the openai backend) so tests verify the
sidecar's adapter logic without loading a real model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from chronicle_pipeline.transcription.base import BiasHints
from chronicle_transcription.backends import build_inner_backend

# ── Dispatcher ────────────────────────────────────────────────────────────────


class TestBuildInnerBackend:
    def test_disabled_backend_returns_none(self, make_config) -> None:
        # given
        config = make_config(backend="disabled")

        # when
        result = build_inner_backend(config)

        # then
        assert result is None

    def test_unknown_backend_raises_value_error(self, make_config) -> None:
        # given
        config = make_config(backend="bogus")

        # when / then
        with pytest.raises(ValueError, match="bogus"):
            build_inner_backend(config)

    def test_faster_whisper_branch_returns_faster_whisper_instance(
        self, monkeypatch: pytest.MonkeyPatch, make_config
    ) -> None:
        # given — patch WhisperModel at its import site inside the backend
        # module so the dispatcher's lazy import returns a stub instead of
        # loading a real model.
        import chronicle_transcription.backends.faster_whisper as fw_mod

        class _StubModel:
            def __init__(self, *args: Any, **kwargs: Any) -> None: ...

        monkeypatch.setattr(fw_mod, "WhisperModel", _StubModel)
        config = make_config(backend="faster-whisper")

        # when
        result = build_inner_backend(config)

        # then
        assert result is not None
        assert result.name == "faster-whisper"

    def test_mlx_whisper_branch_returns_mlx_instance(self, make_config) -> None:
        # given
        config = make_config(backend="mlx-whisper")

        # when — mlx backend's __init__ does no heavy work; only transcribe loads the model
        result = build_inner_backend(config)

        # then
        assert result is not None
        assert result.name == "mlx-whisper"

    def test_openai_branch_returns_openai_instance(self, make_config) -> None:
        # given — OpenAIWhisperBackend.__init__ does no heavy work; OpenAI()
        # is constructed inside transcribe(), not the constructor.
        config = make_config(backend="openai")

        # when
        result = build_inner_backend(config)

        # then
        assert result is not None
        assert result.name == "openai"


# ── MLXWhisperBackend ─────────────────────────────────────────────────────────


class TestMLXWhisperBackend:
    def test_model_shorthand_resolves_to_hf_repo(self) -> None:
        # given
        from chronicle_transcription.backends.mlx_whisper_backend import MLXWhisperBackend

        # when
        backend = MLXWhisperBackend(model="large-v3")

        # then
        assert backend._repo == "mlx-community/whisper-large-v3-mlx"
        assert backend.model_id == "large-v3"

    def test_unknown_model_passes_through_as_repo_path(self) -> None:
        # given
        from chronicle_transcription.backends.mlx_whisper_backend import MLXWhisperBackend

        # when
        backend = MLXWhisperBackend(model="my-org/my-finetune")

        # then
        assert backend._repo == "my-org/my-finetune"

    def test_missing_audio_returns_none_without_calling_whisper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import chronicle_transcription.backends.mlx_whisper_backend as mlx_mod
        from chronicle_transcription.backends.mlx_whisper_backend import MLXWhisperBackend

        called = {"n": 0}

        def fake_transcribe(*args: Any, **kwargs: Any) -> dict:
            called["n"] += 1
            return {"text": "x"}

        monkeypatch.setattr(mlx_mod.mlx_whisper, "transcribe", fake_transcribe)
        backend = MLXWhisperBackend(model="large-v3")

        # when
        result = backend.transcribe(tmp_path / "nope.opus", BiasHints())

        # then
        assert result is None
        assert called["n"] == 0

    def test_bias_and_initial_prompt_are_concatenated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import chronicle_transcription.backends.mlx_whisper_backend as mlx_mod
        from chronicle_transcription.backends.mlx_whisper_backend import MLXWhisperBackend

        captured: dict[str, Any] = {}

        def fake_transcribe(audio: str, **kwargs: Any) -> dict:
            captured.update(kwargs)
            return {"text": "hallo"}

        monkeypatch.setattr(mlx_mod.mlx_whisper, "transcribe", fake_transcribe)
        backend = MLXWhisperBackend(model="large-v3", language="de")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        result = backend.transcribe(
            audio,
            BiasHints(names=("Anna",)),
            initial_prompt="prior chat context",
        )

        # then
        assert result == "hallo"
        assert captured["language"] == "de"
        # Bias prompt comes first, then the conversation context — so the
        # more-recent context sits closest to the audio in attention.
        assert (
            captured["initial_prompt"] == "Names: Anna.\n\nprior chat context"
        )

    def test_initial_prompt_only_when_bias_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import chronicle_transcription.backends.mlx_whisper_backend as mlx_mod
        from chronicle_transcription.backends.mlx_whisper_backend import MLXWhisperBackend

        captured: dict[str, Any] = {}

        def fake_transcribe(audio: str, **kwargs: Any) -> dict:
            captured.update(kwargs)
            return {"text": "ok"}

        monkeypatch.setattr(mlx_mod.mlx_whisper, "transcribe", fake_transcribe)
        backend = MLXWhisperBackend(model="base")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(audio, BiasHints(), initial_prompt="just context")

        # then
        assert captured["initial_prompt"] == "just context"


# ── FasterWhisperBackend ──────────────────────────────────────────────────────


class TestFasterWhisperBackend:
    def _make(self, monkeypatch: pytest.MonkeyPatch, **kwargs: Any):
        import chronicle_transcription.backends.faster_whisper as fw_mod
        from chronicle_transcription.backends.faster_whisper import FasterWhisperBackend

        captured: dict[str, Any] = {}

        class _StubModel:
            def __init__(self, *args: Any, **kw: Any) -> None: ...

            def transcribe(self, audio: str, **kw: Any):  # noqa: ARG002
                captured.update(kw)

                class _Seg:
                    text = "hello"

                return iter([_Seg()]), {}

        monkeypatch.setattr(fw_mod, "WhisperModel", _StubModel)
        backend = FasterWhisperBackend(**kwargs)
        return backend, captured

    def test_missing_audio_returns_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        backend, _ = self._make(monkeypatch)

        # when
        result = backend.transcribe(tmp_path / "nope.opus", BiasHints())

        # then
        assert result is None

    def test_hotwords_included_when_bias_non_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        backend, captured = self._make(monkeypatch)
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(audio, BiasHints(names=("Anna", "Ben")))

        # then
        assert captured["hotwords"] == "Anna Ben"

    def test_hotwords_omitted_when_bias_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        backend, captured = self._make(monkeypatch)
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(audio, BiasHints())

        # then
        assert "hotwords" not in captured

    def test_initial_prompt_forwarded_when_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        backend, captured = self._make(monkeypatch)
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(audio, BiasHints(), initial_prompt="context")

        # then
        assert captured["initial_prompt"] == "context"

    def test_language_forwarded_when_configured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        backend, captured = self._make(monkeypatch, language="de")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(audio, BiasHints())

        # then
        assert captured["language"] == "de"


# ── OpenAIWhisperBackend ──────────────────────────────────────────────────────


class TestOpenAIWhisperBackend:
    def _patch_openai(
        self, monkeypatch: pytest.MonkeyPatch, text: str = "hello"
    ) -> dict[str, Any]:
        """Patch the lazy ``OpenAI`` import inside the backend module and
        capture the kwargs passed to ``client.audio.transcriptions.create``.
        """
        captured: dict[str, Any] = {}

        class _Transcriptions:
            def create(self, **kwargs: Any):
                # Drain the file handle so the caller's `with open(...)` doesn't leak.
                f = kwargs.get("file")
                if hasattr(f, "read"):
                    f.read()
                captured.update(kwargs)

                class _Result:
                    pass

                r = _Result()
                r.text = text  # type: ignore[attr-defined]
                return r

        class _Audio:
            transcriptions = _Transcriptions()

        class _Client:
            def __init__(self, *args: Any, **kw: Any) -> None: ...

            audio = _Audio()

        # The OpenAI symbol is imported lazily inside transcribe() via
        # `from openai import OpenAI`. Patch sys.modules['openai'].OpenAI
        # so the deferred import returns our stub.
        import sys
        import types

        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = _Client  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "openai", fake_openai)
        return captured

    def test_missing_audio_returns_none(self, tmp_path: Path) -> None:
        # given
        from chronicle_transcription.backends.openai_whisper import OpenAIWhisperBackend

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")

        # when
        result = backend.transcribe(tmp_path / "nope.opus", BiasHints())

        # then
        assert result is None

    def test_bias_and_initial_prompt_concatenated_into_single_prompt_field(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import chronicle_transcription.backends.openai_whisper as oai_mod
        from chronicle_transcription.backends.openai_whisper import OpenAIWhisperBackend

        captured = self._patch_openai(monkeypatch)
        # Bypass real ffmpeg: pretend conversion failed so the original
        # opus file is uploaded; that path is simpler to test and exercises
        # the multipart fallback branch.
        monkeypatch.setattr(oai_mod, "to_wav", lambda _: None)

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(
            audio,
            BiasHints(names=("Anna",)),
            initial_prompt="prior context",
        )

        # then
        assert captured["prompt"] == "Names: Anna.\n\nprior context"
        # Fallback branch: file is passed as a (name, fh, mime) triple.
        assert captured["file"][0].endswith(".ogg")
        assert captured["file"][2] == "audio/ogg"

    def test_wav_path_used_when_to_wav_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import chronicle_transcription.backends.openai_whisper as oai_mod
        from chronicle_transcription.backends.openai_whisper import OpenAIWhisperBackend

        captured = self._patch_openai(monkeypatch)
        wav = tmp_path / "converted.wav"
        wav.write_bytes(b"WAV")
        monkeypatch.setattr(oai_mod, "to_wav", lambda _: wav)

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        backend.transcribe(audio, BiasHints())

        # then — happy path uses the raw file handle, not the (name, fh, mime) triple.
        assert not isinstance(captured["file"], tuple)

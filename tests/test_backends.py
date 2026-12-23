"""Tests for the backend dispatcher and the three backends.

The Whisper libraries are patched at their boundary, so no model is loaded.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from whisper_sidecar.backends import build_inner_backend, build_openai_backend, openai_available
from whisper_sidecar.types import BiasHints, TranscriptionError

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
        # given — the config model rejects unknown names, so slip one past it
        config = make_config()
        config.transcription.backend = "bogus"

        # when / then
        with pytest.raises(ValueError, match="bogus"):
            build_inner_backend(config)

    def test_faster_whisper_branch_returns_faster_whisper_instance(
        self, monkeypatch: pytest.MonkeyPatch, make_config
    ) -> None:
        # given — a stub in place of the real model
        import whisper_sidecar.backends.faster_whisper as fw_mod

        class _StubModel:
            def __init__(self, *args: Any, **kwargs: Any) -> None: ...

        monkeypatch.setattr(fw_mod, "WhisperModel", _StubModel)
        config = make_config(backend="faster-whisper")

        # when
        result = build_inner_backend(config)

        # then
        assert result is not None
        assert result.name == "faster-whisper"

    def test_mlx_whisper_branch_returns_loaded_mlx_instance(
        self, make_config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — mlx-whisper loads a model the first time it transcribes
        # with it, so the dispatcher has to run one transcription up front
        import whisper_sidecar.backends.mlx_whisper_backend as mlx_mod

        warmups: list[dict[str, Any]] = []

        def fake_transcribe(audio: Any, **kwargs: Any) -> dict:
            warmups.append({"samples": len(audio), **kwargs})
            return {"text": ""}

        monkeypatch.setattr(mlx_mod.mlx_whisper, "transcribe", fake_transcribe)
        config = make_config(backend="mlx-whisper")
        config.transcription.mlx_whisper.model = "tiny"
        config.transcription.mlx_whisper.language = "de"

        # when
        result = build_inner_backend(config)

        # then
        assert result is not None
        assert result.name == "mlx-whisper"
        assert warmups == [
            {
                "samples": 16_000,
                "path_or_hf_repo": "mlx-community/whisper-tiny-mlx",
                "language": "de",
            }
        ]

    def test_openai_branch_returns_openai_instance(self, make_config) -> None:
        # given
        config = make_config(backend="openai")

        # when
        result = build_inner_backend(config)

        # then
        assert result is not None
        assert result.name == "openai"


# ── MLXWhisperBackend ─────────────────────────────────────────────────────────


class TestOpenAIForOneRequest:
    """What ``backend=openai`` on a request is built from."""

    def test_takes_key_and_model_from_the_openai_block(self, make_config) -> None:
        # given — the sidecar itself runs a local backend
        config = make_config(
            backend="mlx-whisper", openai_api_key="sk-test", openai_model="gpt-4o-transcribe"
        )

        # when
        backend = build_openai_backend(config)

        # then
        assert backend.name == "openai"
        assert backend.model_id == "gpt-4o-transcribe"

    def test_is_available_with_a_key_in_the_config(self, make_config) -> None:
        assert openai_available(make_config(openai_api_key="sk-test")) is True

    def test_is_available_with_a_key_in_the_environment(
        self, make_config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env")

        # when / then
        assert openai_available(make_config()) is True

    def test_is_not_available_without_a_key(self, make_config) -> None:
        assert openai_available(make_config()) is False


class TestMLXWhisperBackend:
    def test_model_shorthand_resolves_to_hf_repo(self) -> None:
        # given
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

        # when
        backend = MLXWhisperBackend(model="large-v3")

        # then
        assert backend._repo == "mlx-community/whisper-large-v3-mlx"
        assert backend.model_id == "large-v3"

    def test_unknown_model_passes_through_as_repo_path(self) -> None:
        # given
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

        # when
        backend = MLXWhisperBackend(model="my-org/my-finetune")

        # then
        assert backend._repo == "my-org/my-finetune"

    def test_missing_audio_raises_without_calling_whisper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import whisper_sidecar.backends.mlx_whisper_backend as mlx_mod
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

        called = {"n": 0}

        def fake_transcribe(*args: Any, **kwargs: Any) -> dict:
            called["n"] += 1
            return {"text": "x"}

        monkeypatch.setattr(mlx_mod.mlx_whisper, "transcribe", fake_transcribe)
        backend = MLXWhisperBackend(model="large-v3")

        # when / then
        with pytest.raises(TranscriptionError, match="not found"):
            backend.transcribe(tmp_path / "nope.opus", BiasHints())
        assert called["n"] == 0

    def test_whisper_failure_raises_transcription_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import whisper_sidecar.backends.mlx_whisper_backend as mlx_mod
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

        def failing_transcribe(*args: Any, **kwargs: Any) -> dict:
            raise ValueError("model exploded")

        monkeypatch.setattr(mlx_mod.mlx_whisper, "transcribe", failing_transcribe)
        backend = MLXWhisperBackend(model="large-v3")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when / then — a failure must not look like silent audio
        with pytest.raises(TranscriptionError, match="model exploded"):
            backend.transcribe(audio, BiasHints())

    def test_bias_and_initial_prompt_are_concatenated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import whisper_sidecar.backends.mlx_whisper_backend as mlx_mod
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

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
        # The bias prompt comes first, then the conversation context.
        assert captured["initial_prompt"] == "Names: Anna.\n\nprior chat context"

    def test_initial_prompt_only_when_bias_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import whisper_sidecar.backends.mlx_whisper_backend as mlx_mod
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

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

    def test_unload_empties_the_model_cache_of_mlx_whisper_and_of_mlx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — stand-ins for the two modules that hold on to the model
        from whisper_sidecar.backends.mlx_whisper_backend import MLXWhisperBackend

        class _ModelHolder:
            model: Any = object()
            model_path: Any = "mlx-community/whisper-tiny-mlx"

        cleared: list[bool] = []
        transcribe_mod = types.ModuleType("mlx_whisper.transcribe")
        transcribe_mod.ModelHolder = _ModelHolder  # type: ignore[attr-defined]
        core_mod = types.ModuleType("mlx.core")
        core_mod.clear_cache = lambda: cleared.append(True)  # type: ignore[attr-defined]
        mlx_mod = types.ModuleType("mlx")
        mlx_mod.core = core_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", transcribe_mod)
        monkeypatch.setitem(sys.modules, "mlx", mlx_mod)
        monkeypatch.setitem(sys.modules, "mlx.core", core_mod)

        # when
        MLXWhisperBackend(model="tiny").unload()

        # then
        assert _ModelHolder.model is None
        assert _ModelHolder.model_path is None
        assert cleared == [True]


# ── FasterWhisperBackend ──────────────────────────────────────────────────────


class TestFasterWhisperBackend:
    def _make(self, monkeypatch: pytest.MonkeyPatch, **kwargs: Any):
        import whisper_sidecar.backends.faster_whisper as fw_mod
        from whisper_sidecar.backends.faster_whisper import FasterWhisperBackend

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

    def test_unload_releases_the_model_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # given — faster-whisper keeps the CTranslate2 model in ``.model``
        backend, _ = self._make(monkeypatch)
        unloads: list[bool] = []
        backend.model.model = types.SimpleNamespace(unload_model=lambda: unloads.append(True))

        # when
        backend.unload()

        # then
        assert unloads == [True]

    def test_missing_audio_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # given
        backend, _ = self._make(monkeypatch)

        # when / then
        with pytest.raises(TranscriptionError, match="not found"):
            backend.transcribe(tmp_path / "nope.opus", BiasHints())

    def test_model_failure_raises_transcription_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        backend, _ = self._make(monkeypatch)

        def failing_transcribe(audio: str, **kw: Any):  # noqa: ARG001
            raise ValueError("model exploded")

        backend.model.transcribe = failing_transcribe
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when / then — a failure must not look like silent audio
        with pytest.raises(TranscriptionError, match="model exploded"):
            backend.transcribe(audio, BiasHints())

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
    def _patch_openai(self, monkeypatch: pytest.MonkeyPatch, text: str = "hello") -> dict[str, Any]:
        """Fake the lazily imported ``OpenAI`` client and capture the
        arguments of ``client.audio.transcriptions.create``."""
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

        # ``OpenAI`` is imported inside transcribe(), so the fake goes into sys.modules.
        import sys
        import types

        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = _Client  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "openai", fake_openai)
        return captured

    def test_missing_audio_raises(self, tmp_path: Path) -> None:
        # given
        from whisper_sidecar.backends.openai_whisper import OpenAIWhisperBackend

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")

        # when / then
        with pytest.raises(TranscriptionError, match="not found"):
            backend.transcribe(tmp_path / "nope.opus", BiasHints())

    def test_bias_and_initial_prompt_concatenated_into_single_prompt_field(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import whisper_sidecar.backends.openai_whisper as oai_mod
        from whisper_sidecar.backends.openai_whisper import OpenAIWhisperBackend

        captured = self._patch_openai(monkeypatch)
        # Pretend ffmpeg is missing, so the original file is uploaded.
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
        import whisper_sidecar.backends.openai_whisper as oai_mod
        from whisper_sidecar.backends.openai_whisper import OpenAIWhisperBackend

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

    def test_api_failure_raises_transcription_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import sys
        import types

        import whisper_sidecar.backends.openai_whisper as oai_mod
        from whisper_sidecar.backends.openai_whisper import OpenAIWhisperBackend

        class _FailingClient:
            def __init__(self, *args: Any, **kw: Any) -> None:
                raise ValueError("invalid api key")

        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = _FailingClient  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "openai", fake_openai)
        wav = tmp_path / "converted.wav"
        wav.write_bytes(b"WAV")
        monkeypatch.setattr(oai_mod, "to_wav", lambda _: wav)

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when / then — a failure must not look like silent audio
        with pytest.raises(TranscriptionError, match="invalid api key"):
            backend.transcribe(audio, BiasHints())
        # and the converted file is cleaned up all the same
        assert not wav.exists()

    def test_wav_above_api_limit_is_uploaded_as_opus(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — a WAV past the size the API accepts
        import whisper_sidecar.backends.openai_whisper as oai_mod
        from whisper_sidecar.backends.openai_whisper import OpenAIWhisperBackend

        captured = self._patch_openai(monkeypatch)
        monkeypatch.setattr(oai_mod, "MAX_UPLOAD_BYTES", 10)
        wav = tmp_path / "converted.wav"
        wav.write_bytes(b"W" * 11)
        ogg = tmp_path / "converted.ogg"
        ogg.write_bytes(b"O" * 5)
        monkeypatch.setattr(oai_mod, "to_wav", lambda _: wav)
        monkeypatch.setattr(oai_mod, "to_ogg_opus", lambda _: ogg)

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when
        result = backend.transcribe(audio, BiasHints())

        # then
        assert result == "hello"
        assert captured["file"].name == str(ogg)
        assert not wav.exists() and not ogg.exists()

    def test_audio_too_large_even_as_opus_raises_without_calling_the_api(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        import whisper_sidecar.backends.openai_whisper as oai_mod
        from whisper_sidecar.backends.openai_whisper import OpenAIWhisperBackend

        captured = self._patch_openai(monkeypatch)
        monkeypatch.setattr(oai_mod, "MAX_UPLOAD_BYTES", 10)
        wav = tmp_path / "converted.wav"
        wav.write_bytes(b"W" * 50)
        ogg = tmp_path / "converted.ogg"
        ogg.write_bytes(b"O" * 11)
        monkeypatch.setattr(oai_mod, "to_wav", lambda _: wav)
        monkeypatch.setattr(oai_mod, "to_ogg_opus", lambda _: ogg)

        backend = OpenAIWhisperBackend(api_key="k", model="whisper-1")
        audio = tmp_path / "voice.opus"
        audio.write_bytes(b"x")

        # when / then
        with pytest.raises(TranscriptionError, match="too large"):
            backend.transcribe(audio, BiasHints())
        assert captured == {}
        assert not wav.exists() and not ogg.exists()

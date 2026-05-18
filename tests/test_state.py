"""Tests for ``state.get_backend()`` and the backend identity it records."""

from __future__ import annotations

import pytest
from chronicle_transcription import state


class TestGetBackend:
    def test_first_call_invokes_build_and_populates_meta(
        self, monkeypatch: pytest.MonkeyPatch, fake_backend
    ) -> None:
        # given
        build_calls: list[object] = []

        def fake_build(config):
            build_calls.append(config)
            return fake_backend

        monkeypatch.setattr(state, "build_inner_backend", fake_build)
        monkeypatch.setattr(state, "load_config", lambda: "sentinel-config")

        # when
        result = state.get_backend()

        # then
        assert result is fake_backend
        assert state.backend is fake_backend
        assert state.backend_meta.name == fake_backend.name
        assert state.backend_meta.model == fake_backend.model_id
        assert len(build_calls) == 1

    def test_second_call_returns_cached_without_rebuilding(
        self, monkeypatch: pytest.MonkeyPatch, fake_backend
    ) -> None:
        # given
        build_calls: list[object] = []
        monkeypatch.setattr(
            state,
            "build_inner_backend",
            lambda config: (build_calls.append(config), fake_backend)[1],
        )
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when
        first = state.get_backend()
        second = state.get_backend()

        # then
        assert first is second
        assert len(build_calls) == 1  # second call did NOT rebuild

    def test_disabled_backend_raises_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        monkeypatch.setattr(state, "build_inner_backend", lambda _config: None)
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when / then
        with pytest.raises(RuntimeError, match="disabled"):
            state.get_backend()

    def test_language_extracted_from_underscore_attribute(
        self, monkeypatch: pytest.MonkeyPatch, make_fake_backend
    ) -> None:
        # given — mlx-whisper stores language as ``_language``.
        backend = make_fake_backend()
        backend._language = "de"  # type: ignore[attr-defined]
        monkeypatch.setattr(state, "build_inner_backend", lambda _config: backend)
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when
        state.get_backend()

        # then
        assert state.backend_meta.language == "de"

    def test_language_extracted_from_public_attribute(
        self, monkeypatch: pytest.MonkeyPatch, make_fake_backend
    ) -> None:
        # given — faster-whisper exposes language as the public ``language`` attr.
        backend = make_fake_backend(language="de")
        monkeypatch.setattr(state, "build_inner_backend", lambda _config: backend)
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when
        state.get_backend()

        # then
        assert state.backend_meta.language == "de"

    def test_backend_without_language_attrs_leaves_language_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — a backend exposing neither `_language` nor `language`.
        class _Bare:
            name = "bare"
            model_id = "v0"

            def transcribe(self, *_a, **_k):  # noqa: ANN001
                return None

        monkeypatch.setattr(state, "build_inner_backend", lambda _config: _Bare())
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when
        state.get_backend()

        # then
        assert state.backend_meta.language is None

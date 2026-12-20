"""Tests for ``state.get_backend()``, the backend identity it records and the idle unload."""

from __future__ import annotations

import pytest

from whisper_sidecar import state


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

    def test_disabled_backend_raises_runtime_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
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


class TestUnloadIfIdle:
    @pytest.fixture
    def loaded(self, monkeypatch: pytest.MonkeyPatch, make_config):
        """Factory: load ``backend`` under a config with the given idle limit."""

        def _load(backend, minutes: float):
            config = make_config(idle_unload_minutes=minutes)
            monkeypatch.setattr(state, "build_inner_backend", lambda _config: backend)
            monkeypatch.setattr(state, "load_config", lambda: config)
            state.get_backend()

        return _load

    def test_idle_backend_is_unloaded_and_keeps_its_identity(self, loaded, fake_backend) -> None:
        # given — the last request ended eleven minutes ago
        loaded(fake_backend, minutes=10)
        state.last_used -= 11 * 60

        # when
        unloaded = state.unload_if_idle()

        # then
        assert unloaded is True
        assert fake_backend.unloaded is True
        assert state.backend is None
        assert state.backend_meta.name == "fake-backend"
        assert state.backend_meta.model == "fake-v1"

    def test_recently_used_backend_stays_loaded(self, loaded, fake_backend) -> None:
        # given
        loaded(fake_backend, minutes=10)
        state.last_used -= 9 * 60

        # when
        unloaded = state.unload_if_idle()

        # then
        assert unloaded is False
        assert state.backend is fake_backend

    def test_setting_of_zero_never_unloads(self, loaded, fake_backend) -> None:
        # given
        loaded(fake_backend, minutes=0)
        state.last_used -= 24 * 60 * 60

        # when
        unloaded = state.unload_if_idle()

        # then
        assert unloaded is False
        assert state.backend is fake_backend

    def test_backend_is_kept_while_a_request_is_pending(self, loaded, fake_backend) -> None:
        # given — a long transcription that started before the limit passed
        loaded(fake_backend, minutes=10)
        state.last_used -= 11 * 60
        state.pending_requests = 1

        # when
        unloaded = state.unload_if_idle()

        # then
        assert unloaded is False
        assert fake_backend.unloaded is False

    def test_backend_without_a_model_is_left_alone(self, loaded) -> None:
        # given — like the OpenAI backend, which has no ``unload``
        class _Remote:
            name = "remote"
            model_id = "v0"

            def transcribe(self, *_a, **_k):  # noqa: ANN001
                return None

        backend = _Remote()
        loaded(backend, minutes=10)
        state.last_used -= 11 * 60

        # when
        unloaded = state.unload_if_idle()

        # then
        assert unloaded is False
        assert state.backend is backend

    def test_nothing_loaded_is_not_an_error(self) -> None:
        assert state.unload_if_idle() is False

    def test_next_use_loads_the_backend_again(self, loaded, fake_backend) -> None:
        # given
        loaded(fake_backend, minutes=10)
        state.last_used -= 11 * 60
        state.unload_if_idle()

        # when
        reloaded = state.get_backend()

        # then — and the idle clock starts over
        assert reloaded is fake_backend
        assert state.unload_if_idle() is False

"""Tests for the startup lifespan."""

from __future__ import annotations

import asyncio

import pytest

from whisper_sidecar import app as app_module
from whisper_sidecar import state
from whisper_sidecar.app import app, lifespan


class TestLifespan:
    @pytest.mark.asyncio
    async def test_lifespan_eagerly_loads_backend(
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
        async with lifespan(app):
            # then
            assert state.backend is fake_backend
            assert state.backend_meta.name == fake_backend.name
            assert state.backend_meta.model == fake_backend.model_id
            assert len(build_calls) == 1

    @pytest.mark.asyncio
    async def test_lifespan_swallows_disabled_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — the backend is disabled in the config
        monkeypatch.setattr(state, "build_inner_backend", lambda _cfg: None)
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when / then — no exception escapes the lifespan
        async with lifespan(app):
            assert state.backend is None
            assert state.backend_meta.name is None

    @pytest.mark.asyncio
    async def test_lifespan_survives_a_backend_that_cannot_be_loaded(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # given — the model cannot be loaded (no network for the download, say)
        def boom(_cfg):
            raise OSError("no route to huggingface.co")

        monkeypatch.setattr(state, "build_inner_backend", boom)
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when
        with caplog.at_level("ERROR"):
            async with lifespan(app):
                # then — up, with nothing loaded
                assert state.backend is None
                assert state.backend_meta.name is None

        assert "Backend could not be loaded at startup" in caplog.text
        assert "no route to huggingface.co" in caplog.text

    @pytest.mark.asyncio
    async def test_lifespan_unloads_the_backend_once_it_is_idle(
        self, monkeypatch: pytest.MonkeyPatch, fake_backend, make_config
    ) -> None:
        # given — a short check interval, and a backend last used long ago
        config = make_config(idle_unload_minutes=10)
        monkeypatch.setattr(state, "build_inner_backend", lambda _cfg: fake_backend)
        monkeypatch.setattr(state, "load_config", lambda: config)
        monkeypatch.setattr(app_module, "IDLE_CHECK_SECONDS", 0.01)

        # when
        async with lifespan(app):
            state.last_used -= 11 * 60
            for _ in range(200):
                if state.backend is None:
                    break
                await asyncio.sleep(0.01)

            # then
            assert state.backend is None
            assert fake_backend.unloaded is True
            assert state.backend_meta.name == fake_backend.name

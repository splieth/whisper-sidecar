"""Tests for the sidecar's startup lifespan.

The lifespan pre-warms the transcription backend so ``/v1/info`` reports
its real ``backend`` + ``model`` from the first request — not after the
first ``/v1/transcribe``. Without this, the pipeline's ``SidecarBackend``
sees null values during its initial ``/v1/info`` probe and caches every
transcription under the orphan key ``(msg_id, "sidecar", "unknown")``.

The ``reset_state`` autouse fixture (in conftest) wipes
``state.backend`` / ``state.backend_meta`` between tests.
"""

from __future__ import annotations

import pytest
from chronicle_transcription import state
from chronicle_transcription.app import app, lifespan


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
            # backend stays None; /v1/info will report nulls (and the
            # pipeline-side validation will refuse to proceed — that's
            # the correct fail-loud behavior for a deliberately-disabled
            # sidecar).
            assert state.backend is None
            assert state.backend_meta.name is None

    @pytest.mark.asyncio
    async def test_lifespan_propagates_unexpected_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — anything other than the "disabled" RuntimeError signals
        # a real configuration bug. Don't swallow it.
        def boom(_cfg):
            raise ValueError("oh no")

        monkeypatch.setattr(state, "build_inner_backend", boom)
        monkeypatch.setattr(state, "load_config", lambda: "cfg")

        # when / then
        with pytest.raises(ValueError, match="oh no"):
            async with lifespan(app):
                pass  # pragma: no cover

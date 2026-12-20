"""Tests for the three routes through FastAPI's TestClient, with a fake backend."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from whisper_sidecar import routes as routes_module
from whisper_sidecar import state
from whisper_sidecar.app import app
from whisper_sidecar.types import TranscriptionError


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def wire_backend(monkeypatch: pytest.MonkeyPatch, make_config):
    """Factory that wires a backend and a test config into state and routes."""

    def _wire(inner, **config_overrides):
        config = make_config(**config_overrides)
        monkeypatch.setattr(state, "build_inner_backend", lambda _cfg: inner)
        monkeypatch.setattr(state, "load_config", lambda: config)
        monkeypatch.setattr(routes_module, "load_config", lambda: config)
        return config

    return _wire


# ── /healthz ─────────────────────────────────────────────────────────────────


class TestHealthz:
    def test_cold_start_reports_ok_with_null_backend(self, client: TestClient) -> None:
        # given

        # when
        response = client.get("/healthz")

        # then
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "backend": None, "model": None}

    def test_after_warmup_reports_backend_meta(
        self,
        client: TestClient,
        fake_backend,
        wire_backend,
        temp_audio,
    ) -> None:
        # given — warm up state by running one transcribe
        wire_backend(fake_backend)
        client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", temp_audio().read_bytes(), "application/octet-stream")},
        )

        # when
        response = client.get("/healthz")

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["backend"] == "fake-backend"
        assert body["model"] == "fake-v1"


# ── /v1/info ─────────────────────────────────────────────────────────────────


class TestInfo:
    def test_returns_expected_shape(self, client: TestClient, fake_backend, wire_backend) -> None:
        # given
        wire_backend(fake_backend, backend="mlx-whisper", bias_names=("Anna",))

        # when
        response = client.get("/v1/info")

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["configured_backend"] == "mlx-whisper"
        assert body["bias"] == {"names": ["Anna"], "words": []}
        assert body["uptime_seconds"] >= 0
        assert body["request_count"] == 0

    def test_load_error_is_reported_until_the_backend_loads(
        self, client: TestClient, fake_backend, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — the first load attempt fails, the next one works
        wire_backend(fake_backend)
        attempts = {"n": 0}

        def flaky_build(_cfg):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise OSError("no route to huggingface.co")
            return fake_backend

        monkeypatch.setattr(state, "build_inner_backend", flaky_build)
        upload = {"file": ("voice.opus", b"\x00\x01", "application/octet-stream")}

        # when
        before = client.get("/v1/info").json()
        client.post("/v1/transcribe", files=upload)
        after_failure = client.get("/v1/info").json()
        client.post("/v1/transcribe", files=upload)
        after_success = client.get("/v1/info").json()

        # then
        assert before["load_error"] is None
        assert after_failure["load_error"] == "no route to huggingface.co"
        assert after_failure["backend"] is None
        assert after_success["load_error"] is None
        assert after_success["backend"] == "fake-backend"

    def test_disabled_backend_is_not_a_load_error(self, client: TestClient, wire_backend) -> None:
        # given
        wire_backend(None, backend="disabled")

        # when
        client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", b"\x00\x01", "application/octet-stream")},
        )

        # then
        assert client.get("/v1/info").json()["load_error"] is None

    async def test_pending_requests_counts_running_and_waiting_uploads(
        self, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — a backend that holds every request until it is released
        release = threading.Event()

        class _BlockingBackend:
            name = "blocking-backend"
            model_id = "fake-v1"

            def transcribe(self, audio_path: Path, bias, initial_prompt=None) -> str | None:  # noqa: ARG002
                release.wait(timeout=10)
                return "done"

        wire_backend(_BlockingBackend())
        monkeypatch.setattr(state, "inference_semaphore", asyncio.Semaphore(1))
        monkeypatch.setattr(state, "lock", asyncio.Lock())
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(transport=transport, base_url="http://sidecar") as http:
            uploads = [
                asyncio.create_task(
                    http.post(
                        "/v1/transcribe",
                        files={"file": ("voice.opus", b"\x00\x01", "application/octet-stream")},
                    )
                )
                for _ in range(3)
            ]
            for _ in range(200):
                if state.pending_requests == 3:
                    break
                await asyncio.sleep(0.01)

            # when — one upload is running, two are waiting behind it
            during = (await http.get("/v1/info")).json()
            release.set()
            responses = await asyncio.gather(*uploads)
            after = (await http.get("/v1/info")).json()

        # then
        assert during["pending_requests"] == 3
        assert [r.status_code for r in responses] == [200, 200, 200]
        assert after["pending_requests"] == 0
        assert after["request_count"] == 3

    def test_failed_request_is_no_longer_pending(self, client: TestClient, wire_backend) -> None:
        # given
        class _FailingBackend:
            name = "failing-backend"
            model_id = "fake-v1"

            def transcribe(self, audio_path: Path, bias, initial_prompt=None) -> str | None:  # noqa: ARG002
                raise TranscriptionError("model exploded")

        wire_backend(_FailingBackend())

        # when
        response = client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", b"\x00\x01", "application/octet-stream")},
        )

        # then
        assert response.status_code == 502
        assert state.pending_requests == 0

    def test_request_count_reflects_prior_transcribes(
        self,
        client: TestClient,
        fake_backend,
        wire_backend,
        temp_audio,
    ) -> None:
        # given
        wire_backend(fake_backend)
        for _ in range(3):
            client.post(
                "/v1/transcribe",
                files={"file": ("a.opus", temp_audio().read_bytes(), "application/octet-stream")},
            )

        # when
        response = client.get("/v1/info")

        # then
        assert response.json()["request_count"] == 3


# ── /v1/transcribe ───────────────────────────────────────────────────────────


class TestTranscribe:
    def _post(self, client: TestClient, payload: bytes = b"\x00\x01", **data: str):
        return client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", payload, "application/octet-stream")},
            data=data,
        )

    def test_happy_path_returns_text_and_increments_request_count(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "transcribed text"
        assert body["backend"] == "fake-backend"
        assert body["model"] == "fake-v1"
        assert body["filtered_reason"] is None
        assert state.request_count == 1

    def test_hallucination_output_is_filtered_to_null_with_reason(
        self, client: TestClient, make_fake_backend, wire_backend
    ) -> None:
        # given — backend returns a known hallucination from the blocklist
        backend = make_fake_backend(result="Vielen Dank fürs Zuschauen!")
        wire_backend(backend)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["text"] is None
        assert body["filtered_reason"] == "blocklist"

    def test_filter_disabled_in_config_passes_hallucination_through(
        self, client: TestClient, make_fake_backend, wire_backend
    ) -> None:
        # given — same hallucinated output, but filter is turned off
        backend = make_fake_backend(result="Vielen Dank fürs Zuschauen!")
        wire_backend(backend, filter_hallucinations=False)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "Vielen Dank fürs Zuschauen!"
        assert body["filtered_reason"] is None

    def test_empty_upload_returns_400_and_does_not_increment_count(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend)

        # when
        response = client.post(
            "/v1/transcribe",
            files={"file": ("e.opus", b"", "application/octet-stream")},
        )

        # then
        assert response.status_code == 400
        assert response.json() == {"detail": "Empty upload"}
        assert state.request_count == 0

    def test_malformed_bias_json_returns_400(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend)

        # when
        response = self._post(client, bias="not-json{")

        # then
        assert response.status_code == 400
        assert "bias" in response.json()["detail"].lower()

    @pytest.mark.parametrize(
        "bias",
        [
            '["Anna"]',  # not an object
            '{"names": "Anna"}',  # a string would be split into letters
            '{"names": [1, 2]}',
            "null",
        ],
    )
    def test_bias_of_the_wrong_shape_returns_400(
        self, client: TestClient, fake_backend, wire_backend, bias: str
    ) -> None:
        # given
        wire_backend(fake_backend)

        # when
        response = self._post(client, bias=bias)

        # then
        assert response.status_code == 400
        assert response.json()["detail"].startswith("Invalid bias")
        assert fake_backend.calls == []

    def test_bias_form_field_overrides_config_bias(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend, bias_names=("ConfigOnly",))

        # when
        response = self._post(client, bias='{"names": ["FromRequest"]}')

        # then
        assert response.status_code == 200
        assert len(fake_backend.calls) == 1
        _audio, bias, _prompt = fake_backend.calls[0]
        assert bias.names == ("FromRequest",)

    def test_initial_prompt_is_forwarded_to_backend(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend)

        # when
        response = self._post(client, initial_prompt="prior context")

        # then
        assert response.status_code == 200
        _audio, _bias, prompt = fake_backend.calls[0]
        assert prompt == "prior context"

    def test_no_form_fields_uses_config_bias_and_no_prompt(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend, bias_names=("Anna",))

        # when
        self._post(client)

        # then
        _audio, bias, prompt = fake_backend.calls[0]
        assert bias.names == ("Anna",)
        assert prompt is None

    def test_disabled_backend_returns_503(self, client: TestClient, wire_backend) -> None:
        # given — a disabled backend
        wire_backend(None, backend="disabled")

        # when
        response = self._post(client)

        # then
        assert response.status_code == 503
        assert "disabled" in response.json()["detail"].lower()

    def test_backend_returning_none_yields_null_text(
        self, client: TestClient, make_fake_backend, wire_backend
    ) -> None:
        # given — backend says "nothing useful" (silence / unintelligible audio)
        backend = make_fake_backend(result=None)
        wire_backend(backend)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["text"] is None
        # Counter still increments — a "no transcription" outcome is still a request.
        assert state.request_count == 1

    def test_backend_failure_returns_502_not_null_text(
        self, client: TestClient, wire_backend
    ) -> None:
        # given — a backend whose transcription attempt fails
        class _FailingBackend:
            name = "failing-backend"
            model_id = "fake-v1"

            def transcribe(self, audio_path: Path, bias, initial_prompt=None) -> str | None:  # noqa: ARG002
                raise TranscriptionError("model exploded")

        wire_backend(_FailingBackend())

        # when
        response = self._post(client)

        # then — the client can tell a failure from silent audio
        assert response.status_code == 502
        assert response.json() == {"detail": "model exploded"}
        assert state.request_count == 0

    def test_long_backend_error_keeps_its_start_and_end(
        self, client: TestClient, wire_backend
    ) -> None:
        # given — an error that drags a whole ffmpeg log along
        message = "mlx-whisper failed: " + "banner " * 500 + "Invalid data found in input"

        class _FailingBackend:
            name = "failing-backend"
            model_id = "fake-v1"

            def transcribe(self, audio_path: Path, bias, initial_prompt=None) -> str | None:  # noqa: ARG002
                raise TranscriptionError(message)

        wire_backend(_FailingBackend())

        # when
        response = self._post(client)

        # then
        detail = response.json()["detail"]
        assert response.status_code == 502
        assert len(detail) < 620
        assert detail.startswith("mlx-whisper failed: banner")
        assert detail.endswith("Invalid data found in input")

    def test_backend_that_cannot_be_loaded_returns_503(
        self, client: TestClient, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — e.g. the model download fails
        wire_backend(None)

        def failing_build(_cfg):
            raise OSError("no route to huggingface.co")

        monkeypatch.setattr(state, "build_inner_backend", failing_build)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 503
        assert response.json() == {
            "detail": "Backend could not be loaded: no route to huggingface.co"
        }

    def test_backend_is_loaded_by_a_later_request_once_it_can_be(
        self, client: TestClient, fake_backend, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — the first load attempt fails, the next one works
        wire_backend(fake_backend)
        attempts = {"n": 0}

        def flaky_build(_cfg):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise OSError("no network yet")
            return fake_backend

        monkeypatch.setattr(state, "build_inner_backend", flaky_build)

        # when
        first = self._post(client)
        second = self._post(client)

        # then
        assert first.status_code == 503
        assert second.status_code == 200
        assert second.json()["text"] == "transcribed text"

    def test_unloaded_backend_is_still_reported_and_loads_on_the_next_request(
        self, client: TestClient, fake_backend, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — one request, then more idle time than the limit allows
        wire_backend(fake_backend, idle_unload_minutes=10)
        builds: list[object] = []
        monkeypatch.setattr(
            state, "build_inner_backend", lambda cfg: (builds.append(cfg), fake_backend)[1]
        )
        self._post(client)
        state.last_used -= 11 * 60

        # when
        unloaded = state.unload_if_idle()
        info = client.get("/v1/info").json()
        health = client.get("/healthz").json()
        response = self._post(client)

        # then
        assert unloaded is True
        assert (info["backend"], info["model"]) == ("fake-backend", "fake-v1")
        assert (health["backend"], health["model"]) == ("fake-backend", "fake-v1")
        assert response.status_code == 200
        assert response.json()["text"] == "transcribed text"
        assert len(builds) == 2

    def test_a_request_restarts_the_idle_clock(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given — loaded long ago, but a request has just finished
        wire_backend(fake_backend, idle_unload_minutes=10)
        state.get_backend()
        state.last_used -= 11 * 60
        self._post(client)

        # when
        unloaded = state.unload_if_idle()

        # then
        assert unloaded is False
        assert state.backend is fake_backend


# ── VAD pre-pass integration ─────────────────────────────────────────────────


class TestTranscribeWithVad:
    """``trim_silence`` is faked, so no audio file or Silero model is needed."""

    def _post(self, client: TestClient, payload: bytes = b"\x00\x01"):
        return client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", payload, "application/octet-stream")},
        )

    def test_vad_disabled_does_not_invoke_trim_silence(
        self,
        client: TestClient,
        fake_backend,
        wire_backend,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # given
        wire_backend(fake_backend, vad_enabled=False)
        called = {"n": 0}
        monkeypatch.setattr(
            routes_module,
            "trim_silence",
            lambda *_a, **_kw: called.update(n=called["n"] + 1) or (None, 0),
        )

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        assert response.json()["vad_trimmed_ms"] is None
        assert called["n"] == 0

    def test_vad_enabled_populates_trimmed_ms(
        self,
        client: TestClient,
        fake_backend,
        wire_backend,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # given — return a fresh fake trimmed wav so the route uses it as input
        fake_trim = tmp_path / "trimmed.wav"
        fake_trim.write_bytes(b"WAV-stub")
        monkeypatch.setattr(routes_module, "trim_silence", lambda _path, _cfg: (fake_trim, 420))
        wire_backend(fake_backend, vad_enabled=True)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "transcribed text"
        assert body["vad_trimmed_ms"] == 420
        # The backend was invoked with the TRIMMED path, not the raw upload.
        called_path, _bias, _prompt = fake_backend.calls[0]
        assert called_path == fake_trim

    def test_vad_all_silence_short_circuits_with_filtered_reason(
        self,
        client: TestClient,
        fake_backend,
        wire_backend,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # given
        monkeypatch.setattr(routes_module, "trim_silence", lambda *_a, **_kw: None)
        wire_backend(fake_backend, vad_enabled=True)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200
        body = response.json()
        assert body["text"] is None
        assert body["filtered_reason"] == "silence"
        # Whisper was never invoked.
        assert len(fake_backend.calls) == 0
        # Counter still increments — a "no speech" outcome is still a request.
        assert state.request_count == 1

    def test_vad_failure_falls_through_to_raw_audio(
        self,
        client: TestClient,
        fake_backend,
        wire_backend,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # given — VAD raises (e.g. corrupt audio); route should not 500
        def boom(*_a, **_kw):
            raise RuntimeError("ffmpeg exploded")

        monkeypatch.setattr(routes_module, "trim_silence", boom)
        wire_backend(fake_backend, vad_enabled=True)

        # when
        response = self._post(client)

        # then — transcription still succeeded against the raw upload
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "transcribed text"
        # 0 is what the route reports when the VAD failed.
        assert body["vad_trimmed_ms"] == 0
        assert len(fake_backend.calls) == 1

    async def test_vad_runs_for_one_request_at_a_time(
        self, fake_backend, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — the Silero model is shared and keeps state between
        # calls, so two requests must never be inside the VAD together
        wire_backend(fake_backend, vad_enabled=True)
        monkeypatch.setattr(state, "inference_semaphore", asyncio.Semaphore(1))
        monkeypatch.setattr(state, "lock", asyncio.Lock())
        guard = threading.Lock()
        running = {"now": 0, "peak": 0}

        def slow_vad(_path, _cfg):
            with guard:
                running["now"] += 1
                running["peak"] = max(running["peak"], running["now"])
            time.sleep(0.1)
            with guard:
                running["now"] -= 1
            return None

        monkeypatch.setattr(routes_module, "trim_silence", slow_vad)
        transport = httpx.ASGITransport(app=app)

        # when — three uploads at once
        async with httpx.AsyncClient(transport=transport, base_url="http://sidecar") as http:
            responses = await asyncio.gather(
                *(
                    http.post(
                        "/v1/transcribe",
                        files={"file": ("voice.opus", b"\x00\x01", "application/octet-stream")},
                    )
                    for _ in range(3)
                )
            )

        # then
        assert [r.status_code for r in responses] == [200, 200, 200]
        assert running["peak"] == 1


# ── /v1/transcribe: upload size ──────────────────────────────────────────────


class _HashingBackend:
    """Backend that records size and digest of its input; the tempfile is
    gone by the time the response returns."""

    name = "hashing-backend"
    model_id = "fake-v1"
    language = None

    def __init__(self) -> None:
        self.seen: list[tuple[int, str]] = []

    def transcribe(self, audio_path: Path, bias, initial_prompt=None) -> str | None:  # noqa: ARG002
        data = audio_path.read_bytes()
        self.seen.append((len(data), hashlib.sha256(data).hexdigest()))
        return "ok"


def _multipart_stream(payload: bytes, boundary: str, piece: int = 64 * 1024) -> Iterator[bytes]:
    """A multipart body as a generator, so the client sends it chunked
    (no ``Content-Length``) — the way a streaming uploader would."""
    yield (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="voice.opus"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    for start in range(0, len(payload), piece):
        yield payload[start : start + piece]
    yield f"\r\n--{boundary}--\r\n".encode()


_LIMIT_1_MB_DETAIL = "Upload exceeds the 1 MiB limit (transcription_server.max_upload_mb)"


class TestTranscribeUploadSize:
    def test_upload_larger_than_one_chunk_reaches_backend_intact(
        self, client: TestClient, wire_backend
    ) -> None:
        # given — 2.5 chunks, so the copy loop runs more than once and
        # ends on a partial chunk
        backend = _HashingBackend()
        wire_backend(backend)
        size = int(routes_module._UPLOAD_CHUNK_BYTES * 2.5)
        payload = bytes(range(256)) * (size // 256)

        # when
        response = client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", payload, "application/octet-stream")},
        )

        # then
        assert response.status_code == 200
        assert backend.seen == [(len(payload), hashlib.sha256(payload).hexdigest())]

    def test_upload_above_limit_returns_413_without_calling_backend(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend, max_upload_mb=1)
        payload = b"\x00" * (1024 * 1024 + 1)

        # when
        response = client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", payload, "application/octet-stream")},
        )

        # then
        assert response.status_code == 413
        assert response.json() == {"detail": _LIMIT_1_MB_DETAIL}
        assert fake_backend.calls == []
        assert state.request_count == 0

    def test_chunked_upload_above_limit_returns_413(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given — no Content-Length to check up front; the limit has to
        # trip while the body is streaming in
        wire_backend(fake_backend, max_upload_mb=1)
        boundary = "test-boundary"
        body = _multipart_stream(b"\x00" * (2 * 1024 * 1024), boundary)

        # when
        response = client.post(
            "/v1/transcribe",
            content=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

        # then
        assert "content-length" not in response.request.headers
        assert response.status_code == 413
        assert response.json() == {"detail": _LIMIT_1_MB_DETAIL}
        assert state.request_count == 0
        assert fake_backend.calls == []

    def test_chunked_upload_below_limit_is_transcribed(
        self, client: TestClient, wire_backend
    ) -> None:
        # given
        backend = _HashingBackend()
        wire_backend(backend, max_upload_mb=1)
        payload = b"\x07" * (512 * 1024)
        boundary = "test-boundary"

        # when
        response = client.post(
            "/v1/transcribe",
            content=_multipart_stream(payload, boundary),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

        # then
        assert response.status_code == 200
        assert backend.seen == [(len(payload), hashlib.sha256(payload).hexdigest())]

    def test_limit_does_not_apply_to_requests_without_a_body(self, client: TestClient) -> None:
        # given — no config wired at all: a GET must not even look up the limit

        # when
        response = client.get("/healthz")

        # then
        assert response.status_code == 200


# ── API token ────────────────────────────────────────────────────────────────


class TestApiToken:
    def _post(self, client: TestClient, **headers: str):
        return client.post(
            "/v1/transcribe",
            files={"file": ("voice.opus", b"\x00\x01", "application/octet-stream")},
            headers=headers,
        )

    def test_without_a_configured_token_requests_pass(
        self, client: TestClient, fake_backend, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        monkeypatch.delenv("WHISPER_SIDECAR_TOKEN", raising=False)
        wire_backend(fake_backend)

        # when
        response = self._post(client)

        # then
        assert response.status_code == 200

    def test_request_without_token_is_refused_before_the_backend_runs(
        self, client: TestClient, fake_backend, wire_backend
    ) -> None:
        # given
        wire_backend(fake_backend, api_token="s3cret")

        # when
        response = self._post(client)

        # then
        assert response.status_code == 401
        assert response.json() == {"detail": "Missing or wrong API token"}
        assert response.headers["www-authenticate"] == "Bearer"
        assert fake_backend.calls == []
        assert state.request_count == 0

    @pytest.mark.parametrize(
        "authorization",
        ["Bearer wrong", "Bearer s3cret-and-more", "Bearer", "Basic s3cret", "s3cret"],
    )
    def test_wrong_token_is_refused(
        self, client: TestClient, fake_backend, wire_backend, authorization: str
    ) -> None:
        # given
        wire_backend(fake_backend, api_token="s3cret")

        # when
        response = self._post(client, Authorization=authorization)

        # then
        assert response.status_code == 401
        assert fake_backend.calls == []

    def test_right_token_is_accepted(self, client: TestClient, fake_backend, wire_backend) -> None:
        # given
        wire_backend(fake_backend, api_token="s3cret")

        # when
        response = self._post(client, Authorization="Bearer s3cret")

        # then
        assert response.status_code == 200
        assert response.json()["text"] == "transcribed text"

    def test_info_needs_the_token_too(self, client: TestClient, fake_backend, wire_backend) -> None:
        # given — /v1/info lists the bias names from the config
        wire_backend(fake_backend, api_token="s3cret", bias_names=("Anna",))

        # when
        refused = client.get("/v1/info")
        accepted = client.get("/v1/info", headers={"Authorization": "bearer s3cret"})

        # then
        assert refused.status_code == 401
        assert "Anna" not in refused.text
        assert accepted.status_code == 200

    @pytest.mark.parametrize("path", ["/healthz", "/docs", "/openapi.json"])
    def test_health_probe_and_docs_stay_open(
        self, client: TestClient, fake_backend, wire_backend, path: str
    ) -> None:
        # given
        wire_backend(fake_backend, api_token="s3cret")

        # when
        response = client.get(path)

        # then
        assert response.status_code == 200

    def test_token_from_environment_applies_when_config_has_none(
        self, client: TestClient, fake_backend, wire_backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        monkeypatch.setenv("WHISPER_SIDECAR_TOKEN", "from-env")
        wire_backend(fake_backend)

        # when
        refused = self._post(client)
        accepted = self._post(client, Authorization="Bearer from-env")

        # then
        assert refused.status_code == 401
        assert accepted.status_code == 200

    def test_openapi_schema_declares_the_token(self, client: TestClient) -> None:
        # given / when
        schema = client.get("/openapi.json").json()

        # then — /docs offers a field for it
        assert schema["paths"]["/v1/transcribe"]["post"]["security"] == [{"HTTPBearer": []}]
        assert schema["paths"]["/v1/info"]["get"]["security"] == [{"HTTPBearer": []}]
        assert "security" not in schema["paths"]["/healthz"]["get"]

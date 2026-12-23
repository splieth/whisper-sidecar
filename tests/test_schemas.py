"""Tests for the response models: required fields and constraints."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from whisper_sidecar.schemas import (
    BiasConfig,
    ErrorResponse,
    HealthResponse,
    InfoResponse,
    TranscribeResponse,
)


class TestHealthResponse:
    def test_minimal_payload_defaults_status_to_ok(self) -> None:
        # given / when
        response = HealthResponse()

        # then
        assert response.status == "ok"
        assert response.backend is None
        assert response.model is None

    def test_populated_payload_round_trips(self) -> None:
        # given
        response = HealthResponse(backend="mlx-whisper", model="large-v3")

        # then
        assert response.backend == "mlx-whisper"
        assert response.model == "large-v3"

    def test_status_must_be_literal_ok(self) -> None:
        # given / when / then
        with pytest.raises(ValidationError):
            HealthResponse(status="degraded")  # type: ignore[arg-type]


class TestBiasConfig:
    def test_defaults_to_empty_lists(self) -> None:
        # given / when
        cfg = BiasConfig()

        # then
        assert cfg.names == []
        assert cfg.words == []

    def test_accepts_populated_lists(self) -> None:
        # given
        cfg = BiasConfig(names=["Anna"], words=["Tagebuch"])

        # then
        assert cfg.names == ["Anna"]
        assert cfg.words == ["Tagebuch"]


class TestInfoResponse:
    def _full_payload(self, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "configured_backend": "mlx-whisper",
            "bias": BiasConfig(),
            "openai": {"available": False, "model": "whisper-1"},
            "uptime_seconds": 10,
            "request_count": 0,
        }
        base.update(overrides)
        return base

    def test_required_fields_must_be_present(self) -> None:
        # given an empty dict — every required field is missing

        # when / then
        with pytest.raises(ValidationError):
            InfoResponse()  # type: ignore[call-arg]

    def test_negative_uptime_rejected(self) -> None:
        # given
        payload = self._full_payload(uptime_seconds=-1)

        # when / then
        with pytest.raises(ValidationError):
            InfoResponse(**payload)  # type: ignore[arg-type]

    def test_negative_request_count_rejected(self) -> None:
        # given
        payload = self._full_payload(request_count=-1)

        # when / then
        with pytest.raises(ValidationError):
            InfoResponse(**payload)  # type: ignore[arg-type]

    def test_full_payload_accepted(self) -> None:
        # given
        payload = self._full_payload(backend="mlx-whisper", model="large-v3", language="de")

        # when
        response = InfoResponse(**payload)  # type: ignore[arg-type]

        # then
        assert response.configured_backend == "mlx-whisper"
        assert response.language == "de"


class TestTranscribeResponse:
    def test_accepts_string_text(self) -> None:
        # given / when
        response = TranscribeResponse(text="hallo", duration_ms=12)

        # then
        assert response.text == "hallo"
        assert response.filtered_reason is None

    def test_accepts_null_text(self) -> None:
        # given / when — the hallucination filter signals "rejected" via null text
        response = TranscribeResponse(text=None, duration_ms=12, filtered_reason="blocklist")

        # then
        assert response.text is None
        assert response.filtered_reason == "blocklist"

    def test_negative_duration_rejected(self) -> None:
        # given / when / then
        with pytest.raises(ValidationError):
            TranscribeResponse(text="x", duration_ms=-1)

    def test_vad_trimmed_ms_accepts_null_and_int(self) -> None:
        # given / when
        with_null = TranscribeResponse(text="ok", duration_ms=10, vad_trimmed_ms=None)
        with_int = TranscribeResponse(text="ok", duration_ms=10, vad_trimmed_ms=420)

        # then
        assert with_null.vad_trimmed_ms is None
        assert with_int.vad_trimmed_ms == 420

    def test_vad_trimmed_ms_rejects_negative(self) -> None:
        # given / when / then
        with pytest.raises(ValidationError):
            TranscribeResponse(text="ok", duration_ms=10, vad_trimmed_ms=-1)


class TestErrorResponse:
    def test_detail_required(self) -> None:
        # given / when / then
        with pytest.raises(ValidationError):
            ErrorResponse()  # type: ignore[call-arg]

    def test_detail_round_trips(self) -> None:
        # given
        err = ErrorResponse(detail="boom")

        # then
        assert err.detail == "boom"

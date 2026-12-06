"""Tests for ``python -m whisper_sidecar`` entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from whisper_sidecar import __main__ as main_mod


class TestMain:
    def test_uvicorn_run_called_with_configured_host_and_port(
        self, monkeypatch: pytest.MonkeyPatch, make_config
    ) -> None:
        # given
        captured: dict[str, Any] = {}

        def fake_run(app: str, **kwargs: Any) -> None:
            captured["app"] = app
            captured.update(kwargs)

        config = make_config()
        config.transcription_server.bind_host = "0.0.0.0"
        config.transcription_server.bind_port = 8000
        monkeypatch.setattr(main_mod, "load_config", lambda: config)
        monkeypatch.setattr(main_mod.uvicorn, "run", fake_run)

        # when
        main_mod.main()

        # then
        assert captured["app"] == "whisper_sidecar.app:app"
        assert captured["host"] == "0.0.0.0"
        assert captured["port"] == 8000

    def test_missing_config_exits_with_code_2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # given
        def fake_load() -> None:
            raise FileNotFoundError("config.yaml not found")

        monkeypatch.setattr(main_mod, "load_config", fake_load)

        # when / then
        with pytest.raises(SystemExit) as excinfo:
            main_mod.main()
        assert excinfo.value.code == 2

    def test_invalid_config_exits_with_code_2(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # given
        def fake_load() -> None:
            raise ValueError("transcription.backend: unknown value")

        monkeypatch.setattr(main_mod, "load_config", fake_load)

        # when / then — a one-line message, not a traceback
        with pytest.raises(SystemExit) as excinfo:
            main_mod.main()
        assert excinfo.value.code == 2
        assert capsys.readouterr().err == "Invalid config: transcription.backend: unknown value\n"


class TestEmptyOversizedLog:
    """The sidecar empties a launchd log file at startup once it is too large."""

    def test_oversized_log_is_emptied_and_stays_writable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — opened for append, the way launchd hands it over
        monkeypatch.setattr(main_mod, "MAX_LOG_BYTES", 100)
        log = tmp_path / "sidecar.err.log"
        log.write_text("x" * 101)

        # when
        with open(log, "a") as stream:
            main_mod._empty_oversized_log(stream)
            stream.write("first line after startup\n")

        # then
        assert log.read_text() == "first line after startup\n"

    def test_log_within_the_limit_is_left_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        monkeypatch.setattr(main_mod, "MAX_LOG_BYTES", 100)
        log = tmp_path / "sidecar.err.log"
        log.write_text("x" * 100)

        # when
        with open(log, "a") as stream:
            main_mod._empty_oversized_log(stream)

        # then
        assert log.read_text() == "x" * 100

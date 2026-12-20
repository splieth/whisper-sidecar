"""Tests for the config models and ``load_config()``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from whisper_sidecar.config import Config, ServerConfig, TranscriptionConfig, load_config

_MINIMAL_YAML = "transcription:\n  backend: disabled\n"


class TestLoadConfig:
    def test_env_var_loads_named_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        cfg_file = tmp_path / "custom.yaml"
        cfg_file.write_text(_MINIMAL_YAML)
        monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(cfg_file))

        # when
        config = load_config()

        # then
        assert config.transcription.backend == "disabled"

    def test_walk_up_finds_config_in_git_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — a tiny repo skeleton with config.yaml at the root + a nested cwd
        (tmp_path / ".git").mkdir()
        (tmp_path / "config.yaml").write_text(_MINIMAL_YAML)
        nested = tmp_path / "subdir" / "deeper"
        nested.mkdir(parents=True)
        monkeypatch.delenv("WHISPER_SIDECAR_CONFIG", raising=False)
        monkeypatch.chdir(nested)

        # when
        config = load_config()

        # then
        assert config.transcription.backend == "disabled"

    def test_no_config_anywhere_raises_filenotfounderror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — a cwd with no config.yaml and no .git ancestor
        isolated = tmp_path / "nothing-here"
        isolated.mkdir()
        monkeypatch.delenv("WHISPER_SIDECAR_CONFIG", raising=False)
        monkeypatch.chdir(isolated)

        # when / then
        with pytest.raises(FileNotFoundError, match="config.yaml"):
            load_config()

    def test_env_path_takes_precedence_over_cwd_walk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — one config at the env path, another in cwd
        env_cfg = tmp_path / "env.yaml"
        env_cfg.write_text(_MINIMAL_YAML)
        cwd_dir = tmp_path / "cwd"
        cwd_dir.mkdir()
        (cwd_dir / "config.yaml").write_text("transcription:\n  backend: mlx-whisper\n")
        (cwd_dir / ".git").mkdir()
        monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(env_cfg))
        monkeypatch.chdir(cwd_dir)

        # when
        config = load_config()

        # then
        assert config.transcription.backend == "disabled"


class TestServerConfig:
    def test_upload_limit_defaults_to_100_mb(self) -> None:
        assert ServerConfig().max_upload_mb == 100

    @pytest.mark.parametrize("value", [0, -1])
    def test_upload_limit_must_be_positive(self, value: int) -> None:
        with pytest.raises(ValidationError):
            ServerConfig(max_upload_mb=value)

    def test_upload_limit_is_read_from_yaml(self, tmp_path: Path) -> None:
        # given
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("transcription_server:\n  max_upload_mb: 25\n")

        # when
        config = Config.load(cfg_file)

        # then
        assert config.transcription_server.max_upload_mb == 25

    def test_idle_unload_is_off_by_default(self) -> None:
        assert ServerConfig().idle_unload_minutes == 0

    def test_idle_unload_must_not_be_negative(self) -> None:
        with pytest.raises(ValidationError):
            ServerConfig(idle_unload_minutes=-1)

    def test_idle_unload_is_read_from_yaml(self, tmp_path: Path) -> None:
        # given
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("transcription_server:\n  idle_unload_minutes: 0.5\n")

        # when
        config = Config.load(cfg_file)

        # then
        assert config.transcription_server.idle_unload_minutes == 0.5


class TestConfigValidation:
    def test_unknown_backend_is_rejected(self) -> None:
        # given / when / then — a typo must fail when the file is read,
        # not when the first request arrives
        with pytest.raises(ValidationError, match="backend"):
            TranscriptionConfig(backend="faster_whisper")  # type: ignore[arg-type]

    def test_file_without_a_mapping_is_rejected(self, tmp_path: Path) -> None:
        # given
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("- just\n- a list\n")

        # when / then
        with pytest.raises(ValueError, match="mapping"):
            Config.load(cfg_file)


class TestConfigReload:
    """``load_config()`` runs on every request."""

    def _write(self, path: Path, port: int, mtime: int) -> None:
        path.write_text(f"transcription_server:\n  bind_port: {port}\n")
        # Set the timestamp by hand: two writes within one test can land
        # on the same mtime.
        os.utime(path, ns=(mtime, mtime))

    def test_unchanged_file_is_parsed_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        cfg_file = tmp_path / "config.yaml"
        self._write(cfg_file, 7001, mtime=1_000_000_000)
        monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(cfg_file))

        # when
        first = load_config()
        second = load_config()

        # then
        assert second is first

    def test_changed_file_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        cfg_file = tmp_path / "config.yaml"
        self._write(cfg_file, 7001, mtime=1_000_000_000)
        monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(cfg_file))
        assert load_config().transcription_server.bind_port == 7001

        # when
        self._write(cfg_file, 7002, mtime=2_000_000_000)

        # then
        assert load_config().transcription_server.bind_port == 7002

    def test_broken_edit_keeps_the_last_good_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # given — a running sidecar whose config file is saved half-written
        cfg_file = tmp_path / "config.yaml"
        self._write(cfg_file, 7001, mtime=1_000_000_000)
        monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(cfg_file))
        good = load_config()
        cfg_file.write_text("transcription_server: [unclosed\n")

        # when
        with caplog.at_level("WARNING"):
            during_first = load_config()
            during_second = load_config()

        # then — still serving the old config, and saying so once
        assert during_first is good and during_second is good
        assert caplog.text.count("keeping the last good one") == 1

        # and the repaired file is picked up again
        self._write(cfg_file, 7003, mtime=3_000_000_000)
        assert load_config().transcription_server.bind_port == 7003

    def test_broken_file_at_startup_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given — nothing loaded yet, so there is nothing to fall back to
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("transcription:\n  backend: nope\n")
        monkeypatch.setenv("WHISPER_SIDECAR_CONFIG", str(cfg_file))

        # when / then
        with pytest.raises(ValidationError, match="backend"):
            load_config()

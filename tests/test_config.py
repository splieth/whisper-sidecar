"""Tests for the config models and ``load_config()``."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from whisper_sidecar.config import Config, ServerConfig, load_config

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

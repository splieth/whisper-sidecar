"""Tests for the sidecar's config-locator.

``load_config()`` honours ``CHRONICLE_CONFIG_PATH``, otherwise walks
up from cwd looking for ``config.yaml`` next to a ``.git`` directory.
Tests use ``monkeypatch.setenv`` + ``monkeypatch.chdir`` to drive
both branches without touching the real filesystem.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from chronicle_transcription.config import load_config

_MINIMAL_YAML = (
    "transcription:\n"
    "  backend: disabled\n"
)


class TestLoadConfig:
    def test_env_var_loads_named_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # given
        cfg_file = tmp_path / "custom.yaml"
        cfg_file.write_text(_MINIMAL_YAML)
        monkeypatch.setenv("CHRONICLE_CONFIG_PATH", str(cfg_file))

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
        monkeypatch.delenv("CHRONICLE_CONFIG_PATH", raising=False)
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
        monkeypatch.delenv("CHRONICLE_CONFIG_PATH", raising=False)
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
        (cwd_dir / "config.yaml").write_text(
            "transcription:\n  backend: mlx-whisper\n"
        )
        (cwd_dir / ".git").mkdir()
        monkeypatch.setenv("CHRONICLE_CONFIG_PATH", str(env_cfg))
        monkeypatch.chdir(cwd_dir)

        # when
        config = load_config()

        # then
        assert config.transcription.backend == "disabled"

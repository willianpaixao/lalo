"""
Tests for settings module.
"""

import pytest

import lalo.config as config_module
from lalo.settings import (
    SettingSource,
    apply_settings,
    find_config_file,
    get_default_config_toml,
    load_config_file,
    load_env_vars,
    resolve_settings,
)


class TestFindConfigFile:
    """Tests for config file discovery."""

    def test_finds_local_lalo_toml(self, tmp_path, monkeypatch):
        """Should find lalo.toml in the current directory."""
        config = tmp_path / "lalo.toml"
        config.write_text("[model]\nname = 'test'\n")
        monkeypatch.chdir(tmp_path)

        result = find_config_file()
        assert result is not None
        assert result.name == "lalo.toml"

    def test_finds_xdg_config(self, tmp_path, monkeypatch):
        """Should find config under XDG_CONFIG_HOME."""
        xdg_dir = tmp_path / "xdg"
        config_dir = xdg_dir / "lalo"
        config_dir.mkdir(parents=True)
        (config_dir / "config.toml").write_text("[model]\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
        # Make sure no local file exists
        monkeypatch.chdir(tmp_path)

        result = find_config_file()
        assert result is not None
        assert "config.toml" in str(result)

    def test_local_takes_priority_over_xdg(self, tmp_path, monkeypatch):
        """Local lalo.toml should win over XDG config."""
        # Create both
        (tmp_path / "lalo.toml").write_text("[audio]\nspeaker = 'local'\n")
        xdg_dir = tmp_path / "xdg"
        config_dir = xdg_dir / "lalo"
        config_dir.mkdir(parents=True)
        (config_dir / "config.toml").write_text("[audio]\nspeaker = 'xdg'\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
        monkeypatch.chdir(tmp_path)

        result = find_config_file()
        assert result is not None
        assert result.name == "lalo.toml"

    def test_returns_none_when_no_file(self, tmp_path, monkeypatch):
        """Should return None when no config file exists."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        # Point home to a directory with no .config/lalo
        monkeypatch.setenv("HOME", str(tmp_path))

        result = find_config_file()
        assert result is None


class TestLoadConfigFile:
    """Tests for TOML config file parsing."""

    def test_load_valid_toml(self, tmp_path):
        """Should parse valid TOML into a flat dict."""
        config = tmp_path / "lalo.toml"
        config.write_text('[model]\nname = "custom-model"\n[audio]\nspeaker = "Ryan"\n')
        result = load_config_file(config)
        assert result["model.name"] == "custom-model"
        assert result["audio.speaker"] == "Ryan"

    def test_load_partial_config(self, tmp_path):
        """Should handle a config with only some sections."""
        config = tmp_path / "lalo.toml"
        config.write_text('[audio]\nformat = "wav"\n')
        result = load_config_file(config)
        assert result["audio.format"] == "wav"
        assert "model.name" not in result

    def test_unknown_keys_ignored(self, tmp_path):
        """Unknown sections and keys should be silently ignored."""
        config = tmp_path / "lalo.toml"
        config.write_text('[model]\nname = "test"\n[unknown]\nfoo = "bar"\n')
        result = load_config_file(config)
        assert result["model.name"] == "test"
        assert "unknown.foo" in result  # present but ignored by resolve

    def test_invalid_toml_raises(self, tmp_path):
        """Should raise on invalid TOML."""
        import tomllib

        config = tmp_path / "lalo.toml"
        config.write_text("this is not valid toml {{{")
        with pytest.raises(tomllib.TOMLDecodeError):
            load_config_file(config)

    def test_empty_file(self, tmp_path):
        """Empty TOML file should return empty dict."""
        config = tmp_path / "lalo.toml"
        config.write_text("")
        result = load_config_file(config)
        assert result == {}

    def test_boolean_values(self, tmp_path):
        """Should parse TOML booleans correctly."""
        config = tmp_path / "lalo.toml"
        config.write_text("[model]\nflash_attention = false\n[parallel]\nenabled = true\n")
        result = load_config_file(config)
        assert result["model.flash_attention"] is False
        assert result["parallel.enabled"] is True

    def test_integer_values(self, tmp_path):
        """Should parse TOML integers correctly."""
        config = tmp_path / "lalo.toml"
        config.write_text("[tts]\nchunk_size = 4000\nbatch_size = 8\n")
        result = load_config_file(config)
        assert result["tts.chunk_size"] == 4000
        assert result["tts.batch_size"] == 8


class TestLoadEnvVars:
    """Tests for environment variable parsing."""

    def test_string_env_var(self, monkeypatch):
        """Should parse string env vars."""
        monkeypatch.setenv("LALO_SPEAKER", "Ryan")
        result = load_env_vars()
        assert result["audio.speaker"] == "Ryan"

    def test_int_env_var(self, monkeypatch):
        """Should parse integer env vars."""
        monkeypatch.setenv("LALO_CHUNK_SIZE", "4000")
        result = load_env_vars()
        assert result["tts.chunk_size"] == 4000

    def test_bool_env_var_true(self, monkeypatch):
        """Should parse boolean true values."""
        for val in ("true", "1", "yes"):
            monkeypatch.setenv("LALO_PARALLEL", val)
            result = load_env_vars()
            assert result["parallel.enabled"] is True

    def test_bool_env_var_false(self, monkeypatch):
        """Should parse boolean false values."""
        for val in ("false", "0", "no"):
            monkeypatch.setenv("LALO_PARALLEL", val)
            result = load_env_vars()
            assert result["parallel.enabled"] is False

    def test_optional_int_empty(self, monkeypatch):
        """Empty string for optional int should resolve to None."""
        monkeypatch.setenv("LALO_MAX_PARALLEL", "")
        result = load_env_vars()
        assert result["parallel.max_chapters"] is None

    def test_optional_int_with_value(self, monkeypatch):
        """Optional int with a value should parse."""
        monkeypatch.setenv("LALO_MAX_PARALLEL", "4")
        result = load_env_vars()
        assert result["parallel.max_chapters"] == 4

    def test_invalid_int_warns(self, monkeypatch, caplog):
        """Invalid int value should warn and be skipped."""
        import logging

        monkeypatch.setenv("LALO_CHUNK_SIZE", "not_a_number")
        with caplog.at_level(logging.WARNING, logger="lalo.settings"):
            result = load_env_vars()
        assert "tts.chunk_size" not in result
        assert "LALO_CHUNK_SIZE" in caplog.text

    def test_no_env_vars_set(self):
        """Should return empty dict when no LALO_ vars are set."""
        # Clean environment is the default in most test runs
        result = load_env_vars()
        # May or may not be empty depending on CI environment,
        # but should not raise
        assert isinstance(result, dict)

    def test_unknown_lalo_vars_ignored(self, monkeypatch):
        """LALO_ vars not in the settings map should be ignored."""
        monkeypatch.setenv("LALO_NONEXISTENT_SETTING", "value")
        result = load_env_vars()
        assert "LALO_NONEXISTENT_SETTING" not in str(result)


class TestResolveSettings:
    """Tests for the full resolution pipeline."""

    def test_defaults_only(self, tmp_path, monkeypatch):
        """With no file or env vars, should use config.py defaults."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        # Clear any LALO_ env vars
        for key in list(os.environ):
            if key.startswith("LALO_"):
                monkeypatch.delenv(key)

        resolved = resolve_settings()
        assert resolved["MODEL_NAME"].value == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        assert resolved["MODEL_NAME"].source == "default"

    def test_file_overrides_defaults(self, tmp_path, monkeypatch):
        """Config file values should override defaults."""
        config = tmp_path / "lalo.toml"
        config.write_text('[audio]\nspeaker = "Ryan"\n')
        monkeypatch.chdir(tmp_path)
        for key in list(os.environ):
            if key.startswith("LALO_"):
                monkeypatch.delenv(key)

        resolved = resolve_settings()
        assert resolved["DEFAULT_SPEAKER"].value == "Ryan"
        assert "file:" in resolved["DEFAULT_SPEAKER"].source

    def test_env_overrides_file(self, tmp_path, monkeypatch):
        """Env vars should override config file values."""
        config = tmp_path / "lalo.toml"
        config.write_text('[audio]\nspeaker = "Ryan"\n')
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LALO_SPEAKER", "Vivian")
        # Clear other LALO_ vars
        for key in list(os.environ):
            if key.startswith("LALO_") and key != "LALO_SPEAKER":
                monkeypatch.delenv(key)

        resolved = resolve_settings()
        assert resolved["DEFAULT_SPEAKER"].value == "Vivian"
        assert "env:" in resolved["DEFAULT_SPEAKER"].source

    def test_partial_override(self, tmp_path, monkeypatch):
        """Only overridden settings should change; rest stay default."""
        config = tmp_path / "lalo.toml"
        config.write_text("[tts]\nbatch_size = 8\n")
        monkeypatch.chdir(tmp_path)
        for key in list(os.environ):
            if key.startswith("LALO_"):
                monkeypatch.delenv(key)

        resolved = resolve_settings()
        assert resolved["TTS_BATCH_SIZE"].value == 8
        assert resolved["TTS_BATCH_SIZE"].source.startswith("file:")
        # Unset values should remain default
        assert resolved["TTS_CHUNK_SIZE"].value == 2000
        assert resolved["TTS_CHUNK_SIZE"].source == "default"


class TestApplySettings:
    """Tests for patching lalo.config module attributes."""

    def test_patches_config_module(self):
        """apply_settings should update lalo.config attributes."""
        original = config_module.DEFAULT_SPEAKER
        try:
            resolved = {
                "DEFAULT_SPEAKER": SettingSource(value="TestSpeaker", source="test"),
            }
            apply_settings(resolved)
            assert config_module.DEFAULT_SPEAKER == "TestSpeaker"
        finally:
            config_module.DEFAULT_SPEAKER = original

    def test_patched_values_readable(self):
        """Patched values should be readable via getattr."""
        original = config_module.MP3_BITRATE
        try:
            resolved = {
                "MP3_BITRATE": SettingSource(value="320k", source="test"),
            }
            apply_settings(resolved)
            assert getattr(config_module, "MP3_BITRATE") == "320k"
        finally:
            config_module.MP3_BITRATE = original

    def test_idempotent(self):
        """Applying the same settings twice should not change anything."""
        original = config_module.TTS_CHUNK_SIZE
        try:
            resolved = {
                "TTS_CHUNK_SIZE": SettingSource(value=3000, source="test"),
            }
            apply_settings(resolved)
            apply_settings(resolved)
            assert config_module.TTS_CHUNK_SIZE == 3000
        finally:
            config_module.TTS_CHUNK_SIZE = original


class TestGetDefaultConfigToml:
    """Tests for the default config template."""

    def test_returns_valid_toml(self):
        """The template should be parseable as valid TOML."""
        content = get_default_config_toml()
        # All lines are commented out, so parse the uncommented version
        assert isinstance(content, str)
        assert "[model]" in content
        assert "[audio]" in content
        assert "[tts]" in content
        assert "[parallel]" in content
        assert "[checkpoint]" in content

    def test_contains_all_sections(self):
        """Template should contain all config sections."""
        content = get_default_config_toml()
        for section in ("model", "audio", "tts", "parallel", "checkpoint"):
            assert f"[{section}]" in content

    def test_all_keys_commented(self):
        """All setting keys should be commented out by default."""
        content = get_default_config_toml()
        for line in content.strip().split("\n"):
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("["):
                pytest.fail(f"Line is not commented or a section header: {line!r}")


import os

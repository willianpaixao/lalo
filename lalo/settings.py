"""
Runtime configuration resolution for Lalo.

Merges settings from three sources (highest priority wins):

1. **CLI flags** — handled by Click, not this module
2. **Environment variables** — ``LALO_*`` prefix
3. **Config file** — ``lalo.toml`` (local) or ``~/.config/lalo/config.toml``
4. **Defaults** — compile-time constants in ``lalo/config.py``

Call :func:`init_settings` once at startup (before other Lalo modules
are imported) to resolve settings and patch ``lalo.config`` so that
``from lalo.config import MODEL_NAME`` returns the resolved value.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

import structlog

import lalo.config as _config_module

logger = structlog.get_logger(__name__)

# When True, log events are queued in _deferred_logs instead of emitted, so a
# caller can run init_settings() before logging is configured and replay the
# events afterwards with flush_deferred_logs().
_defer_logs = False
_deferred_logs: list[tuple[str, str, dict[str, object]]] = []


def _log(level: str, event: str, **fields: object) -> None:
    """Emit a log event now, or queue it while logging is deferred."""
    if _defer_logs:
        _deferred_logs.append((level, event, fields))
    else:
        getattr(logger, level)(event, **fields)


def flush_deferred_logs() -> None:
    """Emit log events queued by ``init_settings(defer_logs=True)``."""
    while _deferred_logs:
        level, event, fields = _deferred_logs.pop(0)
        getattr(logger, level)(event, **fields)


# Maps TOML keys (section.key) to (config.py attribute, env var name, type).
# "type" is one of: str, int, float, bool, optional_str, optional_int,
# optional_str_list.
_SETTINGS_MAP: list[tuple[str, str, str, str]] = [
    # (toml_path,          config_attr,                    env_var,                type)
    # Model
    ("model.name", "MODEL_NAME", "LALO_MODEL_NAME", "str"),
    ("model.dtype", "MODEL_DTYPE", "LALO_MODEL_DTYPE", "str"),
    ("model.device", "MODEL_DEVICE", "LALO_MODEL_DEVICE", "str"),
    ("model.flash_attention", "USE_FLASH_ATTENTION", "LALO_FLASH_ATTENTION", "bool"),
    # Audio
    ("audio.speaker", "DEFAULT_SPEAKER", "LALO_SPEAKER", "str"),
    ("audio.language", "DEFAULT_LANGUAGE", "LALO_LANGUAGE", "str"),
    ("audio.format", "DEFAULT_FORMAT", "LALO_FORMAT", "str"),
    ("audio.sample_rate", "AUDIO_SAMPLE_RATE", "LALO_SAMPLE_RATE", "int"),
    ("audio.mp3_bitrate", "MP3_BITRATE", "LALO_MP3_BITRATE", "str"),
    ("audio.m4b_bitrate", "M4B_BITRATE", "LALO_M4B_BITRATE", "str"),
    # TTS
    ("tts.chunk_size", "TTS_CHUNK_SIZE", "LALO_CHUNK_SIZE", "int"),
    ("tts.batch_size", "TTS_BATCH_SIZE", "LALO_BATCH_SIZE", "int"),
    # Parallel
    ("parallel.enabled", "PARALLEL_PROCESSING_ENABLED", "LALO_PARALLEL", "bool"),
    ("parallel.max_chapters", "MAX_PARALLEL_CHAPTERS", "LALO_MAX_PARALLEL", "optional_int"),
    # Checkpoint
    ("checkpoint.enabled", "CHECKPOINT_ENABLED", "LALO_CHECKPOINT", "bool"),
    ("checkpoint.cache_dir", "CHECKPOINT_CACHE_DIR", "LALO_CACHE_DIR", "optional_str"),
    ("checkpoint.stale_days", "CHECKPOINT_STALE_DAYS", "LALO_STALE_DAYS", "int"),
]


@dataclass
class SettingSource:
    """Tracks where a resolved setting value came from."""

    value: object
    source: str  # "default", "file", "env"


def find_config_file() -> Path | None:
    """Search for a config file in standard locations.

    Search order:
    1. ``./lalo.toml`` (project-local)
    2. ``$XDG_CONFIG_HOME/lalo/config.toml``
    3. ``~/.config/lalo/config.toml``

    Returns:
        Path to the first config file found, or ``None``.
    """
    candidates = [Path("lalo.toml")]

    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        candidates.append(Path(xdg) / "lalo" / "config.toml")
    candidates.append(Path.home() / ".config" / "lalo" / "config.toml")

    for path in candidates:
        if path.is_file():
            return path
    return None


def load_config_file(path: Path) -> dict[str, object]:
    """Parse a TOML config file and return a flat dict.

    The dict is keyed by ``section.key`` strings matching
    ``_SETTINGS_MAP`` entries (e.g. ``"model.name"``).
    Unknown keys are silently ignored.

    Raises:
        tomllib.TOMLDecodeError: If the file contains invalid TOML.
    """
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    flat: dict[str, object] = {}
    for section_name, section_data in raw.items():
        if not isinstance(section_data, dict):
            continue
        for key, value in section_data.items():
            flat[f"{section_name}.{key}"] = value

    return flat


def _parse_bool(value: str) -> bool:
    """Parse a boolean from an environment variable string."""
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Cannot parse '{value}' as bool")


def _parse_env_value(raw: str, type_name: str) -> object:
    """Parse a raw env var string into the expected type."""
    if type_name == "str":
        return raw
    if type_name == "int":
        return int(raw)
    if type_name == "float":
        return float(raw)
    if type_name == "bool":
        return _parse_bool(raw)
    if type_name == "optional_str":
        return None if raw == "" else raw
    if type_name == "optional_int":
        return None if raw == "" else int(raw)
    return raw


def load_env_vars() -> dict[str, object]:
    """Read ``LALO_*`` environment variables and return parsed values.

    Returns a dict keyed by ``section.key`` (the TOML path), matching
    ``_SETTINGS_MAP``.  Variables that cannot be parsed are logged as
    warnings and skipped.
    """
    result: dict[str, object] = {}

    for toml_path, _config_attr, env_var, type_name in _SETTINGS_MAP:
        raw = os.environ.get(env_var)
        if raw is None:
            continue
        try:
            result[toml_path] = _parse_env_value(raw, type_name)
        except (ValueError, TypeError) as exc:
            _log(
                "warning",
                "Ignoring invalid env var",
                env_var=env_var,
                value=raw,
                error=str(exc),
            )

    return result


def resolve_settings() -> dict[str, SettingSource]:
    """Merge all configuration sources and return resolved values.

    Resolution order (highest priority wins):
    config.py defaults < config file < environment variables.

    CLI flags are applied later by Click and are not handled here.

    Returns:
        Dict keyed by config.py attribute name, values are
        :class:`SettingSource` instances.
    """
    resolved: dict[str, SettingSource] = {}

    # 1. Defaults from config.py
    for _toml_path, config_attr, _env_var, _type_name in _SETTINGS_MAP:
        default = getattr(_config_module, config_attr)
        resolved[config_attr] = SettingSource(value=default, source="default")

    # 2. Config file (overrides defaults)
    config_path = find_config_file()
    file_values: dict[str, object] = {}
    if config_path is not None:
        try:
            file_values = load_config_file(config_path)
            _log("info", "Config file loaded", path=str(config_path))
        except tomllib.TOMLDecodeError as exc:
            _log(
                "warning",
                "Invalid config file, using defaults",
                path=str(config_path),
                error=str(exc),
            )
        except OSError as exc:
            _log(
                "warning",
                "Cannot read config file, using defaults",
                path=str(config_path),
                error=str(exc),
            )

    for toml_path, config_attr, _env_var, _type_name in _SETTINGS_MAP:
        if toml_path in file_values:
            resolved[config_attr] = SettingSource(
                value=file_values[toml_path], source=f"file:{config_path}"
            )

    # 3. Environment variables (override file + defaults)
    env_values = load_env_vars()
    for toml_path, config_attr, env_var, _type_name in _SETTINGS_MAP:
        if toml_path in env_values:
            resolved[config_attr] = SettingSource(
                value=env_values[toml_path], source=f"env:{env_var}"
            )

    return resolved


def apply_settings(resolved: dict[str, SettingSource]) -> None:
    """Patch ``lalo.config`` module attributes with resolved values.

    After this call, any code that does
    ``from lalo.config import MODEL_NAME`` will get the resolved value.
    """
    for attr, setting in resolved.items():
        setattr(_config_module, attr, setting.value)


def init_settings(*, defer_logs: bool = False) -> dict[str, SettingSource]:
    """Find config, resolve all sources, and patch ``lalo.config``.

    This should be called once at program startup, before other Lalo
    modules read configuration constants.

    Args:
        defer_logs: Queue log events instead of emitting them, for callers
            that configure logging later. Emit them with
            :func:`flush_deferred_logs`.

    Returns:
        The resolved settings dict (useful for ``lalo config show``).
    """
    global _defer_logs
    _defer_logs = defer_logs
    try:
        resolved = resolve_settings()
    finally:
        _defer_logs = False
    apply_settings(resolved)
    return resolved


def get_default_config_toml() -> str:
    """Return a commented TOML template with all default settings."""
    return """\
# Lalo configuration file
# Place this at ./lalo.toml or ~/.config/lalo/config.toml
# CLI flags and LALO_* environment variables override these values.

[model]
# name = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
# dtype = "bfloat16"           # bfloat16, float16, float32
# device = "cuda:0"
# flash_attention = true

[audio]
# speaker = "Aiden"            # See: lalo speakers --list
# language = "Auto"            # Auto, English, Chinese, Japanese, ...
# format = "mp3"               # wav, mp3, m4b
# sample_rate = 24000
# mp3_bitrate = "192k"
# m4b_bitrate = "192k"

[tts]
# chunk_size = 2000            # Max characters per TTS chunk
# batch_size = 2               # Chunks processed in parallel on GPU

[parallel]
# enabled = true
# max_chapters = null           # null = auto-detect based on GPUs

[checkpoint]
# enabled = true
# cache_dir = null              # null = ~/.cache/lalo
# stale_days = 30
"""

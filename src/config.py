"""Load project defaults with optional YAML overrides."""

from pathlib import Path

import yaml


_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


def _read_mapping(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return config


def _deep_merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path) -> dict:
    """Load defaults and recursively merge the specified configuration."""
    path = Path(config_path)
    config = _read_mapping(_DEFAULT_CONFIG)
    if path.resolve() != _DEFAULT_CONFIG:
        _deep_merge(config, _read_mapping(path))
    return config

"""Load YAML configuration, with configs/default.yaml as the base."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def project_root() -> Path:
    packaged = Path(__file__).resolve().parents[2]
    if (packaged / "configs" / "default.yaml").is_file():
        return packaged
    cwd = Path.cwd()
    if (cwd / "configs" / "default.yaml").is_file():
        return cwd
    return packaged


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict:
    path = Path(path)
    default_path = project_root() / "configs" / "default.yaml"
    with default_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if path.resolve() != default_path.resolve():
        with path.open(encoding="utf-8") as handle:
            override = yaml.safe_load(handle) or {}
        if not isinstance(override, dict):
            raise ValueError(f"{path} must contain a YAML mapping.")
        config = deep_merge(config, override)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return config

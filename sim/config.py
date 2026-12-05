"""Config loading. Parameters live in config.yaml; an experiment's config names a base and the keys it changes."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """The config as a nested dict. `base: <file>` (relative to the config) is loaded first and merged under it."""
    path = Path(path or ROOT / "config.yaml")
    if not path.exists():                               # an experiment name: configs/<name>.yaml
        path = ROOT / "configs" / f"{path}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    return _merge(load_config(path.parent / base), cfg) if base else cfg


def _merge(base: dict, over: dict) -> dict:
    for key, value in over.items():
        base[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return base


def resolve(path: str | Path) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p

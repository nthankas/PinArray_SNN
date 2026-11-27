"""Config loading: the root config.yaml plus the MuJoCo settings under the key "mujoco"."""
from __future__ import annotations

from pathlib import Path

import yaml

from sim.config import load_config as load_root_config

MUJOCO_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def load_config(path: str | Path | None = None, mujoco_path: str | Path | None = None) -> dict:
    """Root config (unchanged) with mujoco_sim/config.yaml added as cfg["mujoco"]."""
    cfg = load_root_config(path)
    with open(mujoco_path or MUJOCO_CONFIG, "r", encoding="utf-8") as f:
        cfg["mujoco"] = yaml.safe_load(f)
    return cfg

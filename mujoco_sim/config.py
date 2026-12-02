"""Config loading: the root config.yaml plus mujoco_sim/config.yaml under the key "mujoco"."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from sim.config import load_config as load_root_config


def load_config(path: str | Path | None = None) -> dict:
    cfg = load_root_config(path)
    override = cfg.get("mujoco") or {}                      # a root config may set mujoco.<section>.<key>
    with open(Path(__file__).resolve().parent / "config.yaml", "r", encoding="utf-8") as f:
        cfg["mujoco"] = yaml.safe_load(f)
    for section, values in override.items():
        cfg["mujoco"][section].update(values)
    return cfg


def add_brake_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--brake-pressure", type=float, nargs="+", default=None, metavar="KPA",
                    help="brake air pressure [kPa] (default: mujoco.gripper.brake_pressure_kPa); pairs "
                         "'squeeze_mm kPa ...' change it during closing, e.g. 0 31 2 0")
    ap.add_argument("--brake-lock", type=float, default=None, help="brake pressure once closing has stopped [kPa]")
    ap.add_argument("--slip-force", type=float, default=None, help="force at which a pin slides [N]; replaces F_move")
    ap.add_argument("--no-relaxation", action="store_true", help="keep the brake force at F_move after stopping")


def apply_brake_arguments(cfg: dict, args: argparse.Namespace) -> None:
    g = cfg["mujoco"]["gripper"]
    bp = args.brake_pressure
    if bp is not None:
        if len(bp) > 1 and len(bp) % 2:
            raise SystemExit("--brake-pressure takes one pressure or pairs of squeeze_mm kPa")
        g["brake_pressure_kPa"] = bp[0] if len(bp) == 1 else [[bp[i], bp[i + 1]] for i in range(0, len(bp), 2)]
    if args.brake_lock is not None:
        g["brake_lock_kPa"] = args.brake_lock
    if args.slip_force is not None:
        g["slip_force_N"] = args.slip_force
    if args.no_relaxation:
        g["brake"]["relaxation"] = False

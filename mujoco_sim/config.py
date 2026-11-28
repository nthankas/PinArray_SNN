"""Config loading: the root config.yaml plus the MuJoCo settings under the key "mujoco"."""
from __future__ import annotations

import argparse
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


def add_brake_arguments(ap: argparse.ArgumentParser) -> None:
    """Command-line overrides of the brake settings, shared by the MuJoCo scripts (see apply_brake_arguments)."""
    ap.add_argument("--brake-pressure", type=float, nargs="+", default=None, metavar="KPA",
                    help="brake air pressure [kPa] (default: mujoco.gripper.brake_pressure_kPa); the slip force "
                         "comes from the measured table. Pairs 'squeeze_mm kPa ...' change it during closing, "
                         "e.g. 0 31 2 0")
    ap.add_argument("--brake-lock", type=float, default=None, help="brake pressure once closing has stopped [kPa]")
    ap.add_argument("--slip-force", type=float, default=None,
                    help="force at which a pin slides [N]; replaces the brake table's F_move")
    ap.add_argument("--no-relaxation", action="store_true", help="keep the brake force at F_move after stopping")


def apply_brake_arguments(cfg: dict, args: argparse.Namespace) -> None:
    """Write the options of add_brake_arguments that were given into cfg["mujoco"]["gripper"]."""
    g = cfg["mujoco"]["gripper"]
    if args.brake_pressure is not None:
        bp = args.brake_pressure
        if len(bp) > 1 and len(bp) % 2:
            raise SystemExit("--brake-pressure takes one pressure or pairs of squeeze_mm kPa")
        g["brake_pressure_kPa"] = bp[0] if len(bp) == 1 else [[bp[i], bp[i + 1]] for i in range(0, len(bp), 2)]
    if args.brake_lock is not None:
        g["brake_lock_kPa"] = args.brake_lock
    if args.slip_force is not None:
        g["slip_force_N"] = args.slip_force
    if args.no_relaxation:
        g["brake"]["relaxation"] = False

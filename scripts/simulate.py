#!/usr/bin/env python3
"""The MuJoCo simulator: one grasp to look at, datasets, and the paper's brake test. Plots and frames
go to outputs/demo/ (frames need OpenGL: set MUJOCO_GL=egl if the default fails).

    python scripts/simulate.py grasp --config cage10_snn --brake-pressure 17 --view    # a caging grasp of the paper
    python scripts/simulate.py grasp --firmness 0.1--width 38 --offset 0.5 2 -2 --tilt 5 -3 --view
    python scripts/simulate.py grasp --squeeze 9 --brake-pressure 24 --frames 3    # pins slide against the brake
    python scripts/simulate.py grasp --fruit deformable --patch 6 0.3               # soft patch under the left finger
    python scripts/simulate.py data --split test --seed 0 --brake-pressure 31 --out data/mujoco/test_31kPa_seed{seed}.npz
    python scripts/simulate.py brake-test

`data --split test` with a training run's seed and --n (the root dataset.n_grasps) gives the same
fruits as that run's test split: test sets for `evaluate.py cross-sim`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mujoco_sim.config import add_brake_arguments, apply_brake_arguments, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="config file or experiment name, e.g. cage10_snn (default: config.yaml)")
    common.add_argument("--fruit", choices=("rigid", "deformable"), default="rigid")
    add_brake_arguments(common)
    g = sub.add_parser("grasp", parents=[common], help="one grasp: summary, force plot, viewer, frames")
    g.add_argument("--firmness", type=float, default=None, help="k_f [N/mm] (default 0.3 rigid, 0.5 deformable)")
    g.add_argument("--width", type=float, default=32.0, help="max diameter [mm]; the length is 1.15 x, the taper 0.3")
    g.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"), help="[mm]")
    g.add_argument("--tilt", type=float, nargs=2, default=[0.0, 0.0], metavar=("ABOUT_X", "ABOUT_Y"), help="[deg]")
    g.add_argument("--seed", type=int, default=0, help="rigid: seed of the stiffness variation, soft patches and noise")
    g.add_argument("--uniform", action="store_true", help="rigid: same stiffness under every pin, no soft patches")
    g.add_argument("--patch", type=float, nargs=2, default=None, metavar=("RADIUS_MM", "FACTOR"),
                   help="deformable: soft patch on the side facing the left finger")
    g.add_argument("--squeeze", type=float, default=None, help="finger travel after both fingers touch [mm]")
    g.add_argument("--hold", type=float, default=None, help="hold time after closing stops [s]")
    g.add_argument("--view", action="store_true", help="play the grasp in the MuJoCo viewer")
    g.add_argument("--speed", type=float, default=1.0, help="viewer playback speed (1 = real time)")
    g.add_argument("--view-seconds", type=float, default=None, help="close the viewer after this long")
    g.add_argument("--frames", type=int, default=0, help="save this many rendered frames per view")
    d = sub.add_parser("data", parents=[common], help="generate a dataset")
    d.add_argument("--n", type=int, default=None, help="grasps of the full dataset (default: mujoco.dataset.n_grasps)")
    d.add_argument("--split", choices=("train", "val", "test"), default=None, help="simulate and store only this split")
    d.add_argument("--seed", type=int, nargs="+", default=None, help="seeds; with several, --out must contain {seed}")
    d.add_argument("--out", default=None, help="output .npz (default: mujoco.dataset.path)")
    d.add_argument("--workers", type=int, default=None, help="parallel processes (default: mujoco.dataset.workers)")
    sub.add_parser("brake-test", help="pins pushed against a plate, as in the paper's Fig. 6").add_argument("--config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.command == "brake-test":
        from mujoco_sim.brake_test import brake_test
        return brake_test(cfg)
    apply_brake_arguments(cfg, args)
    if args.command == "data":
        from mujoco_sim.dataset import write_datasets
        return write_datasets(cfg, args.seed or [int(cfg["seed"])], args.out or cfg["mujoco"]["dataset"]["path"], args.n,
                              args.workers, args.fruit, args.split)
    for value, key in ((args.squeeze, "extra_travel_mm"), (args.hold, "hold_s")):
        if value is not None:
            cfg["closing"][key] = value
    from mujoco_sim.demo import grasp
    grasp(cfg, args)


if __name__ == "__main__":
    main()

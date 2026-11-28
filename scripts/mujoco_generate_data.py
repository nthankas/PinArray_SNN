#!/usr/bin/env python3
"""Generate grasp datasets with the MuJoCo simulator (rigid or deformable fruit).

    python scripts/mujoco_generate_data.py --n 20            # quick check
    python scripts/mujoco_generate_data.py                   # mujoco.dataset.n_grasps -> data/mujoco_contact/grasps.npz
    python scripts/mujoco_generate_data.py --split test --brake-pressure 31 --seed 0 1 2 \\
        --out data/mujoco/test_31kPa_seed{seed}.npz          # test sets at another brake pressure
    python scripts/mujoco_generate_data.py --split test --deformable --seed 0 --out data/mujoco/test_flex_seed0.npz

The file has the format of data/grasps.npz (mujoco_sim/dataset.py lists the extra keys),
so the baseline, the encoder and the models read it unchanged, e.g.
`python deprecated/run_physics_baseline.py --data data/mujoco_contact/grasps.npz`.

Training uses the rigid fruit at the configured brake pressure; scripts/run_seeds.py
--sim mujoco makes and caches its own data. Other brake pressures and the deformable
fruit are for test sets, scored with scripts/cross_simulator.py. With --split only that
split is simulated; its grasps are the same fruits as in the full dataset of the same
seed and --n (the root config's dataset.n_grasps for a run_seeds.py experiment).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mujoco_sim.config import add_brake_arguments, apply_brake_arguments, load_config  # noqa: E402
from mujoco_sim.dataset import generate_dataset  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.dataset import SPLITS, save_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to the root config.yaml")
    ap.add_argument("--n", type=int, default=None,
                    help="number of grasps of the full dataset (default: mujoco.dataset.n_grasps)")
    ap.add_argument("--split", choices=SPLITS, default=None, help="simulate and store only this split")
    ap.add_argument("--deformable", action="store_true", help="deformable fruit (flex_fruit.py) instead of the rigid one")
    ap.add_argument("--seed", type=int, nargs="+", default=None,
                    help="override the config seed; with several seeds --out must contain {seed}")
    ap.add_argument("--out", default=None, help="output .npz (default: mujoco.dataset.path); {seed} is replaced")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: mujoco.dataset.workers)")
    add_brake_arguments(ap)
    args = ap.parse_args()

    cfg = load_config(args.config)
    apply_brake_arguments(cfg, args)
    seeds = args.seed or [int(cfg["seed"])]
    out_pattern = args.out or cfg["mujoco"]["dataset"]["path"]
    if len(seeds) > 1 and "{seed}" not in out_pattern:
        ap.error("with several seeds --out must contain {seed}")
    fruit = "deformable" if args.deformable else "rigid"
    g = cfg["mujoco"]["gripper"]
    print(f"{fruit} fruit, brake pressure {g['brake_pressure_kPa']} kPa, lock {g['brake_lock_kPa']}, "
          f"slip force {g['slip_force_N']}, split {args.split or 'all'}")

    for seed in seeds:
        cfg["seed"] = seed
        out = resolve(out_pattern.replace("{seed}", str(seed)))
        t0 = time.time()
        data = generate_dataset(cfg, args.n, args.workers, progress=True, fruit=fruit, split=args.split)
        t_gen = time.time() - t0
        save_dataset(data, out)

        n = len(data["y"])
        names = [str(c) for c in data["class_names"]]
        touched = data["contact_idx"] >= 0
        print(f"\nseed {seed}: generated {n} grasps in {t_gen:.1f} s ({t_gen / n:.2f} s per grasp) -> {out} "
              f"({out.stat().st_size / 1e6:.1f} MB)")
        print(f"X shape {data['X'].shape}, grasp length {data['lengths'].min()}-{data['lengths'].max()} samples")
        for name in SPLITS:
            idx = data[f"{name}_idx"]
            counts = np.bincount(data["y"][idx], minlength=len(names))
            print(f"  {name:5s}: {len(idx):5d} grasps | " + ", ".join(f"{c} {k}" for c, k in zip(names, counts)))
        print(f"pins touching per grasp: mean {touched.sum(1).mean():.1f}   "
              f"grasps with a touched soft spot: {(data['soft_mask'].sum(1) > 0).mean():.1%}")
        limit = cfg["force_budget"]["bruise_threshold_N"]
        peak = data["peak_fruit_force"]
        print(f"peak force on the fruit at the end of closing: median {np.median(peak):.2f} N, max {peak.max():.2f} N, "
              f"over the {limit:g} N bruise threshold in {(peak > limit).mean():.1%} of grasps")


if __name__ == "__main__":
    main()

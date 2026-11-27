#!/usr/bin/env python3
"""Generate the grasp dataset with the MuJoCo simulator (rigid fruit, soft contacts).

    python scripts/mujoco_generate_data.py --n 20            # quick check
    python scripts/mujoco_generate_data.py                   # mujoco.dataset.n_grasps -> data/mujoco_contact/grasps.npz

The file has the format of data/grasps.npz, so the baseline, the encoder and the
models read it unchanged, e.g. `python scripts/run_physics_baseline.py --data data/mujoco_contact/grasps.npz`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mujoco_sim.config import load_config  # noqa: E402
from mujoco_sim.dataset import generate_dataset  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.dataset import save_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to the root config.yaml")
    ap.add_argument("--n", type=int, default=None, help="number of grasps (default: mujoco.dataset.n_grasps)")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--out", default=None, help="output .npz (default: mujoco.dataset.path)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: mujoco.dataset.workers)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    out = resolve(args.out or cfg["mujoco"]["dataset"]["path"])

    t0 = time.time()
    data = generate_dataset(cfg, args.n, args.workers, progress=True)
    t_gen = time.time() - t0
    save_dataset(data, out)

    n = len(data["y"])
    names = [str(c) for c in data["class_names"]]
    touched = data["contact_idx"] >= 0
    print(f"\nGenerated {n} grasps in {t_gen:.1f} s ({t_gen / n:.2f} s per grasp) -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    print(f"X shape {data['X'].shape}, grasp length {data['lengths'].min()}-{data['lengths'].max()} samples")
    for name in ("train", "val", "test"):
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

#!/usr/bin/env python3
"""Generate the grasp dataset and a sanity plot (pin forces vs finger travel, one grasp per class).

    python scripts/generate_data.py                 # 3000 grasps -> data/grasps.npz
    python scripts/generate_data.py --n 500 --out data/grasps_n500.npz

The plot always goes to outputs/figures/sanity_forces.png.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import generate_dataset, save_dataset  # noqa: E402
from sim.plotstyle import FINGER_COLORS, INK, apply_style, plt  # noqa: E402


def plot_sanity(data: dict, out: Path) -> None:
    """One example grasp per class: every pin's force against finger travel."""
    apply_style()
    names = [str(n) for n in data["class_names"]]
    n_pins = data["X"].shape[2] - 1
    fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 3.9), sharex=False, sharey=True)
    for c, (ax, name) in enumerate(zip(axes, names)):
        i = int(data["train_idx"][np.argmax(data["y"][data["train_idx"]] == c)])
        n = int(data["lengths"][i])
        d = data["X"][i, :n, -1]
        d_both = d[data["both_contact_idx"][i]]
        n_zero = max(int(data["finger_contact_idx"][i].min()) // 2, 1)      # untouched samples
        zeroed = data["X"][i, :n, :-1] - data["X"][i, :n_zero, :-1].mean(axis=0)
        for p in range(n_pins):
            if data["contact_idx"][i, p] < 0:
                continue
            finger = "left" if p < n_pins // 2 else "right"
            soft = bool(data["soft_mask"][i, p])
            ax.plot(d - d_both, zeroed[:, p], color=FINGER_COLORS[finger],
                    lw=1.0, alpha=0.75, ls="--" if soft else "-")
        ax.axvline(0.0, color=INK, lw=1.0, ls=":")
        ax.set_title(f"{name}: k_f = {data['fruit_k_f_base'][i]:.2f} N/mm, "
                     f"width {data['fruit_width'][i]:.0f} mm")
        ax.set_xlabel("finger travel after both-finger contact [mm]")
    axes[0].set_ylabel("pin reading, zeroed before contact [N]")
    handles = [plt.Line2D([], [], color=FINGER_COLORS["left"], lw=2, label="left-finger pins"),
               plt.Line2D([], [], color=FINGER_COLORS["right"], lw=2, label="right-finger pins"),
               plt.Line2D([], [], color=INK, lw=1, ls="--", label="pin on a soft spot"),
               plt.Line2D([], [], color=INK, lw=1, ls=":", label="both fingers in contact")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Sanity check: pin readings vs finger travel, touching pins only (sensor noise, drift and "
                 "40 Hz sampling included)", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--n", type=int, default=None, help="number of grasps (default: dataset.n_grasps)")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--out", default=None, help="output .npz (default: dataset.path)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    out = resolve(args.out or cfg["dataset"]["path"])

    t0 = time.time()
    data = generate_dataset(cfg, args.n, progress=True)
    t_gen = time.time() - t0
    save_dataset(data, out)

    names = [str(n) for n in data["class_names"]]
    print(f"\nGenerated {len(data['y'])} grasps in {t_gen:.1f} s -> {out} "
          f"({out.stat().st_size / 1e6:.0f} MB)")
    print(f"X shape {data['X'].shape}, grasp length {data['lengths'].min()}-{data['lengths'].max()} samples")
    for name in ("train", "val", "test"):
        idx = data[f"{name}_idx"]
        counts = np.bincount(data["y"][idx], minlength=len(names))
        w = data["fruit_width"][idx]
        print(f"  {name:5s}: {len(idx):5d} grasps | " +
              ", ".join(f"{n} {c}" for n, c in zip(names, counts)) +
              f" | width {w.min():.1f}-{w.max():.1f} mm")
    r = np.corrcoef(data["y"], data["fruit_width"])[0, 1]
    touched = (data["contact_idx"] >= 0)
    print(f"corr(label, width) = {r:+.3f}   pins touching per grasp: mean {touched.sum(1).mean():.1f}"
          f"   grasps with a touched soft spot: {(data['soft_mask'].sum(1) > 0).mean():.1%}")

    # Peak squeeze force actually reached (larger finger's sum of true pin forces at the end of closing).
    # Unlike the force-budget script this includes the fruit's x offset: the fruit is fixed in
    # space, so the finger that touches first travels further than `extra_travel_mm`.
    limit = cfg["force_budget"]["bruise_threshold_N"]
    peak = data["peak_fruit_force"]
    print(f"peak total force on the fruit at the end of closing (bruise threshold {limit:g} N):")
    for c, n in enumerate(names):
        pk = peak[data["y"] == c]
        print(f"  {n:9s} median {np.median(pk):5.2f} N, max {pk.max():5.2f} N, "
              f"over threshold in {(pk > limit).mean():6.1%} of grasps")

    fig_path = resolve("outputs/figures/sanity_forces.png")
    plot_sanity(data, fig_path)
    print(f"Sanity plot -> {fig_path}")


if __name__ == "__main__":
    main()

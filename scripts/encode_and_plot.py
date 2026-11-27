#!/usr/bin/env python3
"""Delta-encode the dataset into spikes and plot one spike raster per ripeness class.

    python scripts/encode_and_plot.py

The plot goes to outputs/figures/spike_rasters.png. The spike file is for inspection and
for other tools: training (run_seeds.py) encodes its own data in memory and does not read it.

Output .npz (encoding.path):
    spikes      [N, T, 102] uint8   channels 0-50 = ON (50 pins, travel), 51-101 = OFF (50 pins, travel)
    thresholds  [51]                per-signal delta thresholds
    plus lengths, y, split, *_idx, contact indices and class_names copied from the dataset.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from encoding.delta import encode_grasps, grasp_thresholds  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import load_dataset  # noqa: E402
from sim.plotstyle import INK, MUTED, apply_style, plt  # noqa: E402

C_ON, C_OFF = "#2a78d6", "#eb6834"
COPY_KEYS = ("lengths", "t", "y", "split", "train_idx", "val_idx", "test_idx", "contact_idx",
             "finger_contact_idx", "both_contact_idx", "hold_start_idx", "class_names", "dt")


def plot_rasters(data: dict, spikes: np.ndarray, out: Path) -> None:
    apply_style()
    names = [str(n) for n in data["class_names"]]
    n_sig = spikes.shape[2] // 2
    fig, axes = plt.subplots(len(names), 1, figsize=(10.5, 3.4 * len(names)))
    for c, (ax, name) in enumerate(zip(axes, names)):
        i = int(data["train_idx"][np.argmax(data["y"][data["train_idx"]] == c)])
        n = int(data["lengths"][i])
        t_s = data["t"][:n]            # seconds
        tt, ch = np.nonzero(spikes[i, :n])
        on = ch < n_sig
        ax.scatter(t_s[tt[on]], ch[on], s=16, marker="|", color=C_ON, lw=1.0, label="ON spikes")
        ax.scatter(t_s[tt[~on]], ch[~on], s=16, marker="|", color=C_OFF, lw=1.0, label="OFF spikes")

        # event markers: each finger's first contact (the later one is the both-contact time), hold start
        idx_l, idx_r = data["finger_contact_idx"][i]
        idx_both = data["both_contact_idx"][i]
        t_hold = t_s[data["hold_start_idx"][i]]
        ax.axvline(t_s[idx_l], color=INK, lw=1.1, ls="--")
        ax.axvline(t_s[idx_r], color=INK, lw=1.1, ls=":")
        ax.axvline(t_s[idx_both], color=INK, lw=3.0, alpha=0.22)
        ax.axvline(t_hold, color=MUTED, lw=1.1, ls="-.")
        ax.axhline(n_sig - 0.5, color=MUTED, lw=0.8)
        top = 2 * n_sig + 1
        later = "L" if idx_l > idx_r else "R"
        for side, idx in (("L", idx_l), ("R", idx_r)):
            if side == later:    # label to the right; this line is also the both-contact time
                ax.text(t_s[idx], top, f" {side} finger contact = both fingers in contact",
                        ha="left", va="bottom", fontsize=8.5)
            else:
                ax.text(t_s[idx], top, f"{side} finger contact ", ha="right", va="bottom", fontsize=8.5)
        ax.text(t_hold, top, " hold starts", ha="left", va="bottom", fontsize=8.5, color=MUTED)

        ax.set_ylim(-1.5, 2 * n_sig + 0.5)
        ax.set_xlim(t_s[0], t_s[-1])
        ax.set_yticks([12, 37, 50, 51 + 12, 51 + 37, 101])
        ax.set_yticklabels(["ON  L pins", "ON  R pins", "ON  travel", "OFF L pins", "OFF R pins", "OFF travel"],
                           fontsize=8.5)
        ax.grid(False)
        ax.set_title(f"{name}  ({len(tt)} spikes, k_f = {data['fruit_k_f_base'][i]:.2f} N/mm)",
                     loc="left", pad=20)
    axes[-1].set_xlabel("time since start of recording [s]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, markerscale=2.0, fontsize=9)
    fig.suptitle("Delta-encoded spike rasters, one grasp per class", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="dataset .npz (default: dataset.path)")
    ap.add_argument("--out", default=None, help="spike .npz (default: encoding.path)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    data = load_dataset(resolve(args.data or cfg["dataset"]["path"]))
    out = resolve(args.out or cfg["encoding"]["path"])

    thr = grasp_thresholds(cfg, data["X"].shape[2] - 1)
    t0 = time.time()
    spikes = encode_grasps(data["X"], data["lengths"], cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, spikes=spikes, thresholds=thr, **{k: data[k] for k in COPY_KEYS})

    n_sig = spikes.shape[2] // 2
    per_grasp = spikes.reshape(len(spikes), -1).sum(axis=1)
    # false-spike rate: force channels before the first contact of the grasp
    first = data["finger_contact_idx"].min(axis=1)
    force_ch = np.r_[0:n_sig - 1, n_sig:2 * n_sig - 1]
    pre = sum(int(spikes[i, :first[i]][:, force_ch].sum()) for i in range(len(spikes)))
    rate = pre / max(int(first.sum()) * (n_sig - 1), 1) / float(data["dt"])     # ON + OFF, per pin
    print(f"Encoded {spikes.shape} in {time.time() - t0:.1f} s -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"thresholds: force {thr[0]:.3f} N (after a {cfg['encoding']['smooth_samples']}-sample "
          f"moving average), travel {thr[-1]:.3f} mm")
    print(f"spikes per grasp: mean {per_grasp.mean():.0f}, min {per_grasp.min()}, max {per_grasp.max()} "
          f"(density {spikes.mean():.2%})")
    names = [str(n) for n in data["class_names"]]
    print("mean spikes per grasp by class: " +
          ", ".join(f"{n} {per_grasp[data['y'] == c].mean():.0f}" for c, n in enumerate(names)))
    print(f"noise-only spike rate before contact: {rate:.2f} Hz per pin (ON + OFF)")

    fig_path = resolve("outputs/figures/spike_rasters.png")
    plot_rasters(data, spikes, fig_path)
    print(f"Raster plot -> {fig_path}")


if __name__ == "__main__":
    main()

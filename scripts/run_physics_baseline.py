#!/usr/bin/env python3
"""Run the physics baseline on the saved dataset: fit on train, evaluate on val/test, accuracy vs travel fraction.

    python scripts/run_physics_baseline.py

Writes outputs/figures/baseline_accuracy_vs_travel.png and outputs/numbers/baseline_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from baselines.physics import run_baseline  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import load_dataset  # noqa: E402
from sim.plotstyle import MUTED, apply_style, plt  # noqa: E402

C_TEST, C_VAL = "#2a78d6", "#eb6834"


def plot_results(results: list[dict], out: Path, n_classes: int) -> None:
    apply_style()
    pct = [100 * r["fraction"] for r in results]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for split, col, label in (("test", C_TEST, "test (held-out size / position)"),
                              ("val", C_VAL, "val (same ranges as train)")):
        acc = [100 * r[split]["accuracy"] for r in results]
        ax1.plot(pct, acc, color=col, marker="o", ms=7, mec="white", mew=1.5, label=label)
        if split == "test":
            for x, a in zip(pct, acc):
                ax1.annotate(f"{a:.1f}", (x, a), textcoords="offset points", xytext=(0, 8),
                             ha="center", fontsize=9)
    ax1.axhline(100 / n_classes, color=MUTED, lw=1.0, ls=":")
    ax1.text(pct[0], 100 / n_classes + 1, "chance", color=MUTED, ha="left", fontsize=9)
    ax1.set_ylim(25, 102)
    ax1.set_xticks(pct)
    ax1.set_xlabel("travel used after both-finger contact [%]")
    ax1.set_ylabel("ripeness accuracy [%]")
    ax1.set_title("Ripeness accuracy vs travel used")
    ax1.legend(loc="center right")

    for key, col, label in (("soft_precision", C_TEST, "precision"), ("soft_recall", C_VAL, "recall")):
        ax2.plot(pct, [100 * r["test"][key] for r in results], color=col, marker="o", ms=7,
                 mec="white", mew=1.5, label=label)
    ax2.set_ylim(0, 102)
    ax2.set_xticks(pct)
    ax2.set_xlabel("travel used after both-finger contact [%]")
    ax2.set_ylabel("per-pin soft-spot detection, test [%]")
    ax2.set_title("Soft-spot detection vs travel used")
    ax2.legend(loc="lower right")

    fig.suptitle("Physics baseline (series-spring inversion, no learning)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="dataset .npz (default: dataset.path)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    data = load_dataset(resolve(args.data or cfg["dataset"]["path"]))
    names = [str(n) for n in data["class_names"]]

    results = run_baseline(data, cfg)

    print("\nPhysics baseline -- thresholds and soft-spot rule fitted on train at each travel fraction")
    print(f"{'travel':>7s} | {'train':>6s} {'val':>6s} {'test':>6s} | {'soft P':>7s} {'soft R':>7s} {'soft F1':>7s} |"
          f" {'k_f err':>7s} | thresholds [N/mm]   soft rule")
    for r in results:
        t = r["test"]
        print(f"{100 * r['fraction']:6.0f}% | {100 * r['train']['accuracy']:6.1f} {100 * r['val']['accuracy']:6.1f} "
              f"{100 * t['accuracy']:6.1f} | {100 * t['soft_precision']:7.1f} {100 * t['soft_recall']:7.1f} "
              f"{100 * t['soft_f1']:7.1f} | {100 * t['k_f_median_rel_error']:6.1f}% | "
              f"{r['thresholds'][0]:.3f}, {r['thresholds'][1]:.3f}   z>{r['soft_z']:g}, <{r['soft_ratio']:g}x")
    print("(accuracies in %; soft P/R/F1 = per-pin soft-spot detection on test; "
          "k_f err = median relative error of the fruit stiffness on test)")

    full = results[-1]
    cm = full["test"]["confusion"]
    print(f"\nTest confusion matrix at {100 * full['fraction']:.0f}% travel (rows = true, columns = predicted)")
    print(" " * 10 + "".join(f"{n:>10s}" for n in names))
    for n, row in zip(names, cm):
        print(f"{n:>10s}" + "".join(f"{v:10d}" for v in row))
    print(f"Test accuracy {100 * full['test']['accuracy']:.1f}%   soft-spot precision "
          f"{100 * full['test']['soft_precision']:.1f}%   recall {100 * full['test']['soft_recall']:.1f}%")

    fig_path = resolve("outputs/figures/baseline_accuracy_vs_travel.png")
    num_path = resolve("outputs/numbers/baseline_results.json")
    plot_results(results, fig_path, len(names))
    summary = [{"fraction": r["fraction"], "thresholds_N_per_mm": r["thresholds"].tolist(),
                "soft_z": r["soft_z"], "soft_ratio": r["soft_ratio"],
                **{s: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r[s].items()}
                   for s in ("train", "val", "test")}} for r in results]
    num_path.parent.mkdir(parents=True, exist_ok=True)
    with open(num_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPlot -> {fig_path}")
    print(f"Numbers -> {num_path}")


if __name__ == "__main__":
    main()

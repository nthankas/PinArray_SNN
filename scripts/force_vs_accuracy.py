#!/usr/bin/env python3
"""How hard does each method have to squeeze to reach a given ripeness accuracy?

    python scripts/force_vs_accuracy.py 01_lstm_5cuts_equal
    python scripts/force_vs_accuracy.py 03_matched_equal --models lstm snn --targets 80 85 90

Reads the result files of one experiment (see run_seeds.py). Every travel fraction gives
one point per method: the mean true peak force on the fruit up to that point of the
squeeze, and the test accuracy there. The force needed for a target accuracy is read off
the line through those points (linear interpolation, first crossing), using the mean over
the seeds that every listed model has.

Prints the table and saves <experiment>/force_vs_accuracy.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sim.config import resolve  # noqa: E402


def force_for_accuracy(force: np.ndarray, accuracy: np.ndarray, target: float) -> float:
    """Smallest force at which the accuracy-against-force line first reaches target (NaN if never)."""
    if accuracy[0] >= target:
        return float(force[0])
    for i in range(1, len(force)):
        if accuracy[i] >= target:
            return float(force[i - 1] + (target - accuracy[i - 1]) / (accuracy[i] - accuracy[i - 1])
                         * (force[i] - force[i - 1]))
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="experiment folder under outputs/experiments/")
    ap.add_argument("--models", nargs="+", default=None, help="models to include (default: all in the folder)")
    ap.add_argument("--targets", type=float, nargs="+", default=[80.0, 85.0, 90.0], help="accuracies in %%")
    args = ap.parse_args()

    folder = resolve("outputs/experiments") / args.name
    runs: dict[str, dict[int, dict]] = {}
    for path in sorted(folder.glob("*_seed*.json")):
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        if args.models is None or run["model"] in args.models:
            runs.setdefault(run["model"], {})[run["seed"]] = run
    if not runs:
        raise SystemExit(f"no result files for {args.models or 'any model'} in {folder}")
    seeds = sorted(set.intersection(*(set(by_seed) for by_seed in runs.values())))
    if not seeds:
        raise SystemExit("the listed models have no seed in common")
    first = next(iter(runs.values()))
    if any("peak_force_N" not in first[s] for s in seeds):
        raise SystemExit("these result files were made before peak forces were recorded")

    fractions = first[seeds[0]]["fractions"]
    force = np.mean([[r["test"]["mean"] for r in first[s]["peak_force_N"]] for s in seeds], axis=0)
    force_p95 = np.mean([[r["test"]["p95"] for r in first[s]["peak_force_N"]] for s in seeds], axis=0)
    curves = {"baseline": 100 * np.mean([[r["test"]["accuracy"] for r in first[s]["results"]["baseline"]]
                                         for s in seeds], axis=0)}
    for model, by_seed in runs.items():
        curves[model] = 100 * np.mean([[r["test"]["accuracy"] for r in by_seed[s]["results"]["model"]]
                                       for s in seeds], axis=0)

    print(f"{args.name}, test split, mean over seeds {seeds}")
    print("\nPeak force on the fruit, and accuracy [%] at each travel fraction")
    print(f"{'travel':>7s} | {'mean N':>6s} {'95% N':>6s} | " + " ".join(f"{m:>11s}" for m in curves))
    for j, fraction in enumerate(fractions):
        print(f"{100 * fraction:6.0f}% | {force[j]:6.2f} {force_p95[j]:6.2f} | "
              + " ".join(f"{curves[m][j]:11.1f}" for m in curves))

    print("\nMean peak force [N] needed to reach an accuracy ('-' = not reached at any travel)")
    print(f"{'target':>7s} | " + " ".join(f"{m:>11s}" for m in curves))
    for target in args.targets:
        needed = [force_for_accuracy(force, curves[m], target) for m in curves]
        print(f"{target:6.0f}% | " + " ".join(f"{v:11.2f}" if np.isfinite(v) else f"{'-':>11s}" for v in needed))

    fig, ax = plt.subplots(figsize=(6, 4))
    for model, accuracy in curves.items():
        ax.plot(force, accuracy, "o-", label=model)
    ax.set_xlabel("mean peak force on the fruit [N]")
    ax.set_ylabel("ripeness accuracy, test split [%]")
    ax.set_title(f"{args.name} (seeds {', '.join(map(str, seeds))})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "force_vs_accuracy.png", dpi=150)
    print(f"\nPlot -> {folder / 'force_vs_accuracy.png'}")


if __name__ == "__main__":
    main()

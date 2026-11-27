#!/usr/bin/env python3
"""Plot runs from different experiments side by side: test accuracy and firmness error against travel used.

    python scripts/compare_models.py 03_matched_equal/lstm 05c_snn_adlif_nobias/snn
    python scripts/compare_models.py 01_lstm_5cuts_equal/lstm --out outputs/figures/lstm_5cuts.png

Each argument is <experiment>/<model>, read from outputs/experiments/ (see run_seeds.py).
A line is the mean over the seeds that run has. The physics baseline is taken from the
first argument's files, so it covers the same seeds as that run only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from sim.config import resolve  # noqa: E402
from sim.plotstyle import INK, MUTED, apply_style, plt  # noqa: E402

COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#8e5bd0", "#b8860b")
METRICS = (("accuracy", "acc"), ("k_f_median_rel_error", "err"))


def load(run: str) -> list[dict]:
    """The result files of one <experiment>/<model>, one per seed."""
    experiment, _, model = run.partition("/")
    paths = sorted((resolve("outputs/experiments") / experiment).glob(f"{model}_seed*.json"))
    if not model or not paths:
        raise SystemExit(f"no result files for {run!r}; give <experiment>/<model>, e.g. 03_matched_equal/lstm")
    files = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            files.append(json.load(f))
    return files


def curves(files: list[dict], who: str) -> dict:
    """Travel in % and the seed-averaged test metrics in %, for who = "model" or "baseline"."""
    out = {"travel": [100 * f for f in files[0]["fractions"]]}
    for key, short in METRICS:
        out[short] = 100 * np.mean([[r["test"][key] for r in f["results"][who]] for f in files], axis=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="<experiment>/<model>, e.g. 05c_snn_adlif_nobias/snn")
    ap.add_argument("--out", default="outputs/figures/model_comparison.png", help="where to save the plot")
    args = ap.parse_args()

    loaded = {run: load(run) for run in args.runs}
    first = args.runs[0]
    series = [(f"physics baseline ({first.split('/')[0]})", INK, curves(loaded[first], "baseline"))]
    for i, (run, files) in enumerate(loaded.items()):
        seeds = ", ".join(str(f["seed"]) for f in files)
        series.append((f"{run} (seed{'s' if len(files) > 1 else ''} {seeds})", COLORS[i % len(COLORS)],
                       curves(files, "model")))

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    print("Test split: accuracy % / median firmness error % at each travel fraction")
    for label, colour, c in series:
        for ax, key in ((ax1, "acc"), (ax2, "err")):
            ax.plot(c["travel"], c[key], color=colour, marker="o", ms=6, mec="white", mew=1.2, label=label)
        print(f"{label}\n    " + "  ".join(f"{t:.0f}%: {a:.1f} / {e:.1f}" for t, a, e in zip(c["travel"], c["acc"], c["err"])))
    ticks = sorted({t for _, _, c in series for t in c["travel"]})
    ax1.axhline(100 / 3, color=MUTED, lw=1.0, ls=":")
    ax1.text(ticks[0], 100 / 3 + 1, "chance", color=MUTED, ha="left", fontsize=9)
    ax1.set_ylim(25, 102)
    ax1.set_ylabel("ripeness accuracy, test [%]")
    ax1.set_title("Ripeness accuracy vs travel used")
    ax2.set_ylim(0, None)
    ax2.set_ylabel("median firmness error, test [%]")
    ax2.set_title("Firmness error vs travel used")
    for ax in (ax1, ax2):
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("travel used after both-finger contact [%]")
    fig.legend(*ax1.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12), fontsize=9)
    fig.tight_layout()
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Plot -> {out}")


if __name__ == "__main__":
    main()

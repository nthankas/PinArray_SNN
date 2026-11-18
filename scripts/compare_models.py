#!/usr/bin/env python3
"""Plot the physics baseline, the LSTM and the SNN side by side (test split, vs travel used).

    python scripts/compare_models.py

Reads outputs/baseline_results.json, lstm_results.json and snn_results.json; models that
have not been run yet are left out.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.config import resolve  # noqa: E402
from sim.plotstyle import INK, MUTED, apply_style, plt  # noqa: E402

SERIES = (("baseline", "physics baseline", INK), ("lstm", "LSTM", "#2a78d6"), ("snn", "SNN", "#eb6834"))


def load(out_dir: Path) -> dict:
    found = {}
    for key, _, _ in SERIES:
        path = out_dir / f"{key}_results.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
            found[key] = rows if isinstance(rows, list) else rows["results"]
    return found


def main() -> None:
    out_dir = resolve("outputs")
    results = load(out_dir)
    if not results:
        sys.exit("no results found in outputs/; run the baseline or train a model first")
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    print(f"{'test split':17s} | " + " | ".join(f"{'acc':>5s} {'err':>5s}" for _ in next(iter(results.values()))))
    for key, label, col in SERIES:
        if key not in results:
            continue
        rows = results[key]
        pct = [100 * r["fraction"] for r in rows]
        acc = [100 * r["test"]["accuracy"] for r in rows]
        err = [100 * r["test"]["k_f_median_rel_error"] for r in rows]
        for ax, vals in ((ax1, acc), (ax2, err)):
            ax.plot(pct, vals, color=col, marker="o", ms=7, mec="white", mew=1.5, label=label)
        print(f"{label:17s} | " + " | ".join(f"{a:5.1f} {e:5.1f}" for a, e in zip(acc, err)))
    print("(columns: travel fractions " + ", ".join(f"{p:.0f}%" for p in pct) +
          "; acc = ripeness accuracy %, err = median firmness error %)")
    ax1.axhline(100 / 3, color=MUTED, lw=1.0, ls=":")
    ax1.text(pct[0], 100 / 3 + 1, "chance", color=MUTED, ha="left", fontsize=9)
    ax1.set_ylim(25, 102)
    ax1.set_ylabel("ripeness accuracy, test [%]")
    ax1.set_title("Ripeness accuracy vs travel used")
    ax2.set_ylim(0, None)
    ax2.set_ylabel("median firmness error, test [%]")
    ax2.set_title("Firmness error vs travel used")
    for ax in (ax1, ax2):
        ax.set_xticks(pct)
        ax.set_xlabel("travel used after both-finger contact [%]")
    ax1.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png")
    print(f"Plot -> {out_dir / 'model_comparison.png'}")


if __name__ == "__main__":
    main()

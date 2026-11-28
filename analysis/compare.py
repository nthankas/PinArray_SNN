"""Test accuracy and firmness error against travel used, and the peak force each method needs for an accuracy.

A run is "<experiment>/<model>" or "<experiment>" (each of its models), averaged over its seeds;
its force at a travel fraction is the mean true peak force on the fruit up to that point. The
physics baseline comes from the first run's files. The force for a target accuracy is read off
the line through the (force, accuracy) points: linear interpolation, first crossing.
"""
from __future__ import annotations

import numpy as np

from analysis.report import COLORS, save, table
from analysis.runs import load_runs, split_spec
from sim.plotstyle import INK, MUTED, apply_style, plt


def force_for_accuracy(force: np.ndarray, accuracy: np.ndarray, target: float) -> float:
    if accuracy[0] >= target:
        return float(force[0])
    for i in range(1, len(force)):
        if accuracy[i] >= target:
            return float(force[i - 1] + (target - accuracy[i - 1]) / (accuracy[i] - accuracy[i - 1]) * (force[i] - force[i - 1]))
    return float("nan")


def curve(label: str, files: list[dict], who: str) -> dict:
    """Seed-averaged test accuracy and error [%] and peak force [N] per fraction; who: model or baseline."""
    def mean(force: bool, key: str):
        if force and any("peak_force_N" not in f for f in files):      # files from before forces were recorded
            return np.full(len(files[0]["fractions"]), np.nan)
        return np.mean([[r["test"][key] for r in (f["peak_force_N"] if force else f["results"][who])] for f in files], axis=0)

    return {"run": label, "seeds": " ".join(str(f["seed"]) for f in files), "travel": [100 * x for x in files[0]["fractions"]],
            "accuracy": 100 * mean(False, "accuracy"), "error": 100 * mean(False, "k_f_median_rel_error"),
            "force": mean(True, "mean"), "force_p95": mean(True, "p95")}


def compare(specs, experiments, targets=(80.0, 85.0, 90.0), seeds=None) -> None:
    groups = []
    for spec in specs:
        runs = load_runs(experiments, spec, seeds)
        groups += [(f"{split_spec(spec)[0]}/{m}", [r for r in runs if r["model"] == m]) for m in dict.fromkeys(r["model"] for r in runs)]
    series = [curve(f"physics baseline ({split_spec(groups[0][0])[0]})", groups[0][1], "baseline")]
    series += [curve(label, files, "model") for label, files in groups]
    names, travel, labels = [label for label, _ in groups], series[0]["travel"], [s["run"] for s in series]
    needed = [[force_for_accuracy(s["force"], s["accuracy"], t) for s in series] for t in targets]
    print("\n".join(f"{s['run']}: seeds {s['seeds']}" for s in series))
    for key, title in (("accuracy", "test accuracy [%]"), ("error", "median firmness error [%]"),
                       ("force", "mean peak force on the fruit [N]")):
        print(f"\n{title}\n" + table(["travel", *labels], [[f"{t:.0f}%"] + [f"{s[key][j]:.{2 if key == 'force' else 1}f}"
                                                                         for s in series] for j, t in enumerate(travel)]))
    print("\nMean peak force [N] needed to reach an accuracy ('-' = not reached at any travel)\n" + table(
        ["target", *labels], [[f"{t:.0f}%"] + [f"{v:.2f}" if np.isfinite(v) else "-" for v in row] for t, row in zip(targets, needed)]))
    save("accuracy_vs_travel.csv", [{**{k: s[k] for k in ("run", "seeds")}, "travel_percent": t,
                                         **{k: s[k][j] for k in ("accuracy", "error", "force", "force_p95")}}
                                        for s in series for j, t in enumerate(travel)], names)
    save("force_vs_accuracy.csv", [{"target_accuracy_percent": t, **dict(zip(labels, row))} for t, row in zip(targets, needed)],
             names)

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    for s, colour in zip(series, [INK, *COLORS * 2]):
        for ax, x, y in ((axes[0], "travel", "accuracy"), (axes[1], "travel", "error"), (axes[2], "force", "accuracy")):
            ax.plot(s[x], s[y], color=colour, marker="o", ms=6, mec="white", mew=1.2, label=s["run"])
    axes[0].axhline(100 / 3, color=MUTED, lw=1.0, ls=":")
    axes[0].text(travel[0], 100 / 3 + 1, "chance", color=MUTED, ha="left", fontsize=9)
    axes[0].set(ylim=(25, 102), ylabel="ripeness accuracy, test [%]", title="Ripeness accuracy vs travel used")
    axes[1].set(ylim=(0, None), ylabel="median firmness error, test [%]", title="Firmness error vs travel used")
    axes[2].set(xlabel="mean peak force on the fruit [N]", ylabel="ripeness accuracy, test [%]", title="Accuracy vs the force it took")
    for ax in axes[:2]:
        ax.set(xticks=travel, xticklabels=[f"{t:.0f}" for t in travel[:-1]] + ["100\n+ hold"],
               xlabel="travel used after both-finger contact [%]")
        ax.tick_params(axis="x", labelsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=9)
    fig.tight_layout()
    save("accuracy_vs_travel.png", fig, names)

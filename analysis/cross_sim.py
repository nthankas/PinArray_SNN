"""Score an experiment pair's saved models on other simulations of the same test grasps.

Nothing is refitted. Each test set (one file per seed, "{seed}" replaced) is another simulator,
brake pressure or the deformable fruit, made by `scripts/simulate.py data --split test` with the
training seed and number of grasps; labels, firmness and geometry of every test grasp must match.
With several test sets, a figure shows the accuracy on each next to the training data's.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from analysis.report import save, table
from analysis.robustness import METHODS, METRICS, STYLE, Evaluator
from analysis.runs import load_pair
from baselines.physics import travel_cut_indices
from sim.config import resolve
from sim.dataset import load_dataset
from sim.plotstyle import apply_style, plt

FRUIT_KEYS = ("y", "fruit_k_f_base", "fruit_width", "fruit_length", "fruit_taper", "fruit_offset", "fruit_tilt")


def match_rows(train: dict, test_idx: np.ndarray, other: dict) -> np.ndarray:
    """Rows of `other` that hold the training dataset's test grasps; exits if they are not the same fruits."""
    row_of = {int(g): r for r, g in enumerate(other.get("grasp_index", np.arange(len(other["y"]))))}
    if any(int(i) not in row_of for i in test_idx):
        raise SystemExit("some test grasps are not in the test data: was it made with the training number of grasps?")
    rows = np.array([row_of[int(i)] for i in test_idx])
    if not (other["split"][rows] == 2).all() or any(not np.array_equal(train[k][test_idx], other[k][rows]) for k in FRUIT_KEYS):
        raise SystemExit("the test grasps are not the same fruits: make the test data with the training seed and number of grasps")
    return rows


def flat(cfg: dict, prefix: str = "") -> dict:
    return {k: v for key, value in cfg.items() for k, v in
            (flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {f"{prefix}{key}": value}).items()}


def describe(data: dict) -> tuple[str, dict]:
    """Which simulator made the data, and its settings (without the model settings) as flat keys."""
    cfg = {k: v for k, v in yaml.safe_load(str(data["config_yaml"])).items() if k not in ("models", "seed")}
    return (f"MuJoCo {data.get('fruit_model', 'rigid')} fruit" if "mujoco" in cfg else "analytic"), flat(cfg)


def label(path: str) -> str:
    return Path(path).stem.replace("_seed{seed}", "").removeprefix("test_")


def cross_sim(snn: str, lstm: str, data: list[str], experiments, device: str, seeds=None) -> None:
    pairs = load_pair(experiments, snn, lstm, seeds)
    if len(pairs) > 1 and any("{seed}" not in d for d in data):
        raise SystemExit("several seeds have different fruits: --data must contain {seed}, one test file per seed")
    per_file = {d: [] for d in data}
    for snn_run, lstm_run in pairs:
        ev = Evaluator(snn_run, lstm_run, device)
        own = ev(ev.data["X"][ev.test_idx])
        for d in data:
            other = load_dataset(resolve(d.replace("{seed}", str(snn_run["seed"]))))
            rows = match_rows(ev.data, ev.test_idx, other)
            cut = np.stack([travel_cut_indices(other, f) for f in ev.fractions], axis=1)[rows]
            lengths = other["lengths"][rows]
            per_file[d].append({"training": own, "test": ev(other["X"][rows, :int(lengths.max())], lengths, cut),
                                "reproduced": ev.reproduced(own), "describe": (describe(ev.data), describe(other))})
    fractions, names = pairs[0][0]["config"]["baseline"]["travel_fractions"], [f"{snn}/snn", f"{lstm}/lstm"]
    accuracy = {}
    for d, per_seed in per_file.items():
        (name_a, a), (name_b, b) = per_seed[0]["describe"]
        print(f"\nSNN {snn}, LSTM {lstm}, physics baseline, seeds {[s['seed'] for s, _ in pairs]}: trained on {name_a} "
              f"data, tested on {name_b} data ({d}). Scores on the training data equal the stored ones: largest difference "
              f"{max(r['reproduced'] for r in per_seed):.1e}. Shared settings that differ: "
              + (", ".join(f"{k} {a[k]} -> {b[k]}" for k in sorted(a.keys() & b.keys()) if a[k] != b[k]) or "none"))
        out = []
        for key, title in METRICS:
            mean = {(m, w): 100 * np.mean([r[w][m][key] for r in per_seed], axis=0) for m in METHODS for w in ("training", "test")}
            print(f"\n{title}: training data / test data (change)\n" + table(["travel", *METHODS], [[f"{100 * f:.0f}%"] + [
                f"{mean[m, 'training'][j]:.1f} / {mean[m, 'test'][j]:.1f} ({mean[m, 'test'][j] - mean[m, 'training'][j]:+.1f})"
                for m in METHODS] for j, f in enumerate(fractions)]))
            out += [{"metric": key, "method": m, "travel_fraction": f, "training_data": mean[m, "training"][j],
                     "test_data": mean[m, "test"][j], "test_data_file": d} for m in METHODS for j, f in enumerate(fractions)]
            if key == "accuracy":
                accuracy["as trained"] = {m: mean[m, "training"] for m in METHODS}
                accuracy[label(d)] = {m: mean[m, "test"] for m in METHODS}
        save(f"cross_simulator_{label(d)}.csv", out, names)
    if len(data) == 1:
        return
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    xs = np.arange(len(accuracy))
    for ax, fraction in zip(axes, (0.2, 1.0)):
        j = int(np.argmin(np.abs(np.array(fractions) - fraction)))
        for method, (colour, marker, name) in STYLE.items():
            ax.plot(xs, [acc[method][j] for acc in accuracy.values()], color=colour, marker=marker, ms=7, mec="white",
                    mew=1.5, label=name)
        ax.set(xticks=xs, xlabel="test set", title=f"{100 * fractions[j]:.0f}% of the squeeze used")
        ax.set_xticklabels(list(accuracy), rotation=20, ha="right")
    axes[0].set_ylabel("ripeness accuracy, test grasps [%]")
    axes[0].legend(loc="lower left")
    fig.suptitle(f"Accuracy on other simulations of the test grasps; nothing refitted (seeds "
                 f"{[s['seed'] for s, _ in pairs]})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save("cross_simulator.png", fig, names)

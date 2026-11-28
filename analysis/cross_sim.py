"""Score an experiment pair's saved models on another simulation of the same test grasps.

Nothing is refitted. The test data (one file per seed, "{seed}" replaced) is another simulator,
brake pressure or the deformable fruit, made by `scripts/simulate.py data --split test` with the
training seed and number of grasps; labels, firmness and geometry of every test grasp must match.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from analysis.report import save, table
from analysis.robustness import METHODS, METRICS, Evaluator
from analysis.runs import load_pair
from baselines.physics import travel_cut_indices
from sim.config import resolve
from sim.dataset import load_dataset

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


def cross_sim(snn: str, lstm: str, data: str, experiments, device: str, seeds=None) -> None:
    pairs = load_pair(experiments, snn, lstm, seeds)
    if len(pairs) > 1 and "{seed}" not in data:
        raise SystemExit("several seeds have different fruits: --data must contain {seed}, one test file per seed")
    per_seed = []
    for snn_run, lstm_run in pairs:
        ev = Evaluator(snn_run, lstm_run, device)
        own = ev(ev.data["X"][ev.test_idx])
        other = load_dataset(resolve(data.replace("{seed}", str(snn_run["seed"]))))
        rows = match_rows(ev.data, ev.test_idx, other)
        cut = np.stack([travel_cut_indices(other, f) for f in ev.fractions], axis=1)[rows]
        lengths = other["lengths"][rows]
        per_seed.append({"training": own, "test": ev(other["X"][rows, :int(lengths.max())], lengths, cut),
                         "reproduced": ev.reproduced(own), "describe": (describe(ev.data), describe(other))})
    (name_a, a), (name_b, b) = per_seed[0]["describe"]
    fractions = pairs[0][0]["config"]["baseline"]["travel_fractions"]
    print(f"\nSNN {snn}, LSTM {lstm}, physics baseline, seeds {[s['seed'] for s, _ in pairs]}: trained on {name_a} data, "
          f"tested on {name_b} data ({data}). Scores on the training data equal the stored ones: largest difference "
          f"{max(r['reproduced'] for r in per_seed):.1e}. Shared settings that differ: "
          + (", ".join(f"{k} {a[k]} -> {b[k]}" for k in sorted(a.keys() & b.keys()) if a[k] != b[k]) or "none"))
    out = []
    for key, title in METRICS:
        mean = {(m, w): 100 * np.mean([r[w][m][key] for r in per_seed], axis=0) for m in METHODS for w in ("training", "test")}
        print(f"\n{title}: training data / test data (change)\n" + table(["travel", *METHODS], [[f"{100 * f:.0f}%"] + [
            f"{mean[m, 'training'][j]:.1f} / {mean[m, 'test'][j]:.1f} ({mean[m, 'test'][j] - mean[m, 'training'][j]:+.1f})"
            for m in METHODS] for j, f in enumerate(fractions)]))
        out += [{"metric": key, "method": m, "travel_fraction": f, "training_data": mean[m, "training"][j],
                 "test_data": mean[m, "test"][j], "test_data_file": data} for m in METHODS for j, f in enumerate(fractions)]
    save(f"cross_simulator_{Path(data).stem.replace('_seed{seed}', '')}.csv", out, [f"{snn}/snn", f"{lstm}/lstm"])

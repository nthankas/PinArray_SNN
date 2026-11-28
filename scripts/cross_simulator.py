#!/usr/bin/env python3
"""Score an experiment's saved models on another simulation of the same test grasps.

    python scripts/cross_simulator.py --snn 05c_snn_adlif_nobias --lstm 03_matched_equal --seeds 0 \\
        --data data/mujoco_contact/grasps.npz
    python scripts/cross_simulator.py --snn 08_snn_mujoco --lstm 07_lstm_mujoco --seeds 0 1 2 \\
        --data data/mujoco/test_31kPa_seed{seed}.npz

Nothing is trained or refitted. The models are the saved weights of two run_seeds.py
experiments trained on the same data (analytic or MuJoCo, as their result files say), and
the physics baseline's ripeness thresholds are fitted on the train split of that training
dataset, as in run_seeds.py. --data is the dataset to test on, one file per seed ({seed} is
replaced by the seed): another simulator, another brake pressure or the deformable fruit
(scripts/mujoco_generate_data.py, e.g. with --split test), made with the training seed and
number of grasps so that its test grasps are the same fruits. This is checked: labels,
firmness and fruit geometry of every test grasp must be equal.

Prints the settings in which the test data differs from the training data, then accuracy
and median firmness error per travel fraction on both datasets side by side, averaged over
seeds. With --out the numbers are also written to a JSON file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from baselines.physics import travel_cut_indices  # noqa: E402
from scripts.count_operations import load_runs  # noqa: E402
from scripts.robustness import METHODS, METRICS, Evaluator  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.dataset import load_dataset  # noqa: E402

FRUIT_KEYS = ("y", "fruit_k_f_base", "fruit_width", "fruit_length", "fruit_taper", "fruit_offset", "fruit_tilt")


def match_rows(train: dict, test_idx: np.ndarray, other: dict) -> np.ndarray:
    """Rows of `other` that hold the training dataset's test grasps test_idx. Exits if they are not the same fruits."""
    index = other["grasp_index"] if "grasp_index" in other else np.arange(len(other["y"]))
    row_of = {int(g): r for r, g in enumerate(index)}
    missing = [int(i) for i in test_idx if int(i) not in row_of]
    if missing:
        raise SystemExit(f"{len(missing)} of the {len(test_idx)} test grasps (e.g. grasp {missing[0]}) are not in "
                         "the test data: was it made with the training number of grasps?")
    rows = np.array([row_of[int(i)] for i in test_idx])
    if not (other["split"][rows] == 2).all():
        raise SystemExit("the training test grasps are not test grasps in the test data: different number of grasps?")
    for key in FRUIT_KEYS:
        if not np.array_equal(train[key][test_idx], other[key][rows]):
            raise SystemExit(f"the test grasps are not the same fruits ({key} differs): make the test data with "
                             "the training seed and number of grasps")
    return rows


def describe(data: dict) -> str:
    if "fruit_model" in data:
        return f"MuJoCo, {data['fruit_model']} fruit"
    return "MuJoCo" if "mujoco" in yaml.safe_load(str(data["config_yaml"])) else "analytic"


def differences(train_cfg: dict, test_cfg: dict, prefix: str = "") -> list[str]:
    """Settings in which the test data was made differently from the training data (models and seed left out)."""
    lines = []
    for k in sorted(set(train_cfg) | set(test_cfg), key=str):
        name = f"{prefix}{k}"
        if name in ("models", "seed"):
            continue
        if k not in train_cfg or k not in test_cfg:
            lines.append(f"{name}: only in the {'training' if k in train_cfg else 'test'} data")
        elif isinstance(train_cfg[k], dict) and isinstance(test_cfg[k], dict):
            lines += differences(train_cfg[k], test_cfg[k], f"{name}.")
        elif train_cfg[k] != test_cfg[k]:
            lines.append(f"{name}: {train_cfg[k]} -> {test_cfg[k]}")
    return lines


def run_seed(snn_run: dict, lstm_run: dict, path: Path, args) -> dict:
    ev = Evaluator(snn_run, lstm_run, args.device, args.batch)
    te = ev.test_idx
    own = ev(ev.data["X"][te])
    worst = max(max(d.values()) for d in ev.reproduced(own).values())

    other = load_dataset(path)
    rows = match_rows(ev.data, te, other)
    cut = np.stack([travel_cut_indices(other, f) for f in ev.fractions], axis=1)[rows]
    lengths = other["lengths"][rows]
    test = ev(other["X"][rows, :int(lengths.max())], lengths, cut)
    return {"seed": snn_run["seed"], "data": str(path), "test_grasps": int(len(te)),
            "reproduced_max_difference": float(worst),
            "differences": [f"data: {describe(ev.data)} -> {describe(other)}"]
            + differences(ev.cfg, yaml.safe_load(str(other["config_yaml"]))),
            "training": own, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snn", required=True, help="experiment folder holding the SNN weights")
    ap.add_argument("--lstm", required=True, help="experiment folder holding the LSTM weights")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed both experiments have")
    ap.add_argument("--data", required=True, help="dataset to test on (.npz); {seed} is replaced by the seed")
    ap.add_argument("--out", default=None, help="also write the numbers to this JSON file")
    ap.add_argument("--batch", type=int, default=48, help="grasps per forward pass")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    snn_runs = {r["seed"]: r for r in load_runs(args.snn, "snn", args.seeds)}
    lstm_runs = {r["seed"]: r for r in load_runs(args.lstm, "lstm", args.seeds)}
    seeds = sorted(set(snn_runs) & set(lstm_runs))
    if not seeds:
        raise SystemExit("the two experiments have no seed in common")
    if len(seeds) > 1 and "{seed}" not in args.data:
        raise SystemExit("several seeds have different fruits: --data must contain {seed}, one test file per seed")
    per_seed = []
    for seed in seeds:
        path = resolve(args.data.replace("{seed}", str(seed)))
        per_seed.append(run_seed(snn_runs[seed], lstm_runs[seed], path, args))
        print(f"  seed {seed}: {per_seed[-1]['test_grasps']} test grasps scored on {path.name}", flush=True)
        torch.cuda.empty_cache()

    first = per_seed[0]
    simulator = snn_runs[seeds[0]].get("simulator", "analytic")
    fractions = snn_runs[seeds[0]]["config"]["baseline"]["travel_fractions"]
    seed_note = f"seed {seeds[0]}" if len(seeds) == 1 else f"mean over seeds {', '.join(map(str, seeds))}"
    print(f"\nSNN {args.snn}, LSTM {args.lstm}, physics baseline; trained on {simulator} data. "
          f"Test split ({first['test_grasps']} grasps), {seed_note}.")
    print(f"Test data {args.data} differs from the training data in:")
    for line in first["differences"]:
        print(f"  {line}")
    worst = max(r["reproduced_max_difference"] for r in per_seed)
    print(f"Scores on the training data equal the stored ones: {'yes' if worst < 1e-6 else 'NO'} "
          f"(largest difference {worst:.1e})")

    summary = {}
    for key, title in METRICS:
        print(f"\n{title}: training data / test data (change)")
        print(f"{'travel':>7s} | " + " | ".join(f"{m:^22s}" for m in METHODS))
        for method in METHODS:
            for which in ("training", "test"):
                v = np.array([r[which][method][key] for r in per_seed])                   # [seeds, F]
                summary.setdefault(method, {}).setdefault(which, {})[key] = v.mean(axis=0).tolist()
        for j, f in enumerate(fractions):
            cells = []
            for method in METHODS:
                a, b = (100 * summary[method][w][key][j] for w in ("training", "test"))
                cells.append(f"{a:5.1f} / {b:5.1f} ({b - a:+5.1f})")
            print(f"{100 * f:6.0f}% | " + " | ".join(f"{c:^22s}" for c in cells))

    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"snn": args.snn, "lstm": args.lstm, "seeds": seeds, "data": args.data, "simulator": simulator,
                       "fractions": fractions, "summary": summary, "per_seed": per_seed}, f, indent=2)
        print(f"\nNumbers -> {out}")


if __name__ == "__main__":
    main()

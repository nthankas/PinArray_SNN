#!/usr/bin/env python3
"""Train the physics formula's thresholds and one network per seed, and print the test scores.

    python scripts/train.py cage10_snn --seeds 0             # config configs/cage10_snn.yaml, model from the name
    python scripts/train.py my_run --model lstm --config config.yaml --seeds 0 1 2

Results go to outputs/experiments/<experiment>/: <model>_seed<k>.json (config, code version, loss history,
scores), <model>_seed<k>.pt (weights) and <model>.log. Seeds that have a result file are not rerun, and a folder
takes one set of settings. The grasps of a seed are simulated once and cached in data/mujoco/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.report import table  # noqa: E402
from models.train import run_experiment  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402

MODELS = {"lstm": "the LSTM on the sensor readings", "snn": "the SNN", "lstm_spikes": "the LSTM on the SNN's input"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", help="experiment name: the folder under outputs/experiments/")
    ap.add_argument("--name", help="the same, as an option")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--model", choices=MODELS, help="; ".join(f"{k}: {v}" for k, v in MODELS.items()) +
                    " (default: snn or lstm_spikes for a name ending in _snn or _lstmchange, else lstm)")
    ap.add_argument("--config", help="config file (default: configs/<experiment>.yaml if there is one, else config.yaml)")
    ap.add_argument("--sim", default="mujoco", choices=("mujoco", "analytic"), help="simulator that makes the data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compile", action="store_true", help="snn: compile the neuron update for the training steps (faster)")
    args = ap.parse_args()
    name = args.experiment or args.name or ap.error("give an experiment name")
    kind = args.model or {"snn": "snn", "lstmchange": "lstm_spikes"}.get(name.rsplit("_", 1)[-1], "lstm")
    config = args.config or (p if (p := resolve(f"configs/{name}.yaml")).exists() else None)
    if args.compile:
        import triton
        from models import nets
        # RTX 50 with a driver older than CUDA 13: Triton's own ptxas-blackwell builds code the driver crashes on
        os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", str(Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"))
        nets.train_step = torch.compile(nets.neuron_step)
    if args.sim == "mujoco":
        from mujoco_sim.config import load_config as load_mujoco_config
        from mujoco_sim.dataset import rigid_config
        full = load_mujoco_config(config)
        workers, cfg = int(full["mujoco"]["dataset"]["workers"]), rigid_config(full)
    else:
        cfg, workers = load_config(config), 1
    runs, log = run_experiment(resolve("outputs/experiments") / name, kind, args.seeds, cfg, args.sim, workers, args.device)

    log(f"\nTest split, {len(runs)} seeds ({', '.join(str(r['seed']) for r in runs)}): mean +- standard deviation")
    for key, title in (("accuracy", "ripeness accuracy [%]"), ("k_f_median_rel_error", "median firmness error [%]")):
        rows = []
        for j, f in enumerate(runs[0]["fractions"]):
            b, m = (100 * np.array([r["results"][w][j]["test"][key] for r in runs]) for w in ("baseline", "model"))
            better = (m > b).sum() if key == "accuracy" else (m < b).sum()
            rows.append([f"{100 * f:.0f}%"] + [f"{v.mean():{'+' if i == 2 else ''}.1f} +- {v.std(ddof=1) if len(v) > 1 else 0:.1f}"
                                               for i, v in enumerate((b, m, m - b))] + [f"{better} of {len(runs)}"])
        log(f"\n{title}\n" + table(["travel", "formula", kind, f"{kind} - formula", f"seeds where {kind} is better"], rows))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train the physics baseline and a learned model over several seeds, and summarise.

    python scripts/train.py --name 06_snn_example --model snn --seeds 0 1 2
    python scripts/train.py --name 07_lstm_mujoco --model lstm --seeds 0 1 2 --sim mujoco

An experiment is one set of settings in outputs/experiments/<name>/ (e.g. 05c_snn_adlif_nobias).
Each seed makes its own dataset (mujoco: rigid fruit, the same fruits, cached in data/mujoco/)
and writes <model>_seed<k>.json (config, code version, history, results), <model>_seed<k>.pt
(weights) and <model>.log. Seeds with a file are not rerun; a folder only takes one set of settings.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="experiment name: the folder under outputs/experiments/")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--model", default="lstm", choices=["lstm", "snn", "lstm_spikes"],
                    help="lstm_spikes: the LSTM on the SNN's spike input")
    ap.add_argument("--config", default=None, help="config file (default: config.yaml in the project root)")
    ap.add_argument("--sim", default="analytic", choices=("analytic", "mujoco"), help="simulator that makes the data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compile", action="store_true", help="snn: compile the neuron update (faster training, same results)")
    args = ap.parse_args()
    if args.compile:
        import triton
        from models import nets
        # RTX 50 with a driver older than CUDA 13: Triton's own ptxas-blackwell builds code the driver crashes on
        os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", str(Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"))
        nets.neuron_step = torch.compile(nets.neuron_step)
    cfg, workers = load_config(args.config), 1
    if args.sim == "mujoco":
        from mujoco_sim.config import load_config as load_mujoco_config
        from mujoco_sim.dataset import rigid_config
        full = load_mujoco_config(args.config)
        workers, cfg = int(full["mujoco"]["dataset"]["workers"]), rigid_config(full)
    runs, log = run_experiment(resolve("outputs/experiments") / args.name, args.model, args.seeds, cfg, args.sim, workers,
                               args.device)

    kind = args.model
    log(f"\nTest split, {len(runs)} seeds ({', '.join(str(r['seed']) for r in runs)}): mean +- standard deviation")
    for key, title in (("accuracy", "ripeness accuracy [%]"), ("k_f_median_rel_error", "median firmness error [%]")):
        rows = []
        for j, f in enumerate(runs[0]["fractions"]):
            b, m = (100 * np.array([r["results"][w][j]["test"][key] for r in runs]) for w in ("baseline", "model"))
            better = (m > b).sum() if key == "accuracy" else (m < b).sum()
            rows.append([f"{100 * f:.0f}%"] + [f"{v.mean():{'+' if i == 2 else ''}.1f} +- {v.std(ddof=1) if len(v) > 1 else 0:.1f}"
                                               for i, v in enumerate((b, m, m - b))] + [f"{better} of {len(runs)}"])
        log(f"\n{title}\n" + table(["travel", "baseline", kind, f"{kind} - baseline", f"seeds where {kind} is better"], rows))


if __name__ == "__main__":
    main()

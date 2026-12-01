#!/usr/bin/env python3
"""Evaluate saved experiments; nothing is trained. Figures and tables go to outputs/report/.

    python scripts/evaluate.py compare mujoco_robust_lstm/lstm mujoco_robust_change24/snn   # or <experiment>: all its models
    python scripts/evaluate.py energy development/03_matched_equal/lstm development/05c_snn_adlif_nobias/snn   # SNNs with time-step spike input only
    python scripts/evaluate.py robustness --lstm mujoco_robust_lstm --snn mujoco_robust_change24
    python scripts/evaluate.py cross-sim --lstm mujoco_robust_lstm --snn mujoco_robust_change24 --data data/mujoco/test_24kPa_seed{seed}.npz
    python scripts/evaluate.py latency --lstm development/03_matched_equal --snn development/05c_snn_adlif_nobias
    python scripts/evaluate.py index
    python scripts/evaluate.py all --lstm development/03_matched_equal --snn development/05c_snn_adlif_nobias   # compare, energy, robustness, index

Experiments 01 to 06 (analytic simulator) are passed as development/<name>.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from sim.config import resolve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--experiments", default=str(resolve("outputs/experiments")), help="folder of the experiments")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed there is")
    pair = argparse.ArgumentParser(add_help=False, parents=[common])
    pair.add_argument("--lstm", required=True, help="experiment holding the LSTM weights")
    pair.add_argument("--snn", required=True, help="experiment holding the SNN weights")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", parents=[common], help="accuracy, firmness error and force per travel fraction")
    c.add_argument("runs", nargs="+", help="<experiment>/<model>, or <experiment> for all its models")
    c.add_argument("--targets", type=float, nargs="+", default=[80.0, 85.0, 90.0], help="accuracies in %%")
    sub.add_parser("energy", parents=[common], help="operations and energy per step").add_argument(
        "runs", nargs="+", help="<experiment>/<model>, model lstm or snn")
    r = sub.add_parser("robustness", parents=[pair], help="more sensor noise and dead pins")
    r.add_argument("--noise", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0], help="multiples of sensor.noise_sigma_N")
    r.add_argument("--dead", type=int, nargs="+", default=[0, 1, 2, 5, 10], help="numbers of dead pins")
    r.add_argument("--draws", type=int, default=10, help="random choices of the dead pins")
    sub.add_parser("cross-sim", parents=[pair], help="score on another simulation of the test grasps").add_argument(
        "--data", required=True, nargs="+", help="datasets to test on (.npz); {seed} is replaced by the seed")
    sub.add_parser("latency", parents=[pair], help="decision time with a stopping rule, and compute time per step")
    sub.add_parser("index", parents=[common], help="one row per result file")
    sub.add_parser("all", parents=[pair], help="compare, energy, robustness and index for an LSTM and an SNN")
    a = ap.parse_args()

    from analysis import compare, cross_sim, energy, index, latency, robustness
    runs = [f"{a.lstm}/lstm", f"{a.snn}/snn"] if a.command == "all" else getattr(a, "runs", None)
    if a.command in ("compare", "all"):
        compare.compare(runs, a.experiments, getattr(a, "targets", (80.0, 85.0, 90.0)), a.seeds)
    if a.command in ("energy", "all"):
        energy.energy(runs, a.experiments, a.device, a.seeds)
    if a.command in ("robustness", "all"):
        kw = {k: getattr(a, k) for k in ("noise", "dead", "draws") if hasattr(a, k)}
        robustness.robustness(a.snn, a.lstm, a.experiments, a.device, a.seeds, **kw)
    if a.command == "cross-sim":
        cross_sim.cross_sim(a.snn, a.lstm, a.data, a.experiments, a.device, a.seeds)
    if a.command == "latency":
        latency.latency(a.snn, a.lstm, a.experiments, a.device, a.seeds)
    if a.command in ("index", "all"):
        index.index(a.experiments)


if __name__ == "__main__":
    main()

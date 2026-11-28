"""Decision latency: when the ripeness class of each method settles during the squeeze, and compute time per step.

Stopping rule: from both-finger contact on, a method decides at the first step at which its class has been the
same for K steps in a row; if that never happens before closing stops (hold start), it decides there. LSTM and
SNN are read at every sensor step; the physics baseline is refitted on a grid of travel fractions (every 5%),
so its K counts grid points and its times are only as fine as that grid. Compute times are wall-clock on this
CPU/GPU, not neuromorphic hardware; for the SNN on event-driven hardware see the operation counts of `energy`.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from analysis.report import save, table
from analysis.robustness import STYLE, Evaluator
from analysis.runs import load_pair
from baselines.physics import classify, fit_thresholds, peak_force_at, travel_cut_indices
from models.data import lstm_inputs, snn_inputs
from models.train import predict
from sim.dataset import ripeness_class
from sim.plotstyle import apply_style, plt

KS = (2, 4, 8)
GRID = np.round(np.arange(1, 20) * 0.05, 2)                    # 5..95%; the last grid point is the hold start


def decide(classes: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """Per row of classes [n, S], the first column whose class has held for k columns in a row, else the last valid one."""
    run = np.ones(classes.shape, dtype=int)
    for s in range(1, classes.shape[1]):
        run[:, s] = np.where(classes[:, s] == classes[:, s - 1], run[:, s - 1] + 1, 1)
    hit = (run >= k) & valid
    return np.where(hit.any(axis=1), hit.argmax(axis=1), valid.sum(axis=1) - 1)


def wall_times(fn, n: int = 36, warmup: int = 3) -> np.ndarray:
    """Wall-clock times [ms] of fn(i) for i = warmup .. warmup + n - 1, after fn(0 .. warmup - 1) as a warm-up."""
    times = []
    for i in range(warmup + n):
        start = time.perf_counter()
        fn(i)
        times.append(time.perf_counter() - start)
    return 1000 * np.array(times[warmup:])


def run_seed(snn_run: dict, lstm_run: dict, device: str) -> tuple[list[dict], dict]:
    ev = Evaluator(snn_run, lstm_run, device)
    cfg, data, te, dt = ev.cfg, ev.data, ev.test_idx, 1000.0 / ev.cfg["sensor"]["sample_rate_hz"]
    X, tr, both, hold = data["X"][te], data["train_idx"], data["both_contact_idx"][te], data["hold_start_idx"][te]
    n, T = X.shape[:2]
    dist, force = X[..., -1], {"fruit_force": data["fruit_force"][te]}
    rows = np.arange(n)

    def summary(method, k, step, cls):
        """Row of the table for decisions at time indices step [n] with classes cls [n]."""
        travel = (dist[rows, step] - dist[rows, both]) / (dist[rows, hold] - dist[rows, both])
        time_ms = (step - both) * dt
        return {"seed": snn_run["seed"], "method": method, "K": k, "accuracy": 100 * float((cls == ev.y.astype(int)).mean()),
                "median_ms": float(np.median(time_ms)), "p90_ms": float(np.percentile(time_ms, 90)),
                "travel_percent": 100 * float(np.mean(travel)), "peak_force_N": float(peak_force_at(force, step).mean())}

    out, test = [], {"X": X, "lengths": ev.lengths}
    steps = np.minimum(both[:, None] + np.arange(T)[None, :], T - 1)          # column 0: both-finger contact
    valid = both[:, None] + np.arange(T)[None, :] <= hold[:, None]
    per_step = {}
    for name, x in (("lstm", lstm_inputs(test, cfg)), ("snn", snn_inputs(test, cfg))):
        model, mean, std = ev.models[name]
        x = torch.as_tensor(x, device=device)
        k = np.exp(predict(model, x, torch.as_tensor(steps, device=device), ev.batch).cpu().numpy() * std + mean)
        cls = ripeness_class(cfg, k / cfg["fruit"]["k_f_reference"])
        for K in KS:
            d = decide(cls, valid, K)
            out.append(summary(name, K, steps[rows, d], cls[rows, d]))

        def one(i, model=model, x=x):
            with torch.no_grad():
                model(x[i:i + 1, :ev.lengths[i]])
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        per_step[name] = float(np.median(wall_times(one) / ev.lengths[3:39]))

    cut_all = np.stack([travel_cut_indices(data, f) for f in GRID] + [data["hold_start_idx"]], axis=1)
    cut = cut_all[te]
    cls = np.stack([classify(ev.stiffness(X, cut[:, j]), fit_thresholds(
        ev.stiffness(data["X"][tr], cut_all[tr, j]), data["y"][tr].astype(int), ev.order), ev.order)
        for j in range(cut.shape[1])], axis=1)
    for K in KS:
        d = decide(cls, np.ones_like(cls, dtype=bool), K)
        out.append(summary("baseline (5% grid)", K, cut[rows, d], cls[rows, d]))
    per_step["baseline (one estimate)"] = float(np.median(wall_times(lambda i: ev.stiffness(X[i:i + 1], cut[i:i + 1, -1]))))
    return out, per_step


def latency(snn: str, lstm: str, experiments, device: str, seeds=None) -> None:
    pairs = load_pair(experiments, snn, lstm, seeds)
    results = [run_seed(s, l, device) for s, l in pairs]
    rows = [r for res, _ in results for r in res]
    print(f"\nDecision after both-finger contact; K = steps in a row with the same class (25 ms each; baseline: 5% grid "
          f"points). Seeds {[s['seed'] for s, _ in pairs]}.\n" + table(
              ["seed", "method", "K", "accuracy [%]", "median [ms]", "p90 [ms]", "travel [%]", "peak force [N]"],
              [[r["seed"], r["method"], r["K"], f"{r['accuracy']:.1f}", f"{r['median_ms']:.0f}", f"{r['p90_ms']:.0f}",
                f"{r['travel_percent']:.1f}", f"{r['peak_force_N']:.2f}"] for r in rows]))
    print(f"\nWall-clock compute [ms] on {device} (batch 1; per 25 ms step for the models, per estimate for the baseline; "
          "not neuromorphic hardware: see `evaluate.py energy` for the SNN's event-driven operation counts)")
    for (s, _), (_, per_step) in zip(pairs, results):
        print(f"  seed {s['seed']}: " + ", ".join(f"{m} {v:.3f}" for m, v in per_step.items()))
    names = [f"{snn}/snn", f"{lstm}/lstm"]
    save("latency.csv", rows + [{"seed": s["seed"], "method": m, "compute_ms": v, "device": device}
                                for (s, _), (_, per) in zip(pairs, results) for m, v in per.items()], names)
    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for key, (colour, marker, label) in STYLE.items():
        sel = [r for r in rows if r["method"].startswith(key)]
        ax.plot([r["median_ms"] for r in sel], [r["accuracy"] for r in sel], color=colour, marker=marker, ms=7, label=label)
        for r in sel:
            ax.annotate(f"K={r['K']}", (r["median_ms"], r["accuracy"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set(xlabel="median decision time after both-finger contact [ms]", ylabel="ripeness accuracy, test [%]",
           title="Accuracy vs decision time (stopping rule)")
    ax.legend()
    fig.tight_layout()
    save("latency.png", fig, names)

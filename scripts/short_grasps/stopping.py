"""Gentle grasp: each method stops squeezing at the first point of a 5% travel grid (squeeze only, no hold) where its
log firmness estimate is z validation standard deviations away from every class boundary, else at the end of the
squeeze. Sweeping z gives test accuracy against the mean peak force on the fruit at the stop. Boundaries: the true
class edges for the models, the fitted thresholds for the baseline. Writes outputs/short_grasps/stopping_<snn>_seed<seed>.pkl.
Usage: python -m scripts.short_grasps.stopping <seed> <device> <snn experiment> <lstm experiment>"""
import sys

import numpy as np
import torch

from analysis.robustness import Evaluator
from analysis.runs import load_pair
from baselines.physics import classify, fit_thresholds, peak_force_at, travel_cut_indices
from models.data import lstm_inputs, snn_inputs, travel_steps
from models.train import predict
from sim.config import resolve
from sim.dataset import ripeness_class

GRID = np.round(np.arange(1, 20) * 0.05, 2)                     # 5..95%, then the end of the squeeze
DEV = sys.argv[2]
ZS = np.round(np.arange(0, 3.01, 0.25), 2)
pairs = load_pair(resolve("outputs/experiments"), sys.argv[3], sys.argv[4], [int(sys.argv[1])])
res = {}
for snn, lstm in pairs:
    ev = Evaluator(snn, lstm, DEV)
    cfg, data = ev.cfg, ev.data
    cut = np.stack([travel_cut_indices(data, f) for f in GRID] + [data["hold_start_idx"]], axis=1)
    k_true, y = data["fruit_k_f_base"], data["y"].astype(int)
    tr, va, te = data["train_idx"], data["val_idx"], data["test_idx"]
    estimate, bounds = {}, {}
    for name, inputs in (("lstm", lstm_inputs), ("snn", snn_inputs)):
        model, mean, std = ev.models[name]
        for split, idx in (("val", va), ("test", te)):
            x = torch.as_tensor(inputs({"X": data["X"][idx], "lengths": data["lengths"][idx]}, cfg), device=DEV)
            c = cut[idx]
            if name == "snn" and cfg["encoding"].get("travel_step_mm"):      # the SNN's steps are travel steps
                c = np.take_along_axis(travel_steps(data["X"][idx], data["lengths"][idx], cfg), c, axis=1)
            estimate[name, split] = predict(model, x, torch.as_tensor(c, device=DEV), 12).cpu().numpy() * std + mean
        edges = np.log(np.asarray(cfg["fruit"]["class_edges_rel"]) * cfg["fruit"]["k_f_reference"])
        bounds[name] = np.repeat(edges[None, :], cut.shape[1], axis=0)
    thr = np.stack([fit_thresholds(ev.stiffness(data["X"][tr], cut[tr, g]), y[tr], ev.order) for g in range(cut.shape[1])])
    bounds["baseline"] = np.log(thr)
    for split, idx in (("val", va), ("test", te)):
        with np.errstate(divide="ignore", invalid="ignore"):
            estimate["baseline", split] = np.log(np.stack([ev.stiffness(data["X"][idx], cut[idx, g]) for g in range(cut.shape[1])], 1))
    force = {"fruit_force": data["fruit_force"][te]}
    rows = np.arange(len(te))
    for m in ("baseline", "lstm", "snn"):
        resid = estimate[m, "val"] - np.log(k_true[va])[:, None]
        sigma = np.nanstd(resid, axis=0)
        est = estimate[m, "test"]
        margin = np.nan_to_num(np.min(np.abs(est[:, :, None] - bounds[m][None]), axis=2) / sigma, nan=0.0)
        if m == "baseline":
            cls = np.stack([classify(np.exp(est[:, g]), thr[g], ev.order) for g in range(cut.shape[1])], 1)
        else:
            cls = ripeness_class(cfg, np.exp(est) / cfg["fruit"]["k_f_reference"])
        for z in ZS:
            hit = margin >= z
            stop = np.where(hit.any(axis=1), hit.argmax(axis=1), cut.shape[1] - 1)
            step = cut[te][rows, stop]
            res.setdefault((m, z), []).append((100 * (cls[rows, stop] == y[te]).mean(), peak_force_at(force, step).mean(),
                                               100 * np.append(GRID, 1.0)[stop].mean()))
    print(f"seed {snn['seed']} done", flush=True)
import pickle
pickle.dump(res, open(f"outputs/short_grasps/stopping_{sys.argv[3]}_seed{sys.argv[1]}.pkl", "wb"))
print("method    z  accuracy [%]  mean peak force [N]  mean stop [% of squeeze]")
for (m, z), v in res.items():
    a, f, t = np.mean(v, axis=0)
    print(f"{m:8s} {z:4.2f}  {a:11.1f}  {f:19.2f}  {t:10.1f}")

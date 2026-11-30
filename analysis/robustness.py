"""Test accuracy of the physics baseline, the LSTM and the SNN with more sensor noise and with dead pins.

Only the test grasps change; what was fixed on clean data stays fixed (baseline thresholds and
assumed noise, encoder threshold, LSTM input scaling). More noise: each test grasp's noise is drawn
again with a larger sigma, as sigma times the same standard normals (no physics is rerun, so MuJoCo
experiments work too). Dead pins: k pins,
drawn per grasp, read offset + drift + noise but no force; those dead at k are dead at larger k too.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from analysis.report import save, table
from analysis.runs import load_pair, run_dataset
from baselines.physics import classify, estimate_pins, fit_thresholds, fruit_stiffness, stiffness_order, travel_cut_indices
from models.data import lstm_inputs, snn_inputs, travel_steps
from models.nets import load_model
from models.train import predict
from sim.dataset import ripeness_class, sensor_part
from sim.plotstyle import MUTED, apply_style, plt

METHODS = ("baseline", "lstm", "snn")
STYLE = {"baseline": (MUTED, "o", "physics baseline"), "lstm": ("#2a78d6", "s", "LSTM"), "snn": ("#eb6834", "^", "SNN")}
METRICS = (("accuracy", "Ripeness accuracy [%]"), ("error", "Median firmness error [%]"))


def used(fraction: float) -> str:
    """Plot title for a travel fraction; 1.0 is the whole grasp, the squeeze and the hold."""
    return "whole grasp (squeeze + 1 s hold)" if fraction >= 1.0 else f"{100 * fraction:.0f}% of the squeeze used"


def dead_pin_readings(X: np.ndarray, sensor_only: np.ndarray, dead: np.ndarray) -> np.ndarray:
    """Copy of the readings X [n, T, P + 1] in which the pins dead [n, P] read only offset, drift and noise."""
    out = X.copy()
    mask = np.broadcast_to(dead[:, None, :], sensor_only.shape)
    out[..., :-1][mask] = sensor_only[mask]
    return out


class Evaluator:
    """Scores the three methods on altered test readings of the dataset both runs were trained on."""

    def __init__(self, snn_run: dict, lstm_run: dict, device: str, batch: int = 12):
        # batch 12: at 48 the LSTM needed about 7.8 GB of GPU memory on the longest grasps (0.5 mm/s test sets)
        cfg = self.cfg = snn_run["config"]
        self.device, self.batch = device, batch
        shared = lambda c: {k: v for k, v in c.items() if k not in ("models", "encoding")}   # the LSTM uses neither
        if shared(cfg) != shared(lstm_run["config"]) or lstm_run.get("simulator", "analytic") != snn_run.get("simulator", "analytic"):
            raise SystemExit("the two experiments were not run on the same data settings")
        data = self.data = run_dataset(snn_run)
        self.fractions = cfg["baseline"]["travel_fractions"]
        tr, te = data["train_idx"], data["test_idx"]
        self.test_idx, self.lengths, self.k_true, self.y = te, data["lengths"][te], data["fruit_k_f_base"][te], data["y"][te]
        cut = np.stack([travel_cut_indices(data, f) for f in self.fractions], axis=1)
        self.cut, self.order = cut[te], stiffness_order(cfg)
        self.k_s, self.noise_sigma = float(data["k_s"]), float(data["noise_sigma"])
        self.thresholds = [fit_thresholds(self.stiffness(data["X"][tr], cut[tr, j]), data["y"][tr].astype(int), self.order)
                           for j in range(len(self.fractions))]
        self.models = {k: load_model(k, r["weights"], data["X"].shape[2] - 1, device) for k, r in (("lstm", lstm_run), ("snn", snn_run))}
        self.stored = {"baseline": snn_run["results"]["baseline"], "lstm": lstm_run["results"]["model"],
                       "snn": snn_run["results"]["model"]}

    def stiffness(self, X, cut):
        return fruit_stiffness(*estimate_pins(X, cut, self.k_s, self.noise_sigma, self.cfg["baseline"]))

    def score(self, k: np.ndarray, y_pred: np.ndarray) -> dict:
        with np.errstate(invalid="ignore"):
            error = np.nanmedian(np.abs(k / self.k_true[:, None] - 1.0), axis=0)
        return {"accuracy": (y_pred == self.y.astype(int)[:, None]).mean(axis=0).tolist(), "error": error.tolist()}

    def __call__(self, X: np.ndarray, lengths: np.ndarray | None = None, cut: np.ndarray | None = None) -> dict:
        """Accuracy and median firmness error per fraction of each method on test readings X [n, T, P + 1]
        (by default with the training dataset's lengths and cut indices)."""
        cfg, F = self.cfg, range(len(self.fractions))
        lengths, cut = self.lengths if lengths is None else lengths, self.cut if cut is None else cut
        k_base = np.stack([self.stiffness(X, cut[:, j]) for j in F], axis=1)
        out = {"baseline": self.score(k_base, np.stack([classify(k_base[:, j], self.thresholds[j], self.order) for j in F], 1))}
        test = {"X": X, "lengths": lengths}
        spikes, snn_cut, steps = snn_inputs(test, cfg), cut, lengths
        if cfg["encoding"].get("travel_step_mm"):                 # the SNN's steps are travel steps, not samples
            step = travel_steps(X, lengths, cfg)
            snn_cut, steps = np.take_along_axis(step, cut, axis=1), step[np.arange(len(step)), lengths - 1] + 1
        for name, x, c in (("lstm", lstm_inputs(test, cfg), cut), ("snn", spikes, snn_cut)):
            model, mean, std = self.models[name]
            k = np.exp(predict(model, torch.as_tensor(x, device=self.device), torch.as_tensor(c, device=self.device),
                               self.batch).cpu().numpy() * std + mean)
            out[name] = self.score(k, ripeness_class(cfg, k / cfg["fruit"]["k_f_reference"]))
        out["snn_input_spikes_per_channel_per_step"] = float(spikes[np.arange(spikes.shape[1])[None, :] < steps[:, None]].mean())
        return out

    def reproduced(self, clean: dict) -> float:
        """Largest difference between the clean scores and the ones stored with the weights."""
        return max(float(np.abs(np.array([r["test"][key] for r in self.stored[m]]) - clean[m][ours]).max())
                   for m in METHODS for key, ours in (("accuracy", "accuracy"), ("k_f_median_rel_error", "error")))


def run_seed(snn_run: dict, lstm_run: dict, noise, dead, draws: int, device: str) -> dict:
    ev = Evaluator(snn_run, lstm_run, device)
    cfg, data, te = ev.cfg, ev.data, ev.test_idx
    X_clean = data["X"][te]
    sensor = sensor_part(cfg, data, te)
    result = {"seed": snn_run["seed"], "noise": {}, "dead": {str(k): [] for k in dead}}
    for factor in noise:
        X = X_clean.copy()
        if factor != 1.0:
            noisy = copy.deepcopy(cfg)
            noisy["sensor"]["noise_sigma_N"] = cfg["sensor"]["noise_sigma_N"] * factor
            X[..., :-1] += sensor_part(noisy, data, te) - sensor
        result["noise"][f"{factor:g}"] = [ev(X)]
    clean = result["noise"]["1"][0]
    result["reproduced"] = ev.reproduced(clean)
    if result["reproduced"] > 1e-6:
        raise SystemExit(f"clean test results differ from the stored ones by up to {result['reproduced']:.2e}")
    n, p = sensor.shape[0], sensor.shape[2]
    for draw in range(draws):
        order = np.argsort(np.random.default_rng([int(cfg["seed"]), 7919, draw]).random((n, p)), axis=1)
        for k in dead:
            mask = np.zeros((n, p), dtype=bool)
            np.put_along_axis(mask, order[:, :k], True, axis=1)
            result["dead"][str(k)].append(clean if k == 0 else ev(dead_pin_readings(X_clean, sensor, mask)))
        print(f"  seed {snn_run['seed']}: dead pins, draw {draw + 1} of {draws} done", flush=True)
    return result | {"test_grasps": int(n), "touching_pins_per_grasp": float((data["contact_idx"][te] >= 0).sum(1).mean())}


def summarise(per_seed: list[dict], what: str) -> dict:
    """Per condition and method: mean over seeds and draws, sd over draws (averaged over seeds), sd over seeds."""
    out = {}
    for cond in per_seed[0][what]:
        rows = [r[what][cond] for r in per_seed]                                   # [seeds][draws]
        out[cond] = {"snn_input_spikes_per_channel_per_step": float(np.mean(
            [d["snn_input_spikes_per_channel_per_step"] for draws in rows for d in draws]))}
        for method in METHODS:
            out[cond][method] = {}
            for key, _ in METRICS:
                v = np.array([[d[method][key] for d in draws] for draws in rows], dtype=float)   # [seeds, draws, F]
                out[cond][method][key] = {"mean": v.mean(axis=(0, 1)).tolist(),
                                          "sd_draws": v.std(axis=1, ddof=1).mean(axis=0).tolist() if v.shape[1] > 1 else None,
                                          "sd_seeds": v.mean(axis=1).std(axis=0, ddof=1).tolist() if len(v) > 1 else None}
    return out


def report(title: str, rows: dict, fractions, clean: str, xs, xlabel: str, name: str, experiments) -> None:
    """Tables (value, ± sd over draws, change from the clean row in brackets) and a plot of the accuracy."""
    for key, metric in METRICS:
        lines = [[method, cond] + [f"{100 * m:.1f}" + (f" ±{100 * s:.1f}" if s is not None else "") + (
            f" ({100 * (m - b):+.1f})" if cond != clean else "") for m, b, s in zip(
                row[method][key]["mean"], rows[clean][method][key]["mean"],
                row[method][key]["sd_draws"] if cond != clean and row[method][key]["sd_draws"] else [None] * len(fractions))]
            for method in METHODS for cond, row in rows.items()]
        print(f"\n{metric}, {title}\n" + table(["method", ""] + [f"{100 * f:.0f}%" for f in fractions], lines))
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    for ax, fraction in zip(axes, (0.2, 1.0)):
        j = int(np.argmin(np.abs(np.array(fractions) - fraction)))
        for method, (colour, marker, label) in STYLE.items():
            acc = [row[method]["accuracy"] for row in rows.values()]
            ax.errorbar(xs, [100 * a["mean"][j] for a in acc], [100 * a["sd_draws"][j] if a["sd_draws"] else 0 for a in acc],
                        color=colour, marker=marker, ms=7, mec="white", mew=1.5, capsize=3, label=label)
        ax.set(xticks=xs, xlabel=xlabel, title=used(fractions[j]))
    axes[0].set_ylabel("ripeness accuracy, test split [%]")
    axes[0].legend(loc="lower left")
    fig.suptitle(f"Accuracy, {title}; nothing refitted", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(name, fig, experiments)


def robustness(snn: str, lstm: str, experiments, device: str, seeds=None, noise=(1.0, 1.5, 2.0, 3.0),
               dead=(0, 1, 2, 5, 10), draws: int = 10) -> None:
    if 1.0 not in noise or 0 not in dead:
        raise SystemExit("--noise must include 1 and --dead must include 0: they are the clean reference")
    pairs = load_pair(experiments, snn, lstm, seeds)
    per_seed = [run_seed(s, lstm_run, noise, dead, draws, device) for s, lstm_run in pairs]
    first, fractions, names = per_seed[0], pairs[0][0]["config"]["baseline"]["travel_fractions"], [f"{snn}/snn", f"{lstm}/lstm"]
    summary = {"noise": summarise(per_seed, "noise"), "dead": summarise(per_seed, "dead")}
    print(f"\nSNN {snn}, LSTM {lstm}, physics baseline; test split ({first['test_grasps']} grasps, one grasp = "
          f"{100 / first['test_grasps']:.2f} points), seeds {[r['seed'] for r in per_seed]}. Clean results equal the "
          f"stored ones (largest difference {max(r['reproduced'] for r in per_seed):.1e}). On average "
          f"{first['touching_pins_per_grasp']:.1f} of the 50 pins touch the fruit; {draws} draws of dead pins.")
    report("more sensor noise (x sigma)", summary["noise"], fractions, "1", list(noise),
           "sensor noise [multiple of the configured sigma]", "robustness_noise.png", names)
    report("dead pins (offset, drift and noise, no force)", summary["dead"], fractions, "0", list(dead),
           "dead pins out of 50 (random per grasp)", "robustness_dead_pins.png", names)
    save("robustness.json", {"snn": snn, "lstm": lstm, "seeds": [r["seed"] for r in per_seed], "fractions": fractions,
                                  "draws": draws, "summary": summary, "per_seed": per_seed}, names)

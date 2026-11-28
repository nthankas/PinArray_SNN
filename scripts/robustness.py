#!/usr/bin/env python3
"""Test accuracy of the physics baseline, the LSTM and the SNN with more sensor noise and with dead pins.

    python scripts/robustness.py
    python scripts/robustness.py --snn 05c_snn_adlif_nobias --lstm 03_matched_equal --seeds 0 1 2

Uses the saved weights of two experiments (see run_seeds.py); nothing is trained or refitted.
Only the test grasps are disturbed. Everything that was fixed on clean data stays fixed, as
it would in a gripper whose sensors got worse after it was set up:
  - the baseline's ripeness thresholds are fitted on the clean train split, and it keeps
    assuming the configured noise level (it uses that level to decide which pins touch).
    For the noise test a second baseline row, "base+", is told the true noise level; its
    thresholds are still the clean ones. It shows how much of the baseline's loss comes
    from the wrong assumption alone;
  - the spike encoder keeps the threshold it was trained with (a multiple of the configured
    noise level);
  - the LSTM's input scaling is unchanged.

More sensor noise: a reading is true force + offset + drift + noise. The test grasps are
simulated again with the same seed and a larger sensor.noise_sigma_N. Each grasp draws its
offsets, drifts and noise from one random stream in that order, and the noise is drawn as
sigma times standard normal numbers, so fruit, contact, offsets and drift are identical
and each noise sample is the original one multiplied by the factor.

Dead pins: k of the 50 pins, chosen at random for every grasp, stop responding to force.
Two versions are reported:
  no_response  the pin reads offset + drift + noise but no force (a jammed pin or a broken
               spring or electrode, with the read-out electronics still running). This is
               the main version. A dead pin that would not have touched the fruit anyway
               changes nothing here.
  stuck        the pin reads one constant value for the whole grasp, with no noise (a dead
               read-out channel). Which constant does not matter: all three methods
               remove a pin's starting level.
The draw of dead pins is repeated; the pins dead at k are a subset of those dead at any
larger k in the same draw. The spread given is the standard deviation over draws.

Prints the tables and writes outputs/analysis/robustness.json, robustness_noise.png and
robustness_dead_pins.png. With several seeds the numbers are averaged over seeds.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines.physics import (classify, estimate_pins, fit_thresholds, fruit_stiffness, stiffness_order,  # noqa: E402
                               travel_cut_indices)
from models.data import lstm_inputs, snn_inputs  # noqa: E402
from models.train import predict  # noqa: E402
from scripts.count_operations import build_model, load_runs  # noqa: E402
from scripts.run_seeds import run_dataset  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.dataset import SPLITS, generate_grasp, ripeness_class  # noqa: E402
from sim.geometry import pin_grid  # noqa: E402
from sim.plotstyle import MUTED, apply_style, plt  # noqa: E402

METHODS = ("baseline", "lstm", "snn")
STYLE = {"baseline": (MUTED, "o", "physics baseline"), "lstm": ("#2a78d6", "s", "LSTM"), "snn": ("#eb6834", "^", "SNN")}
METRICS = (("accuracy", "Ripeness accuracy [%]"), ("error", "Median firmness error [%]"))
DEAD_MODES = ("no_response", "stuck")


def simulate_readings(cfg: dict, data: dict, idx: np.ndarray):
    """Simulate the grasps idx again. Returns (readings, true sensed force), both [n, T, P] float32, zero padded."""
    pin_yz = pin_grid(cfg)
    shape = (len(idx), data["X"].shape[1], data["X"].shape[2] - 1)
    readings, force = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    for j, i in enumerate(idx):
        g = generate_grasp(cfg, int(i), SPLITS[data["split"][i]], pin_yz)
        readings[j, :len(g["force"])] = g["force"]
        force[j, :len(g["force"])] = g["force_clean"]
    return readings, force


def dead_pin_readings(X: np.ndarray, sensor_only: np.ndarray, lengths: np.ndarray, dead: np.ndarray, mode: str) -> np.ndarray:
    """Copy of the test readings X [n, T, P + 1] in which the pins dead [n, P] (bool) no longer respond to force."""
    out = X.copy()
    pins = out[..., :-1]
    mask = np.broadcast_to(dead[:, None, :], pins.shape)
    if mode == "no_response":
        pins[mask] = sensor_only[mask]
    else:
        valid = np.arange(X.shape[1])[None, :, None] < lengths[:, None, None]
        pins[mask] = np.broadcast_to(X[:, :1, :-1] * valid, pins.shape)[mask]
    return out


class Evaluator:
    """Scores the three methods on altered test readings of one seed's dataset.

    The dataset is the one both runs were trained on: analytic data is generated again from
    the config, MuJoCo data is read from run_seeds.py's cache.
    """

    def __init__(self, snn_run: dict, lstm_run: dict, device: str, batch: int):
        self.cfg, self.device, self.batch = snn_run["config"], device, batch
        cfg = self.cfg
        self.simulator = snn_run.get("simulator", "analytic")
        same = {k: v for k, v in cfg.items() if k != "models"} == {k: v for k, v in lstm_run["config"].items() if k != "models"}
        if not same or lstm_run.get("simulator", "analytic") != self.simulator:
            raise SystemExit("the two experiments were not run on the same data and encoding settings")
        data = run_dataset(snn_run)                                  # as run_seeds.py: the dataset follows from the seed
        self.data, self.fractions = data, cfg["baseline"]["travel_fractions"]
        tr, te = data["train_idx"], data["test_idx"]
        self.test_idx = te
        self.lengths, self.k_true, self.y = data["lengths"][te], data["fruit_k_f_base"][te], data["y"][te].astype(int)
        self.touching = data["contact_idx"][te] >= 0
        cut = np.stack([travel_cut_indices(data, f) for f in self.fractions], axis=1)
        self.cut = cut[te]
        self.cuts = torch.as_tensor(self.cut, device=device)

        # Baseline: thresholds from the clean train split, once.
        self.order = stiffness_order(cfg)
        self.k_s, self.noise_sigma = float(data["k_s"]), float(data["noise_sigma"])
        self.thresholds = []
        for j in range(len(self.fractions)):
            est = estimate_pins(data["X"][tr], cut[tr, j], self.k_s, self.noise_sigma, cfg["baseline"])
            self.thresholds.append(fit_thresholds(fruit_stiffness(est["k_f"], est["travel"]), data["y"][tr].astype(int),
                                                  self.order))

        n_pins = data["X"].shape[2] - 1
        self.snn, self.snn_mean, self.snn_std = build_model("snn", snn_run["weights"], n_pins, device)
        self.lstm, self.lstm_mean, self.lstm_std = build_model("lstm", lstm_run["weights"], n_pins, device)
        self.stored = {"baseline": snn_run["results"]["baseline"], "lstm": lstm_run["results"]["model"],
                       "snn": snn_run["results"]["model"]}

    def score(self, k: np.ndarray, y_pred: np.ndarray) -> dict:
        with np.errstate(invalid="ignore"):
            error = np.nanmedian(np.abs(k / self.k_true[:, None] - 1.0), axis=0)
        return {"accuracy": (y_pred == self.y[:, None]).mean(axis=0).tolist(), "error": error.tolist()}

    def baseline(self, X: np.ndarray, noise_sigma: float, cut: np.ndarray | None = None) -> dict:
        cut = self.cut if cut is None else cut
        k_base, y_base = [], []
        for j in range(len(self.fractions)):
            est = estimate_pins(X, cut[:, j], self.k_s, noise_sigma, self.cfg["baseline"])
            k_base.append(fruit_stiffness(est["k_f"], est["travel"]))
            y_base.append(classify(k_base[-1], self.thresholds[j], self.order))
        return self.score(np.stack(k_base, axis=1), np.stack(y_base, axis=1))

    def __call__(self, X: np.ndarray, lengths: np.ndarray | None = None, cut: np.ndarray | None = None) -> dict:
        """Accuracy and median firmness error per travel fraction of each method on test readings X [n, T, P + 1].

        The rows of X are the test grasps of the training dataset. By default they are taken to have
        its lengths and cut indices; another simulation of the same grasps passes its own.
        """
        cfg = self.cfg
        lengths = self.lengths if lengths is None else lengths
        cut = self.cut if cut is None else cut
        cuts = self.cuts if cut is self.cut else torch.as_tensor(cut, device=self.device)
        test = {"X": X, "lengths": lengths}
        out = {"baseline": self.baseline(X, self.noise_sigma, cut)}
        spikes = snn_inputs(test, cfg)
        for name, model, x, mean, std in (("lstm", self.lstm, lstm_inputs(test, cfg), self.lstm_mean, self.lstm_std),
                                          ("snn", self.snn, spikes, self.snn_mean, self.snn_std)):
            x = torch.as_tensor(x, device=self.device)
            k = np.exp(predict(model, x, cuts, self.batch).cpu().numpy() * std + mean)
            out[name] = self.score(k, ripeness_class(cfg, k / cfg["fruit"]["k_f_reference"]))
        valid = np.arange(X.shape[1])[None, :] < lengths[:, None]
        out["snn_input_spikes_per_channel_per_step"] = float(spikes[valid].mean())
        return out

    def reproduced(self, clean: dict) -> dict:
        """Largest difference between the clean scores and the ones stored with the weights, per method."""
        diffs = {}
        for name in METHODS:
            acc = [r["test"]["accuracy"] for r in self.stored[name]]
            err = [r["test"]["k_f_median_rel_error"] for r in self.stored[name]]
            diffs[name] = {"accuracy": float(np.abs(np.array(acc) - clean[name]["accuracy"]).max()),
                           "error": float(np.abs(np.array(err) - clean[name]["error"]).max())}
        return diffs


def run_seed(snn_run: dict, lstm_run: dict, args) -> dict:
    if snn_run.get("simulator", "analytic") != "analytic":
        raise SystemExit("robustness.py simulates the analytic test grasps again; it does not support MuJoCo experiments")
    ev = Evaluator(snn_run, lstm_run, args.device, args.batch)
    cfg, data, te = ev.cfg, ev.data, ev.test_idx
    X_clean = data["X"][te]
    readings, force = simulate_readings(cfg, data, te)
    if not np.array_equal(readings, X_clean[..., :-1]):
        raise SystemExit("simulating the test grasps again does not give the dataset's readings")
    sensor_only = readings - force                                   # offset + drift + noise

    result = {"seed": snn_run["seed"], "noise": {}, "dead": {m: {} for m in DEAD_MODES}}
    for factor in args.noise:
        X = X_clean
        if factor != 1.0:
            noisy = copy.deepcopy(cfg)
            noisy["sensor"]["noise_sigma_N"] = cfg["sensor"]["noise_sigma_N"] * factor
            X = X_clean.copy()
            X[..., :-1] = simulate_readings(noisy, data, te)[0]
            added = (X[..., :-1] - readings)[np.arange(X.shape[1])[None, :] < ev.lengths[:, None]]
            expected = (factor - 1.0) * cfg["sensor"]["noise_sigma_N"]
            if abs(added.std() / expected - 1.0) > 0.02:
                raise SystemExit(f"noise x{factor}: the readings changed by something other than the scaled noise")
        result["noise"][f"{factor:g}"] = ev(X)
        result["noise"][f"{factor:g}"]["base+"] = ev.baseline(X, ev.noise_sigma * factor)
        print(f"  seed {snn_run['seed']}: noise x{factor:g} done", flush=True)
    clean = result["noise"].get("1") or ev(X_clean)
    result["reproduced"] = ev.reproduced(clean)
    worst = max(max(d.values()) for d in result["reproduced"].values())
    if worst > 1e-6:
        raise SystemExit(f"clean test results differ from the stored ones by up to {worst:.2e}: {result['reproduced']}")

    n, p = ev.touching.shape
    killed = {str(k): [] for k in args.dead}
    for mode in DEAD_MODES:
        result["dead"][mode] = {str(k): [] for k in args.dead}
    for draw in range(args.draws):
        rng = np.random.default_rng([int(cfg["seed"]), 7919, draw])
        order = np.argsort(rng.random((n, p)), axis=1)
        for k in args.dead:
            dead = np.zeros((n, p), dtype=bool)
            np.put_along_axis(dead, order[:, :k], True, axis=1)
            killed[str(k)].append(float((dead & ev.touching).sum(axis=1).mean()))
            for mode in DEAD_MODES:
                result["dead"][mode][str(k)].append(
                    clean if k == 0 else ev(dead_pin_readings(X_clean, sensor_only, ev.lengths, dead, mode)))
        print(f"  seed {snn_run['seed']}: dead pins, draw {draw + 1} of {args.draws} done", flush=True)
    result["touching_pins_per_grasp"] = float(ev.touching.sum(axis=1).mean())
    result["dead_pins_that_would_have_touched"] = {k: float(np.mean(v)) for k, v in killed.items()}
    result["test_grasps"] = int(n)
    return result


def summarise(per_seed: list[dict]) -> dict:
    """Mean over seeds. Dead pins: mean over draws, the standard deviation over draws (averaged over seeds)."""
    def stack(get):
        return np.array([get(r) for r in per_seed], dtype=float)

    def sd_seeds(v):
        return v.std(axis=0, ddof=1).tolist() if len(v) > 1 else None

    out = {"noise": {}, "dead": {m: {} for m in DEAD_MODES}}
    for level in per_seed[0]["noise"]:
        out["noise"][level] = {"snn_input_spikes_per_channel_per_step": float(np.mean(
            [r["noise"][level]["snn_input_spikes_per_channel_per_step"] for r in per_seed]))}
        for method in ("baseline", "base+", "lstm", "snn"):
            out["noise"][level][method] = {}
            for key, _ in METRICS:
                v = stack(lambda r: r["noise"][level][method][key])                   # [seeds, F]
                out["noise"][level][method][key] = {"mean": v.mean(axis=0).tolist(), "sd_seeds": sd_seeds(v)}
    for mode in DEAD_MODES:
        for k in per_seed[0]["dead"][mode]:
            out["dead"][mode][k] = {"snn_input_spikes_per_channel_per_step": float(np.mean(
                [d["snn_input_spikes_per_channel_per_step"] for r in per_seed for d in r["dead"][mode][k]]))}
            for method in METHODS:
                out["dead"][mode][k][method] = {}
                for key, _ in METRICS:
                    v = stack(lambda r: [d[method][key] for d in r["dead"][mode][k]])    # [seeds, draws, F]
                    sd_draws = v.std(axis=1, ddof=1).mean(axis=0).tolist() if v.shape[1] > 1 else None
                    out["dead"][mode][k][method][key] = {"mean": v.mean(axis=(0, 1)).tolist(), "sd_draws": sd_draws,
                                                         "sd_seeds": sd_seeds(v.mean(axis=1))}
    return out


def print_table(title: str, rows: dict, fractions, key: str, clean_label: str, spread: str | None, label,
                methods=METHODS) -> None:
    """rows: {condition: {method: {key: {"mean": [F], ...}}}}. Each cell: value, spread if any, change from clean."""
    width = 19 if spread else 13
    print(f"\n{title}")
    print(f"{'method':<9s} {'':>7s} | " + " ".join(f"{100 * f:{width - 1}.0f}%" for f in fractions))
    for method in methods:
        base = np.array(rows[clean_label][method][key]["mean"])
        for cond, row in rows.items():
            mean = np.array(row[method][key]["mean"])
            cells = []
            for j in range(len(fractions)):
                cell = f"{100 * mean[j]:5.1f}"
                if spread:
                    sd = row[method][key][spread]
                    cell += f" ±{100 * sd[j]:3.1f}" if cond != clean_label and sd else " " * 5
                cell += f" ({100 * (mean[j] - base[j]):+5.1f})" if cond != clean_label else " " * 8
                cells.append(f"{cell:>{width}s}")
            print(f"{method:<9s} {label(cond):>7s} | " + " ".join(cells))


def plot_lines(rows: dict, fractions, plot_fractions, xs, xlabel: str, title: str, out: Path, spread: str | None) -> None:
    apply_style()
    fig, axes = plt.subplots(1, len(plot_fractions), figsize=(5.2 * len(plot_fractions), 4.0), sharey=True)
    for ax, fraction in zip(np.atleast_1d(axes), plot_fractions):
        j = int(np.argmin(np.abs(np.array(fractions) - fraction)))
        for method in METHODS:
            col, marker, name = STYLE[method]
            mean = np.array([100 * row[method]["accuracy"]["mean"][j] for row in rows.values()])
            if spread:
                sd = [100 * row[method]["accuracy"][spread][j] if row[method]["accuracy"][spread] else 0.0
                      for row in rows.values()]
                ax.errorbar(xs, mean, yerr=sd, color=col, marker=marker, ms=7, mec="white", mew=1.5, capsize=3, label=name)
            else:
                ax.plot(xs, mean, color=col, marker=marker, ms=7, mec="white", mew=1.5, label=name)
        if all("base+" in row for row in rows.values()):
            ax.plot(xs, [100 * row["base+"]["accuracy"]["mean"][j] for row in rows.values()], color=MUTED, ls="--",
                    lw=1.4, marker="o", ms=4, label="physics baseline told the noise level")
        ax.set_xticks(xs)
        ax.set_xlabel(xlabel)
        ax.set_title(f"{100 * fractions[j]:.0f}% of the squeeze used")
    np.atleast_1d(axes)[0].set_ylabel("ripeness accuracy, test split [%]")
    np.atleast_1d(axes)[0].legend(loc="lower left")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snn", default="05c_snn_adlif_nobias", help="experiment folder holding the SNN weights")
    ap.add_argument("--lstm", default="03_matched_equal", help="experiment folder holding the LSTM weights")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed both experiments have")
    ap.add_argument("--noise", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0], help="multiples of sensor.noise_sigma_N")
    ap.add_argument("--dead", type=int, nargs="+", default=[0, 1, 2, 5, 10], help="numbers of dead pins")
    ap.add_argument("--draws", type=int, default=10, help="random choices of the dead pins")
    ap.add_argument("--plot-fractions", type=float, nargs="+", default=[0.2, 1.0], help="travel fractions to plot")
    ap.add_argument("--batch", type=int, default=48, help="grasps per forward pass")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if 1.0 not in args.noise or 0 not in args.dead:
        raise SystemExit("--noise must include 1 and --dead must include 0: they are the clean reference")

    snn_runs = {r["seed"]: r for r in load_runs(args.snn, "snn", args.seeds)}
    lstm_runs = {r["seed"]: r for r in load_runs(args.lstm, "lstm", args.seeds)}
    seeds = sorted(set(snn_runs) & set(lstm_runs))
    if not seeds:
        raise SystemExit("the two experiments have no seed in common")
    per_seed = []
    for seed in seeds:
        per_seed.append(run_seed(snn_runs[seed], lstm_runs[seed], args))
        torch.cuda.empty_cache()
    summary = summarise(per_seed)
    fractions = snn_runs[seeds[0]]["config"]["baseline"]["travel_fractions"]
    first = per_seed[0]
    n_test = first["test_grasps"]

    seed_note = (f"seed {seeds[0]} only: no spread over seeds is known" if len(seeds) == 1
                 else f"mean over seeds {', '.join(map(str, seeds))}")
    print(f"\nSNN {args.snn}, LSTM {args.lstm}, physics baseline. Test split ({n_test} grasps), {seed_note}.")
    print("Clean results equal the ones stored with the weights: yes (largest difference "
          f"{max(max(d.values()) for r in per_seed for d in r['reproduced'].values()):.1e})")
    print(f"One grasp is {100 / n_test:.2f} points of accuracy. The sampling error of one accuracy on {n_test} grasps is "
          "about 1.5 to 2 points;\nchanges from clean are on the same grasps, so smaller changes can be real, but not "
          "ones of a few grasps.")
    print("Columns: share of the squeeze used. In brackets: change from the clean row, in points.")
    for key, title in METRICS:
        print_table(f"{title}, more sensor noise (encoder threshold and baseline settings as on clean data)",
                    summary["noise"], fractions, key, "1", None, lambda c: f"x{c}", ("baseline", "base+", "lstm", "snn"))
    print("(base+: the baseline told the true noise level; its ripeness thresholds are still the clean ones)")
    print("\nInput spikes per channel per step seen by the SNN: " + ", ".join(
        f"x{level} {row['snn_input_spikes_per_channel_per_step']:.4f}" for level, row in summary["noise"].items()))
    print(f"\nDead pins: {args.draws} random draws per count; ± is the standard deviation over draws. On average "
          f"{first['touching_pins_per_grasp']:.1f} of the 50 pins\ntouch the fruit in a test grasp, so of k dead pins "
          "about " + ", ".join(f"{v:.2f} (k={k})" for k, v in first["dead_pins_that_would_have_touched"].items() if k != "0")
          + " would have touched.")
    for mode, text in (("no_response", "dead pins read offset + drift + noise, no force (main version)"),
                       ("stuck", "dead pins read a constant")):
        for key, title in METRICS:
            print_table(f"{title}, {text}", summary["dead"][mode], fractions, key, "0", "sd_draws", lambda c: f"{c} dead")

    out_dir = resolve("outputs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "robustness.json", "w", encoding="utf-8") as f:
        json.dump({"snn": args.snn, "lstm": args.lstm, "seeds": seeds,
                   "note": "single seed, no spread over seeds known" if len(seeds) == 1 else "mean over seeds",
                   "fractions": fractions, "draws": args.draws, "summary": summary, "per_seed": per_seed}, f, indent=2)
    tag = f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}"
    plot_lines(summary["noise"], fractions, args.plot_fractions, args.noise, "sensor noise [multiple of the configured sigma]",
               f"Accuracy with more sensor noise, nothing refitted ({tag})", out_dir / "robustness_noise.png", None)
    plot_lines(summary["dead"]["no_response"], fractions, args.plot_fractions, args.dead, "dead pins out of 50 (random per grasp)",
               f"Accuracy with dead pins: no force response, noise still present ({tag}; bars: sd over {args.draws} draws)",
               out_dir / "robustness_dead_pins.png", "sd_draws")
    print(f"\nNumbers -> {out_dir / 'robustness.json'}")
    print(f"Plots -> {out_dir / 'robustness_noise.png'}, {out_dir / 'robustness_dead_pins.png'}")


if __name__ == "__main__":
    main()

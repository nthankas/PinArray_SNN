"""Training and evaluation shared by the LSTM and the SNN, and one seed of an experiment (scripts/train.py).

The loss is taken at the cut index of every travel fraction at once (weighted by
models.fraction_weights), so one model is read at every fraction, like the physics baseline.
Model selection uses the validation split only.
"""
from __future__ import annotations

import copy
import datetime
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baselines.physics import peak_force_at, run_baseline, travel_cut_indices
from sim.config import ROOT
from sim.dataset import generate_dataset, ripeness_class, sensor_part

from .data import (cut_table, formula_estimates, log_firmness, lstm_inputs, permute_pins, pin_symmetries, snn_inputs,
                   with_formula)
from .nets import PinLSTM, PinSNN


def code_version() -> dict:
    """Commit the code is at, and whether files differ from it. None when git is not available."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "--short", "HEAD"), "uncommitted_changes": None if status is None else bool(status)}


def make_dataset(cfg: dict, simulator: str, log=print, workers: int = 8) -> tuple[dict, str | None]:
    """The dataset of one seed (cfg holds it), and its cache file relative to the project (None if analytic)."""
    if simulator == "analytic":
        return generate_dataset(cfg), None
    from mujoco_sim.dataset import cached_dataset
    data, path = cached_dataset(cfg, workers, log)
    return data, str(path.relative_to(ROOT))


def settings(cfg: dict, simulator: str = "analytic") -> dict:
    """What has to match for two runs to belong to one experiment: the simulator and the config without the seed."""
    return json.loads(json.dumps({"simulator": simulator, **{k: v for k, v in cfg.items() if k != "seed"}}))


def check_experiment(folder: Path, cfg: dict, simulator: str) -> None:
    """Refuse to add runs to an experiment folder whose result files were made with other settings."""
    for path in sorted(folder.glob("*_seed*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if settings(run["config"], run.get("simulator", "analytic")) != settings(cfg, simulator):
            raise SystemExit(f"{path} was made with different settings or another simulator than the current "
                             "config. Use a new --name for a new set of settings.")


def run_seed(seed: int, kind: str, cfg: dict, simulator: str, workers: int, device: str, log, weights: Path) -> dict:
    """Baseline and model for one seed; saves the weights and returns the content of the result file."""
    cfg = dict(cfg, seed=seed)
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.time()
    data, data_path = make_dataset(cfg, simulator, log, workers)
    data_minutes = round((time.time() - t0) / 60, 1)
    base = [{"fraction": r["fraction"], **{s: {k: r[s][k] for k in ("accuracy", "k_f_median_rel_error")}
                                           for s in ("train", "val", "test")}} for r in run_baseline(data, cfg)]
    model, mean, std, info = train_and_evaluate(kind, data, cfg, device, log)
    torch.save({"state_dict": model.state_dict(), "target_mean": mean, "target_std": std}, weights)
    peak = []
    for r in base:          # true peak force on the fruit up to each travel fraction: mean and 95th percentile [N]
        force = peak_force_at(data, travel_cut_indices(data, r["fraction"]))
        peak.append({"fraction": float(r["fraction"]), **{
            s: {"mean": float(force[data[f"{s}_idx"]].mean()), "p95": float(np.percentile(force[data[f"{s}_idx"]], 95))}
            for s in ("train", "val", "test")}})
    return {"model": kind, "seed": seed, "simulator": simulator, "dataset": data_path, "started": started,
            "minutes": round((time.time() - t0) / 60, 1), "data_minutes": data_minutes,
            "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else device, "code": code_version(),
            "parameters": info["parameters"], "best_epoch": info["best_epoch"], "best_val": info["best_val"],
            "fractions": [r["fraction"] for r in base], "results": {"baseline": base, "model": info["results"]},
            "peak_force_N": peak, "spikes": info.get("spikes"), "history": info["history"], "config": cfg}


def run_experiment(folder: Path, kind: str, seeds, cfg: dict, simulator: str, workers: int, device: str) -> tuple[list, object]:
    """Train the seeds that have no result file yet; returns (every seed's result, log function).
    Everything logged also goes to <model>.log; with nothing to train the settings are not checked."""
    folder.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(folder / f"{kind}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    if not all((folder / f"{kind}_seed{seed}.json").exists() for seed in seeds):
        check_experiment(folder, cfg, simulator)
    runs = []
    for seed in seeds:
        path = folder / f"{kind}_seed{seed}.json"
        if path.exists():
            log(f"seed {seed}: already done ({path.name})")
        else:
            log(f"\n=== {folder.name}: {kind} seed {seed} ===")
            result = {"experiment": folder.name, **run_seed(seed, kind, cfg, simulator, workers, device, log, path.with_suffix(".pt"))}
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            log(f"seed {seed} done in {result['minutes']} min")
            torch.cuda.empty_cache()
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    return runs, log


def predict(model: nn.Module, x: torch.Tensor, cuts: torch.Tensor, batch: int) -> torch.Tensor:
    """Model output at the cut indices, [N, F]."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]).gather(1, cuts[i:i + batch]) for i in range(0, len(x), batch)])


def fit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cuts: torch.Tensor, train_idx, val_idx,
        cfg: dict, hp: dict, log=print) -> dict:
    """Train on train_idx and keep the weights with the lowest validation loss; hp: the model's config entry."""
    m = {**cfg["models"], **hp}
    perms = torch.as_tensor(pin_symmetries(cfg["gripper"]["pins_per_side"]), device=x.device)
    train_idx = torch.as_tensor(train_idx, device=x.device)
    val_idx = torch.as_tensor(val_idx, device=x.device)
    gen = torch.Generator(device=x.device).manual_seed(int(cfg["seed"]))
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    steps = m["epochs"] * -(-len(train_idx) // m["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=m["lr"], total_steps=steps)
    weights = torch.as_tensor(m["fraction_weights"], dtype=torch.float32, device=x.device)
    weights = weights / weights.sum()

    def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        per_cut = nn.functional.smooth_l1_loss(pred, target[:, None].expand_as(pred), reduction="none").mean(dim=0)
        return (per_cut * weights).sum()

    best = {"val": float("inf"), "epoch": -1, "state": None}
    history = []
    for epoch in range(m["epochs"]):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=x.device, generator=gen)]
        total = 0.0
        for i in range(0, len(order), m["batch_size"]):
            idx = order[i:i + m["batch_size"]]
            perm = perms[torch.randint(len(perms), (1,), device=x.device, generator=gen).item()]
            opt.zero_grad()
            for part in idx.chunk(m.get("batch_parts", 1)):     # in parts the gradients add up to the whole batch's,
                loss = loss_fn(model(permute_pins(x[part], perm, model.n_pins)).gather(1, cuts[part]), y[part])
                (loss * len(part) / len(idx)).backward()        #   with less GPU memory in use at a time
                total += loss.item() * len(part)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        val = loss_fn(predict(model, x[val_idx], cuts[val_idx], m["batch_size"]), y[val_idx]).item()
        history.append({"epoch": epoch + 1, "train": total / len(order), "val": val})
        if val < best["val"]:
            best = {"val": val, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}
        if (epoch + 1) % m["log_every"] == 0 or epoch == 0:
            log(f"  epoch {epoch + 1:3d}  train {history[-1]['train']:.4f}  val {val:.4f}  (best {best['val']:.4f} "
                f"at {best['epoch']})")
    model.load_state_dict(best["state"])
    return {"history": history, "best_epoch": best["epoch"], "best_val": best["val"]}


def train_and_evaluate(kind: str, data: dict, cfg: dict, device: str, log=print):
    """Train and score "lstm" (readings), "snn" (delta spikes) or "lstm_spikes" (the LSTM on the SNN input, to show
    what the encoding alone loses). Returns (model, target mean, target std, info)."""
    hp = cfg["models"]["snn" if kind == "snn" else "lstm"]
    fractions = cfg["baseline"]["travel_fractions"]
    n_pins = data["X"].shape[2] - 1
    torch.manual_seed(int(cfg["models"].get("init_seed", cfg["seed"])))   # init_seed: other initial weights on the same data
    if cfg["models"].get("train_noise_factor") or cfg["models"].get("train_drift_factor"):
        data = noisier(data, cfg)
        log(f"train and val grasps: noise x U{cfg['models'].get('train_noise_factor')}, drift x "
            f"U{cfg['models'].get('train_drift_factor')}; test grasps unchanged")
    if cfg["models"].get("brake_input_kPa"):
        from mujoco_sim.dataset import brake_pressures
        data = {**data, "brake_kPa": brake_pressures(cfg, data)}
    cut_steps = cut_table(data, fractions, None if kind == "lstm" else cfg)
    if cfg["models"].get("formula_input"):
        data = {**data, "formula_logk": formula_estimates(data, cfg)}
    inputs = with_formula(lstm_inputs(data, cfg) if kind == "lstm" else snn_inputs(data, cfg), data, cfg, cut_steps)
    target = log_firmness(data)
    mean, std = float(target[data["train_idx"]].mean()), float(target[data["train_idx"]].std())
    x = torch.as_tensor(inputs, device=device)
    y = torch.as_tensor((target - mean) / std, device=device)
    cuts = torch.as_tensor(cut_steps, device=device)

    if kind == "snn":
        model = PinSNN(n_pins, hp["hidden"], pool=hp["pool"], neuron=hp["neuron"], bias=hp["bias"],
                       threshold=hp.get("threshold", "fixed"), channels=2 * x.shape[2] // (n_pins + 1)).to(device)
        if hp["init_rate"]:
            match_initial_rates(model, x[torch.as_tensor(data["train_idx"][:32], device=device)], hp["init_rate"], log)
    else:
        model = PinLSTM(n_pins, hp["hidden"], channels=2 * x.shape[2] // (n_pins + 1), pool=hp["pool"],
                        dropout=hp.get("dropout", 0.0)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{kind.upper()} on {device}: {n_params} parameters, {hp['epochs']} epochs, "
        f"{len(data['train_idx'])} train grasps")
    info = fit(model, x, y, cuts, data["train_idx"], data["val_idx"], cfg, hp, log)
    k_pred = np.exp(predict(model, x, cuts, hp["batch_size"]).cpu().numpy() * std + mean)
    info.update(model=kind, parameters=n_params, results=evaluate(k_pred, data, cfg, fractions))
    if kind == "snn":
        info["spikes"] = spike_rates(model, x[torch.as_tensor(data["test_idx"], device=device)], hp["batch_size"])
        log("  spikes per neuron per time step on the test split: " + ", ".join(
            f"{name} {s['rate']:.3f} ({100 * s['silent']:.0f}% of neurons never fire)"
            if "silent" in s else f"{name} {s['rate']:.3f}" for name, s in info["spikes"].items()))
    return model, mean, std, info


def noisier(data: dict, cfg: dict) -> dict:
    """data with the white noise (and the drift) of each train and val grasp multiplied by a factor drawn per grasp
    from models.train_noise_factor (train_drift_factor) [low, high]. Test grasps unchanged."""
    idx = np.concatenate([data["train_idx"], data["val_idx"]])
    X = np.array(data["X"], copy=True)
    base = sensor_part(cfg, data, idx)
    for stream, (key, setting) in enumerate((("train_noise_factor", "noise_sigma_N"),
                                             ("train_drift_factor", "drift_sigma_N_per_s")), start=7):
        if not cfg["models"].get(key):
            continue
        double = copy.deepcopy(cfg)
        double["sensor"][setting] *= 2
        part = sensor_part(double, data, idx) - base                    # this part of the sensor model alone
        factor = np.random.default_rng([int(cfg["seed"]), stream]).uniform(*cfg["models"][key], len(idx))
        X[idx, :, :-1] += (factor.astype(np.float32) - 1)[:, None, None] * part
    return {**data, "X": X}


def match_initial_rates(model: nn.Module, x: torch.Tensor, target: float, log=print) -> None:
    """Scale each spiking layer's starting weights until it fires about `target` times per step on x:
    without biases the default weights leave the SNN almost silent, and a silent network passes no
    gradient. In layer 2 only the weights from layer 1 are scaled (the recurrent ones make the rate jump)."""
    model.eval()
    with torch.no_grad():
        for i, layer in enumerate((model.fc1, model.fc2, model.fc3)):
            for _ in range(60):
                model(x)
                rate = float(model.neuron_rates[i].mean())
                if abs(rate / target - 1.0) < 0.1:
                    break
                layer.weight.mul_(min(max((target / max(rate, 1e-4)) ** 0.3, 0.7), 1.5))
        model(x)
    log("  starting spike rates per layer: " + ", ".join(f"{float(r.mean()):.3f}" for r in model.neuron_rates))


def spike_rates(model: nn.Module, x: torch.Tensor, batch: int) -> dict:
    """Spikes per step (mean over neurons, steps including padding, and grasps), the share of
    neurons that never spiked, and the busiest neuron's rate, per layer."""
    model.eval()
    total = None
    with torch.no_grad():
        for i in range(0, len(x), batch):
            n = len(x[i:i + batch])
            model(x[i:i + batch])
            rates = [r * n for r in model.neuron_rates]
            total = rates if total is None else [a + b for a, b in zip(total, rates)]
    stats = {"input": {"rate": float(x.float().mean())}}
    for name, r in zip(("layer1", "layer2", "layer3"), total):
        r = r / len(x)
        stats[name] = {"rate": float(r.mean()), "silent": float((r == 0).float().mean()),
                       "max_neuron_rate": float(r.max())}
    return stats


def evaluate(k_pred: np.ndarray, data: dict, cfg: dict, fractions) -> list[dict]:
    """Accuracy, confusion matrix (rows true, columns predicted) and median firmness error per
    fraction and split; k_pred [N, F] in N/mm."""
    f = cfg["fruit"]
    k_true, y = data["fruit_k_f_base"], data["y"].astype(int)
    y_pred = ripeness_class(cfg, k_pred / f["k_f_reference"])
    n_classes = len(f["class_names"])
    results = []
    for j, fraction in enumerate(fractions):
        row = {"fraction": float(fraction)}
        for name in ("train", "val", "test"):
            idx = data[f"{name}_idx"]
            confusion = np.zeros((n_classes, n_classes), dtype=int)
            np.add.at(confusion, (y[idx], y_pred[idx, j]), 1)
            row[name] = {"accuracy": float((y_pred[idx, j] == y[idx]).mean()), "confusion": confusion.tolist(),
                         "k_f_median_rel_error": float(np.median(np.abs(k_pred[idx, j] / k_true[idx] - 1.0)))}
        results.append(row)
    return results

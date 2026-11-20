"""Training and evaluation shared by the LSTM and the SNN.

The loss is taken at the cut index of every travel fraction at once, so one
model answers "how early in the grasp can we tell?" the same way the physics
baseline does. Each fraction's share of the loss is set by models.fraction_weights.
Model selection uses the validation split only.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from baselines.physics import confusion_matrix
from sim.dataset import ripeness_class

from .data import permute_pins, pin_symmetries


def predict(model: nn.Module, x: torch.Tensor, cuts: torch.Tensor, batch: int) -> torch.Tensor:
    """Model output at the cut indices, [N, F]."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch]).gather(1, cuts[i:i + batch]))
    return torch.cat(out)


def fit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cuts: torch.Tensor, train_idx, val_idx,
        cfg: dict, hp: dict, log=print) -> dict:
    """Train on train_idx, keep the weights with the lowest validation loss. Returns the loss history.

    hp: this model's entry in the config (epochs, batch_size, lr).
    """
    m = {**cfg["models"], **hp}
    n_pins = model.n_pins
    perms = torch.as_tensor(pin_symmetries(cfg["gripper"]["pins_per_side"]), device=x.device)
    train_idx = torch.as_tensor(train_idx, device=x.device)
    val_idx = torch.as_tensor(val_idx, device=x.device)
    gen = torch.Generator(device=x.device).manual_seed(int(cfg["seed"]))
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    steps = m["epochs"] * -(-len(train_idx) // m["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=m["lr"], total_steps=steps)
    weights = torch.as_tensor(m["fraction_weights"], dtype=torch.float32, device=x.device)
    if len(weights) != cuts.shape[1]:
        raise ValueError("models.fraction_weights needs one entry per baseline.travel_fractions entry")
    weights = weights / weights.sum()

    def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """SmoothL1 per travel fraction, averaged over grasps, then the weighted sum over fractions."""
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
            pred = model(permute_pins(x[idx], perm, n_pins)).gather(1, cuts[idx])
            loss = loss_fn(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        val_pred = predict(model, x[val_idx], cuts[val_idx], m["batch_size"])
        val = loss_fn(val_pred, y[val_idx]).item()
        history.append({"epoch": epoch + 1, "train": total / len(order), "val": val})
        if val < best["val"]:
            best = {"val": val, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}
        if (epoch + 1) % m["log_every"] == 0 or epoch == 0:
            log(f"  epoch {epoch + 1:3d}  train {history[-1]['train']:.4f}  val {val:.4f}  (best {best['val']:.4f} "
                f"at {best['epoch']})")
    model.load_state_dict(best["state"])
    return {"history": history, "best_epoch": best["epoch"], "best_val": best["val"]}


def train_and_evaluate(kind: str, data: dict, cfg: dict, device: str, log=print):
    """Build the inputs, train a model on a dataset and score it.

    kind: "lstm" (LSTM on the readings), "snn" (SNN on the delta spikes) or "lstm_spikes"
    (the LSTM, with its own hyperparameters, on the SNN's spike input: shows how much is
    lost by the spike encoding alone).

    Returns (model, target mean, target std, info) where info holds the parameter count,
    the loss history and the per-fraction results; for the SNN also its spike rates.
    """
    from .data import cut_table, log_firmness, lstm_inputs, snn_inputs
    from .nets import PinLSTM, PinSNN

    hp = cfg["models"]["snn" if kind == "snn" else "lstm"]
    fractions = cfg["baseline"]["travel_fractions"]
    n_pins = data["X"].shape[2] - 1
    torch.manual_seed(int(cfg["seed"]))

    inputs = lstm_inputs(data, cfg) if kind == "lstm" else snn_inputs(data, cfg)
    target = log_firmness(data)
    mean, std = float(target[data["train_idx"]].mean()), float(target[data["train_idx"]].std())
    x = torch.as_tensor(inputs, device=device)
    y = torch.as_tensor((target - mean) / std, device=device)
    cuts = torch.as_tensor(cut_table(data, fractions), device=device)

    if kind == "snn":
        model = PinSNN(n_pins, hp["hidden"], pool=hp["pool"], neuron=hp["neuron"], bias=hp["bias"]).to(device)
        if hp["init_rate"]:
            match_initial_rates(model, x[torch.as_tensor(data["train_idx"][:32], device=device)], hp["init_rate"], log)
    else:
        model = PinLSTM(n_pins, hp["hidden"], channels=2 if kind == "lstm" else 4, pool=hp["pool"]).to(device)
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


def match_initial_rates(model: nn.Module, x: torch.Tensor, target: float, log=print) -> None:
    """Scale the starting weights of each spiking layer until its neurons fire about `target` times per step on x.

    Without biases the default starting weights leave the SNN almost silent, and a silent
    network passes no gradient. Layers are adjusted in order, input side first; in layer 2
    only the weights from layer 1 are scaled, not the recurrent ones (scaling those makes
    the rate jump). Needs bias-free layers: with biases the firing does not depend on the
    weights enough.
    """
    if model.fc1.bias is not None:
        raise ValueError("models.snn.init_rate needs models.snn.bias: false")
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
    """How often the SNN's inputs and neurons spike on the grasps x.

    rate: spikes per time step, averaged over neurons, time steps (padding included) and grasps.
    silent: fraction of the layer's neurons that never spiked on any of these grasps.
    """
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
    """Same metrics as the physics baseline, per travel fraction and split. k_pred: [N, F] in N/mm."""
    f = cfg["fruit"]
    k_true, y = data["fruit_k_f_base"], data["y"].astype(int)
    y_pred = ripeness_class(cfg, k_pred / f["k_f_reference"])
    results = []
    for j, fraction in enumerate(fractions):
        row = {"fraction": float(fraction)}
        for name in ("train", "val", "test"):
            idx = data[f"{name}_idx"]
            row[name] = {
                "accuracy": float((y_pred[idx, j] == y[idx]).mean()),
                "confusion": confusion_matrix(y[idx], y_pred[idx, j], len(f["class_names"])).tolist(),
                "k_f_median_rel_error": float(np.median(np.abs(k_pred[idx, j] / k_true[idx] - 1.0))),
            }
        results.append(row)
    return results

"""Training and evaluation shared by the LSTM and the SNN.

The loss is taken at the cut index of every travel fraction at once, so one
model answers "how early in the grasp can we tell?" the same way the physics
baseline does. Model selection uses the validation split only.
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
    loss_fn = nn.SmoothL1Loss()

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
            loss = loss_fn(pred, y[idx, None].expand_as(pred))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        val_pred = predict(model, x[val_idx], cuts[val_idx], m["batch_size"])
        val = loss_fn(val_pred, y[val_idx, None].expand_as(val_pred)).item()
        history.append({"epoch": epoch + 1, "train": total / len(order), "val": val})
        if val < best["val"]:
            best = {"val": val, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}
        if (epoch + 1) % m["log_every"] == 0 or epoch == 0:
            log(f"  epoch {epoch + 1:3d}  train {history[-1]['train']:.4f}  val {val:.4f}  (best {best['val']:.4f} "
                f"at {best['epoch']})")
    model.load_state_dict(best["state"])
    return {"history": history, "best_epoch": best["epoch"], "best_val": best["val"]}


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

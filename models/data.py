"""Inputs and targets for the learned models: LSTM input [N, T, 51] (readings zeroed on the start of
the recording and scaled, travel since the start), SNN input [N, T, 102] (delta spikes), log
firmness, and the cut index of each travel fraction. Both inputs are causal, so a model read out
at a cut has seen exactly what the physics baseline sees at that travel fraction.
"""
from __future__ import annotations

import numpy as np
import torch

from baselines.physics import estimate_pins, fruit_stiffness, travel_cut_indices
from encoding.delta import change_inputs, encode_grasps


def detrended(X: np.ndarray, cfg: dict) -> np.ndarray:
    """X with each pin's offset and linear drift removed, both fitted on the first models.detrend_samples
    samples (before any pin touches: recordings start closing.pre_contact_s before the first contact), as the
    physics baseline does. Unchanged when the setting is absent. Every cut is after contact, so the inputs a
    model reads at a cut stay causal."""
    n = cfg["models"].get("detrend_samples")
    if not n:
        return X
    t = np.arange(X.shape[1], dtype=np.float32)
    f = X[:, :n, :-1]
    centred = t[:n] - t[:n].mean()
    slope = (centred[None, :, None] * f).sum(axis=1, keepdims=True) / (centred ** 2).sum()
    out = X.copy()
    out[..., :-1] -= f.mean(axis=1, keepdims=True) + slope * (t - t[:n].mean())[None, :, None]
    return out


def lstm_inputs(data: dict, cfg: dict) -> np.ndarray:
    m = cfg["models"]
    X = detrended(data["X"], cfg)
    x = X.copy()
    x -= x[:, :1, :]                                   # travel since the start; pins re-zeroed below
    x[..., :-1] = X[..., :-1] - X[:, :m["zero_samples"], :-1].mean(axis=1, keepdims=True)
    x[..., :-1] /= m["force_scale_N"]
    x[..., -1] /= m["travel_scale_mm"]
    x[np.arange(x.shape[1])[None, :] >= data["lengths"][:, None]] = 0.0
    return with_brake(x, data, cfg)


def snn_inputs(data: dict, cfg: dict) -> np.ndarray:
    mode = cfg["models"]["snn"].get("input")                     # no spikes: the first layer gets an input current,
    if mode == "readings":                                      #   the LSTM's input or ("changes") the change per step
        return lstm_inputs(data, cfg)
    X, lengths = detrended(data["X"], cfg), data["lengths"]
    if cfg["encoding"].get("travel_step_mm"):
        step = travel_steps(data["X"], lengths, cfg)
        X, lengths = per_travel_step(X, lengths, step), step[np.arange(len(step)), lengths - 1] + 1
    return with_brake((change_inputs if mode == "changes" else encode_grasps)(X, lengths, cfg), data, cfg)


def with_brake(x: np.ndarray, data: dict, cfg: dict) -> np.ndarray:
    """x with more signals per pin, each a block of P + 1 channels like x's own (see pin_view).
    models.grid_inputs: the mean of the pin's signal over its neighbours on the finger's grid, and the pin's
    distance from the middle of the grid (0 to 1), so a model can tell the pins that meet the fruit head on
    from those at its sides. models.brake_input_kPa: the grasp's brake pressure (data["brake_kPa"]) divided by
    it, at every step. The gripper sets the pressure, so a model may be told it."""
    m, blocks = cfg["models"], [x]
    n_all = data["X"].shape[2]
    if m.get("grid_inputs"):
        side = int(round(((n_all - 1) / 2) ** 0.5))
        iz, iy = np.divmod(np.arange(side * side), side)
        near = (np.abs(iz[:, None] - iz) + np.abs(iy[:, None] - iy) == 1).astype(np.float32)
        near = np.kron(np.eye(2, dtype=np.float32), near / near.sum(axis=1, keepdims=True))     # both fingers
        centre = (side - 1) / 2
        radius = np.tile(np.hypot(iz - centre, iy - centre) / np.hypot(centre, centre), 2).astype(np.float32)
        zero = np.zeros((*x.shape[:2], 1), dtype=np.float32)
        blocks += [x[..., :n_all - 1] @ near.T, zero, np.broadcast_to(radius, (*x.shape[:2], n_all - 1)), zero]
    if m.get("brake_input_kPa"):
        brake = (np.asarray(data["brake_kPa"], dtype=np.float32) / m["brake_input_kPa"])[:, None, None]
        blocks.append(np.broadcast_to(brake, (*x.shape[:2], n_all)))
    return np.concatenate(blocks, axis=2, dtype=np.float32) if len(blocks) > 1 else x


def formula_estimates(data: dict, cfg: dict) -> np.ndarray:
    """The physics formula's fruit stiffness at each travel fraction as log(k / fruit.k_f_reference), clipped
    to +-3 [N, F]; 0 where no pin gave a ramp."""
    b = cfg["baseline"]
    k = np.stack([fruit_stiffness(*estimate_pins(data["X"], travel_cut_indices(data, f), float(data["k_s"]),
                                                 float(data["noise_sigma"]), b)) for f in b["travel_fractions"]], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(np.clip(np.log(k / cfg["fruit"]["k_f_reference"]), -3, 3)).astype(np.float32)


def with_formula(x: np.ndarray, data: dict, cfg: dict, cuts: np.ndarray) -> np.ndarray:
    """x with one more block when models.formula_input is set: the formula's latest estimate
    (data["formula_logk"], see formula_estimates). The estimate of a travel fraction appears at its cut step
    (cuts [N, F], in the steps of x) and stays until the next one; 0 before the first. Causal: the estimate at
    a cut uses the samples up to that cut."""
    if not cfg["models"].get("formula_input"):
        return x
    passed = (np.arange(x.shape[1])[None, :, None] >= cuts[:, None, :]).sum(axis=2)              # cuts reached [N, T]
    est = np.concatenate([np.zeros((len(x), 1), dtype=np.float32), data["formula_logk"]], axis=1)
    block = np.take_along_axis(est, passed, axis=1)[:, :, None]
    return np.concatenate([x, np.broadcast_to(block, (*x.shape[:2], data["X"].shape[2]))], axis=2, dtype=np.float32)


def travel_steps(X: np.ndarray, lengths: np.ndarray, cfg: dict) -> np.ndarray:
    """With encoding.travel_step_mm the SNN takes one step per that much finger travel instead of one per sample,
    so a grasp looks the same at any closing speed; with encoding.travel_step_max_samples also one step per that
    many samples when the fingers move slower or stand still (without it, no steps while they stand still). Returns the last step finished by each sample [N, T], so a model
    read at the step of a cut sample has seen nothing after the cut."""
    e = cfg["encoding"]
    d = np.maximum.accumulate(X[..., -1], axis=1)
    mm = np.floor((d - d[:, :1]) / e["travel_step_mm"] + 1e-4).astype(np.int64)
    ends, limit = np.ones(mm.shape, dtype=bool), e.get("travel_step_max_samples") or mm.shape[1]   # ends: samples that end a step
    last_mm, last_t = mm[:, 0].copy(), np.zeros(len(mm), dtype=np.int64)
    for t in range(1, mm.shape[1]):
        ends[:, t] = (mm[:, t] > last_mm) | (t - last_t >= limit)
        last_mm[ends[:, t]], last_t[ends[:, t]] = mm[ends[:, t], t], t
    return np.cumsum(ends, axis=1) - 1


def per_travel_step(X: np.ndarray, lengths: np.ndarray, step: np.ndarray) -> np.ndarray:
    """X [N, T, C] per step: the mean reading over each step's samples, and the travel at its end. Zero-padded."""
    out = np.zeros((len(X), int(step[np.arange(len(X)), lengths - 1].max()) + 1, X.shape[2]), dtype=X.dtype)
    for i, n in enumerate(lengths):
        end = np.flatnonzero(np.diff(step[i, :n], prepend=-1))                     # the sample that ends each step
        total = np.cumsum(X[i, :n], axis=0, dtype=np.float64)[end]
        out[i, :len(end)] = np.diff(total, axis=0, prepend=0.0) / np.diff(end, prepend=-1)[:, None]
        out[i, :len(end), -1] = X[i, end, -1]
    return out


def log_firmness(data: dict) -> np.ndarray:
    return np.log(data["fruit_k_f_base"]).astype(np.float32)


def cut_table(data: dict, fractions, cfg: dict | None = None) -> np.ndarray:
    """Cut index of each travel fraction [N, F]; with cfg (the SNN's input) in travel steps if those are in use."""
    cuts = np.stack([travel_cut_indices(data, f) for f in fractions], axis=1)
    if cfg and cfg["encoding"].get("travel_step_mm"):
        cuts = np.take_along_axis(travel_steps(data["X"], data["lengths"], cfg), cuts, axis=1)
    return cuts


def pin_view(x: torch.Tensor, n_pins: int) -> torch.Tensor:
    """[B, T, k * (P + 1)] -> [B, T, P, 2k]: each pin's own k channels next to the k travel channels.

    k = 1 for the LSTM input (reading, travel) and 2 for spikes (pin ON, pin OFF, travel ON, travel OFF).
    """
    b, t, c = x.shape
    x = x.reshape(b, t, c // (n_pins + 1), n_pins + 1)
    pins, travel = x[..., :n_pins], x[..., n_pins:].expand(-1, -1, -1, n_pins)
    return torch.cat([pins, travel], dim=2).transpose(2, 3)


def pin_symmetries(n_side: int) -> np.ndarray:
    """The 8 pin orderings that leave firmness unchanged: mirror in y, mirror in z, swap fingers. [8, 2 * n_side^2]"""
    grid = np.arange(n_side * n_side).reshape(n_side, n_side)          # [iz, iy]
    perms = []
    for flip_z in (False, True):
        for flip_y in (False, True):
            g = grid[::-1] if flip_z else grid
            g = (g[:, ::-1] if flip_y else g).ravel()
            perms += [np.concatenate([g, g + grid.size]), np.concatenate([g + grid.size, g])]
    return np.array(perms)


def permute_pins(x: torch.Tensor, perm: torch.Tensor, n_pins: int) -> torch.Tensor:
    """Reorder the pin channels of an input batch [B, T, k * (P + 1)]; travel channels stay put."""
    b, t, c = x.shape
    x = x.reshape(b, t, c // (n_pins + 1), n_pins + 1)
    return torch.cat([x[..., perm], x[..., n_pins:]], dim=-1).reshape(b, t, c)

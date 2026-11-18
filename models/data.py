"""Inputs and targets for the learned models, built from the grasp dataset.

    LSTM input  [N, T, 51]   float32  pin readings zeroed on the start of the recording and
                                      scaled, then finger travel since the start, scaled
    SNN input   [N, T, 102]  uint8    delta spikes from encoding.delta (ON 0-50, OFF 51-101)
    target      [N]          float32  log firmness, standardised on the train split
    cuts        [N, F]       int64    time index at which each travel fraction is reached

Both inputs are causal: the value at time t depends only on samples up to t, so a
model read out at cuts[:, f] has seen exactly what the physics baseline sees at
that travel fraction.
"""
from __future__ import annotations

import numpy as np
import torch

from baselines.physics import travel_cut_indices
from encoding.delta import encode_grasps


def lstm_inputs(data: dict, cfg: dict) -> np.ndarray:
    m = cfg["models"]
    x = data["X"].copy()
    x -= x[:, :1, :]                                   # travel since the start; pins re-zeroed below
    x[..., :-1] = data["X"][..., :-1] - data["X"][:, :m["zero_samples"], :-1].mean(axis=1, keepdims=True)
    x[..., :-1] /= m["force_scale_N"]
    x[..., -1] /= m["travel_scale_mm"]
    x[np.arange(x.shape[1])[None, :] >= data["lengths"][:, None]] = 0.0
    return x


def snn_inputs(data: dict, cfg: dict) -> np.ndarray:
    return encode_grasps(data["X"], data["lengths"], cfg)


def log_firmness(data: dict) -> np.ndarray:
    return np.log(data["fruit_k_f_base"]).astype(np.float32)


def cut_table(data: dict, fractions) -> np.ndarray:
    return np.stack([travel_cut_indices(data, f) for f in fractions], axis=1)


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

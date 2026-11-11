"""Delta (send-on-delta) spike encoding.

Each of the C input signals becomes two spike channels:

    channel c       ON  : spike when the signal has RISEN  by more than its threshold
    channel C + c   OFF : spike when the signal has FALLEN by more than its threshold

both measured against the signal's value at its last spike (the reference is
reset to the current value whenever a spike is emitted; it starts at the first
sample). For the grasp data C = 51 -> 102 spike channels:
ON = [50 pin forces, travel], OFF = [50 pin forces, travel].
"""
from __future__ import annotations

import numpy as np


def delta_encode(x: np.ndarray, thresholds, lengths: np.ndarray | None = None) -> np.ndarray:
    """Encode x [N, T, C] (or [T, C]) into spikes [N, T, 2C] (or [T, 2C]), dtype uint8.

    thresholds: scalar or [C] per-channel thresholds (same units as x).
    lengths:    optional [N] valid lengths; no spikes are emitted in the padding.
    """
    single = x.ndim == 2
    if single:
        x = x[None]
    n, t_max, c = x.shape
    thr = np.broadcast_to(np.asarray(thresholds, dtype=x.dtype), (c,))
    spikes = np.zeros((n, t_max, 2 * c), dtype=np.uint8)
    ref = x[:, 0, :].copy()
    for t in range(1, t_max):
        diff = x[:, t, :] - ref
        on, off = diff > thr, diff < -thr
        if lengths is not None:
            valid = (t < lengths)[:, None]
            on, off = on & valid, off & valid
        spikes[:, t, :c] = on
        spikes[:, t, c:] = off
        fired = on | off
        ref[fired] = x[:, t, :][fired]
    return spikes[0] if single else spikes


def grasp_thresholds(cfg: dict, n_pins: int = 50) -> np.ndarray:
    """Per-channel thresholds for the 51 grasp signals, from the config."""
    e = cfg["encoding"]
    thr = np.full(n_pins + 1, e["force_threshold_sigma"] * cfg["sensor"]["noise_sigma_N"], dtype=np.float32)
    thr[-1] = e["travel_threshold_mm"]
    return thr

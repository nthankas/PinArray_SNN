"""Delta (send-on-delta) spike encoding.

Each of the C input signals becomes two spike channels: ON (channel c) when it has risen by
more than its threshold since its last spike, OFF (channel C + c) when it has fallen by more.
For the grasp data C = 51: ON = [50 pin forces, travel], OFF = the same.
"""
from __future__ import annotations

import numpy as np


def delta_encode(x: np.ndarray, thresholds, lengths: np.ndarray | None = None) -> np.ndarray:
    """Spikes [N, T, 2C] uint8 of x [N, T, C]; no spikes beyond lengths [N] if given."""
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
    return spikes


def smooth_causal(x: np.ndarray, k: int) -> np.ndarray:
    """Causal moving average over the last k samples along axis -2 (the first k - 1 average what there is)."""
    if k <= 1:
        return x
    csum = np.cumsum(x, axis=-2, dtype=np.float64)
    out = csum.copy()
    out[..., k:, :] = csum[..., k:, :] - csum[..., :-k, :]
    count = np.minimum(np.arange(1, x.shape[-2] + 1), k)
    return (out / count[:, None]).astype(x.dtype)


def smoothed(X: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """X with the force channels smoothed, and the spike threshold of each of the 51 signals."""
    e = cfg["encoding"]
    k = int(e["smooth_samples"])
    x = X.copy()
    x[..., :-1] = smooth_causal(x[..., :-1], k)
    if k > 1:
        # Until the average is full it is noisier, and the first sample becomes every pin's
        # reference: hold the first full average instead, so no force spikes come from the warm-up.
        x[..., :k - 1, :-1] = x[..., k - 1:k, :-1]
    thr = np.full(X.shape[-1], e["force_threshold_sigma"] * cfg["sensor"]["noise_sigma_N"], dtype=np.float32)
    thr[-1] = e["travel_threshold_mm"]
    return x, thr


def encode_grasps(X: np.ndarray, lengths: np.ndarray, cfg: dict) -> np.ndarray:
    """Smooth the force channels, then delta-encode all 51 signals -> [N, T, 102]."""
    return delta_encode(*smoothed(X, cfg), lengths)


def change_inputs(X: np.ndarray, lengths: np.ndarray, cfg: dict) -> np.ndarray:
    """The encoder without its threshold: each signal's change since the last step, in spike thresholds -> [N, T, 51]."""
    x, thr = smoothed(X, cfg)
    out = np.diff(x, axis=1, prepend=x[:, :1]) / thr
    out[np.arange(x.shape[1])[None, :] >= lengths[:, None]] = 0.0
    return out.astype(np.float32)

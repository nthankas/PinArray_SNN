"""Sensor model: reading = force + offset_p + drift_p * t + white noise.

The offset is constant per pin for the whole grasp: it stands in for the real sensor not
returning to its rest level after a release. Offset and drift are electrical only; they do not
move the pin.
"""
from __future__ import annotations

import numpy as np


def apply_sensor(force, t, cfg: dict, rng: np.random.Generator):
    """Sensor readings for the true pin forces [T, P] sampled at times t [T]."""
    s = cfg["sensor"]
    n_pins = force.shape[1]
    offset = rng.normal(0.0, s["offset_sigma_N"], size=n_pins)
    drift = rng.normal(0.0, s["drift_sigma_N_per_s"], size=n_pins)
    noise = rng.normal(0.0, s["noise_sigma_N"], size=force.shape)
    return force + offset[None, :] + drift[None, :] * np.asarray(t)[:, None] + noise

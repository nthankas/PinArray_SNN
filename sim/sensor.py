"""Sensor model: additive force noise and an optional force -> raw-counts map."""
from __future__ import annotations

import numpy as np


def add_noise(force, sigma: float, rng: np.random.Generator):
    """Independent Gaussian noise on every pin-force sample."""
    return force + rng.normal(0.0, sigma, size=np.shape(force))


def force_to_counts(force, cfg: dict):
    """Convert sensed pin force [N] to raw sensor counts.

    linear :  counts = offset + gain * F
    inv_gap:  the real sensor is linear in capacitance, and C ~ 1 / gap with
              gap = gap0 - x, x = F / k_s the pin displacement:

                  counts = offset + gain * F * gap0 / (gap0 - x)

              The scaling is chosen so the small-signal slope equals `gain`
              (identical to the linear map near F = 0) and the curve steepens
              as the gap closes.
    """
    c = cfg["sensor"]["counts"]
    force = np.asarray(force, dtype=float)
    if c["nonlinearity"] == "linear":
        return c["offset_counts"] + c["gain_counts_per_N"] * force
    if c["nonlinearity"] == "inv_gap":
        g = cfg["gripper"]
        if c["gap0_mm"] <= g["stroke_mm"]:
            raise ValueError("sensor.counts.gap0_mm must exceed gripper.stroke_mm")
        x = np.clip(force / g["k_s"], -0.5 * c["gap0_mm"], g["stroke_mm"])
        return c["offset_counts"] + c["gain_counts_per_N"] * force * c["gap0_mm"] / (c["gap0_mm"] - x)
    raise ValueError(f"unknown nonlinearity: {c['nonlinearity']}")

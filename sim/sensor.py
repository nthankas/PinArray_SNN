"""Sensor model: additive force noise and an optional force -> raw-counts map."""
from __future__ import annotations

import numpy as np


def apply_sensor(force, t, cfg: dict, rng: np.random.Generator):
    """Turn true pin forces [T, P] sampled at times t [T] into sensor readings.

    reading = force + offset_p + drift_p * t + white noise

    * offset: constant per pin for the whole grasp. Stands in for the real
      sensor not returning to its rest level after the previous release.
    * drift:  constant per-pin rate over the grasp (slow baseline creep).
    * noise:  independent Gaussian on every sample.

    Offset and drift are modelled as electrical effects only; they do not move
    the pin, so contact geometry is unchanged.
    """
    s = cfg["sensor"]
    n_pins = force.shape[1]
    offset = rng.normal(0.0, s["offset_sigma_N"], size=n_pins)
    drift = rng.normal(0.0, s["drift_sigma_N_per_s"], size=n_pins)
    noise = rng.normal(0.0, s["noise_sigma_N"], size=force.shape)
    return force + offset[None, :] + drift[None, :] * np.asarray(t)[:, None] + noise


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

"""Per-pin contact physics and the finger closing profile.

Every pin contact is an independent flesh spring k_f,i in series with the pin spring k_s
(Winkler). With finger travel d and first-touch travel h_i, the travel past contact
g_i = d - h_i splits into pin slide x_i and fruit dent delta_i with F_i = k_s x_i = k_f,i delta_i:

    free pin:      F_i = k_eff,i g_i,  k_eff,i = k_s k_f,i / (k_s + k_f,i)
    bottomed out:  x_i = stroke,       F_fruit,i = k_f,i (g_i - stroke)

The pin bottoms out at g* = stroke (1 + k_s / k_f,i), where both forms equal k_s * stroke, so the
force is continuous. The sensed force is k_s x_i and saturates at k_s * stroke; the force on
the fruit keeps rising. With viscoelasticity a damper c_i = tau k_f,i sits in parallel with each
flesh spring (Kelvin-Voigt).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .geometry import Fruit, ray_cast_x


def series_stiffness(k_s, k_f):
    return k_s * k_f / (k_s + k_f)


def invert_series(k_s, k_eff):
    """Flesh stiffness from the effective (series) stiffness."""
    return k_s * k_eff / (k_s - k_eff)


def contact_travel(fruit: Fruit, pin_yz: np.ndarray, open_gap: float):
    """First-touch travel h [2P] of every pin (NaN where its ray misses) and the touch points [2P, 3].

    Pin tips start at x = -open_gap/2 (left) and +open_gap/2 (right).
    """
    x_lo, x_hi = ray_cast_x(fruit, pin_yz[:, 0], pin_yz[:, 1])
    h = np.concatenate([x_lo + open_gap / 2.0, open_gap / 2.0 - x_hi])
    pts = np.column_stack([np.concatenate([x_lo, x_hi]), np.tile(pin_yz[:, 0], 2), np.tile(pin_yz[:, 1], 2)])
    return h, pts


def pin_response_elastic(g, k_f, k_s: float, stroke: float):
    """Quasi-static (x_pin, f_fruit) for travel past contact g [..., P] (<= 0: not touching).

    k_f [P] may be np.inf for a rigid object.
    """
    g = np.clip(g, 0.0, None)
    k_f = np.asarray(k_f, dtype=float)
    x = np.minimum(g / (1.0 + k_s / k_f), stroke)
    stiff = np.where(np.isfinite(k_f), k_f, 0.0)        # avoid inf * 0 (rigid object)
    f_fruit = np.where(x >= stroke, np.maximum(stiff * (g - stroke), k_s * stroke), k_s * x)
    return x, f_fruit


def pin_response_kelvin_voigt(g, k_f, k_s: float, stroke: float, tau: float, dt: float):
    """Kelvin-Voigt (x_pin, f_fruit) for g [T, P], implicit Euler in time.

    Below the stroke each step is c (delta_n - delta_{n-1}) / dt = k_s (g_n - delta_n) - k_f delta_n,
    a first-order linear filter of g, so it runs through lfilter. If any pin would exceed its
    stroke the general time loop is used instead.
    """
    g = np.clip(g, 0.0, None)
    k_f = np.asarray(k_f, dtype=float)
    c = tau * k_f
    a = c / dt
    denom = a + k_s + k_f
    delta = np.zeros_like(g)
    for i in np.flatnonzero(g.any(axis=0)):
        delta[:, i] = lfilter([k_s / denom[i]], [1.0, -a[i] / denom[i]], g[:, i])
    x = g - delta
    if (x <= stroke).all():
        return x, k_s * x

    x = np.empty_like(g)
    f = np.empty_like(g)
    delta_prev = np.zeros(g.shape[1])
    for n in range(g.shape[0]):
        delta_n = (a * delta_prev + k_s * g[n]) / denom
        bottomed = g[n] - delta_n > stroke
        delta_n = np.where(bottomed, g[n] - stroke, delta_n)
        x[n] = np.where(bottomed, stroke, g[n] - delta_n)
        f[n] = np.where(bottomed, k_f * delta_n + c * (delta_n - delta_prev) / dt, k_s * x[n])
        delta_prev = delta_n
    return x, f


def closing_profile(d_stop: float, cfg: dict):
    """Per-finger travel against time: fast approach, slow zone, stop at d_stop, hold.

    Returns (t [T], d [T], hold_start_idx) at closing.sim_rate_hz. Both fingers follow d(t).
    """
    c = cfg["closing"]
    fs = float(c["sim_rate_hz"])
    d_slow = max((c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0, 0.0)
    t_fast = min(d_stop, d_slow) / c["fast_speed_mm_s"]
    t_stop = t_fast + max(d_stop - d_slow, 0.0) / c["slow_speed_mm_s"]
    t = np.arange(int(np.ceil((t_stop + c["hold_s"]) * fs)) + 1) / fs
    d = np.where(t < t_fast, c["fast_speed_mm_s"] * t, min(d_stop, d_slow) + c["slow_speed_mm_s"] * (t - t_fast))
    d = np.minimum(d, d_stop)
    return t, d, int(np.argmax(d >= d_stop))

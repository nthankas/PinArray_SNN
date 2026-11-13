"""Per-pin contact physics and the finger closing profile.

Model (Winkler): every pin contact is an independent flesh spring k_f,i in
series with the pin spring k_s. With finger travel d and first-touch travel
h_i, the travel past contact g_i = d - h_i splits into pin slide x_i and fruit
dent delta_i:

    g_i = x_i + delta_i,        F_i = k_s * x_i = k_f,i * delta_i

Free regime (x_i < stroke):
    F_i = k_eff,i * g_i,        k_eff,i = k_s * k_f,i / (k_s + k_f,i)

Bottomed-out regime (x_i = stroke, the pin is now rigid):
    the pin reaches its stroke at g*_i = stroke * (1 + k_s / k_f,i); beyond it
    all further travel dents the fruit, delta_i = g_i - stroke, so

        F_fruit,i = k_f,i * (g_i - stroke)
                  = k_s * stroke + k_f,i * (g_i - g*_i)      (same thing)

    which is continuous at g*_i (both sides equal k_s * stroke).
    NOTE: the brief's "k_f * (d - h - stroke) + k_s * stroke" double-counts
    k_s * stroke and would jump at the transition; the form above is the
    continuous one.

Two forces are therefore distinguished:
    * sensed force  = k_s * x_i   -- what the pin sensor sees (it measures pin
      displacement). Saturates at k_s * stroke.
    * fruit force   = force actually applied to the fruit. Equal to the sensed
      force until the pin bottoms out, larger afterwards (the excess goes
      through the hard stop).

Optional Kelvin-Voigt viscoelasticity: a damper c_i = tau * k_f,i in parallel
with each flesh spring, F_i = k_f,i * delta_i + c_i * d(delta_i)/dt. Force is
slightly higher while closing and relaxes toward the elastic value in a hold.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .geometry import Fruit, ray_cast_x


def series_stiffness(k_s, k_f):
    """Effective stiffness of the pin spring in series with the flesh spring."""
    return k_s * k_f / (k_s + k_f)


def invert_series(k_s, k_eff):
    """Flesh stiffness from the effective (series) stiffness."""
    return k_s * k_eff / (k_s - k_eff)


# --------------------------------------------------------------------------- #
# Geometry -> first-touch travel
# --------------------------------------------------------------------------- #
def contact_travel(fruit: Fruit, pin_yz: np.ndarray, open_gap: float):
    """First-touch finger travel h_i for all pins of both fingers.

    Pin tips start at x = -open_gap/2 (left) and +open_gap/2 (right).
    Returns
        h   [2P]     travel at first touch (NaN where the pin's ray misses)
        pts [2P, 3]  world contact point on the fruit surface (NaN on a miss)
    """
    x_lo, x_hi = ray_cast_x(fruit, pin_yz[:, 0], pin_yz[:, 1])
    h = np.concatenate([x_lo + open_gap / 2.0, open_gap / 2.0 - x_hi])
    pts = np.column_stack([np.concatenate([x_lo, x_hi]),
                           np.tile(pin_yz[:, 0], 2),
                           np.tile(pin_yz[:, 1], 2)])
    return h, pts


# --------------------------------------------------------------------------- #
# Pin response
# --------------------------------------------------------------------------- #
def pin_response_elastic(g, k_f, k_s: float, stroke: float):
    """Quasi-static response.

    g   [..., P] travel past contact (values <= 0 mean "not touching")
    k_f [P]      flesh stiffness (np.inf = rigid object)
    Returns (x_pin, f_fruit), both shaped like g.
    """
    g = np.clip(g, 0.0, None)
    k_f = np.asarray(k_f, dtype=float)
    x = np.minimum(g / (1.0 + k_s / k_f), stroke)       # = g * k_f / (k_s + k_f)
    bottomed = x >= stroke
    stiff = np.where(np.isfinite(k_f), k_f, 0.0)        # avoid inf * 0 (rigid object)
    f_fruit = np.where(bottomed, np.maximum(stiff * (g - stroke), k_s * stroke), k_s * x)
    return x, f_fruit


def pin_response_kelvin_voigt(g, k_f, k_s: float, stroke: float, tau: float, dt: float,
                              force_loop: bool = False):
    """Kelvin-Voigt response, implicit Euler in time.

    g [T, P] travel past contact over time, k_f [P] finite. Returns (x_pin, f_fruit).

    Free regime per step:  c (delta_n - delta_{n-1}) / dt = k_s (g_n - delta_n) - k_f delta_n
    which is a first-order linear filter of g, so it is run with lfilter (fast
    path). If any pin would exceed its stroke the general time loop is used.
    """
    g = np.clip(g, 0.0, None)
    k_f = np.asarray(k_f, dtype=float)
    c = tau * k_f
    a = c / dt
    denom = a + k_s + k_f

    if not force_loop:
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
        x_n = g[n] - delta_n
        bottomed = x_n > stroke
        delta_n = np.where(bottomed, g[n] - stroke, delta_n)
        x[n] = np.where(bottomed, stroke, x_n)
        f[n] = np.where(bottomed, k_f * delta_n + c * (delta_n - delta_prev) / dt, k_s * x[n])
        delta_prev = delta_n
    return x, f


# --------------------------------------------------------------------------- #
# Closing profile
# --------------------------------------------------------------------------- #
def closing_profile(d_stop: float, cfg: dict):
    """Per-finger travel vs time: fast approach, slow zone, stop at d_stop, hold.

    Returns (t [T], d [T], hold_start_idx) at the physics rate `sim_rate_hz`.
    Both fingers follow the same d(t) (symmetric closing).
    """
    c = cfg["closing"]
    fs = float(c["sim_rate_hz"])
    d_slow = max((c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0, 0.0)
    t_fast = min(d_stop, d_slow) / c["fast_speed_mm_s"]
    t_stop = t_fast + max(d_stop - d_slow, 0.0) / c["slow_speed_mm_s"]
    n = int(np.ceil((t_stop + c["hold_s"]) * fs)) + 1
    t = np.arange(n) / fs
    d = np.where(t < t_fast,
                 c["fast_speed_mm_s"] * t,
                 min(d_stop, d_slow) + c["slow_speed_mm_s"] * (t - t_fast))
    d = np.minimum(d, d_stop)
    hold_start = int(np.argmax(d >= d_stop))
    return t, d, hold_start

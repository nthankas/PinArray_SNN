"""Contact physics: series-spring slopes, rigid limit, stroke limit, viscoelasticity."""
import copy

import numpy as np
import pytest

from sim.config import load_config
from sim.contact import (closing_profile, pin_response_elastic, pin_response_kelvin_voigt,
                         series_stiffness)
from sim.dataset import simulate_grasp


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["fruit"]["viscoelastic"]["enabled"] = False
    return c


def _closing_slopes(cfg, h, k_f):
    """Slope of noise-free sensed force vs finger travel for each pin, during closing after contact."""
    sim = simulate_grasp(cfg, h, k_f, rng_noise=None)
    d, f = sim["d"], sim["force_clean"]
    slopes = []
    for p in range(len(h)):
        sel = (d > h[p] + 0.05) & (np.arange(len(d)) < sim["hold_start_idx"])
        slopes.append(np.polyfit(d[sel], f[sel, p], 1)[0])
    return np.array(slopes)


def test_rigid_object_slope_is_k_s(cfg):
    """(a) k_f -> infinity: all travel goes into the pin spring, so dF/dd = k_s."""
    k_s = cfg["gripper"]["k_s"]
    h = np.full(50, 12.0)
    for rigid in (1e12, np.inf):
        slopes = _closing_slopes(cfg, h, np.full(50, rigid))
        np.testing.assert_allclose(slopes, k_s, rtol=1e-6)


def test_series_slope(cfg):
    """(b) finite k_f: dF/dd = k_s * k_f / (k_s + k_f)."""
    k_s = cfg["gripper"]["k_s"]
    rng = np.random.default_rng(0)
    h = rng.uniform(11.0, 13.0, size=50)
    k_f = rng.uniform(0.05, 2.0, size=50)
    slopes = _closing_slopes(cfg, h, k_f)
    np.testing.assert_allclose(slopes, series_stiffness(k_s, k_f), rtol=1e-6)


def test_force_balance_and_split(cfg):
    """Pin slide + fruit dent = travel past contact, with equal force in both springs."""
    k_s, stroke = 0.5, 10.0
    g = np.linspace(0, 5, 50)[:, None]
    k_f = np.array([0.1, 0.5, 2.0])
    x, f = pin_response_elastic(g, k_f, k_s, stroke)
    delta = g - x
    np.testing.assert_allclose(k_s * x, k_f * delta, atol=1e-12)
    np.testing.assert_allclose(f, k_s * x, atol=1e-12)


def test_stroke_limit_is_continuous_and_stiffens():
    """Past the stroke the pin is rigid: slope becomes k_f and the force has no jump."""
    k_s, k_f, stroke = 0.5, 0.25, 2.0
    g_star = stroke * (1 + k_s / k_f)                     # travel at which the pin bottoms out
    g = np.linspace(0, 2 * g_star, 4001)[:, None]
    x, f = pin_response_elastic(g, np.array([k_f]), k_s, stroke)
    assert x.max() == pytest.approx(stroke)
    assert np.abs(np.diff(f[:, 0])).max() < 1.01 * k_f * (g[1, 0] - g[0, 0])       # no jump
    before, after = g[:, 0] < g_star - 0.01, g[:, 0] > g_star + 0.01
    assert np.polyfit(g[before, 0], f[before, 0], 1)[0] == pytest.approx(series_stiffness(k_s, k_f))
    assert np.polyfit(g[after, 0], f[after, 0], 1)[0] == pytest.approx(k_f)
    np.testing.assert_allclose(f[after, 0], k_f * (g[after, 0] - stroke))
    # the sensed force (k_s * x) saturates at k_s * stroke
    assert (k_s * x).max() == pytest.approx(k_s * stroke)


def test_kelvin_voigt_relaxes_to_elastic(cfg):
    """During a long hold the viscoelastic force decays to the elastic series value."""
    cfg["fruit"]["viscoelastic"].update(enabled=True, tau_s=0.03)
    cfg["closing"]["hold_s"] = 1.0
    k_s = cfg["gripper"]["k_s"]
    h, k_f = np.full(50, 12.0), np.linspace(0.1, 1.5, 50)
    sim = simulate_grasp(cfg, h, k_f, rng_noise=None)
    f = sim["force_clean"]
    f_elastic = series_stiffness(k_s, k_f) * (sim["d"][-1] - h)
    np.testing.assert_allclose(f[-1], f_elastic, rtol=1e-4)
    assert (f[sim["hold_start_idx"]] > f[-1]).all()          # force was higher while closing


def test_kelvin_voigt_fast_path_matches_time_loop():
    rng = np.random.default_rng(1)
    t = np.arange(600) / 1000.0
    d = np.minimum(10.0 * t, 4.0)
    g = d[:, None] - rng.uniform(0.0, 2.0, size=8)[None, :]
    k_f = rng.uniform(0.1, 1.5, size=8)
    fast = pin_response_kelvin_voigt(g, k_f, 0.5, 10.0, 0.03, 1e-3)
    loop = pin_response_kelvin_voigt(g, k_f, 0.5, 10.0, 0.03, 1e-3, force_loop=True)
    np.testing.assert_allclose(fast[0], loop[0], atol=1e-10)
    np.testing.assert_allclose(fast[1], loop[1], atol=1e-10)


def test_closing_profile(cfg):
    c = cfg["closing"]
    t, d, hold = closing_profile(15.0, cfg)
    assert d[0] == 0.0 and d[-1] == pytest.approx(15.0)
    assert (np.diff(d) >= 0).all()
    v = np.diff(d) * c["sim_rate_hz"]
    assert v.max() == pytest.approx(c["fast_speed_mm_s"])
    d_slow = (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2
    in_slow = (d[:-1] > d_slow + 0.1) & (d[1:] < 15.0 - 0.1)
    np.testing.assert_allclose(v[in_slow], c["slow_speed_mm_s"])
    assert (len(t) - 1 - hold) / c["sim_rate_hz"] == pytest.approx(c["hold_s"], abs=2e-3)


def test_sensor_samples_the_physics(cfg):
    """The recording is the 1 kHz physics sampled at the sensor rate, starting before first contact."""
    h, k_f = np.full(50, 12.0), np.full(50, 0.4)
    sim = simulate_grasp(cfg, h, k_f, rng_noise=None)
    fs = cfg["sensor"]["sample_rate_hz"]
    np.testing.assert_allclose(np.diff(sim["t"]), 1.0 / fs, atol=1e-9)
    first = sim["finger_contact_idx"].min()
    assert first == pytest.approx(cfg["closing"]["pre_contact_s"] * fs, abs=1)
    assert (sim["force_clean"][:first] == 0).all() and (sim["force_clean"][first + 1] > 0).all()
    k_eff = series_stiffness(cfg["gripper"]["k_s"], 0.4)
    np.testing.assert_allclose(sim["force_clean"][-1], k_eff * (sim["d"][-1] - 12.0), rtol=1e-9)


def test_both_contact_is_later_finger(cfg):
    h = np.concatenate([np.full(25, 12.0), np.full(25, 13.5)])     # right finger touches later
    sim = simulate_grasp(cfg, h, np.full(50, 0.4), rng_noise=None)
    left, right = sim["finger_contact_idx"]
    assert left < right
    assert sim["both_contact_idx"] == right
    assert sim["d"][sim["hold_start_idx"]] == pytest.approx(13.5 + cfg["closing"]["extra_travel_mm"])

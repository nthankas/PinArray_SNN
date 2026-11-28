"""Analytic simulator: geometry, contact physics, closing, sensor sampling, dataset, baseline, encoding."""
import copy

import numpy as np
import pytest

from baselines.physics import estimate_pins, fruit_stiffness, run_baseline, travel_cut_indices
from encoding.delta import delta_encode, encode_grasps, smooth_causal
from sim.config import load_config
from sim.contact import closing_profile, contact_travel, pin_response_elastic, pin_response_kelvin_voigt, series_stiffness
from sim.dataset import generate_dataset, ripeness_class, simulate_grasp
from sim.geometry import Fruit, pin_grid, ray_cast_x


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["fruit"]["viscoelastic"]["enabled"] = False
    return c


@pytest.fixture(scope="module")
def data():
    return generate_dataset(load_config(), n_grasps=1500)


def closing_slopes(cfg, h, k_f):
    """Slope of noise-free sensed force against finger travel for each pin, during closing after contact."""
    sim = simulate_grasp(cfg, h, k_f)
    sel = [(sim["d"] > h[p] + 0.05) & (np.arange(len(sim["d"])) < sim["hold_start_idx"]) for p in range(len(h))]
    return np.array([np.polyfit(sim["d"][s], sim["force_clean"][s, p], 1)[0] for p, s in enumerate(sel)])


def test_geometry_and_missed_pins(cfg):
    yz = pin_grid(cfg)
    assert yz.shape == (25, 2)
    np.testing.assert_allclose(yz.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.unique(yz[:, 0]), [-15, -7.5, 0, 7.5, 15])
    assert np.abs(yz).max() + cfg["gripper"]["pin_diameter_mm"] / 2 <= cfg["gripper"]["face_mm"] / 2
    # taper 0 and width = length is a sphere, which has an analytic answer
    r, c = 15.0, np.array([1.0, -2.0, 0.5])
    y, z = np.array([0.0, 5.0, -8.0, 3.0]), np.array([0.0, 2.0, 4.0, -9.0])
    x_lo, x_hi = ray_cast_x(Fruit(width=2 * r, length=2 * r, taper=0.0, center=c, tilt=[0.1, -0.2]), y, z)
    half = np.sqrt(r ** 2 - (y - c[1]) ** 2 - (z - c[2]) ** 2)
    np.testing.assert_allclose(x_lo, c[0] - half, atol=1e-6)
    np.testing.assert_allclose(x_hi, c[0] + half, atol=1e-6)
    zz = np.linspace(-19.9, 19.9, 2001)                    # the widest cross-section is the configured width
    lo, hi = ray_cast_x(Fruit(width=30.0, length=40.0, taper=0.45), np.zeros_like(zz), zz)
    assert np.nanmax(hi - lo) == pytest.approx(30.0, abs=1e-3)
    pin_yz = pin_grid(cfg)                                 # contact travel: the centre pin first, both fingers alike
    h, _ = contact_travel(Fruit(width=30.0, length=36.0, taper=0.0), pin_yz, cfg["closing"]["open_gap_mm"])
    assert np.nanargmin(h[:25]) == 12 and h[12] == pytest.approx(cfg["closing"]["open_gap_mm"] / 2 - 15.0, abs=1e-6)
    np.testing.assert_allclose(h[:25], h[25:], atol=1e-6)
    # a small fruit: the corner pins miss, never touch and read exactly zero
    h, pts = contact_travel(Fruit(width=12.0, length=14.0, taper=0.2), pin_yz, cfg["closing"]["open_gap_mm"])
    miss = np.isnan(h)
    corner = np.all(np.abs(pin_yz) == np.abs(pin_yz).max(), axis=1)
    assert miss[:25][corner].all() and miss[25:][corner].all() and (~miss).any() and np.isnan(pts[miss, 0]).all()
    sim = simulate_grasp(cfg, h, np.where(miss, np.nan, 0.4))
    assert (sim["force_clean"][:, miss] == 0.0).all() and (sim["f_fruit"][:, miss] == 0.0).all()
    assert (sim["contact_idx"][miss] == -1).all() and sim["force_clean"][:, ~miss].max() > 0.0


def test_series_slopes(cfg):
    """dF/dd = k_s for a rigid object and k_s k_f / (k_s + k_f) for flesh."""
    k_s = cfg["gripper"]["k_s"]
    for rigid in (1e12, np.inf):
        np.testing.assert_allclose(closing_slopes(cfg, np.full(50, 12.0), np.full(50, rigid)), k_s, rtol=1e-6)
    rng = np.random.default_rng(0)
    h, k_f = rng.uniform(11.0, 13.0, size=50), rng.uniform(0.05, 2.0, size=50)
    np.testing.assert_allclose(closing_slopes(cfg, h, k_f), series_stiffness(k_s, k_f), rtol=1e-6)
    # pin slide + fruit dent = travel past contact, with equal force in both springs
    g, k_f = np.linspace(0, 5, 50)[:, None], np.array([0.1, 0.5, 2.0])
    x, f = pin_response_elastic(g, k_f, 0.5, 10.0)
    np.testing.assert_allclose(0.5 * x, k_f * (g - x), atol=1e-12)
    np.testing.assert_allclose(f, 0.5 * x, atol=1e-12)
    # Kelvin-Voigt: higher force while closing, relaxing to the elastic value in the hold
    cfg["fruit"]["viscoelastic"].update(enabled=True, tau_s=0.03)
    h, k_f = np.full(50, 12.0), np.linspace(0.1, 1.5, 50)
    sim = simulate_grasp(cfg, h, k_f)
    np.testing.assert_allclose(sim["force_clean"][-1], series_stiffness(k_s, k_f) * (sim["d"][-1] - h), rtol=1e-4)
    assert (sim["force_clean"][sim["hold_start_idx"]] > sim["force_clean"][-1]).all()


def test_stroke_limit_is_continuous_and_stiffens():
    k_s, k_f, stroke = 0.5, 0.25, 2.0
    g_star = stroke * (1 + k_s / k_f)                     # travel at which the pin bottoms out
    g = np.linspace(0, 2 * g_star, 4001)[:, None]
    x, f = pin_response_elastic(g, np.array([k_f]), k_s, stroke)
    assert x.max() == pytest.approx(stroke) and (k_s * x).max() == pytest.approx(k_s * stroke)
    assert np.abs(np.diff(f[:, 0])).max() < 1.01 * k_f * (g[1, 0] - g[0, 0])       # no jump
    before, after = g[:, 0] < g_star - 0.01, g[:, 0] > g_star + 0.01
    assert np.polyfit(g[before, 0], f[before, 0], 1)[0] == pytest.approx(series_stiffness(k_s, k_f))
    np.testing.assert_allclose(f[after, 0], k_f * (g[after, 0] - stroke))
    xv, fv = pin_response_kelvin_voigt(g, np.array([k_f]), k_s, stroke, 0.03, 1e-3)    # past the stroke: the time loop
    assert xv.max() == pytest.approx(stroke) and (fv[after, 0] >= f[after, 0] - 1e-9).all()


def test_closing_and_sampling(cfg):
    c = cfg["closing"]
    t, d, hold = closing_profile(15.0, cfg)
    v = np.diff(d) * c["sim_rate_hz"]
    assert d[0] == 0.0 and d[-1] == pytest.approx(15.0) and (v >= 0).all() and v.max() == pytest.approx(c["fast_speed_mm_s"])
    np.testing.assert_allclose(v[(d[:-1] > (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2 + 0.1) & (d[1:] < 14.9)],
                               c["slow_speed_mm_s"])
    assert (len(t) - 1 - hold) / c["sim_rate_hz"] == pytest.approx(c["hold_s"], abs=2e-3)
    # the recording is the physics sampled at the sensor rate, starting before the first contact
    h = np.concatenate([np.full(25, 12.0), np.full(25, 13.5)])     # right finger touches later
    sim = simulate_grasp(cfg, h, np.full(50, 0.4))
    fs = cfg["sensor"]["sample_rate_hz"]
    np.testing.assert_allclose(np.diff(sim["t"]), 1.0 / fs, atol=1e-9)
    first, right = sim["finger_contact_idx"]
    assert first == pytest.approx(c["pre_contact_s"] * fs, abs=1) and first < right == sim["both_contact_idx"]
    assert (sim["force_clean"][:first] == 0).all() and (sim["force_clean"][first + 1, :25] > 0).all()
    assert sim["d"][sim["hold_start_idx"]] == pytest.approx(13.5 + c["extra_travel_mm"])


def test_dataset(data):
    n, t_max, c = data["X"].shape
    assert c == 51 and data["X"].dtype == np.float32 and data["t"].shape == (t_max,) and data["lengths"].max() == t_max
    assert all(data[k].shape == (n, 50) for k in ("h", "contact_idx", "soft_mask", "k_f_true"))
    i = int(np.argmin(data["lengths"]))
    assert (data["X"][i, data["lengths"][i]:] == 0).all() and (data["contact_idx"][data["soft_mask"] == 1] >= 0).all()
    assert (data["finger_contact_idx"].max(axis=1) == data["both_contact_idx"]).all()
    assert (data["both_contact_idx"] < data["hold_start_idx"]).all() and (data["hold_start_idx"] < data["lengths"]).all()
    # ripeness must not be predictable from size, shape or pose; the classes are about equally common
    y = data["y"].astype(float)
    geometry = [data[k] for k in ("fruit_width", "fruit_length", "fruit_taper")] + list(data["fruit_offset"].T)
    assert all(abs(np.corrcoef(y, g)[0, 1]) < 0.08 for g in geometry) and np.bincount(data["y"], minlength=3).min() > 0.25 * n
    # the labels follow the firmness edges; soft spots are softer than the fruit
    cfg = load_config()
    np.testing.assert_array_equal(data["y"], ripeness_class(cfg, data["fruit_k_f_base"] / cfg["fruit"]["k_f_reference"]))
    soft = data["soft_mask"] == 1
    ratio = data["k_f_true"][soft] / np.broadcast_to(data["fruit_k_f_base"][:, None], soft.shape)[soft]
    assert ratio.max() < 0.5 * (1 + 3 * cfg["fruit"]["point_variation"]) + 1e-6
    # the test split uses held-out sizes and offsets
    r = cfg["fruit"]["ranges"]["train"]
    w_train, w_test = data["fruit_width"][data["train_idx"]], data["fruit_width"][data["test_idx"]]
    assert ((w_train >= r["width_mm"][0][0]) & (w_train <= r["width_mm"][0][1])).all()
    assert ((w_test <= r["width_mm"][0][0]) | (w_test >= r["width_mm"][0][1])).all()
    # the same seed gives the same grasps (the split of grasp i depends on n, so compare train grasps)
    again = generate_dataset(cfg, n_grasps=40)
    k, m = int((data["split"][:40] == 0).sum()), min(again["X"].shape[1], t_max)
    same = again["split"][:k] == 0
    np.testing.assert_array_equal(again["X"][:k][same][:, :m], data["X"][:k][same][:, :m])


def test_baseline(cfg, data):
    """Noise-free elastic data: the series-formula inversion returns the true k_f; noisy data: well above chance."""
    c = copy.deepcopy(cfg)
    c["sensor"].update(noise_sigma_N=0.0, drift_sigma_N_per_s=0.0)      # the per-pin offset stays on
    c["fruit"]["soft_spots"]["probability"], c["fruit"]["point_variation"] = 0.0, 0.0
    d = generate_dataset(c, n_grasps=30)
    cut = travel_cut_indices(d, 1.0)
    k_pin, travel = estimate_pins(d["X"], cut, float(d["k_s"]), 1e-4, c["baseline"])   # tiny sigma: every ramp counts
    ok = np.isfinite(k_pin)
    assert ok.sum() > 100 and not np.isfinite(k_pin[d["contact_idx"] < 0]).any()
    np.testing.assert_allclose(k_pin[ok], d["k_f_true"][ok], rtol=5e-3)
    np.testing.assert_allclose(fruit_stiffness(k_pin, travel), d["fruit_k_f_base"], rtol=5e-3)
    np.testing.assert_allclose(travel[ok], (d["X"][np.arange(30), cut, -1][:, None] - d["h"])[ok], atol=2e-2)
    cfg["baseline"]["travel_fractions"] = [1.0]
    assert run_baseline(data, cfg)[0]["val"]["accuracy"] > 0.8


def test_delta_encoding(data):
    x = np.zeros((1, 10, 2), dtype=np.float32)
    x[0, :, 0] = [0, 0.5, 1.2, 1.3, 2.5, 2.5, 1.0, 1.0, 0.9, -0.2]     # threshold 1.0
    x[0, :, 1] = 0.3                                                   # constant: never spikes
    s = delta_encode(x, 1.0)
    assert s.shape == (1, 10, 4) and s.dtype == np.uint8 and s[0, :, 1].sum() == 0 and s[0, :, 3].sum() == 0
    np.testing.assert_array_equal(np.flatnonzero(s[0, :, 0]), [2, 4])  # ON: 0 -> 1.2, 1.2 -> 2.5
    np.testing.assert_array_equal(np.flatnonzero(s[0, :, 2]), [6, 9])  # OFF: 2.5 -> 1.0, 1.0 -> -0.2
    np.testing.assert_allclose(smooth_causal(np.arange(10, dtype=np.float32)[:, None], 4)[:, 0],
                               [0, 0.5, 1, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])

    cfg, sub = load_config(), slice(0, 200)
    s = encode_grasps(data["X"][sub], data["lengths"][sub], cfg)
    assert s.shape == (200, data["X"].shape[1], 102)
    assert all(s[i, data["lengths"][sub][i]:].sum() == 0 for i in range(200))       # nothing in the padding
    # noise fires ON and OFF alike, so the signal is the surplus of ON over OFF spikes on touched pins
    touched = data["contact_idx"][sub] >= 0
    net = s[:, :, :50].sum(axis=1).astype(int) - s[:, :, 51:101].sum(axis=1)
    assert net[touched].mean() > 3 and net[touched].mean() > 5 * abs(net[~touched].mean())
    # the per-pin offset does not matter, and the travel only rises
    shifted = data["X"][sub].copy()
    shifted[:, :, :50] += 3.0
    shifted[~(np.arange(shifted.shape[1])[None, :] < data["lengths"][sub][:, None])] = 0.0
    assert (encode_grasps(shifted, data["lengths"][sub], cfg)[:, :, :50] == s[:, :, :50]).mean() > 0.999
    assert s[:, :, 50].sum() > 0 and s[:, :, 101].sum() == 0

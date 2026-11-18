"""Dataset: label independence, format, reproducibility, held-out test ranges, baseline, encoding."""
import copy

import numpy as np
import pytest

from baselines.physics import estimate_pin_stiffness, fruit_stiffness, run_at_fraction, travel_cut_indices
from encoding.delta import delta_encode, encode_grasps, smooth_causal
from sim.config import load_config
from sim.dataset import class_bands_rel, generate_dataset
from sim.sensor import force_to_counts


@pytest.fixture(scope="module")
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture(scope="module")
def data(cfg):
    return generate_dataset(cfg, n_grasps=1500)


def test_labels_independent_of_size(data):
    """(d) ripeness must not be predictable from fruit size / shape / pose."""
    y = data["y"].astype(float)
    for idx in (data["train_idx"], np.arange(len(y))):
        for key in ("fruit_width", "fruit_length", "fruit_taper"):
            r = np.corrcoef(y[idx], data[key][idx])[0, 1]
            assert abs(r) < 0.08, f"corr(label, {key}) = {r:.3f}"
        for axis in range(3):
            r = np.corrcoef(y[idx], data["fruit_offset"][idx, axis])[0, 1]
            assert abs(r) < 0.08
    # all classes are present in roughly equal numbers
    counts = np.bincount(data["y"], minlength=3)
    assert counts.min() > 0.25 * len(y)


def test_format(data):
    n, t_max, c = data["X"].shape
    assert c == 51 and data["X"].dtype == np.float32
    assert data["t"].shape == (t_max,)
    assert data["lengths"].max() == t_max
    for key in ("h", "contact_idx", "soft_mask", "k_f_true"):
        assert data[key].shape == (n, 50)
    # padding is zero, index ordering is sane
    i = int(np.argmin(data["lengths"]))
    assert (data["X"][i, data["lengths"][i]:] == 0).all()
    assert (data["finger_contact_idx"].max(axis=1) == data["both_contact_idx"]).all()
    assert (data["both_contact_idx"] < data["hold_start_idx"]).all()
    assert (data["hold_start_idx"] < data["lengths"]).all()
    # soft-spot labels only on pins that touched
    assert (data["contact_idx"][data["soft_mask"] == 1] >= 0).all()
    assert len(data["train_idx"]) + len(data["val_idx"]) + len(data["test_idx"]) == n


def test_reproducible(cfg, data):
    again = generate_dataset(cfg, n_grasps=40)
    # same seed -> identical grasps (the split of grasp i can differ with n, so compare train ones)
    k = int((data["split"][:40] == 0).sum())
    m = min(again["X"].shape[1], data["X"].shape[1])
    same_split = again["split"][:k] == 0
    np.testing.assert_array_equal(again["X"][:k][same_split][:, :m], data["X"][:k][same_split][:, :m])
    np.testing.assert_array_equal(again["y"][:k], data["y"][:k])


def test_test_split_is_held_out(cfg, data):
    r = cfg["fruit"]["ranges"]
    lo, hi = r["train"]["width_mm"][0]
    w_train = data["fruit_width"][data["train_idx"]]
    w_test = data["fruit_width"][data["test_idx"]]
    assert ((w_train >= lo) & (w_train <= hi)).all()
    assert ((w_test <= lo) | (w_test >= hi)).all()
    y_lo, y_hi = r["train"]["offset_y_mm"][0]
    off_test = data["fruit_offset"][data["test_idx"], 1]
    assert ((off_test <= y_lo) | (off_test >= y_hi)).all()


def test_stiffness_bands(cfg, data):
    f = cfg["fruit"]
    bands = class_bands_rel(cfg)
    for c, name in enumerate(f["class_names"]):
        lo, hi = np.array(bands[name]) * f["k_f_reference"]
        k = data["fruit_k_f_base"][data["y"] == c]
        assert k.min() >= lo - 1e-6 and k.max() <= hi + 1e-6
    # the classes tile the firmness range: stiffest first, no gap between neighbours
    assert bands["unripe"][0] == bands["ripe"][1] and bands["ripe"][0] == bands["overripe"][1]
    k_rel = data["fruit_k_f_base"] / f["k_f_reference"]
    assert k_rel.min() >= f["k_f_range_rel"][0] - 1e-6 and k_rel.max() <= f["k_f_range_rel"][1] + 1e-6
    # soft-spot pins are softer than the fruit's base stiffness
    soft = data["soft_mask"] == 1
    ratio = data["k_f_true"][soft] / np.broadcast_to(data["fruit_k_f_base"][:, None], soft.shape)[soft]
    assert ratio.max() < 0.5 * (1 + 3 * f["point_variation"]) + 1e-6


def test_baseline_recovers_stiffness_without_noise(cfg):
    """Noise-free, elastic data: the series-formula inversion returns the true k_f."""
    c = copy.deepcopy(cfg)
    c["sensor"].update(noise_sigma_N=0.0, drift_sigma_N_per_s=0.0)      # the per-pin offset stays on
    c["fruit"]["viscoelastic"]["enabled"] = False
    c["fruit"]["soft_spots"]["probability"] = 0.0
    c["fruit"]["point_variation"] = 0.0
    d = generate_dataset(c, n_grasps=30)
    cut = travel_cut_indices(d, 1.0)
    # zero noise: pass a tiny sigma so every real ramp counts as detected
    k_pin, travel = estimate_pin_stiffness(d["X"], cut, float(d["k_s"]), 1e-4, c["baseline"])
    ok = np.isfinite(k_pin)
    assert ok.sum() > 100
    np.testing.assert_allclose(k_pin[ok], d["k_f_true"][ok], rtol=5e-3)
    np.testing.assert_allclose(fruit_stiffness(k_pin, travel), d["fruit_k_f_base"], rtol=5e-3)
    true_travel = (d["X"][np.arange(30), cut, -1][:, None] - d["h"])[ok]
    np.testing.assert_allclose(travel[ok], true_travel, atol=2e-2)
    # pins that never touched are not reported
    assert not np.isfinite(k_pin[d["contact_idx"] < 0]).any()


def test_baseline_beats_chance(cfg, data):
    res = run_at_fraction(data, cfg, 1.0)
    assert res["val"]["accuracy"] > 0.8
    assert res["test"]["confusion"].sum() == len(data["test_idx"])


def test_delta_encoding_basics():
    x = np.zeros((1, 10, 2), dtype=np.float32)
    x[0, :, 0] = [0, 0.5, 1.2, 1.3, 2.5, 2.5, 1.0, 1.0, 0.9, -0.2]     # threshold 1.0
    x[0, :, 1] = 0.3                                                   # constant -> never spikes
    s = delta_encode(x, 1.0)
    assert s.shape == (1, 10, 4) and s.dtype == np.uint8
    np.testing.assert_array_equal(np.flatnonzero(s[0, :, 0]), [2, 4])  # ON: 0 -> 1.2, 1.2 -> 2.5
    np.testing.assert_array_equal(np.flatnonzero(s[0, :, 2]), [6, 9])  # OFF: 2.5 -> 1.0, 1.0 -> -0.2
    assert s[0, :, 1].sum() == 0 and s[0, :, 3].sum() == 0


def test_delta_encoding_of_grasps(cfg, data):
    sub = slice(0, 200)
    s = encode_grasps(data["X"][sub], data["lengths"][sub], cfg)
    assert s.shape == (200, data["X"].shape[1], 102)
    touched = data["contact_idx"][sub] >= 0
    net = s[:, :, :50].sum(axis=1).astype(int) - s[:, :, 51:101].sum(axis=1)
    for i in range(200):
        assert s[i, data["lengths"][sub][i]:].sum() == 0               # nothing in the padding
    # Noise fires ON and OFF spikes alike, so the signal is the surplus of ON over OFF:
    # clearly positive on touched pins, about zero on untouched ones (noise and drift only).
    assert net[touched].mean() > 3 and net[touched].mean() > 5 * abs(net[~touched].mean())
    # the per-pin offset must not matter: delta encoding only sees changes
    shifted = data["X"][sub].copy()
    shifted[:, :, :50] += 3.0
    valid = np.arange(shifted.shape[1])[None, :] < data["lengths"][sub][:, None]
    shifted[~valid] = 0.0
    assert (encode_grasps(shifted, data["lengths"][sub], cfg)[:, :, :50] == s[:, :, :50]).mean() > 0.999
    # the travel signal only increases: ON spikes, no OFF spikes
    assert s[:, :, 50].sum() > 0 and s[:, :, 101].sum() == 0


def test_smooth_causal():
    x = np.arange(10, dtype=np.float32)[:, None]
    y = smooth_causal(x, 4)
    np.testing.assert_allclose(y[:, 0], [0, 0.5, 1, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    assert smooth_causal(x, 1) is x


def test_counts_conversion(cfg):
    c = copy.deepcopy(cfg)
    f = np.linspace(0, 2, 50)
    c["sensor"]["counts"]["nonlinearity"] = "linear"
    lin = force_to_counts(f, c)
    c["sensor"]["counts"]["nonlinearity"] = "inv_gap"
    inv = force_to_counts(f, c)
    off, gain = c["sensor"]["counts"]["offset_counts"], c["sensor"]["counts"]["gain_counts_per_N"]
    np.testing.assert_allclose(lin, off + gain * f)
    assert inv[0] == pytest.approx(off)
    assert (np.diff(inv) > 0).all() and (inv[1:] > lin[1:]).all()       # monotonic, steeper than linear
    assert (inv[1] - inv[0]) / (f[1] - f[0]) == pytest.approx(gain, rel=0.02)   # same small-signal gain

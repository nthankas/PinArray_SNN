"""Geometry: pin grid, ray casting, missed rays."""
import copy

import numpy as np
import pytest

from sim.config import load_config
from sim.contact import contact_travel
from sim.dataset import simulate_grasp
from sim.geometry import Fruit, pin_grid, ray_cast_x


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


def test_pin_grid(cfg):
    yz = pin_grid(cfg)
    assert yz.shape == (25, 2)
    np.testing.assert_allclose(yz.mean(axis=0), 0.0, atol=1e-12)          # centred on the face
    np.testing.assert_allclose(np.unique(yz[:, 0]), [-15, -7.5, 0, 7.5, 15])
    assert np.abs(yz).max() + cfg["gripper"]["pin_diameter_mm"] / 2 <= cfg["gripper"]["face_mm"] / 2


def test_ray_cast_matches_sphere():
    """taper = 0 and width = length is a sphere, which has an analytic answer."""
    r, c = 15.0, np.array([1.0, -2.0, 0.5])
    fruit = Fruit(width=2 * r, length=2 * r, taper=0.0, center=c, tilt=[0.1, -0.2])
    y = np.array([0.0, 5.0, -8.0, 3.0])
    z = np.array([0.0, 2.0, 4.0, -9.0])
    x_lo, x_hi = ray_cast_x(fruit, y, z)
    half = np.sqrt(r ** 2 - (y - c[1]) ** 2 - (z - c[2]) ** 2)
    np.testing.assert_allclose(x_lo, c[0] - half, atol=1e-6)
    np.testing.assert_allclose(x_hi, c[0] + half, atol=1e-6)


def test_max_width_is_respected():
    """The fruit's widest cross-section equals its configured width, whatever the taper."""
    for taper in (0.0, 0.2, 0.45):
        fruit = Fruit(width=30.0, length=40.0, taper=taper)
        z = np.linspace(-19.9, 19.9, 2001)
        x_lo, x_hi = ray_cast_x(fruit, np.zeros_like(z), z)
        assert np.nanmax(x_hi - x_lo) == pytest.approx(30.0, abs=1e-3)


def test_missed_ray_has_zero_force(cfg):
    """(c) a pin whose ray misses the fruit never touches and reads exactly zero force."""
    cfg["fruit"]["viscoelastic"]["enabled"] = False
    pin_yz = pin_grid(cfg)
    fruit = Fruit(width=12.0, length=14.0, taper=0.2)                 # small: outer pins miss
    h, pts = contact_travel(fruit, pin_yz, cfg["closing"]["open_gap_mm"])
    miss = np.isnan(h)
    assert miss.any() and (~miss).any()
    corner = np.all(np.abs(pin_yz) == np.abs(pin_yz).max(), axis=1)
    assert miss[:25][corner].all() and miss[25:][corner].all()
    assert np.isnan(pts[miss, 0]).all()

    k_f = np.where(miss, np.nan, 0.4)
    sim = simulate_grasp(cfg, h, k_f, rng_noise=None)
    assert (sim["force_clean"][:, miss] == 0.0).all()
    assert (sim["f_fruit"][:, miss] == 0.0).all()
    assert (sim["contact_idx"][miss] == -1).all()
    assert sim["force_clean"][:, ~miss].max() > 0.0


def test_centre_pin_touches_first(cfg):
    pin_yz = pin_grid(cfg)
    fruit = Fruit(width=30.0, length=36.0, taper=0.0)
    h, _ = contact_travel(fruit, pin_yz, cfg["closing"]["open_gap_mm"])
    assert np.nanargmin(h[:25]) == 12
    assert h[12] == pytest.approx(cfg["closing"]["open_gap_mm"] / 2 - 15.0, abs=1e-6)
    np.testing.assert_allclose(h[:25], h[25:], atol=1e-6)             # symmetric fruit, centred

"""Deformable (flex) fruit: mesh, single-tip indentation, soft patch, and a full grasp through the runner.

The quick tests use a coarse mesh and take a few seconds in total. The full
grasp takes about half a minute and only runs with RUN_SLOW_TESTS=1.
"""
import copy
import os

import numpy as np
import pytest

from mujoco_sim import flex_fruit as ff
from mujoco_sim.config import load_config
from sim.geometry import Fruit

slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW_TESTS"), reason="slow; set RUN_SLOW_TESTS=1 to run")

YOUNG = 0.3                     # MPa
COARSE = dict(h_fine=3.0, h_coarse=6.0, reach=5.0)


@pytest.fixture(scope="module")
def fruit():
    return Fruit(width=32.0, length=37.0, taper=0.0)


@pytest.fixture(scope="module")
def mesh(fruit):
    return ff.make_mesh(fruit, **COARSE)


@pytest.fixture(scope="module")
def press(fruit, mesh):
    """Flat 4 mm tip pressed 0.8 mm into the middle of the left side."""
    return ff.indent(fruit, YOUNG, mesh=mesh, depth_mm=0.8, speed_mm_s=2.0, return_model=True)


def test_mesh_follows_the_fruit_shape():
    shape = Fruit(width=30.0, length=40.0, taper=0.3, center=[0.5, -1.0, 2.0], tilt=np.deg2rad([5.0, -3.0]))
    mesh = ff.make_mesh(shape, **COARSE)
    surface = mesh.points[:mesh.n_surface]
    # surface vertices lie on the implicit surface (it is in mm^2, hence the scaling by the radius)
    assert np.abs(shape.implicit(surface)).max() / shape.width < 1e-4      # i.e. within 0.1 micron
    assert (shape.implicit(mesh.points[mesh.n_surface:]) < 0).all()
    assert len(np.unique(mesh.tets)) == len(mesh.points)             # no stray vertices
    assert mesh.quality().min() > 0.02
    p = mesh.points[mesh.tets]
    volume = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])).sum() / 6
    u = np.linspace(-1, 1, 20001)
    exact = np.pi * np.sum(shape.radius(u) ** 2) * (shape.length / 2) * (u[1] - u[0])
    assert volume == pytest.approx(exact, rel=0.04)                  # a coarse inscribed mesh is slightly small
    assert 4 <= len(mesh.pinned) < len(mesh.points) // 4


def test_fine_region_faces_the_fingers(fruit):
    coarse_all = ff.make_mesh(fruit, h_fine=6.0)
    graded = ff.make_mesh(fruit, **COARSE)
    fine_all = ff.make_mesh(fruit, h_fine=3.0)
    assert len(coarse_all.points) < len(graded.points) < len(fine_all.points)
    # the two caps facing the fingers and the band round the middle have about the same area
    x = np.abs(graded.points[:graded.n_surface, 0])
    assert (x > fruit.width / 2 - 3.0).sum() > 2 * (x < 3.0).sum()


def test_model_builds_and_force_rises_with_indentation(press, mesh):
    assert press["model"].nflex == 1
    assert press["nv"] == 3 * (len(mesh.points) - len(mesh.pinned))
    assert sum(w.number for w in press["data"].warning) == 0
    depth, force = press["depth"], press["force"]
    assert np.all(force[depth < -0.1] == 0.0)                        # nothing before the tip arrives
    at = lambda d: float(np.interp(d, depth, force))
    assert 0.0 < at(0.2) < at(0.4) < at(0.6) < at(0.8)
    # a few contact points, not one vertex poking through
    assert press["ncon"][depth > 0.4].min() >= 2


def test_stiffness_is_near_the_half_space_value(press):
    k, _ = ff.fit_stiffness(press["depth"], press["force"], 0.2)
    k_half_space = ff.punch_stiffness(YOUNG, 0.35, 2.0)
    assert ff.young_for_stiffness(k_half_space, 0.35, 2.0) == pytest.approx(YOUNG)
    assert 0.9 * k_half_space < k < 2.2 * k_half_space               # coarse mesh, finite fruit


def test_stiffer_modulus_gives_proportionally_more_force(fruit, mesh, press):
    stiff = ff.indent(fruit, 3 * YOUNG, mesh=mesh, depth_mm=0.8, speed_mm_s=2.0)
    sel = press["depth"] > 0.3
    np.testing.assert_allclose(stiff["force"][sel] / press["force"][sel], 3.0, rtol=0.03)


def test_soft_patch_lowers_the_force_under_it(fruit, mesh, press):
    under_tip = [-fruit.width / 2, 0.0, 0.0]
    soft = ff.indent(fruit, YOUNG, mesh=mesh, depth_mm=0.8, speed_mm_s=2.0, patches=[(under_tip, 6.0, 0.3)])
    f_plain = np.interp(0.7, press["depth"], press["force"])
    f_soft = np.interp(0.7, soft["depth"], soft["force"])
    assert 0.3 * f_plain < f_soft < 0.7 * f_plain


def test_neighbouring_tips_share_the_flesh(fruit, mesh):
    """A tip 7.5 mm away that is already pressed in lowers the force on this one."""
    kw = dict(mesh=mesh, depth_mm=0.6, speed_mm_s=2.0)
    alone = ff.indent(fruit, YOUNG, yz=(-3.75, 0.0), **kw)
    both = ff.indent(fruit, YOUNG, yz=(-3.75, 0.0), others_yz=[(3.75, 0.0)], others_depth_mm=[0.6], **kw)
    ratio = np.interp(0.55, both["depth"], both["force"]) / np.interp(0.55, alone["depth"], alone["force"])
    assert 0.6 < ratio < 0.97


@slow
def test_grasp_runs_through_the_runner():
    from mujoco_sim.grasp import run_grasp
    from sim.contact import contact_travel
    from sim.dataset import simulate_grasp
    from sim.geometry import pin_grid

    cfg = copy.deepcopy(load_config())
    cfg["mujoco"]["gripper"]["visual"] = "primitive"
    cfg["fruit"]["viscoelastic"]["enabled"] = False
    shape = Fruit(width=32.0, length=37.0, taper=0.3)
    res = run_grasp(ff.flex_run_config(cfg), ff.FlexFruit(cfg, shape, k_f=0.5))
    h, _ = contact_travel(shape, pin_grid(cfg), cfg["closing"]["open_gap_mm"])
    ref = simulate_grasp(cfg, h, np.where(np.isfinite(h), 0.5, np.nan))
    assert set(ref) <= set(res)
    assert res["n_warnings"] == 0
    assert res["force_clean"].shape[1] == 50
    assert res["d_both"] == pytest.approx(ref["d_both"], abs=0.5)
    end = res["force_clean"][res["hold_start_idx"]]
    assert end[:25].sum() > 0.3 and end[25:].sum() > 0.3             # both fingers press
    assert end.sum() == pytest.approx(ref["force_clean"][ref["hold_start_idx"]].sum(), rel=0.6)

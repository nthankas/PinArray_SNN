"""MuJoCo simulator: model, contact calibration, pins and brake, grasp output, dataset format, deformable fruit mesh."""
import copy

import mujoco
import numpy as np
import pytest

from baselines.physics import travel_cut_indices
from mujoco_sim import flex_fruit as ff
from mujoco_sim.config import load_config
from mujoco_sim.contact_fruit import ContactFruit
from mujoco_sim.dataset import generate_dataset
from mujoco_sim.grasp import build_model, run_grasp
from mujoco_sim.gripper import MM
from sim.contact import closing_profile, contact_travel, series_stiffness
from sim.dataset import generate_dataset as generate_analytic
from sim.dataset import simulate_grasp
from sim.geometry import Fruit, pin_grid

CENTRE = 12                     # left-finger pin on the gripper axis
FRUIT = Fruit(width=32.0, length=37.0, taper=0.0)


@pytest.fixture()
def cfg():
    c = copy.deepcopy(load_config())
    c["mujoco"]["gripper"]["visual"] = "none"            # the tests do not depend on the CAD meshes
    c["fruit"]["viscoelastic"]["enabled"] = False
    return c


def squeezed(cfg: dict, squeeze: float, slip_force=None, brake=43.0) -> dict:
    """Copy of cfg with `squeeze` mm of travel after both fingers touch; brake None = constant slip force."""
    c = copy.deepcopy(cfg)
    c["mujoco"]["gripper"].update(sense_range_mm=3.0, slip_force_N=slip_force, brake_pressure_kPa=brake)
    c["closing"]["extra_travel_mm"] = squeeze
    return c


def test_model(cfg):
    model, data, gripper = build_model(cfg, ContactFruit(cfg, FRUIT, 0.3))
    assert model.nq == 102 and model.nu == 2 and model.npair == 50          # 2 fingers, 50 carriers, 50 springs
    assert [model.geom(i).name for i in np.flatnonzero(gripper.pin_of_geom >= 0)] == gripper.tip_geoms
    np.testing.assert_allclose(model.jnt_stiffness[model.dof_jntid[gripper.pin_dof]], 500.0)
    np.testing.assert_allclose(model.jnt_range[model.dof_jntid[gripper.pin_dof], 1], 0.003)    # sensing range
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    tips = data.geom_xpos[[model.geom(n).id for n in gripper.tip_geoms]] / MM
    np.testing.assert_allclose(tips[:, 1:], np.tile(pin_grid(cfg), (2, 1)), atol=1e-9)
    reach = tips[:, 0] + np.repeat([1.0, -1.0], 25) * gripper.tip_radius       # tip faces start open_gap apart
    np.testing.assert_allclose(reach, np.repeat([-1.0, 1.0], 25) * cfg["closing"]["open_gap_mm"] / 2.0, atol=1e-9)
    mujoco.mj_step(model, data, 50)
    assert data.ncon == 0 and np.abs(data.qpos).max() < 1e-9               # at rest nothing touches or moves
    cfg["mujoco"]["gripper"]["visual"] = "mesh"                            # the CAD parts are drawn only
    model, _, gripper = build_model(cfg, ContactFruit(cfg, FRUIT, 0.3))
    assert model.nmesh == 11 and set(model.pair_geom1) == set(np.flatnonzero(gripper.pin_of_geom >= 0))


@pytest.mark.parametrize("k_f", [0.015, 0.3, 3.0])
def test_contact_stiffness_calibration(cfg, k_f):
    """Press one pin into the fruit: force against penetration is a line of slope k_f."""
    model, data, gripper = build_model(cfg, ContactFruit(cfg, FRUIT, k_f))
    start = cfg["closing"]["open_gap_mm"] / 2.0 - FRUIT.width / 2.0 - 0.1
    data.qpos[gripper.finger_qpos[0]] = start * MM                          # only the left finger moves
    tip, wrench, pen, force = model.geom(gripper.tip_geoms[CENTRE]).id, np.zeros(6), [], []
    for i in range(3000):
        data.ctrl[gripper.actuators[0]] = (start + 0.001 * i) * MM          # 1 mm/s
        mujoco.mj_step(model, data)
        for j in np.flatnonzero(data.contact.geom[:, 0] == tip):
            mujoco.mj_contactForce(model, data, j, wrench)
            pen.append(-data.contact.dist[j] / MM)
            force.append(wrench[0])
    pen, force = np.array(pen), np.array(force)
    sel = pen > 0.05
    slope, offset = np.polyfit(pen[sel], force[sel], 1)
    assert pen.max() > 0.4 and slope == pytest.approx(k_f, rel=1e-3)
    assert np.abs(force[sel] - (slope * pen[sel] + offset)).max() < 0.01 * force.max()


def test_grasp_output(cfg):
    """Touched pins as in the analytic model, nothing on missed pins, travel = the commanded closing profile."""
    cfg["mujoco"]["gripper"]["tip_diameter_mm"] = 0.2        # a near-point tip: like the ray from the pin centre
    shape = Fruit(width=30.0, length=30.0, taper=0.0, center=[0.0, 6.0, -5.0])
    res = run_grasp(cfg, ContactFruit(cfg, shape, 0.3))
    h, _ = contact_travel(shape, pin_grid(cfg), cfg["closing"]["open_gap_mm"])
    ref = simulate_grasp(cfg, h, np.where(np.isfinite(h), 0.3, np.nan))
    touched = res["contact_idx"] >= 0
    np.testing.assert_array_equal(touched, ref["contact_idx"] >= 0)
    assert np.abs(res["contact_idx"] - ref["contact_idx"]).max() <= 1 and res["n_warnings"] == 0
    # the commanded travel at first touch leads the measured one a little
    np.testing.assert_allclose(res["h_measured"][touched], h[touched], atol=0.03)
    assert (res["h"][touched] >= res["h_measured"][touched]).all() and np.isnan(res["h"][~touched]).all()
    assert np.abs(res["force_clean"][:, ~touched]).max() < 1e-4 and (res["f_fruit"][:, ~touched] == 0.0).all()
    hold = res["hold_start_idx"]
    assert all(np.abs(res["force_clean"][:first - 1, p]).max() < 1e-4 and (np.diff(res["force_clean"][first:hold, p]) > -1e-4).all()
               for p, first in zip(np.flatnonzero(touched), res["contact_idx"][touched]))     # nothing before contact, then rising
    np.testing.assert_allclose(res["f_fruit"][-1], res["force_clean"][-1], atol=2e-3)   # no pin at the end of its range
    assert res["fruit_force"].max() == pytest.approx(res["peak_fruit_force"], rel=0.02)
    assert res["finger_contact_idx"].max() == res["both_contact_idx"] < hold < len(res["t"])
    _, d, hold_ref = closing_profile(res["d_stop"], cfg)
    step = int(round(cfg["closing"]["sim_rate_hz"] / cfg["sensor"]["sample_rate_hz"]))
    i0 = int(np.argmin(np.abs(d[:hold_ref] - res["d"][0])))                 # tick at which the recording starts
    np.testing.assert_array_equal(res["d"], d[np.minimum(i0 + step * np.arange(len(res["d"])), len(d) - 1)])
    assert hold == -(-(hold_ref - i0) // step) and res["d"][hold] == res["d_stop"] == res["d"][-1]
    lag = res["d"] - res["d_measured"]                                       # the drive gives way a little under load
    assert (lag[res["both_contact_idx"]:hold] > 0).all() and lag.max() < 0.05


def test_firmer_fruit_gives_steeper_rise(cfg):
    """Pins held by the brake: the centre pin sees the series stiffness of the analytic model, within 1 %."""
    slopes = []
    for k in (0.075, 0.3, 1.5):
        res = run_grasp(cfg, ContactFruit(cfg, FRUIT, k))
        a, b = res["contact_idx"][CENTRE] + 2, res["hold_start_idx"]
        slopes.append(np.polyfit(res["d"][a:b], res["force_clean"][a:b, CENTRE], 1)[0])
        assert res["pin_slide"].max() < 0.01                                # the brake held every pin
    np.testing.assert_allclose(slopes, series_stiffness(cfg["gripper"]["k_s"], np.array([0.075, 0.3, 1.5])), rtol=0.01)


def test_brake_table_and_slip_force(cfg):
    def gripper(pressure, slip_force=None):
        c = squeezed(cfg, 2.0, slip_force, pressure)
        model, _, g = build_model(c, ContactFruit(c, FRUIT, 0.3))
        np.testing.assert_allclose(model.dof_frictionloss[g.carrier_dof], g.slip_force)
        return g

    table, g = cfg["mujoco"]["gripper"]["brake"]["table"], cfg["mujoco"]["gripper"]
    assert g["brake_pressure_kPa"] == 43.0 and gripper(43.0).slip_force == pytest.approx(g["sense_range_mm"] * 0.5, abs=0.02)
    assert gripper(None).brake is None and gripper(None).slip_force == pytest.approx(1.5)     # no brake: k_s * range
    expected = {24.0: 0.70, 27.5: 0.825, 0.0: g["brake"]["residual_friction_N"], 80.0: table["f_move_N"][-1]}
    assert all(gripper(kpa).slip_force == pytest.approx(f) for kpa, f in expected.items())    # table, between rows, ends
    assert gripper(24.0, slip_force=0.3).slip_force == pytest.approx(0.3)                    # explicit value wins
    schedule = gripper([[0.0, 31.0], [2.0, 0.0]]).brake
    assert schedule.pressure(1.9) == 31.0 and schedule.pressure(2.1) == 0.0 and schedule.forces(31.0) == pytest.approx((0.95, 0.54))


def test_pins_slide(cfg):
    """Long squeeze on a firm fruit: sensed force capped at k_s * range, pins pushed in and staying there."""
    res = run_grasp(c := squeezed(cfg, 6.0), ContactFruit(c, FRUIT, 3.0))
    hold, slid = res["hold_start_idx"], res["pin_slide"][-1] > 0.5
    assert res["n_warnings"] == 0 and res["force_clean"].max() <= 1.01 * 1.5 and res["f_fruit"].max() < 1.04 * 1.5
    assert slid[CENTRE] and (res["contact_idx"][slid] >= 0).all()
    assert res["force_clean"][-1, CENTRE] < res["force_clean"][hold, CENTRE] - 0.2     # the brake relaxes after stopping
    res = run_grasp(c := squeezed(cfg, 6.0, brake=None), ContactFruit(c, FRUIT, 3.0))      # constant slip force 1.5 N
    slid, hold = res["pin_slide"][-1] > 0.5, res["hold_start_idx"]
    assert slid.sum() >= 2 and res["force_clean"].max() == pytest.approx(1.5, abs=0.01)
    np.testing.assert_allclose(res["f_fruit"][:hold, CENTRE][res["pin_slide"][:hold, CENTRE] > 0.5], 1.5, rtol=0.01)
    assert np.abs(res["pin_slide"][-1] - res["pin_slide"][hold]).max() < 0.05
    # measured travel past contact = spring compression + pin slide + dent of the fruit
    past = res["d_measured"][-1] - res["h_measured"][CENTRE]
    assert res["pin_slide"][-1, CENTRE] == pytest.approx(past - 3.0 - 1.5 / 3.0, abs=0.05)


@pytest.mark.parametrize("relaxation", [True, False])
def test_brake_force_relaxes_after_the_fingers_stop(cfg, relaxation):
    c = squeezed(cfg, 4.0, brake=24.0)                                            # F_move 0.70, F_stop 0.40
    c["closing"]["hold_s"] = 3.0
    c["mujoco"]["gripper"]["brake"]["relaxation"] = relaxation
    res = run_grasp(c, ContactFruit(c, FRUIT, 3.0))
    hold = res["hold_start_idx"]
    assert res["pin_slide"][hold, CENTRE] > 1.0 and res["f_fruit"][hold, CENTRE] == pytest.approx(0.70, abs=0.02)
    assert res["f_fruit"][-1, CENTRE] == pytest.approx(0.40 if relaxation else 0.70, abs=0.02)
    assert res["force_clean"][-1, CENTRE] == pytest.approx(res["f_fruit"][-1, CENTRE], abs=0.01)


def test_dataset_has_the_analytic_format(cfg):
    cfg["fruit"]["viscoelastic"]["enabled"] = True
    data = generate_dataset(cfg, n_grasps=6, workers=1)
    ref = generate_analytic({k: v for k, v in cfg.items() if k != "mujoco"}, n_grasps=6)
    assert set(data) == set(ref) | {"d_measured", "h_measured", "grasp_index", "fruit_model"}
    for key in set(ref) - {"config_yaml"}:
        assert data[key].dtype == ref[key].dtype and (key in ("X", "t", "fruit_force") or data[key].shape == ref[key].shape)
    assert "mujoco:" in str(data["config_yaml"]) and str(data["fruit_model"]) == "rigid"
    for key in ("y", "split", "fruit_k_f_base", "fruit_width", "fruit_offset", "fruit_tilt", "fruit_n_patches"):
        np.testing.assert_array_equal(data[key], ref[key])                  # same seed: the same fruits
    both = np.isfinite(data["k_f_true"]) & np.isfinite(ref["k_f_true"])
    np.testing.assert_array_equal(data["k_f_true"][both], ref["k_f_true"][both])
    # the travel channel is commanded, the measured travel is stored beside it; the cuts agree with it
    valid = np.arange(data["X"].shape[1])[None, :] < data["lengths"][:, None]
    travel, rows, cut = data["X"][..., -1], np.arange(6), travel_cut_indices(data, 0.5)
    assert (data["d_measured"][~valid] == 0).all() and np.abs(travel - data["d_measured"])[valid].max() < 0.05
    half = 0.5 * (travel[rows, data["both_contact_idx"]] + travel[rows, data["hold_start_idx"]])
    assert (travel[rows, cut] >= half - 1e-5).all() and (travel[rows, cut - 1] < half).all()
    # one split on its own: the same grasps, bit for bit
    test = generate_dataset(cfg, n_grasps=6, workers=1, split="test")
    i, n = int(data["test_idx"][0]), int(test["lengths"][0])
    assert test["grasp_index"].tolist() == [i] and test["test_idx"].tolist() == [0] and n == data["lengths"][i]
    np.testing.assert_array_equal(test["X"][0, :n], data["X"][i, :n])


def test_flex_mesh():
    shape = Fruit(width=30.0, length=40.0, taper=0.3, center=[0.5, -1.0, 2.0], tilt=np.deg2rad([5.0, -3.0]))
    coarse = dict(h_fine=3.0, h_coarse=6.0, reach=5.0)
    mesh = ff.make_mesh(shape, **coarse)
    # surface vertices lie on the implicit surface (in mm^2, hence the scaling), the others inside
    assert np.abs(shape.implicit(mesh.points[:mesh.n_surface])).max() / shape.width < 1e-4
    assert (shape.implicit(mesh.points[mesh.n_surface:]) < 0).all() and len(np.unique(mesh.tets)) == len(mesh.points)
    assert mesh.quality().min() > 0.02 and 4 <= len(mesh.pinned) < len(mesh.points) // 4
    p = mesh.points[mesh.tets]
    volume = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])).sum() / 6
    u = np.linspace(-1, 1, 20001)
    assert volume == pytest.approx(np.pi * np.sum(shape.radius(u) ** 2) * (shape.length / 2) * (u[1] - u[0]), rel=0.04)
    graded = ff.make_mesh(FRUIT, **coarse)
    x = np.abs(graded.points[:graded.n_surface, 0])                          # the fine region faces the fingers
    assert (x > FRUIT.width / 2 - 3.0).sum() > 2 * (x < 3.0).sum()

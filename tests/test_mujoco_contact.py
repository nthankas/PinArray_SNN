"""MuJoCo simulator with the rigid, soft-contact fruit: model, calibration, grasp output, dataset format."""
import copy

import mujoco
import numpy as np
import pytest

from mujoco_sim.config import load_config
from mujoco_sim.contact_fruit import ContactFruit
from mujoco_sim.dataset import generate_dataset
from mujoco_sim.grasp import build_model, run_grasp
from mujoco_sim.gripper import ASSETS, MM
from sim.contact import contact_travel, series_stiffness
from sim.dataset import generate_dataset as generate_analytic
from sim.dataset import simulate_grasp
from sim.geometry import Fruit, pin_grid

CENTRE = 12                     # left-finger pin on the gripper axis


@pytest.fixture()
def cfg():
    c = copy.deepcopy(load_config())
    c["mujoco"]["gripper"]["visual"] = "primitive"       # the tests do not depend on the CAD meshes
    c["fruit"]["viscoelastic"]["enabled"] = False
    return c


def ellipsoid(**kwargs) -> Fruit:
    return Fruit(width=32.0, length=37.0, taper=0.0, **kwargs)


def closing_slope(res: dict, pin: int) -> float:
    """Sensed force per mm of finger travel between a pin's contact and the end of closing."""
    a, b = res["contact_idx"][pin] + 2, res["hold_start_idx"]
    return float(np.polyfit(res["d"][a:b], res["force_clean"][a:b, pin], 1)[0])


def test_model_builds(cfg):
    model, data, gripper = build_model(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    assert model.nq == 52 and model.nu == 2 and model.npair == 50
    assert len(gripper.tip_geoms) == 50 and len(set(gripper.pin_qpos)) == 50
    np.testing.assert_allclose(model.jnt_stiffness[model.dof_jntid[gripper.pin_dof]], 500.0)
    np.testing.assert_allclose(model.jnt_range[model.dof_jntid[gripper.pin_dof], 1], 0.010)
    assert model.opt.timestep == pytest.approx(1.0 / cfg["closing"]["sim_rate_hz"])
    # at rest nothing touches and nothing moves
    mujoco.mj_step(model, data, 50)
    assert data.ncon == 0 and np.abs(data.qpos).max() < 1e-9


@pytest.mark.skipif(not (ASSETS / "pin.stl").exists(), reason="CAD meshes not generated")
def test_model_builds_with_cad_meshes(cfg):
    cfg["mujoco"]["gripper"]["visual"] = "mesh"
    model, _, gripper = build_model(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    assert model.nmesh == 11                              # 5 parts x 2 fingers + the fruit
    # the meshes are drawn only: the tips are still the only geoms in a contact pair
    assert set(model.pair_geom1) == set(np.flatnonzero(gripper.pin_of_geom >= 0))


def test_pin_indexing_matches_sim(cfg):
    model, data, gripper = build_model(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    pin_yz = pin_grid(cfg)
    tips = data.geom_xpos[[model.geom(n).id for n in gripper.tip_geoms]] / MM
    np.testing.assert_allclose(tips[:25, 1:], pin_yz, atol=1e-9)
    np.testing.assert_allclose(tips[25:, 1:], pin_yz, atol=1e-9)
    assert (tips[:25, 0] < 0).all() and (tips[25:, 0] > 0).all()
    # tip faces start open_gap apart
    reach = tips[:, 0] + np.repeat([1.0, -1.0], 25) * gripper.tip_radius
    np.testing.assert_allclose(reach, np.repeat([-1.0, 1.0], 25) * cfg["closing"]["open_gap_mm"] / 2.0, atol=1e-9)

    # A fruit pushed into one corner of the grid is touched by the same pins as in the analytic
    # model (a near-point tip is used so that both mean a ray from the pin centre).
    cfg["mujoco"]["gripper"]["tip_diameter_mm"] = 0.2
    shape = Fruit(width=30.0, length=30.0, taper=0.0, center=[0.0, 6.0, -5.0])
    res = run_grasp(cfg, ContactFruit(cfg, shape, 0.3))
    h, _ = contact_travel(shape, pin_yz, cfg["closing"]["open_gap_mm"])
    ref = simulate_grasp(cfg, h, np.where(np.isfinite(h), 0.3, np.nan))
    np.testing.assert_array_equal(res["contact_idx"] >= 0, ref["contact_idx"] >= 0)
    touched = res["contact_idx"] >= 0
    np.testing.assert_allclose(res["h"][touched], h[touched], atol=0.03)
    assert np.abs(res["contact_idx"] - ref["contact_idx"]).max() <= 1


def test_missed_pin_reads_zero_and_force_rises(cfg):
    res = run_grasp(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    assert res["n_warnings"] == 0
    touched = res["contact_idx"] >= 0
    assert touched[CENTRE] and not touched[0] and not touched[24]          # corner pins miss a 32 mm fruit
    assert np.abs(res["force_clean"][:, ~touched]).max() < 1e-4
    assert (res["f_fruit"][:, ~touched] == 0.0).all()
    assert np.isnan(res["h"][~touched]).all()

    hold = res["hold_start_idx"]
    for pin in np.flatnonzero(touched):
        f = res["force_clean"][:, pin]
        first = res["contact_idx"][pin]
        assert np.abs(f[:first - 1]).max() < 1e-4                           # nothing before contact
        assert (np.diff(f[first:hold]) > -1e-4).all() and f[hold] > f[first]
    # sensed force = force on the fruit while no pin has bottomed out
    np.testing.assert_allclose(res["f_fruit"][-1], res["force_clean"][-1], atol=2e-3)
    assert res["fruit_force"].max() == pytest.approx(res["peak_fruit_force"], rel=0.02)
    assert res["finger_contact_idx"].max() == res["both_contact_idx"] < res["hold_start_idx"] < len(res["t"])
    assert res["d"][res["hold_start_idx"]] == pytest.approx(res["d_stop"], abs=0.01)


def test_firmer_fruit_gives_steeper_rise(cfg):
    slopes = [closing_slope(run_grasp(cfg, ContactFruit(cfg, ellipsoid(), k)), CENTRE) for k in (0.075, 0.3, 1.5)]
    assert slopes[0] < slopes[1] < slopes[2]
    # the centre pin meets the fruit head-on, so it sees the series stiffness of the analytic model
    k_s = cfg["gripper"]["k_s"]
    np.testing.assert_allclose(slopes, series_stiffness(k_s, np.array([0.075, 0.3, 1.5])), rtol=0.01)


@pytest.mark.parametrize("k_f, pin_model", [(0.015, "spring"), (0.3, "spring"), (3.0, "spring"), (0.3, "two_stage")])
def test_contact_stiffness_calibration(cfg, k_f, pin_model):
    """Press one pin into the fruit: force against penetration is a line of slope k_f."""
    cfg["mujoco"]["gripper"]["pin_model"] = pin_model
    shape = ellipsoid()
    model, data, gripper = build_model(cfg, ContactFruit(cfg, shape, k_f))
    start = cfg["closing"]["open_gap_mm"] / 2.0 - shape.width / 2.0 - 0.1
    data.qpos[gripper.finger_qpos[0]] = start * MM                          # only the left finger moves
    tip = model.geom(gripper.tip_geoms[CENTRE]).id
    wrench = np.zeros(6)
    pen, force = [], []
    for i in range(3000):
        data.ctrl[gripper.actuators[0]] = (start + 0.001 * i) * MM          # 1 mm/s
        mujoco.mj_step(model, data)
        for j in np.flatnonzero(data.contact.geom[:, 0] == tip):
            mujoco.mj_contactForce(model, data, j, wrench)
            pen.append(-data.contact.dist[j] / MM)
            force.append(wrench[0])
    pen, force = np.array(pen), np.array(force)
    assert pen.max() > 0.4                 # 2.9 mm of travel past contact; the firmest fruit dents least
    sel = pen > 0.05
    slope, offset = np.polyfit(pen[sel], force[sel], 1)
    assert slope == pytest.approx(k_f, rel=1e-3)
    assert np.abs(force[sel] - (slope * pen[sel] + offset)).max() < 0.01 * force.max()


def test_matches_analytic_model_with_point_tip(cfg):
    """With a near-point tip and stiffness along the pin axis the two simulators agree."""
    cfg["mujoco"]["gripper"]["tip_diameter_mm"] = 0.2
    cfg["mujoco"]["contact_fruit"]["stiffness_direction"] = "pin_axis"
    shape = Fruit(width=34.0, length=40.0, taper=0.3, center=[0.3, 1.5, -1.0], tilt=np.deg2rad([4.0, -3.0]))
    res = run_grasp(cfg, ContactFruit(cfg, shape, 0.4))
    h, _ = contact_travel(shape, pin_grid(cfg), cfg["closing"]["open_gap_mm"])
    ref = simulate_grasp(cfg, h, np.where(np.isfinite(h), 0.4, np.nan))
    assert len(res["t"]) == len(ref["t"])
    np.testing.assert_allclose(res["force_clean"], ref["force_clean"], atol=0.02)
    assert res["peak_fruit_force"] == pytest.approx(ref["peak_fruit_force"], rel=0.03)


def two_stage(cfg: dict, squeeze: float, slip_force: float | None = None) -> dict:
    c = copy.deepcopy(cfg)
    c["mujoco"]["gripper"].update(pin_model="two_stage", sense_range_mm=3.0, slip_force_N=slip_force)
    c["closing"]["extra_travel_mm"] = squeeze
    return c


def test_two_stage_pin_slides_at_the_full_spring_force(cfg):
    """Default slip force = k_s * sensing range: the spring fills up, then the pin is pushed in at that force."""
    c = two_stage(cfg, squeeze=6.0)
    model, _, gripper = build_model(c, ContactFruit(c, ellipsoid(), 3.0))
    assert model.nq == 102 and len(gripper.carrier_qpos) == 50 and gripper.slip_force == pytest.approx(1.5)
    assert [model.geom(i).name for i in np.flatnonzero(gripper.pin_of_geom >= 0)] == gripper.tip_geoms

    res = run_grasp(c, ContactFruit(c, ellipsoid(), 3.0))
    assert res["n_warnings"] == 0 and res["pin_slide"].shape == res["force_clean"].shape
    slid = res["pin_slide"][-1] > 0.5
    assert slid[CENTRE] and slid.sum() >= 2 and (res["contact_idx"][slid] >= 0).all()
    # the sensor only sees the spring: it saturates at k_s * sensing range
    assert res["force_clean"].max() == pytest.approx(1.5, abs=0.01)
    np.testing.assert_allclose(res["force_clean"][-1, slid], 1.5, atol=0.01)
    # the force on the fruit never jumps above it, and stays there while the pin slides
    assert res["f_fruit"].max() < 1.5 * 1.04
    sliding = res["pin_slide"][:res["hold_start_idx"], CENTRE] > 0.5
    np.testing.assert_allclose(res["f_fruit"][:res["hold_start_idx"], CENTRE][sliding], 1.5, rtol=0.01)
    # pushed-in pins stay where they are during the hold
    assert np.abs(res["pin_slide"][-1] - res["pin_slide"][res["hold_start_idx"]]).max() < 0.05
    # travel past contact = spring compression + pin slide + dent of the fruit
    past = res["d"][-1] - res["h"][CENTRE]
    assert res["pin_slide"][-1, CENTRE] == pytest.approx(past - 3.0 - 1.5 / 3.0, abs=0.05)


def test_two_stage_pin_with_low_slip_force(cfg):
    """A slip force below k_s * sensing range: the pin slides before the spring is fully compressed."""
    c = two_stage(cfg, squeeze=6.0, slip_force=0.3)
    res = run_grasp(c, ContactFruit(c, ellipsoid(), 3.0))
    slid = res["pin_slide"][-1] > 0.5
    assert slid.sum() >= 2
    assert res["force_clean"].max() == pytest.approx(0.3, abs=0.01)          # spring stops at 0.6 mm
    assert res["f_fruit"].max() < 0.3 * 1.05
    np.testing.assert_allclose(res["f_fruit"][res["hold_start_idx"], slid], 0.3, rtol=0.02)
    assert res["peak_fruit_force"] < 0.3 * (res["contact_idx"][:25] >= 0).sum() * 1.05


def test_brake_pressure_sets_the_slip_force(cfg):
    def slip(pressure, slip_force=None):
        c = two_stage(cfg, squeeze=2.0, slip_force=slip_force)
        c["mujoco"]["gripper"]["brake_pressure_kPa"] = pressure
        model, _, gripper = build_model(c, ContactFruit(c, ellipsoid(), 0.3))
        np.testing.assert_allclose(model.dof_frictionloss[gripper.carrier_dof], gripper.slip_force)
        return gripper

    table = cfg["mujoco"]["gripper"]["brake"]["table"]
    assert table["pressure_kPa"] == sorted(table["pressure_kPa"])
    assert slip(None).brake is None and slip(None).slip_force == pytest.approx(1.5)       # no brake: as before
    assert slip(24.0).slip_force == pytest.approx(0.70)
    assert slip(27.5).slip_force == pytest.approx(0.825)                                  # between two rows
    assert slip(0.0).slip_force == pytest.approx(cfg["mujoco"]["gripper"]["brake"]["residual_friction_N"])
    assert slip(80.0).slip_force == pytest.approx(table["f_move_N"][-1])
    assert slip(24.0, slip_force=0.3).slip_force == pytest.approx(0.3)                    # explicit value wins
    gripper = slip([[0.0, 31.0], [2.0, 0.0]])
    assert gripper.brake.pressure(1.9) == 31.0 and gripper.brake.pressure(2.1) == 0.0
    assert gripper.brake.forces(31.0) == pytest.approx((0.95, 0.54))


@pytest.mark.parametrize("relaxation", [True, False])
def test_brake_force_relaxes_after_the_fingers_stop(cfg, relaxation):
    c = two_stage(cfg, squeeze=4.0)
    c["closing"]["hold_s"] = 3.0
    c["mujoco"]["gripper"]["brake_pressure_kPa"] = 24.0                                   # F_move 0.70, F_stop 0.40
    c["mujoco"]["gripper"]["brake"]["relaxation"] = relaxation
    res = run_grasp(c, ContactFruit(c, ellipsoid(), 3.0))
    hold = res["hold_start_idx"]
    assert res["pin_slide"][hold, CENTRE] > 1.0
    assert res["f_fruit"][hold, CENTRE] == pytest.approx(0.70, abs=0.02)
    assert res["f_fruit"][-1, CENTRE] == pytest.approx(0.40 if relaxation else 0.70, abs=0.02)
    assert res["force_clean"][-1, CENTRE] == pytest.approx(res["f_fruit"][-1, CENTRE], abs=0.01)
    assert res["f_fruit"].max() < 0.70 * 1.05


def test_default_pins_are_single_spring_and_agree_with_two_stage_when_gentle(cfg):
    assert cfg["mujoco"]["gripper"]["pin_model"] == "spring"
    spring = run_grasp(cfg, ContactFruit(cfg, ellipsoid(), 0.5))
    assert not spring["pin_slide"].any()
    # with the default 2 mm squeeze no pin reaches the slip force, so the signals are the same
    c = two_stage(cfg, squeeze=cfg["closing"]["extra_travel_mm"])
    gentle = run_grasp(c, ContactFruit(c, ellipsoid(), 0.5))
    assert spring["force_clean"].max() < 1.5
    np.testing.assert_allclose(gentle["force_clean"], spring["force_clean"], atol=0.005)
    assert gentle["pin_slide"].max() < 0.01


def test_dataset_has_the_analytic_format(cfg):
    cfg["fruit"]["viscoelastic"]["enabled"] = True
    data = generate_dataset(cfg, n_grasps=6, workers=1)
    ref_cfg = {k: v for k, v in cfg.items() if k != "mujoco"}
    ref = generate_analytic(ref_cfg, n_grasps=6)
    assert set(data) == set(ref)
    for key in set(ref) - {"config_yaml"}:
        assert data[key].dtype == ref[key].dtype, key
        if key not in ("X", "t", "fruit_force"):
            assert data[key].shape == ref[key].shape, key
    assert "mujoco:" in str(data["config_yaml"])                        # the MuJoCo settings are stored too
    assert data["X"].shape[0] == 6 and data["X"].shape[2] == 51 and data["lengths"].max() == data["X"].shape[1]
    # same seed -> the same fruits, labels and split as the analytic dataset
    for key in ("y", "split", "fruit_k_f_base", "fruit_width", "fruit_offset", "fruit_tilt", "fruit_n_patches"):
        np.testing.assert_array_equal(data[key], ref[key])
    both = np.isfinite(data["k_f_true"]) & np.isfinite(ref["k_f_true"])
    np.testing.assert_array_equal(data["k_f_true"][both], ref["k_f_true"][both])
    assert (data["both_contact_idx"] < data["hold_start_idx"]).all()
    assert (data["hold_start_idx"] < data["lengths"]).all()
    assert (data["contact_idx"][data["soft_mask"] == 1] >= 0).all()
    assert (data["peak_fruit_force"] > 0).all()

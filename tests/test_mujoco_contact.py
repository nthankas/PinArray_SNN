"""MuJoCo simulator with the rigid, soft-contact fruit: model, calibration, pins and brake, grasp output, dataset format."""
import copy

import mujoco
import numpy as np
import pytest

from mujoco_sim.config import load_config
from mujoco_sim.contact_fruit import ContactFruit
from mujoco_sim.dataset import generate_dataset
from mujoco_sim.grasp import build_model, run_grasp
from mujoco_sim.gripper import ASSETS, MM
from sim.contact import closing_profile, contact_travel, series_stiffness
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
    """Sensed force per mm of commanded finger travel between a pin's contact and the end of closing."""
    a, b = res["contact_idx"][pin] + 2, res["hold_start_idx"]
    return float(np.polyfit(res["d"][a:b], res["force_clean"][a:b, pin], 1)[0])


def squeezed(cfg: dict, squeeze: float, slip_force: float | None = None, brake: float | None = 43.0) -> dict:
    """Copy of cfg with `squeeze` mm of travel after both fingers touch; brake None = constant slip force."""
    c = copy.deepcopy(cfg)
    c["mujoco"]["gripper"].update(sense_range_mm=3.0, slip_force_N=slip_force, brake_pressure_kPa=brake)
    c["closing"]["extra_travel_mm"] = squeeze
    return c


def test_model_builds(cfg):
    model, data, gripper = build_model(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    assert model.nq == 102 and model.nu == 2 and model.npair == 50          # 2 fingers, 50 carriers, 50 springs
    assert len(gripper.tip_geoms) == 50 and len(set(gripper.pin_qpos)) == 50 and len(set(gripper.carrier_qpos)) == 50
    assert [model.geom(i).name for i in np.flatnonzero(gripper.pin_of_geom >= 0)] == gripper.tip_geoms
    np.testing.assert_allclose(model.jnt_stiffness[model.dof_jntid[gripper.pin_dof]], 500.0)
    np.testing.assert_allclose(model.jnt_range[model.dof_jntid[gripper.pin_dof], 1], 0.003)    # sensing range
    np.testing.assert_allclose(model.dof_frictionloss[gripper.carrier_dof], gripper.slip_force)
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    assert model.opt.timestep == pytest.approx(1.0 / cfg["closing"]["sim_rate_hz"])
    # at rest nothing touches and nothing moves
    mujoco.mj_step(model, data, 50)
    assert data.ncon == 0 and np.abs(data.qpos).max() < 1e-9


def test_default_brake_holds_up_to_the_end_of_the_sensing_range(cfg):
    """43 kPa: F_move is about k_s * sensing range, so the pins slip about when the tip spring is full."""
    g = cfg["mujoco"]["gripper"]
    assert g["brake_pressure_kPa"] == 43.0 and g["slip_force_N"] is None
    _, _, gripper = build_model(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    assert gripper.brake is not None
    assert gripper.slip_force == pytest.approx(cfg["gripper"]["k_s"] * g["sense_range_mm"], abs=0.02)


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
    # the measured travel at first touch is the geometric one; the commanded travel leads it a little
    np.testing.assert_allclose(res["h_measured"][touched], h[touched], atol=0.03)
    np.testing.assert_allclose(res["h"][touched], h[touched], atol=0.03)
    assert (res["h"][touched] >= res["h_measured"][touched]).all()
    assert np.abs(res["contact_idx"] - ref["contact_idx"]).max() <= 1


def test_missed_pin_reads_zero_and_force_rises(cfg):
    res = run_grasp(cfg, ContactFruit(cfg, ellipsoid(), 0.3))
    assert res["n_warnings"] == 0
    touched = res["contact_idx"] >= 0
    assert touched[CENTRE] and not touched[0] and not touched[24]          # corner pins miss a 32 mm fruit
    assert np.abs(res["force_clean"][:, ~touched]).max() < 1e-4
    assert (res["f_fruit"][:, ~touched] == 0.0).all()
    assert np.isnan(res["h"][~touched]).all() and np.isnan(res["h_measured"][~touched]).all()

    hold = res["hold_start_idx"]
    for pin in np.flatnonzero(touched):
        f = res["force_clean"][:, pin]
        first = res["contact_idx"][pin]
        assert np.abs(f[:first - 1]).max() < 1e-4                           # nothing before contact
        assert (np.diff(f[first:hold]) > -1e-4).all() and f[hold] > f[first]
    # sensed force = force on the fruit while no pin is at the end of its sensing range
    np.testing.assert_allclose(res["f_fruit"][-1], res["force_clean"][-1], atol=2e-3)
    assert res["fruit_force"].max() == pytest.approx(res["peak_fruit_force"], rel=0.02)
    assert res["finger_contact_idx"].max() == res["both_contact_idx"] < res["hold_start_idx"] < len(res["t"])
    assert res["d"][res["hold_start_idx"]] == res["d_stop"] == res["d"][-1]


def test_travel_is_the_commanded_closing_profile(cfg):
    """d is closing_profile(d_stop) of the analytic simulator, sampled at the sensor rate; d_measured lags it."""
    res = run_grasp(cfg, ContactFruit(cfg, ellipsoid(), 1.5))
    _, d, hold = closing_profile(res["d_stop"], cfg)
    step = int(round(cfg["closing"]["sim_rate_hz"] / cfg["sensor"]["sample_rate_hz"]))
    i0 = int(np.argmin(np.abs(d[:hold] - res["d"][0])))                    # tick at which the recording starts
    ticks = np.minimum(i0 + step * np.arange(len(res["d"])), len(d) - 1)
    np.testing.assert_array_equal(res["d"], d[ticks])
    np.testing.assert_allclose(res["t"], step * np.arange(len(res["d"])) / cfg["closing"]["sim_rate_hz"], atol=1e-9)
    assert res["hold_start_idx"] == -(-(hold - i0) // step)
    # the fingers lag the command: the finger drive gives way a little under the grasp force
    lag = res["d"] - res["d_measured"]
    closing = slice(res["both_contact_idx"], res["hold_start_idx"])
    assert (lag[closing] > 0).all() and lag.max() < 0.05
    touched = res["contact_idx"] >= 0
    assert (res["h"][touched] >= res["h_measured"][touched]).all()
    assert res["d_both"] == pytest.approx(np.nanmax([np.nanmin(res["h"][:25]), np.nanmin(res["h"][25:])]))


def test_firmer_fruit_gives_steeper_rise(cfg):
    """Pins held by the brake in a gentle squeeze: each pin sees the series stiffness of the analytic model."""
    runs = [run_grasp(cfg, ContactFruit(cfg, ellipsoid(), k)) for k in (0.075, 0.3, 1.5)]
    slopes = [closing_slope(r, CENTRE) for r in runs]
    assert slopes[0] < slopes[1] < slopes[2]
    # the centre pin meets the fruit head-on: k_s k_f / (k_s + k_f) per mm of commanded travel, within 1 %
    k_s = cfg["gripper"]["k_s"]
    np.testing.assert_allclose(slopes, series_stiffness(k_s, np.array([0.075, 0.3, 1.5])), rtol=0.01)
    for r in runs:
        assert r["pin_slide"].max() < 0.01                                  # the brake held every pin


@pytest.mark.parametrize("k_f", [0.015, 0.3, 3.0])
def test_contact_stiffness_calibration(cfg, k_f):
    """Press one pin into the fruit: force against penetration is a line of slope k_f."""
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
    """With a near-point tip, stiffness along the pin axis and the pins held, the two simulators agree."""
    cfg["mujoco"]["gripper"]["tip_diameter_mm"] = 0.2
    cfg["mujoco"]["contact_fruit"]["stiffness_direction"] = "pin_axis"
    shape = Fruit(width=34.0, length=40.0, taper=0.3, center=[0.3, 1.5, -1.0], tilt=np.deg2rad([4.0, -3.0]))
    res = run_grasp(cfg, ContactFruit(cfg, shape, 0.4))
    h, _ = contact_travel(shape, pin_grid(cfg), cfg["closing"]["open_gap_mm"])
    ref = simulate_grasp(cfg, h, np.where(np.isfinite(h), 0.4, np.nan))
    assert res["pin_slide"].max() < 0.01
    assert len(res["t"]) == len(ref["t"])
    np.testing.assert_allclose(res["d"], ref["d"], atol=0.03)
    np.testing.assert_allclose(res["force_clean"], ref["force_clean"], atol=0.02)
    assert res["peak_fruit_force"] == pytest.approx(ref["peak_fruit_force"], rel=0.03)


def test_sensed_force_never_exceeds_the_sensing_range(cfg):
    """Default brake, firm fruit, long squeeze: pins slide, and no reading goes above k_s * sensing range."""
    c = squeezed(cfg, squeeze=6.0)
    res = run_grasp(c, ContactFruit(c, ellipsoid(), 3.0))
    assert res["n_warnings"] == 0
    full = cfg["gripper"]["k_s"] * c["mujoco"]["gripper"]["sense_range_mm"]
    assert res["force_clean"].max() <= 1.01 * full
    assert res["f_fruit"].max() < 1.04 * full
    slid = res["pin_slide"][-1] > 0.5
    assert slid[CENTRE] and (res["contact_idx"][slid] >= 0).all()
    # after the fingers stop the brake relaxes and the loaded pins give way to below F_move
    assert res["force_clean"][-1, CENTRE] < res["force_clean"][res["hold_start_idx"], CENTRE] - 0.2


def test_pin_slides_at_the_full_spring_force_without_brake(cfg):
    """No brake, default slip force = k_s * sensing range: the spring fills up, then the pin is pushed in at that force."""
    c = squeezed(cfg, squeeze=6.0, brake=None)
    model, _, gripper = build_model(c, ContactFruit(c, ellipsoid(), 3.0))
    assert gripper.brake is None and gripper.slip_force == pytest.approx(1.5)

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
    # measured travel past contact = spring compression + pin slide + dent of the fruit
    past = res["d_measured"][-1] - res["h_measured"][CENTRE]
    assert res["pin_slide"][-1, CENTRE] == pytest.approx(past - 3.0 - 1.5 / 3.0, abs=0.05)


def test_pin_with_low_slip_force(cfg):
    """A slip force below k_s * sensing range: the pin slides before the spring is fully compressed."""
    c = squeezed(cfg, squeeze=6.0, slip_force=0.3, brake=None)
    res = run_grasp(c, ContactFruit(c, ellipsoid(), 3.0))
    slid = res["pin_slide"][-1] > 0.5
    assert slid.sum() >= 2
    assert res["force_clean"].max() == pytest.approx(0.3, abs=0.01)          # spring stops at 0.6 mm
    assert res["f_fruit"].max() < 0.3 * 1.05
    np.testing.assert_allclose(res["f_fruit"][res["hold_start_idx"], slid], 0.3, rtol=0.02)
    assert res["peak_fruit_force"] < 0.3 * (res["contact_idx"][:25] >= 0).sum() * 1.05


def test_brake_pressure_sets_the_slip_force(cfg):
    def slip(pressure, slip_force=None):
        c = squeezed(cfg, squeeze=2.0, slip_force=slip_force, brake=pressure)
        model, _, gripper = build_model(c, ContactFruit(c, ellipsoid(), 0.3))
        np.testing.assert_allclose(model.dof_frictionloss[gripper.carrier_dof], gripper.slip_force)
        return gripper

    table = cfg["mujoco"]["gripper"]["brake"]["table"]
    assert table["pressure_kPa"] == sorted(table["pressure_kPa"])
    assert slip(None).brake is None and slip(None).slip_force == pytest.approx(1.5)       # no brake model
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
    c = squeezed(cfg, squeeze=4.0, brake=24.0)                                            # F_move 0.70, F_stop 0.40
    c["closing"]["hold_s"] = 3.0
    c["mujoco"]["gripper"]["brake"]["relaxation"] = relaxation
    res = run_grasp(c, ContactFruit(c, ellipsoid(), 3.0))
    hold = res["hold_start_idx"]
    assert res["pin_slide"][hold, CENTRE] > 1.0
    assert res["f_fruit"][hold, CENTRE] == pytest.approx(0.70, abs=0.02)
    assert res["f_fruit"][-1, CENTRE] == pytest.approx(0.40 if relaxation else 0.70, abs=0.02)
    assert res["force_clean"][-1, CENTRE] == pytest.approx(res["f_fruit"][-1, CENTRE], abs=0.01)
    assert res["f_fruit"].max() < 0.70 * 1.05


def test_dataset_has_the_analytic_format(cfg):
    cfg["fruit"]["viscoelastic"]["enabled"] = True
    data = generate_dataset(cfg, n_grasps=6, workers=1)
    ref_cfg = {k: v for k, v in cfg.items() if k != "mujoco"}
    ref = generate_analytic(ref_cfg, n_grasps=6)
    assert set(data) == set(ref) | {"d_measured", "h_measured", "grasp_index", "fruit_model"}
    assert str(data["fruit_model"]) == "rigid"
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
    np.testing.assert_array_equal(data["grasp_index"], np.arange(6))

    # travel channel: commanded, as in the analytic dataset; the measured travel is stored beside it
    valid = np.arange(data["X"].shape[1])[None, :] < data["lengths"][:, None]
    travel = data["X"][..., -1]
    assert data["d_measured"].shape == travel.shape and (data["d_measured"][~valid] == 0).all()
    assert np.abs(travel - data["d_measured"])[valid].max() < 0.05
    assert (np.diff(travel, axis=1)[valid[:, 1:]] >= 0).all()
    for i in range(6):
        hold = data["hold_start_idx"][i]
        assert (travel[i, hold:data["lengths"][i]] == travel[i, hold]).all()        # flat during the hold
    # both-finger contact and the cut indices agree with the travel channel as in the analytic data
    from baselines.physics import travel_cut_indices
    cut = travel_cut_indices(data, 0.5)
    rows = np.arange(6)
    d_both, d_stop = travel[rows, data["both_contact_idx"]], travel[rows, data["hold_start_idx"]]
    assert (travel[rows, cut] >= d_both + 0.5 * (d_stop - d_both) - 1e-5).all()
    assert (travel[rows, cut - 1] < d_both + 0.5 * (d_stop - d_both)).all()

    # one split on its own: the same grasps, bit for bit
    test = generate_dataset(cfg, n_grasps=6, workers=1, split="test")
    i = int(data["test_idx"][0])
    assert len(test["y"]) == len(data["test_idx"]) == 1 and test["grasp_index"][0] == i
    assert (test["split"] == 2).all() and len(test["train_idx"]) == 0 and test["test_idx"].tolist() == [0]
    n = int(test["lengths"][0])
    assert n == data["lengths"][i]
    np.testing.assert_array_equal(test["X"][0, :n], data["X"][i, :n])
    np.testing.assert_array_equal(test["d_measured"][0, :n], data["d_measured"][i, :n])

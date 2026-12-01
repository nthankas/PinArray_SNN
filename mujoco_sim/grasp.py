"""Run one grasp in MuJoCo and return it in the format of sim.dataset.simulate_grasp.

The fruit is a plug-in with add_to_spec(spec, gripper), bind(model, data, gripper) and optionally
tip_collision = (contype, conaffinity). Contact is detected from the constraint force on each
pin's joint; the true force on the fruit comes from MuJoCo's contact list. The drives follow
sim.contact.closing_profile and stop extra_travel_mm after the later finger contact. d, h, d_both
and d_stop are commanded travels (the robot knows them exactly); the measured finger position,
which lags by up to a few hundredths of a mm under load, is d_measured (h_measured at first touch).
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim.contact import closing_profile
from sim.sensor import apply_sensor

from .gripper import MM, Gripper, add_gripper

_TOUCH_FORCE = 1e-7          # [N] constraint force on a pin joint above which the pin counts as touched


def build_model(cfg: dict, fruit) -> tuple[mujoco.MjModel, mujoco.MjData, Gripper]:
    """Compile the gripper plus the given fruit."""
    spec = mujoco.MjSpec()
    spec.modelname = "pin_array_grasp"
    spec.option.timestep = 1.0 / float(cfg["closing"]["sim_rate_hz"])
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    # for the viewer and offscreen frames only: frame size, light, near clipping (the scene is centimetres across)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    spec.visual.map.znear = 0.02
    contype, conaffinity = getattr(fruit, "tip_collision", (0, 0))
    gripper = add_gripper(spec, cfg, tip_contype=contype, tip_conaffinity=conaffinity)
    fruit.add_to_spec(spec, gripper)
    model = spec.compile()
    data = mujoco.MjData(model)
    gripper.bind(model)
    fruit.bind(model, data, gripper)
    mujoco.mj_forward(model, data)
    return model, data, gripper


def pin_contact_forces(model: mujoco.MjModel, data: mujoco.MjData, gripper: Gripper) -> np.ndarray:
    """Force each pin applies to the fruit along the closing axis [N]."""
    force = np.zeros(gripper.n_pins)
    wrench = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        pins = [p for p in (gripper.pin_of_geom[g] for g in con.geom if g >= 0) if p >= 0]
        if pins:
            mujoco.mj_contactForce(model, data, i, wrench)
            # con.frame holds the contact axes as rows; only the x component of the force is needed
            force[pins[0]] += abs(float(wrench[:3] @ con.frame[0::3]))
    return force


def run_grasp(cfg: dict, fruit, rng_noise: np.random.Generator | None = None, on_step=None) -> dict:
    """One closing and hold: the dict of simulate_grasp plus h, d_measured, h_measured, pin_slide [T, P]
    (mm each pin has been pushed into the finger), n_warnings, sim_steps. on_step(model, data) runs after every tick."""
    model, data, gripper = build_model(cfg, fruit)
    c = cfg["closing"]
    fs = float(c["sim_rate_hz"])
    step = max(int(round(fs / cfg["sensor"]["sample_rate_hz"])), 1)
    n_pins = gripper.n_pins
    p = n_pins // 2
    finger_of_pin = np.repeat([0, 1], p)
    d_limit = c["open_gap_mm"] / 2.0 - 1.0                  # same margin as sim.dataset.grasp_is_valid
    n_pre = int(round(c["pre_contact_s"] * fs))
    n_hold = int(np.ceil(c["hold_s"] * fs))
    # Commanded travel at every tick until the fingers would meet; cut at d_stop this equals
    # closing_profile(d_stop, cfg) sample for sample.
    _, profile, _ = closing_profile(c["open_gap_mm"] / 2.0, cfg)

    contact_step = np.full(n_pins, -1)
    h, h_measured = np.full(n_pins, np.nan), np.full(n_pins, np.nan)
    slides, carrier, commanded, travels, forces = [], [], [], [], {}
    i0 = d_both = d_stop = hold_start = None
    d_cmd, n = 0.0, 0                                       # d_cmd: drive set point reached at tick n
    while True:
        slides.append(data.qpos[gripper.pin_qpos] / MM)
        carrier.append(data.qpos[gripper.carrier_qpos] / MM)
        commanded.append(d_cmd)
        travels.append(data.qpos[gripper.finger_qpos] / MM)
        if i0 is not None and ((n - i0) % step == 0 or n == hold_start):
            forces[n] = pin_contact_forces(model, data, gripper)
        if hold_start is not None and n >= hold_start + n_hold:
            break
        if hold_start is None:
            d_cmd = float(profile[min(n + 1, len(profile) - 1)])
            if d_stop is not None and d_cmd >= d_stop:
                d_cmd, hold_start = d_stop, n + 1
            elif d_stop is None and d_cmd > d_limit:
                raise RuntimeError("the fingers ran out of travel before both touched the fruit")
        data.ctrl[gripper.actuators] = d_cmd * MM
        gripper.step_brake(model, data, 1.0 / fs, squeeze=0.0 if d_both is None else d_cmd - d_both,
                           holding=hold_start is not None)
        mujoco.mj_step(model, data)
        n += 1

        new = (np.abs(data.qfrc_constraint[gripper.pin_dof]) > _TOUCH_FORCE) & (contact_step < 0)
        if new.any():
            contact_step[new] = n
            h[new] = d_cmd
            h_measured[new] = data.qpos[gripper.finger_qpos][finger_of_pin[new]] / MM
            if i0 is None:
                i0 = max(n - n_pre, 0)
            if d_stop is None and (contact_step[:p] >= 0).any() and (contact_step[p:] >= 0).any():
                d_both = d_cmd                              # caged: the pins that miss the fruit end cage_gap_mm apart
                d_stop = (c["open_gap_mm"] - c["cage_gap_mm"]) / 2.0 if c.get("cage_gap_mm") else d_cmd + c["extra_travel_mm"]
        if on_step is not None:
            on_step(model, data)

    keep = np.arange(i0, n + 1, step)

    def to_sensor(idx):
        return -(-(np.asarray(idx) - i0) // step)

    t = (keep - i0) / fs
    f_fruit = np.array([forces.get(int(k), np.zeros(n_pins)) for k in keep])
    at_stop = forces[hold_start]
    finger_step = np.array([contact_step[:p][contact_step[:p] >= 0].min(), contact_step[p:][contact_step[p:] >= 0].min()])
    sensed = gripper.k_s * np.array(slides)[keep]
    return {
        "t": t,
        "d": np.array(commanded)[keep],
        "force": apply_sensor(sensed, t, cfg, rng_noise) if rng_noise is not None else sensed,
        "force_clean": sensed,
        "f_fruit": f_fruit,
        "fruit_force": np.maximum(f_fruit[:, :p].sum(axis=1), f_fruit[:, p:].sum(axis=1)),
        "contact_idx": np.where(contact_step >= 0, to_sensor(contact_step), -1),
        "finger_contact_idx": to_sensor(finger_step),
        "both_contact_idx": int(to_sensor(finger_step.max())),
        "hold_start_idx": int(to_sensor(hold_start)),
        "peak_fruit_force": float(max(at_stop[:p].sum(), at_stop[p:].sum())),
        "d_both": float(d_both),
        "d_stop": float(d_stop),
        "h": h,
        "d_measured": np.array(travels)[keep].mean(axis=1),
        "h_measured": h_measured,
        "pin_slide": np.array(carrier)[keep],
        "n_warnings": int(sum(w.number for w in data.warning)),
        "sim_steps": n,
    }

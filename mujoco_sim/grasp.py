"""Run one grasp in MuJoCo and return it in the format of sim.dataset.simulate_grasp.

The runner owns the gripper (gripper.py), the closing profile, the recording
and the sensor model. The fruit is a plug-in: any object with

    add_to_spec(spec, gripper)     add the fruit's bodies, geoms and contacts to the MjSpec.
                                   `gripper.tip_geoms` are the 50 tip geom names in pin order.
    bind(model, data, gripper)     called once after compiling, e.g. to look up ids or to set
                                   parameters that depend on the compiled model.

and, optionally, the attributes

    tip_collision = (contype, conaffinity)   collision bits for the pin tips (default (0, 0):
                                             the tips only collide through explicit pairs)
    substeps = n                             MuJoCo steps per physics tick, overriding the config

Nothing else is needed: the runner reads the pin slides from the joints, detects
contact from the constraint force on each pin's joint, and takes the true force
on the fruit from MuJoCo's contact list (any contact that involves a tip geom,
rigid or flex).

Closing: the finger drives are commanded along sim.contact.closing_profile,
the profile of the analytic simulator (fast approach, slow zone). Closing stops
`extra_travel_mm` after the later of the two finger contacts, as detected in
the simulation, and is followed by the hold. As in the analytic simulator the
recording starts `pre_contact_s` before the first contact and is sampled at
the sensor rate.

Travel: `d` is the commanded finger travel, which the robot knows exactly, so
it is what the methods are given, as in the analytic dataset. `h` (the
commanded travel at each pin's first touch, NaN for pins that never touched),
`d_both` and `d_stop` are commanded travels too. The measured finger position
(mean of the two fingers) lags the command, by up to a few hundredths of a
millimetre under load; it is returned as `d_measured`, and the measured travel
at first touch as `h_measured`.
"""
from __future__ import annotations

from typing import Callable, Protocol

import mujoco
import numpy as np

from sim.contact import closing_profile
from sim.sensor import apply_sensor

from .gripper import MM, Gripper, add_gripper

_INTEGRATORS = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
                "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
                "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}
_TOUCH_FORCE = 1e-7          # [N] constraint force on a pin joint above which the pin counts as touched


class FruitModel(Protocol):
    def add_to_spec(self, spec: mujoco.MjSpec, gripper: Gripper) -> None: ...
    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, gripper: Gripper) -> None: ...


def build_model(cfg: dict, fruit: FruitModel) -> tuple[mujoco.MjModel, mujoco.MjData, Gripper]:
    """Compile the gripper plus the given fruit."""
    m = cfg["mujoco"]
    substeps = int(getattr(fruit, "substeps", m["substeps"]))
    spec = mujoco.MjSpec()
    spec.modelname = "pin_array_grasp"
    spec.option.timestep = 1.0 / (float(cfg["closing"]["sim_rate_hz"]) * substeps)
    spec.option.integrator = _INTEGRATORS[m["integrator"]]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    _add_scene(spec)
    contype, conaffinity = getattr(fruit, "tip_collision", (0, 0))
    gripper = add_gripper(spec, cfg, tip_contype=contype, tip_conaffinity=conaffinity)
    fruit.add_to_spec(spec, gripper)
    model = spec.compile()
    data = mujoco.MjData(model)
    gripper.bind(model)
    fruit.bind(model, data, gripper)
    mujoco.mj_forward(model, data)
    return model, data, gripper


def _add_scene(spec: mujoco.MjSpec) -> None:
    """Background and lights, for the viewer and offscreen frames only."""
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient = [0.30, 0.30, 0.30]
    spec.visual.headlight.diffuse = [0.40, 0.40, 0.40]
    spec.visual.map.znear = 0.02                 # the scene is a few centimetres across
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.94, 0.96], rgb2=[0.70, 0.74, 0.80], width=64, height=64 * 6)
    for pos in ([0.15, -0.25, 0.30], [-0.15, 0.25, 0.30]):
        spec.worldbody.add_light(pos=pos, dir=[-p for p in pos], diffuse=[0.3, 0.3, 0.3],
                                 specular=[0.1, 0.1, 0.1], castshadow=False)


def pin_contact_forces(model: mujoco.MjModel, data: mujoco.MjData, gripper: Gripper) -> np.ndarray:
    """Force each pin applies to the fruit along the closing axis [N], from MuJoCo's contacts."""
    force = np.zeros(gripper.n_pins)
    wrench = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        pins = [gripper.pin_of_geom[g] for g in con.geom if g >= 0]
        pins = [p for p in pins if p >= 0]
        if not pins:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        # con.frame holds the contact axes as rows; the x component of the force is all that is needed
        force[pins[0]] += abs(float(wrench[:3] @ con.frame[0::3]))
    return force


def run_grasp(cfg: dict, fruit: FruitModel, rng_noise: np.random.Generator | None = None,
              on_step: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None) -> dict:
    """Simulate one closing + hold on `fruit`.

    Returns the dict of sim.dataset.simulate_grasp (arrays at the sensor rate,
    indices relative to the start of the recording) plus `h`, `d_measured`,
    `h_measured` (see the module docstring), `pin_slide` ([T, P] mm: how far
    each pin has been pushed into the finger), `n_warnings` and `sim_steps`.
    The sensed force is k_s times the compression of the pin's tip spring.
    `on_step` is called after every physics tick (viewer, rendering).
    """
    model, data, gripper = build_model(cfg, fruit)
    c = cfg["closing"]
    fs = float(c["sim_rate_hz"])
    substeps = int(round(1.0 / (fs * model.opt.timestep)))
    step = max(int(round(fs / cfg["sensor"]["sample_rate_hz"])), 1)
    n_pins = gripper.n_pins
    p = n_pins // 2
    finger_of_pin = np.repeat([0, 1], p)
    d_limit = c["open_gap_mm"] / 2.0 - 1.0                  # same margin as sim.dataset.grasp_is_valid
    n_pre = int(round(c["pre_contact_s"] * fs))
    n_hold = int(np.ceil(c["hold_s"] * fs))
    # Commanded travel at every tick until the fingers would meet. Where closing stops is not known
    # in advance; cut at d_stop this equals closing_profile(d_stop, cfg) sample for sample.
    _, profile, _ = closing_profile(c["open_gap_mm"] / 2.0, cfg)

    contact_step = np.full(n_pins, -1)
    h, h_measured = np.full(n_pins, np.nan), np.full(n_pins, np.nan)
    slides, carrier, commanded, travels, forces = [], [], [], [], {}
    i0 = d_both = d_stop = hold_start = None
    d_cmd, n = 0.0, 0                                       # d_cmd: drive set point reached at tick n
    while True:
        # record the state at tick n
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
        mujoco.mj_step(model, data, substeps)
        n += 1

        new = (np.abs(data.qfrc_constraint[gripper.pin_dof]) > _TOUCH_FORCE) & (contact_step < 0)
        if new.any():
            contact_step[new] = n
            h[new] = d_cmd
            h_measured[new] = data.qpos[gripper.finger_qpos][finger_of_pin[new]] / MM
            if i0 is None:
                i0 = max(n - n_pre, 0)
            if d_stop is None and (contact_step[:p] >= 0).any() and (contact_step[p:] >= 0).any():
                d_both, d_stop = d_cmd, d_cmd + c["extra_travel_mm"]
        if on_step is not None:
            on_step(model, data)

    keep = np.arange(i0, n + 1, step)

    def to_sensor(idx):
        return -(-(np.asarray(idx) - i0) // step)          # ceil: first sensor sample at/after the event

    x_pin = np.array(slides)[keep]
    pin_slide = np.array(carrier)[keep]
    t = (keep - i0) / fs
    f_fruit = np.array([forces.get(int(k), np.zeros(n_pins)) for k in keep])
    at_stop = forces[hold_start]
    finger_step = np.array([contact_step[:p][contact_step[:p] >= 0].min(),
                            contact_step[p:][contact_step[p:] >= 0].min()])
    sensed = gripper.k_s * x_pin
    force = apply_sensor(sensed, t, cfg, rng_noise) if rng_noise is not None else sensed
    return {
        "t": t,
        "d": np.array(commanded)[keep],
        "force": force,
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
        "pin_slide": pin_slide,
        "n_warnings": int(sum(w.number for w in data.warning)),
        "sim_steps": n * substeps,
    }

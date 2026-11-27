"""The two-finger pin-array gripper as a MuJoCo model.

Frame and pin order are those of sim/geometry.py: the fingers close along x
(left finger at -x moving +x, right finger at +x moving -x), the pin grid lies
in the (y, z) plane, pin index = finger * 25 + iz * 5 + iy.

MuJoCo runs in SI units (m, kg, N). The rest of the project uses mm and N/mm;
the conversion happens here and in the fruit modules through the constants MM
and N_PER_MM, and the runner (grasp.py) converts back.

Model, per finger:
  * a finger body on a slide joint along x whose coordinate is the finger
    travel d (0 = open, positive = closing), driven by a position actuator;
  * 25 pin bodies, each on a slide joint whose coordinate is how far the pin
    has slid back into the finger (0 = fully out). The joint carries the pin
    spring k_s and is limited to the stroke. The sensed force is k_s times
    this coordinate.
  * each pin ends in a tip geom: a 2 mm radius sphere, which is the domed end
    of the 4 mm cap in the CAD. Tips start at x = -/+ open_gap / 2.

Two-stage pins (`mujoco.gripper.pin_model: two_stage`): each pin is two bodies
in series. A carrier slides in the finger against dry friction (MuJoCo
`frictionloss` = the slip force), with no spring, over the pin travel. The pin
body, with the tip and the drawn pin, sits on the carrier on the spring joint,
which is limited to the sensing range. The spring compresses first; once the
force reaches the slip force the whole pin is pushed into the finger at that
force and stays where it was pushed. The sensed force is still k_s times the
spring joint's coordinate, so it saturates at min(slip force, k_s * sensing
range). Names and addresses of the spring stage are the same as for
single-spring pins (pin_joints, pin_qpos, pin_dof, pin_bodies, tip_geoms); the
carriers are in carrier_joints / carrier_qpos.

MuJoCo's dry friction is a soft constraint: below the slip force the carrier
creeps instead of standing still. Its default settings let it creep by
millimetres, so the friction constraint is given the stiffest settings the
1 ms step allows (_FRICTION_SOLREF, _FRICTION_SOLIMP) and the carrier joint an
armature of 50 g, which the creep speed is inversely proportional to. With
these the carrier has moved about 4 micrometres by the time the force reaches
90 % of a 1.5 N slip force at 1 mm/s; the sliding force equals the setting to
0.1 %, with an overshoot of up to 3 % for a few milliseconds when sliding
starts on a firm fruit. Held at exactly the slip force after sliding, the
carrier creeps on by about 15 micrometres in the first second.

A friction constraint this stiff needs MuJoCo's Newton solver. The CG solver
(which the deformable fruit asks for) runs into its iteration limit on it and
returns a wrong friction force for single steps: the carrier jumps, the tip
loses contact, and every sliding pin's force chatters between zero and the slip
force. Gripper.bind therefore switches a model with two-stage pins to Newton,
whatever the fruit chose (about twice the run time on the deformable fruit).

Pneumatic brake (`brake_pressure_kPa`, two-stage pins only): the real gripper
clamps the pins with a pressurised silicone block. Huh et al. (IEEE RA-L 2026,
Fig. 6b) measured, for one pin, the force while the pin is pushed through the
brake, F_move(P), and the lower force left after the gripper stops, F_stop(P).
With a brake pressure set, the carrier's friction limit is F_move from that
table (config, `brake.table`) while the fingers close, and from the moment
they stop it decays to F_stop with a time constant (`relax_tau_s`; the paper
gives no time scale). A pin loaded above the decaying limit slides in until
its tip spring has unloaded to it. The limit is written to
model.dof_frictionloss before every physics tick by Gripper.step_brake, which
the runner calls; a pressure schedule and a lock pressure change the set point
during the grasp, and the pressure follows it with a lag. Not modelled: the
1 to 2 mm of push over which the measured force builds up, and the larger
force at high closing speed (Fig. 6c, e).

Drawing: with `mujoco.gripper.visual: mesh` the finger body, guide plate,
silicone block, fasteners and pins are drawn from the CAD meshes in assets/
(see assets/convert_step.py); with `primitive` a box and cylinders are drawn.
The CAD has one finger; the other is its mirror image. In the CAD the finger
body extends beyond the guide plate on one side (where it is mounted); that
side is placed at -y here, which is a guess until the mount is known. The
meshes are never used for collisions, and the pin rest position is the one in
the CAD (0.5 mm short of the forward hard stop). The CAD hard stops allow
19.4 mm of pin travel; the simulated stroke is `gripper.stroke_mm`.

Collisions: every geom of the gripper has contype = conaffinity = 0, so
nothing collides unless a fruit asks for it. A fruit either adds explicit
<contact><pair> entries against the tip geoms (contact_fruit.py does this) or
calls add_gripper(..., tip_contype=..., tip_conaffinity=...) through its
`tip_collision` attribute to give the tips collision bits (needed for flex
bodies, which cannot be named in a pair).

Interface:
    gripper = add_gripper(spec, cfg)        # adds bodies, joints, actuators to an MjSpec
    gripper.tip_geoms                       # 50 geom names in pin order, for contact pairs
    gripper.bind(model)                     # after spec.compile(): look up the addresses below
    gripper.pin_qpos, gripper.pin_dof       # [50] addresses into qpos / qvel-sized arrays
    gripper.finger_qpos, gripper.actuators  # [2] addresses of the finger travel and its drive
    gripper.pin_of_geom                     # [ngeom] pin index of a tip geom, -1 for any other geom
    gripper.pin_bodies                      # [50] body ids
    gripper.carrier_qpos                    # [50] two-stage pins only (empty otherwise): carrier slides
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from sim.geometry import pin_grid

MM = 1e-3                # mm -> m
N_PER_MM = 1e3           # N/mm -> N/m
ASSETS = Path(__file__).resolve().parent / "assets"

FINGERS = ("left", "right")
_SIDE = {"left": -1.0, "right": 1.0}        # sign of the finger's x position

# Drawing-only dimensions, from the finger CAD [mm].
ROD_DIAMETER = 3.0
PIN_LENGTH = 50.0
PIN_PROTRUSION = 24.4                       # tip to the front of the guide plate
TIP_LENGTH = 2.0                            # length of the cap beyond the end of the rod
BODY_DEPTH = 24.1                           # body plus guide plate
BODY_HEIGHT = 76.0                          # long side of the guide plate (along z)
_STEEL = [0.72, 0.74, 0.78, 1.0]
_BODY = [0.25, 0.27, 0.30, 1.0]

# Two-stage pins: solver settings of the carrier's dry friction (see the module docstring).
_FRICTION_SOLREF = [0.002, 1.0]
_FRICTION_SOLIMP = [0.9999, 0.9999, 0.001, 0.5, 2.0]
_CARRIER_ARMATURE = 0.05                    # [kg]
# CAD meshes fixed to the finger (assets/finger_<part>.stl) and their colours
_FINGER_MESHES = {"body": _BODY, "plate": [0.42, 0.45, 0.50, 1.0],
                  "silicone": [0.85, 0.83, 0.75, 1.0], "hardware": [0.55, 0.56, 0.58, 1.0]}


@dataclass
class Brake:
    """Pneumatic brake of the two-stage pins: slip force from the air pressure (see the module docstring)."""
    table: dict                              # pressure_kPa, f_move_N, f_stop_N lists (config)
    schedule: list                           # [[squeeze_mm, kPa], ...], sorted; pressure while closing
    lock: float | None                       # pressure once closing has stopped (None = unchanged)
    slip_override: float | None              # explicit slip_force_N: replaces the table's F_move
    residual: float                          # friction of an unbraked pin [N]
    relaxation: bool
    tau: float                               # [s] decay of the holding force after stopping
    pressure_tau: float                      # [s] lag of the air pressure behind its set point

    def pressure(self, squeeze: float = 0.0, holding: bool = False) -> float:
        """Brake pressure [kPa] at `squeeze` mm of travel after both fingers touched."""
        if holding and self.lock is not None:
            return self.lock
        current = self.schedule[0][1]
        for start, kpa in self.schedule[1:]:
            if squeeze >= start:
                current = kpa
        return float(current)

    def forces(self, pressure: float) -> tuple[float, float]:
        """(F_move, F_stop) [N] of one pin at a brake pressure, interpolated in the table."""
        t = self.table
        f_move = max(float(np.interp(pressure, t["pressure_kPa"], t["f_move_N"])), self.residual)
        f_stop = max(float(np.interp(pressure, t["pressure_kPa"], t["f_stop_N"])), self.residual)
        if self.slip_override is not None:
            f_move = self.slip_override
        return f_move, min(f_stop, f_move)


@dataclass
class Gripper:
    """Names of the gripper's parts and, after bind(), their addresses in the compiled model."""
    k_s: float                               # pin spring [N/mm]
    stroke: float                            # pin stroke [mm]
    open_gap: float                          # tip-to-tip distance at zero travel [mm]
    pin_yz: np.ndarray                       # [P, 2] pin centres on a finger face [mm]
    tip_radius: float                        # [mm]
    pin_travel: float = 0.0                  # two-stage pins: carrier travel [mm]
    slip_force: float = 0.0                  # two-stage pins: force at which the carrier slides [N]
    brake: Brake | None = None               # set when the slip force comes from a brake pressure
    tip_geoms: list[str] = field(default_factory=list)
    pin_joints: list[str] = field(default_factory=list)
    carrier_joints: list[str] = field(default_factory=list)       # empty unless pin_model is two_stage
    finger_joints: list[str] = field(default_factory=list)
    actuator_names: list[str] = field(default_factory=list)

    @property
    def n_pins(self) -> int:
        return len(self.pin_joints)

    def bind(self, model: mujoco.MjModel) -> None:
        self.pin_qpos = np.array([model.joint(n).qposadr[0] for n in self.pin_joints])
        self.pin_dof = np.array([model.joint(n).dofadr[0] for n in self.pin_joints])
        self.pin_bodies = np.array([model.joint(n).bodyid[0] for n in self.pin_joints])
        self.carrier_qpos = np.array([model.joint(n).qposadr[0] for n in self.carrier_joints], dtype=int)
        self.carrier_dof = np.array([model.joint(n).dofadr[0] for n in self.carrier_joints], dtype=int)
        if len(self.carrier_dof) and model.opt.solver != mujoco.mjtSolver.mjSOL_NEWTON:
            # The carriers' nearly rigid friction needs the Newton solver (see the module docstring).
            model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        self.brake_force = np.full(len(self.carrier_joints), self.slip_force)    # current friction limit [N]
        self.hold_time = 0.0                                                     # since closing stopped [s]
        self.brake_pressure = self.brake.pressure() if self.brake else 0.0       # current air pressure [kPa]
        self.finger_qpos = np.array([model.joint(n).qposadr[0] for n in self.finger_joints])
        self.actuators = np.array([model.actuator(n).id for n in self.actuator_names])
        self.pin_of_geom = np.full(model.ngeom, -1)
        for i, name in enumerate(self.tip_geoms):
            self.pin_of_geom[model.geom(name).id] = i

    def step_brake(self, model: mujoco.MjModel, data: mujoco.MjData, dt: float,
                   squeeze: float = 0.0, holding: bool = False) -> None:
        """Set the carriers' friction limit for the next physics tick of length dt [s].

        Does nothing without a brake. `squeeze` is the finger travel since both fingers touched
        [mm] and `holding` says that the fingers have stopped closing: while they close the limit
        is F_move of the current pressure, and from the moment they stop it decays to F_stop.
        """
        if self.brake is None:
            return
        # the air pressure follows its set point with a lag, so a release does not let go at once
        target = self.brake.pressure(squeeze, holding)
        self.brake_pressure += (target - self.brake_pressure) * min(dt / self.brake.pressure_tau, 1.0)
        f_move, f_stop = self.brake.forces(self.brake_pressure)
        self.hold_time = self.hold_time + dt if holding else 0.0
        if holding and self.brake.relaxation:
            f_move = f_stop + (f_move - f_stop) * np.exp(-self.hold_time / self.brake.tau)
        self.brake_force[:] = f_move
        model.dof_frictionloss[self.carrier_dof] = f_move


def add_gripper(spec: mujoco.MjSpec, cfg: dict, tip_contype: int = 0, tip_conaffinity: int = 0) -> Gripper:
    """Add both fingers, their pins and the finger drives to `spec`."""
    g, m = cfg["gripper"], cfg["mujoco"]["gripper"]
    k_s, stroke = float(g["k_s"]), float(g["stroke_mm"])
    open_gap = float(cfg["closing"]["open_gap_mm"])
    pin_yz = pin_grid(cfg)
    tip_radius = 0.5 * float(m["tip_diameter_mm"] or g["pin_diameter_mm"])
    pin_mass = float(m["pin_mass_g"]) * 1e-3
    pin_damping = 2.0 * float(m["pin_damping_ratio"]) * np.sqrt(k_s * N_PER_MM * pin_mass)
    pin_inertia = [pin_mass * (ROD_DIAMETER * MM) ** 2 / 8.0] + [pin_mass * (PIN_LENGTH * MM) ** 2 / 12.0] * 2
    use_mesh = m["visual"] == "mesh"
    if m["visual"] not in ("mesh", "primitive"):
        raise ValueError(f"unknown mujoco.gripper.visual: {m['visual']}")
    if use_mesh:
        _add_mesh_assets(spec)

    pin_model = m.get("pin_model", "spring")
    if pin_model not in ("spring", "two_stage"):
        raise ValueError(f"unknown mujoco.gripper.pin_model: {pin_model}")
    two_stage = pin_model == "two_stage"
    pin_travel = slip_force = 0.0
    brake = None
    if two_stage:
        # the spring stage only works over the sensing range; the rest of the travel is the carrier's
        stroke, pin_travel = float(m["sense_range_mm"]), float(m["pin_travel_mm"])
        slip_force = k_s * stroke if m["slip_force_N"] is None else float(m["slip_force_N"])
        if m.get("brake_pressure_kPa") is not None:
            brake = _brake(m)
            slip_force = brake.forces(brake.pressure())[0]

    gripper = Gripper(k_s=k_s, stroke=stroke, open_gap=open_gap, pin_yz=pin_yz, tip_radius=tip_radius,
                      pin_travel=pin_travel, slip_force=slip_force, brake=brake)
    for name in FINGERS:
        side = _SIDE[name]
        finger = spec.worldbody.add_body(name=f"finger_{name}", pos=[side * open_gap / 2.0 * MM, 0.0, 0.0])
        finger.add_joint(name=f"travel_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-side, 0.0, 0.0],
                         armature=float(m["finger_armature_kg"]))
        # Masses are given per body, so the drawing geoms (primitive or CAD mesh) carry none.
        finger.mass, finger.inertia, finger.explicitinertial = 0.2, [1e-4, 1e-4, 1e-4], True
        if use_mesh:
            for part, rgba in _FINGER_MESHES.items():
                _add_visual(finger, f"{part}_{name}", f"finger_{part}_{name}", rgba)
        else:
            finger.add_geom(name=f"body_{name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[side * (PIN_PROTRUSION + BODY_DEPTH / 2.0) * MM, 0.0, 0.0],
                            size=[BODY_DEPTH / 2.0 * MM, 0.5 * float(g["face_mm"]) * MM, BODY_HEIGHT / 2.0 * MM],
                            rgba=_BODY, contype=0, conaffinity=0, mass=0.0)

        for i, (y, z) in enumerate(pin_yz):
            parent = finger
            if two_stage:
                parent = finger.add_body(name=f"carrier_{name}_{i}", pos=[0.0, y * MM, z * MM])
                parent.mass, parent.inertia, parent.explicitinertial = pin_mass, pin_inertia, True
                parent.add_joint(name=f"carrier_{name}_{i}", type=mujoco.mjtJoint.mjJNT_SLIDE,
                                 axis=[side, 0.0, 0.0], frictionloss=slip_force, armature=_CARRIER_ARMATURE,
                                 limited=True, range=[-1.0 * MM, pin_travel * MM],
                                 solref_limit=[0.002, 1.0], solimp_limit=[0.999, 0.999, 0.001, 0.5, 2.0],
                                 solref_friction=_FRICTION_SOLREF, solimp_friction=_FRICTION_SOLIMP)
                gripper.carrier_joints.append(f"carrier_{name}_{i}")
            pin = parent.add_body(name=f"pin_{name}_{i}", pos=[0.0, 0.0, 0.0] if two_stage else [0.0, y * MM, z * MM])
            pin.mass, pin.inertia, pin.explicitinertial = pin_mass, pin_inertia, True
            # The lower limit is below zero so that a resting pin (at 0) does not sit on its limit.
            # The limit is much stiffer than MuJoCo's default (which gives way by millimetres under a
            # few newtons), so that a bottomed-out pin acts as rigid.
            pin.add_joint(name=f"slide_{name}_{i}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[side, 0.0, 0.0],
                          stiffness=k_s * N_PER_MM, damping=pin_damping, limited=True,
                          range=[-1.0 * MM, stroke * MM], solref_limit=[0.002, 1.0],
                          solimp_limit=[0.999, 0.999, 0.001, 0.5, 2.0])
            tip = pin.add_geom(name=f"tip_{name}_{i}", rgba=_STEEL, mass=0.0, condim=1,
                               contype=tip_contype, conaffinity=tip_conaffinity)
            if m["tip_shape"] == "cylinder":
                tip.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                tip.fromto = [0.0, 0.0, 0.0, side * TIP_LENGTH * MM, 0.0, 0.0]
                tip.size = [tip_radius * MM, 0.0, 0.0]
            elif m["tip_shape"] == "sphere":
                tip.type = mujoco.mjtGeom.mjGEOM_SPHERE
                tip.pos = [side * tip_radius * MM, 0.0, 0.0]
                tip.size = [tip_radius * MM, 0.0, 0.0]
            else:
                raise ValueError(f"unknown mujoco.gripper.tip_shape: {m['tip_shape']}")
            if use_mesh:
                tip.group = 3                                   # collision shape: hidden by default
                _add_visual(pin, f"rod_{name}_{i}", f"pin_{name}", _STEEL)
            else:
                rod = pin.add_geom(name=f"rod_{name}_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                   size=[ROD_DIAMETER / 2.0 * MM, 0.0, 0.0], rgba=_STEEL,
                                   contype=0, conaffinity=0, mass=0.0)
                rod.fromto = [side * TIP_LENGTH * MM, 0.0, 0.0, side * PIN_LENGTH * MM, 0.0, 0.0]
            gripper.tip_geoms.append(tip.name)
            gripper.pin_joints.append(f"slide_{name}_{i}")

        act = spec.add_actuator(name=f"drive_{name}", target=f"travel_{name}",
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=float(m["finger_kp_N_per_mm"]) * N_PER_MM, dampratio=1.0)
        gripper.finger_joints.append(f"travel_{name}")
        gripper.actuator_names.append(act.name)
    return gripper


def _brake(m: dict) -> Brake:
    """Brake settings from the gripper section of the MuJoCo config."""
    b = m["brake"]
    pressure = m["brake_pressure_kPa"]
    schedule = sorted([float(s), float(p)] for s, p in pressure) if isinstance(pressure, list) \
        else [[0.0, float(pressure)]]
    lock = m.get("brake_lock_kPa")
    slip = m["slip_force_N"]
    return Brake(table=b["table"], schedule=schedule, lock=None if lock is None else float(lock),
                 slip_override=None if slip is None else float(slip),
                 residual=float(b["residual_friction_N"]), relaxation=bool(b["relaxation"]),
                 tau=float(b["relax_tau_s"]), pressure_tau=float(b["pressure_tau_s"]))


def _add_mesh_assets(spec: mujoco.MjSpec) -> None:
    """Register the CAD meshes (made by assets/convert_step.py, in mm, in the left finger's frame).

    The right finger is the mirror image: its copies are flipped in x with a negative scale.
    """
    for part in [f"finger_{p}" for p in _FINGER_MESHES] + ["pin"]:
        path = ASSETS / f"{part}.stl"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run mujoco_sim/assets/convert_step.py or set "
                                    "mujoco.gripper.visual to primitive")
        for name in FINGERS:
            mesh = spec.add_mesh(name=f"{part}_{name}", file=str(path))
            mesh.scale = [-_SIDE[name] * MM, MM, MM]


def _add_visual(body, name: str, mesh: str, rgba) -> None:
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=rgba,
                  contype=0, conaffinity=0, mass=0.0)

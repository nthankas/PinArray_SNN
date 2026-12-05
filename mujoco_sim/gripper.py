"""Two-finger pin-array gripper as a MuJoCo model (SI inside; MM and N_PER_MM convert).

Per finger: a body on a slide joint along x (coordinate = travel d) with a position actuator, and 25 two-stage
pins. A carrier slides in the finger against dry friction (frictionloss = slip force) and carries the pin on the
tip spring k_s, limited to the sensing range; the sensed force is k_s times the spring coordinate. The slip
force follows the pneumatic brake of Huh et al. (IEEE RA-L 2026, Fig. 6b): F_move(P) while the fingers close,
decaying to F_stop(P) once they stop. Tips are spheres with contype = conaffinity = 0, so a fruit adds contact
pairs or sets tip collision bits; the CAD meshes are drawn only.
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
ROD_DIAMETER, PIN_LENGTH = 3.0, 50.0        # from the CAD [mm]; inertia only
_STEEL = [0.72, 0.74, 0.78, 1.0]
_FINGER_MESHES = {"body": [0.25, 0.27, 0.30, 1.0], "plate": [0.42, 0.45, 0.50, 1.0],
                  "silicone": [0.85, 0.83, 0.75, 1.0], "hardware": [0.55, 0.56, 0.58, 1.0]}
_LIMIT = dict(solref_limit=[0.002, 1.0], solimp_limit=[0.999, 0.999, 0.001, 0.5, 2.0])


@dataclass
class Brake:
    table: dict                              # pressure_kPa, f_move_N, f_stop_N lists
    schedule: list                           # [[squeeze_mm, kPa], ...], sorted
    lock: float | None                       # pressure once closing has stopped
    slip_override: float | None              # replaces the table's F_move
    residual: float                          # friction of an unbraked pin [N]
    relaxation: bool
    tau: float                               # [s] decay of the holding force after stopping
    pressure_tau: float                      # [s] lag of the air pressure behind its set point

    @classmethod
    def from_config(cls, m: dict) -> Brake:
        b, pressure, lock, slip = m["brake"], m["brake_pressure_kPa"], m["brake_lock_kPa"], m["slip_force_N"]
        schedule = sorted([float(s), float(p)] for s, p in pressure) if isinstance(pressure, list) else [[0.0, float(pressure)]]
        return cls(b["table"], schedule, None if lock is None else float(lock), None if slip is None else float(slip),
                   float(b["residual_friction_N"]), bool(b["relaxation"]), float(b["relax_tau_s"]), float(b["pressure_tau_s"]))

    def pressure(self, squeeze: float = 0.0, holding: bool = False) -> float:
        """Set pressure [kPa] at `squeeze` mm of travel after both fingers touched."""
        if holding and self.lock is not None:
            return self.lock
        current = self.schedule[0][1]
        for start, kpa in self.schedule[1:]:
            if squeeze >= start:
                current = kpa
        return float(current)

    def forces(self, pressure: float) -> tuple[float, float]:
        """(F_move, F_stop) [N] of one pin, interpolated in the table."""
        t = self.table
        f_move = max(float(np.interp(pressure, t["pressure_kPa"], t["f_move_N"])), self.residual)
        f_stop = max(float(np.interp(pressure, t["pressure_kPa"], t["f_stop_N"])), self.residual)
        if self.slip_override is not None:
            f_move = self.slip_override
        return f_move, min(f_stop, f_move)


@dataclass
class Gripper:
    """Part names and, after bind(), their addresses in the compiled model."""
    k_s: float                               # tip spring [N/mm]
    open_gap: float                          # tip-to-tip distance at zero travel [mm]
    pin_yz: np.ndarray                       # [P, 2] pin centers on a finger face [mm]
    tip_radius: float                        # [mm]
    slip_force: float                        # carrier slip force at the start [N]
    brake: Brake | None = None
    tip_geoms: list[str] = field(default_factory=list)
    pin_joints: list[str] = field(default_factory=list)
    carrier_joints: list[str] = field(default_factory=list)
    finger_joints: list[str] = field(default_factory=list)
    actuator_names: list[str] = field(default_factory=list)

    @property
    def n_pins(self) -> int:
        return len(self.pin_joints)

    def bind(self, model: mujoco.MjModel) -> None:
        def adr(names, key):
            return np.array([getattr(model.joint(n), key)[0] for n in names])

        self.pin_qpos, self.pin_dof, self.pin_bodies = (adr(self.pin_joints, k) for k in ("qposadr", "dofadr", "bodyid"))
        self.carrier_qpos, self.carrier_dof = adr(self.carrier_joints, "qposadr"), adr(self.carrier_joints, "dofadr")
        self.finger_qpos = adr(self.finger_joints, "qposadr")
        self.actuators = np.array([model.actuator(n).id for n in self.actuator_names])
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON      # with CG (set by the flex fruit) sliding pins chatter
        self.hold_time = 0.0
        self.brake_pressure = self.brake.pressure() if self.brake else 0.0
        self.pin_of_geom = np.full(model.ngeom, -1)
        for i, name in enumerate(self.tip_geoms):
            self.pin_of_geom[model.geom(name).id] = i

    def step_brake(self, model: mujoco.MjModel, data: mujoco.MjData, dt: float,
                   squeeze: float = 0.0, holding: bool = False) -> None:
        """Set the carriers' friction limit for the next tick: F_move while closing, decaying after."""
        if self.brake is None:
            return
        target = self.brake.pressure(squeeze, holding)
        self.brake_pressure += (target - self.brake_pressure) * min(dt / self.brake.pressure_tau, 1.0)
        f_move, f_stop = self.brake.forces(self.brake_pressure)
        self.hold_time = self.hold_time + dt if holding else 0.0
        if holding and self.brake.relaxation:
            f_move = f_stop + (f_move - f_stop) * np.exp(-self.hold_time / self.brake.tau)
        model.dof_frictionloss[self.carrier_dof] = f_move


def add_gripper(spec: mujoco.MjSpec, cfg: dict, tip_contype: int = 0, tip_conaffinity: int = 0) -> Gripper:
    """Add both fingers, their pins and the finger drives to `spec`."""
    g, m = cfg["gripper"], cfg["mujoco"]["gripper"]
    k_s, sense_range = float(g["k_s"]), float(m["sense_range_mm"])
    open_gap = float(cfg["closing"]["open_gap_mm"])
    pin_yz = pin_grid(cfg)
    tip_radius = 0.5 * float(m["tip_diameter_mm"] or g["pin_diameter_mm"])
    pin_mass = float(m["pin_mass_g"]) * 1e-3
    pin_damping = 2.0 * float(m["pin_damping_ratio"]) * np.sqrt(k_s * N_PER_MM * pin_mass)
    pin_inertia = [pin_mass * (ROD_DIAMETER * MM) ** 2 / 8.0] + [pin_mass * (PIN_LENGTH * MM) ** 2 / 12.0] * 2
    use_mesh = m["visual"] == "mesh"
    if use_mesh:
        for part in [f"finger_{p}" for p in _FINGER_MESHES] + ["pin"]:
            for name in FINGERS:          # the right finger is the mirror image: flipped in x
                spec.add_mesh(name=f"{part}_{name}", file=str(ASSETS / f"{part}.stl")).scale = [-_SIDE[name] * MM, MM, MM]

    brake = Brake.from_config(m) if m["brake_pressure_kPa"] is not None else None
    if brake:
        slip_force = brake.forces(brake.pressure())[0]
    else:
        slip_force = k_s * sense_range if m["slip_force_N"] is None else float(m["slip_force_N"])
    gripper = Gripper(k_s=k_s, open_gap=open_gap, pin_yz=pin_yz, tip_radius=tip_radius, slip_force=slip_force,
                      brake=brake)
    for name in FINGERS:
        side = _SIDE[name]
        finger = spec.worldbody.add_body(name=f"finger_{name}", pos=[side * open_gap / 2.0 * MM, 0.0, 0.0])
        finger.add_joint(name=f"travel_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-side, 0.0, 0.0],
                         armature=float(m["finger_armature_kg"]))
        # masses are given per body, so the drawing geoms carry none
        finger.mass, finger.inertia, finger.explicitinertial = 0.2, [1e-4, 1e-4, 1e-4], True
        for part, rgba in _FINGER_MESHES.items() if use_mesh else ():
            _add_visual(finger, f"{part}_{name}", f"finger_{part}_{name}", rgba)

        for i, (y, z) in enumerate(pin_yz):
            carrier = finger.add_body(name=f"carrier_{name}_{i}", pos=[0.0, y * MM, z * MM])
            carrier.mass, carrier.inertia, carrier.explicitinertial = pin_mass, pin_inertia, True
            # MuJoCo's dry friction is a soft constraint: with the stiffest settings a 1 ms step allows, the
            # carrier creeps about 4 um by 90 % of a 1.5 N slip force at 1 mm/s.
            carrier.add_joint(name=f"carrier_{name}_{i}", type=mujoco.mjtJoint.mjJNT_SLIDE,
                              axis=[side, 0.0, 0.0], frictionloss=slip_force, armature=0.05,
                              limited=True, range=[-1.0 * MM, float(m["pin_travel_mm"]) * MM], **_LIMIT,
                              solref_friction=[0.002, 1.0], solimp_friction=[0.9999, 0.9999, 0.001, 0.5, 2.0])
            gripper.carrier_joints.append(f"carrier_{name}_{i}")
            pin = carrier.add_body(name=f"pin_{name}_{i}", pos=[0.0, 0.0, 0.0])
            pin.mass, pin.inertia, pin.explicitinertial = pin_mass, pin_inertia, True
            # Lower limit below zero so a resting pin does not sit on it. _LIMIT is far stiffer than MuJoCo's
            # default (which yields millimeters under a few newtons), so a spring at its end stop acts rigid.
            pin.add_joint(name=f"slide_{name}_{i}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[side, 0.0, 0.0],
                          stiffness=k_s * N_PER_MM, damping=pin_damping, limited=True,
                          range=[-1.0 * MM, sense_range * MM], **_LIMIT)
            tip = pin.add_geom(name=f"tip_{name}_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, rgba=_STEEL, mass=0.0,
                               condim=1, contype=tip_contype, conaffinity=tip_conaffinity,
                               pos=[side * tip_radius * MM, 0.0, 0.0], size=[tip_radius * MM, 0.0, 0.0])
            if use_mesh:
                tip.group = 3                                   # collision shape: hidden by default
                _add_visual(pin, f"rod_{name}_{i}", f"pin_{name}", _STEEL)
            gripper.tip_geoms.append(tip.name)
            gripper.pin_joints.append(f"slide_{name}_{i}")

        act = spec.add_actuator(name=f"drive_{name}", target=f"travel_{name}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=float(m["finger_kp_N_per_mm"]) * N_PER_MM, dampratio=1.0)
        gripper.finger_joints.append(f"travel_{name}")
        gripper.actuator_names.append(act.name)
    return gripper


def _add_visual(body, name: str, mesh: str, rgba) -> None:
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=rgba,
                  contype=0, conaffinity=0, mass=0.0)

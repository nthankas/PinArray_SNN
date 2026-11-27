"""Rigid fruit with soft contacts: the tapered ellipsoid of sim/geometry.py as a MuJoCo body.

Shape, size, taper, offset and tilt come from a sim.geometry.Fruit. The surface
is a convex triangle mesh of that shape (the profile is convex for taper < 0.7).
The fruit does not deform; its softness is the softness of the contact between
a pin tip and the mesh. Each pin gets its own <contact><pair>, so each pin can
have its own stiffness (point-to-point variation, soft patches).

Calibration: flesh stiffness k_f [N/mm] -> MuJoCo contact parameters
---------------------------------------------------------------------
MuJoCo's contact force is not a spring in newtons per metre; it is defined in
acceleration space. For one contact with penetration r, impedance d, constraint
regularisation R = (1 - d) / d * w and reference acceleration -b v - k r, the
static force is f = k r / R. Here w is MuJoCo's inverse-weight estimate of the
two bodies (model.body_invweight0[body, 0], equal to 1 / (3 * pin mass) for a
pin against a fixed fruit). With the "direct" form solref = (-stiffness, -damping)
and an impedance that does not vary with penetration (solimp = d, d, ...),
k = stiffness / d and b = damping / d, so

    contact stiffness K [N/m] = stiffness / ((1 - d) * w)
    stiffness = k_f * 1000 * (1 - d) * w            (contact_solref below)
    damping   = tau * stiffness                     (Kelvin-Voigt time constant tau = c / k_f)

This is exact in MuJoCo's equations, and the single-pin test in
tests/test_mujoco_contact.py measures it: pressing one pin in at 1 mm/s, force
against penetration is a straight line whose slope is within 0.1 % of k_f, for
k_f from 0.015 to 3 N/mm, impedance 0.9 to 0.99, pin mass 1 to 6 g and dents up
to 6 mm (local slope constant to 0.1 % from 0.02 mm on). Deviations from the
line stay below 0.5 % of the peak force at impedance 0.95 (transients at first
touch; 1 to 2 % at impedance 0.99). The mapping needs MuJoCo's default diagonal
approximation: with the mjENBL_DIAGEXACT flag the regularisation changes and
the stiffness comes out about three times too low, depending on the contact
direction. It also needs one contact point per pin (see add_to_spec).

The spring acts along the contact normal. A pin can only move along x, so a
frictionless pin that meets the surface at angle a to its normal sees
k_f * cos(a)^2 along its axis. `stiffness_direction: pin_axis` divides that
factor out using the normal at the pin's expected contact point.

Without viscoelasticity the contact still needs a little damping to stay
quiet; `_ELASTIC_TAU` is used, which is far below the sensor's sample period.

Friction: MuJoCo's friction is itself a soft constraint, and at the 1 mm/s
closing speed with contacts this soft the tip creeps along the surface at a
small fraction of the Coulomb force. A friction coefficient is accepted but
changes the pin forces by well under 1 %. MuJoCo's `impratio` option makes the
friction constraint harder (`friction_impratio`); with 0.4 and impratio 100 a
9 mm squeeze on a firm fruit gains 1 % (two-stage pins) to 4 % (single-spring
pins) in total force. The fruit is fixed and the pins only move along x, so
friction has little to act on.

Mount: by default the fruit is fixed in space, as in the analytic model. With
`mount: stem` it hangs from a ball joint at its calyx end and is pushed to the
middle by whichever finger touches first.

What a rigid fruit cannot show: the dent is not drawn (the tips sink into the
mesh), pins do not interact through the flesh, and the contact area does not
grow with the dent.
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim.contact import contact_travel
from sim.dataset import sample_stiffness
from sim.geometry import Fruit, ray_cast_x

from .gripper import MM, N_PER_MM, Gripper

_ELASTIC_TAU = 0.003         # [s] contact damping time constant when viscoelasticity is off
_MIN_COS = 0.3               # pin_axis mode: the correction is capped at 1 / _MIN_COS^2
_RGBA = [0.80, 0.16, 0.20, 1.0]


def contact_solref(k_f, tau: float, impedance: float, invweight) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo direct solref (stiffness, damping), both positive, for a contact of stiffness k_f [N/mm]."""
    stiffness = np.asarray(k_f, dtype=float) * N_PER_MM * (1.0 - impedance) * np.asarray(invweight)
    return stiffness, tau * stiffness


def tip_contact_points(shape: Fruit, pin_yz: np.ndarray, open_gap: float, tip_radius: float):
    """Where each pin is expected to touch the fruit: (h [2P], points [2P, 3]), NaN = cannot touch.

    A ray from the pin centre, as in the analytic model. A pin whose centre ray
    misses can still touch with the edge of its tip, so for those the ray is
    cast again from the point of the tip face nearest the fruit's axis.
    """
    h, pts = contact_travel(shape, pin_yz, open_gap)
    p = len(pin_yz)
    miss = np.flatnonzero(np.isnan(h))
    if len(miss) and tip_radius > 0:
        yz = pts[miss, 1:]
        to_axis = shape.center[1:] - yz
        dist = np.linalg.norm(to_axis, axis=1, keepdims=True)
        yz = yz + to_axis * np.minimum(tip_radius / np.maximum(dist, 1e-9), 1.0)
        x_lo, x_hi = ray_cast_x(shape, yz[:, 0], yz[:, 1])
        left = miss < p
        x = np.where(left, x_lo, x_hi)
        h[miss] = np.where(left, x + open_gap / 2.0, open_gap / 2.0 - x)
        pts[miss] = np.column_stack([x, yz])
        pts[miss[np.isnan(x)]] = np.nan
    return h, pts


def pin_stiffness(rng: np.random.Generator, cfg: dict, k_base: float, shape: Fruit, pin_yz: np.ndarray):
    """Per-pin flesh stiffness, drawn exactly as the analytic simulator draws it.

    Returns (k_f [2P] with NaN where the pin cannot touch, in_patch [2P] bool).
    """
    m = cfg["mujoco"]["gripper"]
    tip_radius = 0.5 * float(m["tip_diameter_mm"] or cfg["gripper"]["pin_diameter_mm"])
    _, pts = tip_contact_points(shape, pin_yz, cfg["closing"]["open_gap_mm"], tip_radius)
    return sample_stiffness(rng, cfg, k_base, shape, pts)


def surface_mesh(shape: Fruit, n_rings: int, n_segments: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices [V, 3] (body frame, mm) and triangles [F, 3] of the fruit surface."""
    u = -np.cos(np.pi * np.arange(1, n_rings) / n_rings)           # denser towards the two ends
    phi = 2.0 * np.pi * np.arange(n_segments) / n_segments
    r = shape.radius(u)[:, None]
    ring = np.stack([r * np.cos(phi), r * np.sin(phi),
                     np.broadcast_to(u[:, None] * shape.length / 2.0, (len(u), n_segments))], axis=2)
    verts = np.vstack([ring.reshape(-1, 3), [0.0, 0.0, -shape.length / 2.0], [0.0, 0.0, shape.length / 2.0]])
    bottom, top = len(verts) - 2, len(verts) - 1
    j = np.arange(n_segments)
    jn = (j + 1) % n_segments
    faces = [np.column_stack([np.full(n_segments, bottom), jn, j])]
    for i in range(len(u) - 1):
        a, b = i * n_segments, (i + 1) * n_segments
        faces += [np.column_stack([a + j, a + jn, b + jn]), np.column_stack([a + j, b + jn, b + j])]
    last = (len(u) - 1) * n_segments
    faces.append(np.column_stack([np.full(n_segments, top), last + j, last + jn]))
    return verts, np.vstack(faces)


class ContactFruit:
    """Fruit plug-in for mujoco_sim.grasp: rigid tapered ellipsoid, one soft contact pair per pin."""

    def __init__(self, cfg: dict, shape: Fruit, k_f):
        """k_f [50]: flesh stiffness per pin [N/mm], or one number. NaN = use the fruit's median."""
        if shape.taper >= 0.7:
            raise ValueError("the fruit profile is not convex for taper >= 0.7; the collision mesh would differ")
        self.cfg, self.shape = cfg, shape
        self.settings = cfg["mujoco"]["contact_fruit"]
        k_f = np.broadcast_to(np.asarray(k_f, dtype=float), (2 * int(cfg["gripper"]["pins_per_side"]) ** 2,)).copy()
        k_f[np.isnan(k_f)] = np.nanmedian(k_f)
        self.k_f = k_f
        visco = cfg["fruit"]["viscoelastic"]
        self.tau = float(visco["tau_s"]) if visco["enabled"] and visco["tau_s"] > 0 else _ELASTIC_TAU

    def normal_stiffness(self, gripper: Gripper) -> np.ndarray:
        """Stiffness along the contact normal per pin [N/mm]."""
        if self.settings["stiffness_direction"] == "normal":
            return self.k_f
        if self.settings["stiffness_direction"] != "pin_axis":
            raise ValueError(f"unknown stiffness_direction: {self.settings['stiffness_direction']}")
        _, pts = tip_contact_points(self.shape, gripper.pin_yz, gripper.open_gap, gripper.tip_radius)
        eps = 1e-4
        grad = np.stack([(self.shape.implicit(pts + eps * e) - self.shape.implicit(pts - eps * e)) / (2 * eps)
                         for e in np.eye(3)], axis=1)
        with np.errstate(invalid="ignore"):
            cos = np.abs(grad[:, 0]) / np.linalg.norm(grad, axis=1)
        return self.k_f / np.clip(np.nan_to_num(cos, nan=1.0), _MIN_COS, 1.0) ** 2

    def add_to_spec(self, spec: mujoco.MjSpec, gripper: Gripper) -> None:
        s, shape = self.settings, self.shape
        verts, faces = surface_mesh(shape, int(s["mesh_rings"]), int(s["mesh_segments"]))
        mesh = spec.add_mesh(name="fruit")
        mesh.uservert = (verts * MM).ravel()
        mesh.userface = faces.ravel()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, shape.rot.ravel())
        body = spec.worldbody.add_body(name="fruit", pos=shape.center * MM, quat=quat)
        geom = body.add_geom(name="fruit", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="fruit", rgba=_RGBA,
                             contype=0, conaffinity=0, density=float(s["density_g_cm3"]) * 1e3)
        if s["mount"] == "stem":
            # hangs from the calyx end (+z of the fruit); mass and inertia come from the mesh and density
            mass = geom.density * np.pi * np.trapezoid(shape.radius(np.linspace(-1, 1, 201)) ** 2,
                                                       dx=shape.length / 200) * MM ** 3
            stiffness = float(s["stem_stiffness_Nmm_rad"]) * MM
            inertia = mass * (0.75 * shape.length * MM) ** 2       # rough, only sets the damping
            body.add_joint(name="stem", type=mujoco.mjtJoint.mjJNT_BALL,
                           pos=[0.0, 0.0, shape.length / 2.0 * MM], stiffness=stiffness,
                           damping=2.0 * float(s["stem_damping_ratio"]) * np.sqrt(stiffness * inertia))
        elif s["mount"] != "fixed":
            raise ValueError(f"unknown mount: {s['mount']}")

        # One contact point per pin: with several (MuJoCo's default for a flat face on a mesh) each
        # point would carry its own spring and the pin would see a multiple of k_f.
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
        d, mu = float(s["impedance"]), float(s["friction"])
        for tip in gripper.tip_geoms:
            pair = spec.add_pair(name=f"fruit_{tip}", geomname1=tip, geomname2="fruit")
            pair.condim = 3 if mu > 0 else 1
            pair.friction = [mu, mu, 0.005, 0.0001, 0.0001]
            pair.solimp = [d, d, 0.001, 0.5, 2.0]

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, gripper: Gripper) -> None:
        """Set each pair's stiffness from the compiled model's inverse weights (see module docstring)."""
        invweight = model.body_invweight0[gripper.pin_bodies, 0] + model.body_invweight0[model.body("fruit").id, 0]
        stiffness, damping = contact_solref(self.normal_stiffness(gripper), self.tau,
                                            float(self.settings["impedance"]), invweight)
        for i, tip in enumerate(gripper.tip_geoms):
            model.pair_solref[model.pair(f"fruit_{tip}").id] = [-stiffness[i], -damping[i]]
        if float(self.settings["friction"]) > 0:
            model.opt.impratio = float(self.settings.get("friction_impratio", 1.0))

"""Rigid fruit with soft contacts: the tapered ellipsoid of sim/geometry.py as a fixed MuJoCo body.

The surface is a convex triangle mesh; the fruit's softness is that of the contact between a
pin tip and the mesh, one contact pair per pin. MuJoCo's contact force is defined in
acceleration space: with impedance d constant over penetration and w the inverse weight of the
two bodies, the direct solref stiffness = k_f * 1000 * (1 - d) * w gives a contact of k_f N/mm
along the normal (tests/test_mujoco.py measures it within 0.1 %), damping = tau * stiffness.
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim.contact import contact_travel
from sim.dataset import sample_stiffness
from sim.geometry import Fruit, ray_cast_x

from .gripper import MM, N_PER_MM, Gripper

_ELASTIC_TAU = 0.003         # [s] contact damping time constant when viscoelasticity is off


def contact_solref(k_f, tau: float, impedance: float, invweight) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo direct solref (stiffness, damping), both positive, for a contact of stiffness k_f [N/mm]."""
    stiffness = np.asarray(k_f, dtype=float) * N_PER_MM * (1.0 - impedance) * np.asarray(invweight)
    return stiffness, tau * stiffness


def pin_stiffness(rng: np.random.Generator, cfg: dict, k_base: float, shape: Fruit, pin_yz: np.ndarray):
    """Per-pin flesh stiffness drawn as the analytic simulator draws it: (k_f [2P], in_patch [2P]).

    The points are where each pin is expected to touch: the ray from the pin centre, or, for a
    pin whose centre ray misses, the ray from the point of its tip face nearest the fruit's axis.
    """
    tip_radius = 0.5 * float(cfg["mujoco"]["gripper"]["tip_diameter_mm"] or cfg["gripper"]["pin_diameter_mm"])
    open_gap = cfg["closing"]["open_gap_mm"]
    h, pts = contact_travel(shape, pin_yz, open_gap)
    p = len(pin_yz)
    miss = np.flatnonzero(np.isnan(h))
    if len(miss):
        yz = pts[miss, 1:]
        to_axis = shape.center[1:] - yz
        dist = np.linalg.norm(to_axis, axis=1, keepdims=True)
        yz = yz + to_axis * np.minimum(tip_radius / np.maximum(dist, 1e-9), 1.0)
        x_lo, x_hi = ray_cast_x(shape, yz[:, 0], yz[:, 1])
        x = np.where(miss < p, x_lo, x_hi)
        pts[miss] = np.column_stack([x, yz])
        pts[miss[np.isnan(x)]] = np.nan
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
        """k_f [50]: flesh stiffness per pin [N/mm], or one number. NaN = the fruit's median."""
        self.shape, self.settings = shape, cfg["mujoco"]["contact_fruit"]
        k_f = np.broadcast_to(np.asarray(k_f, dtype=float), (2 * int(cfg["gripper"]["pins_per_side"]) ** 2,)).copy()
        k_f[np.isnan(k_f)] = np.nanmedian(k_f)
        self.k_f = k_f
        visco = cfg["fruit"]["viscoelastic"]
        self.tau = float(visco["tau_s"]) if visco["enabled"] and visco["tau_s"] > 0 else _ELASTIC_TAU

    def add_to_spec(self, spec: mujoco.MjSpec, gripper: Gripper) -> None:
        s, shape = self.settings, self.shape
        verts, faces = surface_mesh(shape, int(s["mesh_rings"]), int(s["mesh_segments"]))
        mesh = spec.add_mesh(name="fruit")
        mesh.uservert = (verts * MM).ravel()
        mesh.userface = faces.ravel()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, shape.rot.ravel())
        body = spec.worldbody.add_body(name="fruit", pos=shape.center * MM, quat=quat)
        body.add_geom(name="fruit", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="fruit", rgba=[0.80, 0.16, 0.20, 1.0],
                      contype=0, conaffinity=0)
        # One contact point per pin: with several (MuJoCo's default for a flat face on a mesh) each
        # point would carry its own spring and the pin would see a multiple of k_f.
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
        d = float(s["impedance"])
        for tip in gripper.tip_geoms:
            pair = spec.add_pair(name=f"fruit_{tip}", geomname1=tip, geomname2="fruit")
            pair.condim = 1
            pair.solimp = [d, d, 0.001, 0.5, 2.0]

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, gripper: Gripper) -> None:
        """Set each pair's stiffness from the compiled model's inverse weights."""
        invweight = model.body_invweight0[gripper.pin_bodies, 0] + model.body_invweight0[model.body("fruit").id, 0]
        stiffness, damping = contact_solref(self.k_f, self.tau, float(self.settings["impedance"]), invweight)
        for i, tip in enumerate(gripper.tip_geoms):
            model.pair_solref[model.pair(f"fruit_{tip}").id] = [-stiffness[i], -damping[i]]

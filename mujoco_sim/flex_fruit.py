"""Deformable fruit for MuJoCo (test sets only): a tetrahedral flex with continuum elasticity.

The fruit has the shape of a sim.geometry.Fruit, meshed here (surface points plus a body-centred
cubic lattice inside, joined by a Delaunay triangulation) and handed to MuJoCo as a 3D flex. A
core around the fruit axis (a stone) is fixed. The material is Stable Neo-Hookean (elastic3d 1,
experimental in MuJoCo): the default, Saint Venant-Kirchhoff, buckles under a 4 mm tip from about
1 mm of dent. Units are mm, N, s and MPa; add_flex and regularise_mass convert to SI.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial import Delaunay, cKDTree

from sim.contact import contact_travel
from sim.geometry import Fruit, pin_grid

from .grasp import run_grasp

MM, MPA = 1e-3, 1e6


@dataclass
class TetMesh:
    points: np.ndarray        # [n, 3] world coordinates [mm]
    tets: np.ndarray          # [m, 4] vertex ids
    n_surface: int            # the first n_surface points lie on the fruit surface
    pinned: np.ndarray        # vertex ids fixed to the world
    body_points: np.ndarray   # [n, 3] the same points in the fruit's body frame [mm]

    def quality(self) -> np.ndarray:
        """Per-tet shape quality in (0, 1]: 1 for a regular tet, near 0 for a sliver."""
        p = self.points[self.tets]
        e = p[:, [1, 2, 3, 2, 3, 3]] - p[:, [0, 0, 0, 1, 1, 2]]
        vol = np.abs(np.einsum("ij,ij->i", np.cross(e[:, 0], e[:, 1]), e[:, 2])) / 6.0
        return 6.0 * np.sqrt(2.0) * vol / np.sqrt((e ** 2).sum(axis=(1, 2)) / 6.0) ** 3


def _surface_points(fruit: Fruit, h_of, h_min: float) -> np.ndarray:
    """Surface points (body frame) about h_of(point) apart: rings along the profile, each filled at
    the spacing asked for at its own points."""
    u = -np.cos(np.linspace(0.0, np.pi, 4001))
    r, z = fruit.radius(u), u * fruit.length / 2.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
    pts, s_now, k = [[0.0, 0.0, z[0]]], 0.0, 0
    phi = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    while True:
        r_now, z_now = np.interp(s_now, s, r), np.interp(s_now, s, z)
        ring = np.column_stack([r_now * np.cos(phi), r_now * np.sin(phi), np.full(72, z_now)])
        s_now += 0.866 * max(float(np.min(h_of(ring))), h_min)    # the finest size asked for on this ring
        if s_now > s[-1] - 0.5 * h_min:
            break
        k += 1
        r_k, z_k = np.interp(s_now, s, r), np.interp(s_now, s, z)
        angles, a = [], 0.7 * k
        end = a + 2.0 * np.pi
        while a < end:
            angles.append(a)
            a += max(float(h_of(np.array([[r_k * np.cos(a), r_k * np.sin(a), z_k]]))[0]), h_min) / max(r_k, 1e-9)
        angles = np.array(angles)
        if len(angles) > 3 and end - angles[-1] < 0.5 * (angles[-1] - angles[-2]):
            angles = angles[:-1]
        if len(angles) < 3:
            angles = a - 2.0 * np.pi + np.arange(3) * 2.0 * np.pi / 3.0
        pts.extend(np.column_stack([r_k * np.cos(angles), r_k * np.sin(angles), np.full(len(angles), z_k)]))
    return np.array(pts + [[0.0, 0.0, z[-1]]])


def _lattice_points(fruit: Fruit, h_of, h_min: float, levels: int) -> np.ndarray:
    """Interior points (body frame): nested body-centred cubic lattices of cell edge a 2^l. A level-(l+1)
    point is also a level-l point, so keeping points where the local size allows their level grades the set."""
    a = h_min * 2.0 / np.sqrt(3.0)             # cell edge whose nearest neighbours are h_min apart
    half = np.array([fruit.width / 2.0, fruit.width / 2.0, fruit.length / 2.0])
    keep = []
    for level in range(levels):
        cell = a * 2 ** level
        axes = [np.arange(-m, m + 1) * cell for m in np.ceil(half / cell).astype(int) + 1]
        corners = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        pts = np.concatenate([corners, corners + cell / 2.0])
        size = h_of(pts)
        ok = (size < h_min * 2 ** (level + 1)) if level < levels - 1 else np.ones(len(pts), dtype=bool)
        ok &= size >= h_min * 2 ** level if level > 0 else True
        keep.append(pts[ok])
    pts = np.unique(np.round(np.concatenate(keep), 6), axis=0)
    return pts[fruit.implicit(pts) < 0.0]


def make_mesh(fruit: Fruit, h_fine: float = 2.0, h_coarse: float | None = None, fine_depth: float = 5.0,
              reach: float | None = None, growth: float = 1.0, core_fraction: float = 0.35, seed: int = 0) -> TetMesh:
    """Tetrahedral mesh: spacing h_fine down to fine_depth below the surface and, with `reach`, only
    within that distance along x of the fruit's leftmost and rightmost points (where the pins press);
    elsewhere growing by `growth` per mm up to h_coarse. Points inside the shape scaled by core_fraction are fixed."""
    plain = Fruit(fruit.width, fruit.length, fruit.taper)
    h_coarse = h_fine if h_coarse is None else max(h_coarse, h_fine)
    levels = int(np.floor(np.log2(h_coarse / h_fine) + 1e-9)) + 1
    r_ref = min(fruit.width, fruit.length) / 2.0
    uu, pp = np.meshgrid(np.linspace(-1.0, 1.0, 181), np.linspace(0.0, 2.0 * np.pi, 180), indexing="ij")
    rr = plain.radius(uu)
    x_dense = np.stack([rr * np.cos(pp), rr * np.sin(pp), uu * fruit.length / 2.0], axis=-1).reshape(-1, 3) @ fruit.rot[0]
    x_lo, x_hi = x_dense.min(), x_dense.max()

    def depth(q):
        """Rough depth below the surface: 1 - the smallest scale at which q is still inside, times r_ref."""
        lo, hi = np.zeros(len(q)), np.ones(len(q))
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            inside = plain.implicit(q / np.maximum(mid, 1e-9)[:, None]) < 0.0
            hi, lo = np.where(inside, mid, hi), np.where(inside, lo, mid)
        return (1.0 - hi) * r_ref

    def h_of(q):
        excess = depth(q) - fine_depth
        if reach is not None:
            x = q @ fruit.rot[0]                # world x relative to the fruit centre
            excess = np.maximum(excess, np.minimum(x - x_lo, x_hi - x) - reach)
        return np.minimum(h_fine + growth * np.clip(excess, 0.0, None), h_coarse)

    surf = _surface_points(plain, h_of, h_fine)
    inner = _lattice_points(plain, h_of, h_fine, levels)
    dist, idx = cKDTree(surf).query(inner)
    inner = inner[dist > 0.6 * h_of(surf[idx])]                 # no flat tets under the skin
    inner = inner + np.random.default_rng(seed).uniform(-0.02, 0.02, size=inner.shape) * h_fine   # breaks lattice degeneracy
    body = np.concatenate([surf, inner])
    tets = Delaunay(body).simplices
    # drop tets outside the surface (where it is slightly concave) and flat hull tets
    tets = tets[(plain.implicit(body[tets].mean(axis=1)) < 0.0) & (TetMesh(body, tets, 0, None, body).quality() > 0.02)]
    pinned = np.flatnonzero(plain.implicit(body / core_fraction) < 0.0)
    if len(pinned) < 4:                         # coarse mesh: take the points nearest the centre
        pinned = np.argsort(np.linalg.norm(body, axis=1))[:4]
    return TetMesh(body @ fruit.rot.T + fruit.center, tets, len(surf), pinned, body)


def add_flex(spec, mesh: TetMesh, young_mpa: float, poisson: float, damping_s: float = 0.0,
             impedance: float = 0.99, solref_s: float = 0.002, contype: int = 1, conaffinity: int = 1) -> None:
    """Add the fruit to an MjSpec, with the solver settings a flex needs: one point-mass body per free
    vertex and the flex that joins them (what <flexcomp type="direct"> expands to, written out because
    the material switch only exists on the spec). damping_s is the Kelvin-Voigt tau. Gravity is off,
    because the vertex masses are numerical (regularise_mass)."""
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE     # the only one that integrates flex elasticity
    spec.option.solver, spec.option.tolerance, spec.option.iterations = mujoco.mjtSolver.mjSOL_CG, 1e-6, 100
    spec.option.gravity = [0.0, 0.0, 0.0]
    pinned = np.zeros(len(mesh.points), dtype=bool)
    pinned[mesh.pinned] = True
    pts = mesh.points * MM
    names, local = [], np.zeros_like(pts)
    for i, p in enumerate(pts):
        if pinned[i]:
            names.append("world")
            local[i] = p
            continue
        body = spec.worldbody.add_body(name=f"fruit_{i}", pos=p)
        body.mass, body.inertia, body.explicitinertial = 1e-3, [1e-9, 1e-9, 1e-9], True
        for axis in np.eye(3):
            body.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
        names.append(body.name)
    flex = spec.add_flex()
    # with a radius of exactly 0 MuJoCo draws the smooth skin black, so a hair's width is used
    flex.name, flex.dim, flex.radius, flex.rgba = "fruit", 3, 0.05 * MM, [0.80, 0.12, 0.15, 1.0]
    flex.vertbody, flex.vert, flex.elem = names, local.ravel(), mesh.tets.ravel()
    flex.young, flex.poisson, flex.damping, flex.elastic3d = young_mpa * MPA, poisson, damping_s, 1
    flex.selfcollide = mujoco.mjtFlexSelf.mjFLEXSELF_NONE
    flex.contype, flex.conaffinity, flex.priority, flex.condim = contype, conaffinity, 1, 1
    flex.solref, flex.solimp = [solref_s, 1.0], [impedance, impedance, 0.0001, 0.5, 2.0]


def regularise_mass(model, mesh: TetMesh, young_mpa: float, poisson: float, ratio: float, damping_s: float) -> None:
    """Give every free vertex the mass ratio * (h^2 + h * damping_s) * its elastic stiffness.

    The grasp is quasi-static, but the mass conditions MuJoCo's implicit step (M + (h^2 + h damping) K):
    with real masses (milligrams per vertex) the solve stops converging and the contacts, whose
    stiffness MuJoCo scales by the vertex mass, become far too soft.
    """
    p = mesh.points[mesh.tets] * MM
    stiff = np.zeros(len(mesh.points))
    vol = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])) / 6.0
    p_wave = young_mpa * MPA * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    for i in range(4):                          # stiffness of vertex i ~ modulus * volume / altitude^2
        a, b, c = (p[:, j] for j in range(4) if j != i)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        np.add.at(stiff, mesh.tets[:, i], p_wave * vol / (3.0 * vol / area) ** 2)
    adr = int(model.flex_vertadr[0])
    body = model.flex_vertbodyid[adr:adr + len(mesh.points)]
    free = np.ones(len(body), dtype=bool)
    free[mesh.pinned] = False
    h = model.opt.timestep
    model.body_mass[body[free]] = ratio * (h * h + h * damping_s) * stiff[free]
    mujoco.mj_setConst(model, mujoco.MjData(model))


def soften_patches(model, mesh: TetMesh, patches, young_mpa: float, poisson: float) -> None:
    """Modulus factor * young_mpa in the tets whose centroid lies in a patch (body-frame centre, radius,
    factor; the softest wins). MuJoCo has one modulus per flex but one row of material data per tet
    (flex_stiffness), so those rows are copied from a second compilation with the lower modulus."""
    n_elem, adr = int(model.flex_elemnum[0]), int(model.flex_elemadr[0])
    rows = model.flex_stiffness.reshape(int(model.nflexelem), -1)
    cen = mesh.body_points[mesh.tets].mean(axis=1)
    for center, radius, factor in sorted(patches, key=lambda p: -p[2]):
        sel = np.flatnonzero(np.linalg.norm(cen - np.asarray(center), axis=1) < radius)
        if len(sel):
            spec = mujoco.MjSpec()
            add_flex(spec, mesh, factor * young_mpa, poisson)
            with warnings.catch_warnings():     # MuJoCo's notice that the flex has no edge constraints
                warnings.filterwarnings("ignore", message="(?s).*no equality constraints or passive forces")
                rows[adr + sel] = spec.compile().flex_stiffness.reshape(n_elem, -1)[sel]     # same element order


class FlexFruit:
    """Deformable fruit plug-in for the grasp runner (give the runner flex_run_config(cfg)).

    The modulus makes a flat tip pressed squarely into the fruit see the stiffness of the firm pins,
    via the measured ratio to the half-space value 2 E a / (1 - nu^2). Per-pin variation is not
    reproduced; the soft patches of `shape` become regions of lower modulus.
    """
    tip_collision = (0, 1)       # tips are hit by the flex but not by each other

    def __init__(self, cfg: dict, shape: Fruit, k_f):
        s = self.settings = cfg["mujoco"]["flex"]
        self.shape, self.poisson = shape, float(s["poisson"])
        k = np.atleast_1d(np.asarray(k_f, dtype=float))
        k = k[np.isfinite(k)]
        k_base = float(np.median(k[k >= 0.7 * k.max()]))
        radius = 0.5 * cfg["gripper"]["pin_diameter_mm"]
        self.young_mpa = k_base * (1.0 - self.poisson ** 2) / (2.0 * radius) / float(s["stiffness_ratio"])
        visco = cfg["fruit"]["viscoelastic"]
        self.damping_s = float(visco["tau_s"]) if visco["enabled"] else 0.0
        self.mesh = make_mesh(shape, core_fraction=s["core_fraction"], **s["mesh"])

    def add_to_spec(self, spec, gripper) -> None:
        add_flex(spec, self.mesh, self.young_mpa, self.poisson, self.damping_s, float(self.settings["contact"]["impedance"]),
                 float(self.settings["contact"]["solref_s"]), contype=1, conaffinity=0)

    def bind(self, model, data, gripper) -> None:
        regularise_mass(model, self.mesh, self.young_mpa, self.poisson, float(self.settings["mass_ratio"]), self.damping_s)
        if len(self.shape.patch_radii):
            patches = zip(self.shape.patch_centers, self.shape.patch_radii, self.shape.patch_factors)
            soften_patches(model, self.mesh, list(patches), self.young_mpa, self.poisson)


def flex_run_config(cfg: dict) -> dict:
    """Copy of cfg at flex.sim_rate_hz: the flex is far more expensive per step and, integrated
    implicitly, does not need 1 kHz."""
    out = copy.deepcopy(cfg)
    out["closing"]["sim_rate_hz"] = float(cfg["mujoco"]["flex"]["sim_rate_hz"])
    return out


def run_flex_grasp(cfg: dict, shape: Fruit, k_f, rng_noise=None, on_step=None) -> dict:
    """One grasp on the flex fruit. The fingers start just far enough out for the untouched
    pre_contact_s of the recording, which saves about 40 % of the steps; the travels are shifted
    back, so the result reads as if they had started fully open."""
    run_cfg = flex_run_config(cfg)
    c = run_cfg["closing"]
    shift = 0.0
    h, _ = contact_travel(shape, pin_grid(cfg), c["open_gap_mm"])
    # a flat tip on a slanted surface touches up to about 1 mm before its centre ray does
    start = np.nanmin(h) - c["pre_contact_s"] * c["slow_speed_mm_s"] - 1.5
    if start > (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0:
        shift = float(start)
        c["open_gap_mm"] -= 2.0 * shift
        c["slow_zone_gap_mm"] = c["open_gap_mm"]
    res = run_grasp(run_cfg, FlexFruit(cfg, shape, k_f), rng_noise, on_step)
    for key in ("d", "h", "d_both", "d_stop", "d_measured", "h_measured"):
        res[key] = res[key] + shift
    return res

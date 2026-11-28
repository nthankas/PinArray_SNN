"""Deformable fruit for MuJoCo: a tetrahedral flex with continuum elasticity.

The fruit has the shape of sim.geometry.Fruit (tapered ellipsoid, same width,
length, taper, centre and tilt). It is meshed here (points on the surface plus
a body-centred cubic lattice inside, joined by a Delaunay triangulation) and
handed to MuJoCo as a 3D flex with elasticity, MuJoCo's finite-element solid.
A set of vertices is fixed to the world so the fruit stays in place: either a
core around the fruit axis (a stone, the default) or the calyx end (a stem).

What is here:
    make_mesh, add_flex, regularise_mass, soften_patches   the fruit itself
    FlexFruit, run_flex_grasp     plug-in for mujoco_sim.grasp.run_grasp, and a grasp in one call
    indent, fit_stiffness         one rigid tip pressed in, to measure the flesh

Material: Stable Neo-Hookean (mjsFlex.elastic3d = 1, marked experimental by
MuJoCo). MuJoCo's default, Saint Venant-Kirchhoff, loses its stiffness in
compression and buckles under a 4 mm tip from about 1 mm of dent.

Units: everything this module takes and returns is in mm, N, s, N/mm and MPa.
MuJoCo runs in SI; the conversion happens in add_flex, regularise_mass and
indent_spec, and nowhere else.
"""
from __future__ import annotations

import copy
import time
import warnings
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial import Delaunay, cKDTree

from sim.contact import contact_travel
from sim.geometry import Fruit, pin_grid, ray_cast_x

from .grasp import run_grasp

MM = 1e-3                      # mm -> m
MPA = 1e6                      # MPa -> Pa
MATERIALS = {"stvk": 0, "snh": 1}     # values of mjsFlex.elastic3d


def punch_stiffness(young_mpa: float, poisson: float, radius_mm: float) -> float:
    """Flat circular punch on an elastic half-space: k = 2 E a / (1 - nu^2) [N/mm]."""
    return 2.0 * young_mpa * radius_mm / (1.0 - poisson ** 2)


def young_for_stiffness(k_n_mm: float, poisson: float, radius_mm: float) -> float:
    """Inverse of punch_stiffness [MPa]."""
    return k_n_mm * (1.0 - poisson ** 2) / (2.0 * radius_mm)


# --------------------------------------------------------------------------- #
# Mesh
# --------------------------------------------------------------------------- #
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
        rms = np.sqrt((e ** 2).sum(axis=(1, 2)) / 6.0)
        return 6.0 * np.sqrt(2.0) * vol / rms ** 3


def _surface_points(fruit: Fruit, h_of, h_min: float) -> np.ndarray:
    """Points on the surface in the body frame, about h_of(point) apart.

    Rings of constant axial position are laid along the profile; each ring is
    filled at the spacing asked for at its own points, so the spacing can vary
    around the fruit as well as along it.
    """
    theta = np.linspace(0.0, np.pi, 4001)
    u = -np.cos(theta)
    r, z = fruit.radius(u), u * fruit.length / 2.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])

    pts = [[0.0, 0.0, z[0]]]
    s_now, k = 0.0, 0
    while True:
        r_now, z_now = np.interp(s_now, s, r), np.interp(s_now, s, z)
        # ring spacing follows the finest size asked for anywhere on this ring
        phi = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        ring = np.column_stack([r_now * np.cos(phi), r_now * np.sin(phi), np.full(72, z_now)])
        s_now += 0.866 * max(float(np.min(h_of(ring))), h_min)
        if s_now > s[-1] - 0.5 * h_min:
            break
        k += 1
        r_k, z_k = np.interp(s_now, s, r), np.interp(s_now, s, z)
        # walk around the ring, stepping by the local size
        angles, a = [], 0.7 * k
        end = a + 2.0 * np.pi
        while a < end:
            angles.append(a)
            q = np.array([[r_k * np.cos(a), r_k * np.sin(a), z_k]])
            a += max(float(h_of(q)[0]), h_min) / max(r_k, 1e-9)
        angles = np.array(angles)
        if len(angles) > 3 and end - angles[-1] < 0.5 * (angles[-1] - angles[-2]):
            angles = angles[:-1]
        if len(angles) < 3:
            angles = a - 2.0 * np.pi + np.arange(3) * 2.0 * np.pi / 3.0
        pts.extend(np.column_stack([r_k * np.cos(angles), r_k * np.sin(angles),
                                    np.full(len(angles), z_k)]))
    pts.append([0.0, 0.0, z[-1]])
    return np.array(pts)


def _lattice_points(fruit: Fruit, h_of, h_min: float, levels: int) -> np.ndarray:
    """Interior points in the body frame: nested body-centred cubic lattices.

    Level l has cell edge a * 2^l. Every level-(l+1) point is also a level-l
    point, so keeping a point when the local size allows its level gives a
    graded point set without hanging gaps.
    """
    a = h_min * 2.0 / np.sqrt(3.0)             # cell edge whose nearest neighbours are h_min apart
    half = np.array([fruit.width / 2.0, fruit.width / 2.0, fruit.length / 2.0])
    keep = []
    for level in range(levels):
        cell = a * 2 ** level
        n = np.ceil(half / cell).astype(int) + 1
        axes = [np.arange(-m, m + 1) * cell for m in n]
        corners = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        pts = np.concatenate([corners, corners + cell / 2.0])
        size = h_of(pts)
        last = level == levels - 1
        # a level is used where the wanted size is between its spacing and the next one's
        ok = (size < h_min * 2 ** (level + 1)) if not last else np.ones(len(pts), dtype=bool)
        ok &= size >= h_min * 2 ** level if level > 0 else True
        keep.append(pts[ok])
    pts = np.unique(np.round(np.concatenate(keep), 6), axis=0)
    # body frame: the implicit function is evaluated with an untilted copy
    plain = Fruit(fruit.width, fruit.length, fruit.taper)
    return pts[plain.implicit(pts) < 0.0]


def make_mesh(fruit: Fruit, h_fine: float = 2.0, h_coarse: float | None = None,
              fine_depth: float = 5.0, reach: float | None = None, growth: float = 1.0,
              pin: str = "core", core_fraction: float = 0.35, stem_depth: float = 4.0,
              seed: int = 0) -> TetMesh:
    """Tetrahedral mesh of the fruit.

    h_fine      vertex spacing [mm] where the pins press
    h_coarse    spacing deep inside and on the parts the pins cannot reach
                (None = h_fine everywhere, a uniform mesh)
    fine_depth  the mesh is fine down to this depth [mm] below the surface
    reach       the pins only press the two caps of the fruit that face the fingers.
                The mesh is fine within this distance [mm], along world x, of the
                fruit's leftmost and rightmost points. None = fine all round.
    growth      how fast the spacing grows outside the fine region [mm per mm]
    pin         "core": vertices inside the fruit shape scaled by core_fraction are fixed.
                "stem": vertices within stem_depth of the calyx (+z) end are fixed.
    """
    plain = Fruit(fruit.width, fruit.length, fruit.taper)
    h_coarse = h_fine if h_coarse is None else max(h_coarse, h_fine)
    levels = int(np.floor(np.log2(h_coarse / h_fine) + 1e-9)) + 1
    r_ref = min(fruit.width, fruit.length) / 2.0
    # extent of the fruit along world x, from a dense sample of its surface
    uu, pp = np.meshgrid(np.linspace(-1.0, 1.0, 181), np.linspace(0.0, 2.0 * np.pi, 180), indexing="ij")
    rr = plain.radius(uu)
    dense = np.stack([rr * np.cos(pp), rr * np.sin(pp), uu * fruit.length / 2.0], axis=-1).reshape(-1, 3)
    x_dense = dense @ fruit.rot[0]
    x_lo, x_hi = x_dense.min(), x_dense.max()

    def depth(q):
        """Rough depth below the surface: 0 on it, growing inward (body frame)."""
        lo, hi = np.zeros(len(q)), np.ones(len(q))
        for _ in range(24):                     # smallest scale s for which q / s is still inside
            mid = 0.5 * (lo + hi)
            inside = plain.implicit(q / np.maximum(mid, 1e-9)[:, None]) < 0.0
            hi = np.where(inside, mid, hi)
            lo = np.where(inside, lo, mid)
        return (1.0 - hi) * r_ref

    def h_of(q):
        excess = depth(q) - fine_depth
        if reach is not None:
            x = q @ fruit.rot[0]                # world x relative to the fruit centre
            excess = np.maximum(excess, np.minimum(x - x_lo, x_hi - x) - reach)
        return np.minimum(h_fine + growth * np.clip(excess, 0.0, None), h_coarse)

    surf = _surface_points(plain, h_of, h_fine)
    inner = _lattice_points(plain, h_of, h_fine, levels)
    # lattice points too close to the surface would make flat tets under the skin
    dist, idx = cKDTree(surf).query(inner)
    inner = inner[dist > 0.6 * h_of(surf[idx])]
    rng = np.random.default_rng(seed)
    inner = inner + rng.uniform(-0.02, 0.02, size=inner.shape) * h_fine   # breaks lattice degeneracy

    body = np.concatenate([surf, inner])
    tets = Delaunay(body).simplices
    cen = body[tets].mean(axis=1)
    # drop tets outside the surface (where it is slightly concave) and flat hull tets
    mesh = TetMesh(body, tets, len(surf), np.zeros(0, dtype=int), body)
    tets = tets[(plain.implicit(cen) < 0.0) & (mesh.quality() > 0.02)]

    if pin == "core":
        pinned = np.flatnonzero(plain.implicit(body / core_fraction) < 0.0)
        if len(pinned) < 4:                     # coarse mesh: take the points nearest the centre
            pinned = np.argsort(np.linalg.norm(body, axis=1))[:4]
    elif pin == "stem":
        pinned = np.flatnonzero(body[:, 2] > fruit.length / 2.0 - stem_depth)
    else:
        raise ValueError("pin must be 'core' or 'stem'")
    world = body @ fruit.rot.T + fruit.center
    return TetMesh(world, tets, len(surf), pinned, body)


# --------------------------------------------------------------------------- #
# MuJoCo model
# --------------------------------------------------------------------------- #
def set_options(spec, timestep_s: float | None = None, solver: str = "CG", tolerance: float = 1e-6,
                iterations: int = 100) -> None:
    """Solver settings the flex needs.

    Flex elasticity is only integrated by the "discrete" integrator. CG is the
    solver MuJoCo recommends for a large soft solid; Newton gives the same
    forces here but takes about four times longer per step. Gravity is switched off
    because the vertex masses are numerical (see regularise_mass).
    """
    if timestep_s is not None:
        spec.option.timestep = timestep_s
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    spec.option.solver = {"CG": mujoco.mjtSolver.mjSOL_CG, "Newton": mujoco.mjtSolver.mjSOL_NEWTON}[solver]
    spec.option.tolerance = tolerance
    spec.option.iterations = iterations
    spec.option.gravity = [0.0, 0.0, 0.0]


def add_flex(spec, mesh: TetMesh, young_mpa: float, poisson: float = 0.35, damping_s: float = 0.0,
             material: str = "snh", name: str = "fruit", impedance: float = 0.99, solref_s: float = 0.002,
             condim: int = 1, friction: float = 0.5, margin_mm: float = 0.0, radius_mm: float = 0.05,
             contype: int = 1, conaffinity: int = 1, rgba=(0.80, 0.12, 0.15, 1.0)):
    """Add the fruit to an MjSpec: one point-mass body per free vertex and the flex that joins them.

    This is what <flexcomp type="direct"> expands to; it is written out here
    because the material switch (mjsFlex.elastic3d) only exists on the spec.

    damping_s   Rayleigh damping time [s]: the flesh is a Kelvin-Voigt solid with
                this relaxation time (the analytic model's tau_s)
    impedance   MuJoCo contact impedance of the fruit surface. The flex has
                priority, so the tips' own contact parameters are not mixed in.
    radius_mm   inflates the surface by this much. With exactly 0 MuJoCo draws the
                smooth skin black, so a hair's width is used.
    """
    pinned = np.zeros(len(mesh.points), dtype=bool)
    pinned[mesh.pinned] = True
    pts = mesh.points * MM
    names, local = [], np.zeros_like(pts)
    for i, p in enumerate(pts):
        if pinned[i]:
            names.append("world")
            local[i] = p
            continue
        body = spec.worldbody.add_body(name=f"{name}_{i}", pos=p)
        body.mass, body.inertia, body.explicitinertial = 1e-3, [1e-9, 1e-9, 1e-9], True   # placeholder mass, see regularise_mass
        for axis in np.eye(3):
            body.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
        names.append(body.name)

    flex = spec.add_flex()
    flex.name, flex.dim, flex.radius, flex.rgba = name, 3, radius_mm * MM, list(rgba)
    flex.vertbody, flex.vert, flex.elem = names, local.ravel(), mesh.tets.ravel()
    flex.young, flex.poisson, flex.damping = young_mpa * MPA, poisson, damping_s
    flex.elastic3d = MATERIALS[material]
    flex.selfcollide = mujoco.mjtFlexSelf.mjFLEXSELF_NONE
    flex.contype, flex.conaffinity, flex.priority = contype, conaffinity, 1
    flex.condim, flex.friction = condim, [friction, 0.005, 0.0001]
    flex.solref = [solref_s, 1.0]
    flex.solimp = [impedance, impedance, 0.0001, 0.5, 2.0]
    flex.margin = margin_mm * MM
    return flex


def compile_quietly(spec):
    """spec.compile() without MuJoCo's notice that the flex has no edge constraints or passive
    forces. The notice does not count elasticity, which is what holds this flex together."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="(?s).*no equality constraints or passive forces")
        return spec.compile()


def regularise_mass(model, mesh: TetMesh, young_mpa: float, poisson: float, ratio: float,
                    damping_s: float = 0.0, flex_id: int = 0) -> None:
    """Give every free vertex the mass ratio * (h^2 + h * damping_s) * its elastic stiffness.

    The grasp is slow enough to be static, so the real mass of the flesh plays
    no part. What the mass does do is condition MuJoCo's implicit step, which
    solves with M + (h^2 + h * damping) K for time step h: with real masses
    (milligrams per vertex) K dominates completely, the built-in solve stops
    converging and the contacts, whose stiffness MuJoCo scales by the vertex
    mass, become far too soft. A mass tied to the local stiffness keeps both in
    proportion on any mesh and time step. The fruit then settles within a few
    steps of a load change. The price: fruit masses are not physical, so gravity
    must be off (set_options) and the fruit cannot be dropped or shaken.
    """
    p = mesh.points[mesh.tets] * MM
    stiff = np.zeros(len(mesh.points))
    vol = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])) / 6.0
    p_wave = young_mpa * MPA * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    for i in range(4):                          # stiffness of vertex i of each tet ~ modulus * volume / altitude^2
        a, b, c = (p[:, j] for j in range(4) if j != i)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        np.add.at(stiff, mesh.tets[:, i], p_wave * vol / (3.0 * vol / area) ** 2)
    adr = int(model.flex_vertadr[flex_id])
    body = model.flex_vertbodyid[adr:adr + len(mesh.points)]
    free = np.ones(len(body), dtype=bool)
    free[mesh.pinned] = False
    h = model.opt.timestep
    model.body_mass[body[free]] = ratio * (h * h + h * damping_s) * stiff[free]
    mujoco.mj_setConst(model, mujoco.MjData(model))


def soften_patches(model, mesh: TetMesh, patches, young_mpa: float, poisson: float = 0.35,
                   material: str = "snh", flex_id: int = 0) -> int:
    """Lower the modulus inside spherical regions (bruises).

    patches is a list of (centre in the fruit's body frame [mm], radius [mm],
    factor); tets whose centroid lies inside get the modulus factor * young_mpa.
    Where patches overlap the softest wins, as in sim.geometry.

    MuJoCo has one modulus per flex and no attribute for a per-element one. The
    compiled model does keep one row of material data per tet
    (mjModel.flex_stiffness), so the rows of the patch are copied from a second
    compilation of the same mesh with the lower modulus. Returns the number of
    tets changed.
    """
    n_elem = int(model.flex_elemnum[flex_id])
    adr = int(model.flex_elemadr[flex_id])
    rows = model.flex_stiffness.reshape(int(model.nflexelem), -1)
    cen = mesh.body_points[mesh.tets].mean(axis=1)
    changed = np.zeros(n_elem, dtype=bool)
    for center, radius, factor in sorted(patches, key=lambda p: -p[2]):
        sel = np.flatnonzero(np.linalg.norm(cen - np.asarray(center), axis=1) < radius)
        if len(sel) == 0:
            continue
        spec = mujoco.MjSpec()
        set_options(spec)
        add_flex(spec, mesh, factor * young_mpa, poisson, material=material)
        soft = compile_quietly(spec)
        # the element order is that of mesh.tets in both models
        rows[adr + sel] = soft.flex_stiffness.reshape(n_elem, -1)[sel]
        changed[sel] = True
    return int(changed.sum())


# --------------------------------------------------------------------------- #
# Plug-in for mujoco_sim.grasp.run_grasp
# --------------------------------------------------------------------------- #
class FlexFruit:
    """Deformable fruit for the grasp runner: FlexFruit(cfg, shape, k_f).

    cfg is the merged config of mujoco_sim.config.load_config (the settings are
    cfg["mujoco"]["flex"]); pass it through flex_run_config() before giving it
    to the runner. k_f is the wanted per-pin flesh stiffness [N/mm], a number or
    the per-pin array of the analytic simulator; the flesh modulus is chosen so
    that a flat tip pressed squarely into the fruit sees the stiffness of the
    firm (unpatched) pins. Per-pin variation is not reproduced: the flesh is
    uniform apart from the soft patches of `shape`, which become regions of
    lower modulus.
    """
    tip_collision = (0, 1)       # tips are hit by the flex but not by each other
    substeps = 1

    def __init__(self, cfg: dict, shape: Fruit, k_f, young_mpa: float | None = None):
        s = self.settings = cfg["mujoco"]["flex"]
        self.shape = shape
        self.poisson = float(s["poisson"])
        if young_mpa is None:
            k = np.atleast_1d(np.asarray(k_f, dtype=float))
            k = k[np.isfinite(k)]
            k_base = float(np.median(k[k >= 0.7 * k.max()]))
            young_mpa = young_for_stiffness(k_base, self.poisson, 0.5 * cfg["gripper"]["pin_diameter_mm"])
            young_mpa /= float(s["stiffness_ratio"])
        self.young_mpa = float(young_mpa)
        visco = cfg["fruit"]["viscoelastic"]
        self.damping_s = float(visco["tau_s"]) if visco["enabled"] else 0.0
        self.mesh = make_mesh(shape, pin=s["pin"], core_fraction=s["core_fraction"],
                              stem_depth=s["stem_depth_mm"], **s["mesh"])

    def add_to_spec(self, spec, gripper) -> None:
        s = self.settings
        set_options(spec, solver=s["solver"], tolerance=float(s["tolerance"]), iterations=int(s["iterations"]))
        add_flex(spec, self.mesh, self.young_mpa, self.poisson, self.damping_s, material=s["material"],
                 impedance=float(s["contact"]["impedance"]), solref_s=float(s["contact"]["solref_s"]),
                 condim=int(s["contact"]["condim"]), friction=float(s["contact"]["friction"]),
                 contype=1, conaffinity=0)

    def bind(self, model, data, gripper) -> None:
        regularise_mass(model, self.mesh, self.young_mpa, self.poisson, float(self.settings["mass_ratio"]),
                        self.damping_s)
        if self.settings["soft_patches"] and len(self.shape.patch_radii):
            patches = zip(self.shape.patch_centers, self.shape.patch_radii, self.shape.patch_factors)
            soften_patches(model, self.mesh, list(patches), self.young_mpa, self.poisson, self.settings["material"])


def flex_run_config(cfg: dict) -> dict:
    """Copy of cfg with the physics rate the flex is meant to run at.

    The runner steps MuJoCo at closing.sim_rate_hz. The flex is far more
    expensive per step than a rigid fruit and, being integrated implicitly, does
    not need 1 kHz, so the rate is replaced by flex.sim_rate_hz.
    """
    out = copy.deepcopy(cfg)
    rate = float(cfg["mujoco"]["flex"]["sim_rate_hz"])
    if abs(rate / cfg["sensor"]["sample_rate_hz"] - round(rate / cfg["sensor"]["sample_rate_hz"])) > 1e-9:
        raise ValueError("flex.sim_rate_hz must be a multiple of sensor.sample_rate_hz")
    out["closing"]["sim_rate_hz"] = rate
    return out


def run_flex_grasp(cfg: dict, shape: Fruit, k_f, rng_noise=None, on_step=None,
                   skip_approach: bool = True) -> dict:
    """One grasp on the flex fruit; returns what mujoco_sim.grasp.run_grasp returns.

    With skip_approach the fingers start just far enough from the fruit for the
    untouched pre_contact_s of the recording instead of at the full open gap,
    which saves about 40 % of the steps. The reported travels (d, h, d_both,
    d_stop and the measured ones) are shifted back, so the result reads as if
    the fingers had started fully open. Nothing touches during the skipped part
    and the recording lies in the slow zone either way.
    """
    run_cfg = flex_run_config(cfg)
    c = run_cfg["closing"]
    shift = 0.0
    if skip_approach:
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


# --------------------------------------------------------------------------- #
# Single-indenter test rig
# --------------------------------------------------------------------------- #
def first_touch_x(fruit: Fruit, y: float, z: float, radius_mm: float, side: int = -1) -> float:
    """World x at which a flat tip of the given radius, moving along x, first touches the fruit."""
    phi = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    rr = np.concatenate([[0.0], np.full(24, 0.5 * radius_mm), np.full(24, radius_mm)])
    pp = np.concatenate([[0.0], phi, phi])
    lo, hi = ray_cast_x(fruit, y + rr * np.cos(pp), z + rr * np.sin(pp))
    return float(np.nanmin(lo) if side < 0 else np.nanmax(hi))


def indent_spec(mesh: TetMesh, young_mpa: float, tips_yz, start_x, radius_mm: float = 2.0,
                tip_shape: str = "flat", timestep_s: float = 0.005, solver: str = "CG",
                tolerance: float = 1e-6, **flex_kw):
    """MjSpec of the fruit plus rigid tips on the -x side that are moved along x by mocap.

    tips_yz [k, 2] and start_x [k] give each tip's (y, z) and the world x of its
    front at the start [mm]. tip_shape is "flat" (the end of a cylinder) or
    "sphere" (a dome of the same radius). Tip k is the mocap body "tip{k}".
    """
    spec = mujoco.MjSpec()
    spec.modelname = "flex_fruit_indent"
    set_options(spec, timestep_s, solver, tolerance)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.map.znear = 0.01
    spec.stat.extent, spec.stat.center = 0.08, [0.0, 0.0, 0.0]
    for pos in ([-0.15, -0.25, 0.30], [-0.20, 0.15, 0.10]):
        spec.worldbody.add_light(pos=pos, dir=[-p for p in pos], diffuse=[0.6, 0.6, 0.6], castshadow=False)
    add_flex(spec, mesh, young_mpa, **flex_kw)
    for k, ((y, z), x0) in enumerate(zip(np.atleast_2d(tips_yz), np.atleast_1d(start_x))):
        body = spec.worldbody.add_body(name=f"tip{k}", mocap=True, pos=[x0 * MM, y * MM, z * MM])
        geom = body.add_geom(name=f"tip{k}", rgba=[0.75, 0.75, 0.78, 1.0], condim=1)
        if tip_shape == "flat":
            geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            geom.fromto = [0.0, 0.0, 0.0, -3.0 * radius_mm * MM, 0.0, 0.0]
            geom.size = [radius_mm * MM, 0.0, 0.0]
        elif tip_shape == "sphere":
            geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
            geom.pos = [-radius_mm * MM, 0.0, 0.0]
            geom.size = [radius_mm * MM, 0.0, 0.0]
        else:
            raise ValueError("tip_shape must be 'flat' or 'sphere'")
    return spec


def geom_contact_force(model, data, geom_id: int) -> float:
    """Total normal contact force [N] on a geom from all its current contacts."""
    total, wrench = 0.0, np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if geom_id in (c.geom[0], c.geom[1]):
            mujoco.mj_contactForce(model, data, i, wrench)
            total += wrench[0]
    return total


def indent(fruit: Fruit, young_mpa: float, yz=(0.0, 0.0), depth_mm: float = 2.0,
           speed_mm_s: float = 1.0, mesh: TetMesh | None = None, mesh_kw: dict | None = None,
           radius_mm: float = 2.0, tip_shape: str = "flat", timestep_s: float = 0.005,
           solver: str = "CG", tolerance: float = 1e-6, mass_ratio: float = 0.05,
           others_yz=(), others_depth_mm=(), patches=(), return_model: bool = False, **flex_kw) -> dict:
    """Press one rigid tip into the left (-x) side of the fruit and record force against depth.

    The tip starts 0.2 mm clear of where it first meets the ideal surface and
    moves in +x at speed_mm_s. `others_yz` adds further tips that are first
    pushed (together, over 1 s) to `others_depth_mm` and then held, so the effect
    of a neighbour's dent on the main tip can be measured. `patches` is a list
    of (center_body [3], radius_mm, factor) soft regions. Further keywords go to
    add_flex (poisson, damping_s, material, impedance, ...).

    Returns depth [mm] (0 at the ideal first touch), force [N], force_others
    [T, k], ncon (contacts on the main tip), wall_s, sim_s, nv and the mesh.
    """
    mesh = mesh or make_mesh(fruit, **(mesh_kw or {}))
    tips = np.atleast_2d(np.array([yz, *others_yz], dtype=float))
    touch = np.array([first_touch_x(fruit, y, z, radius_mm if tip_shape == "flat" else 0.0) for y, z in tips])
    clear = 0.2
    spec = indent_spec(mesh, young_mpa, tips, touch - clear, radius_mm, tip_shape, timestep_s, solver,
                       tolerance, **flex_kw)
    model = compile_quietly(spec)
    regularise_mass(model, mesh, young_mpa, flex_kw.get("poisson", 0.35), mass_ratio, flex_kw.get("damping_s", 0.0))
    if len(patches):
        soften_patches(model, mesh, patches, young_mpa, flex_kw.get("poisson", 0.35), flex_kw.get("material", "snh"))
    data = mujoco.MjData(model)
    geoms = [model.geom(f"tip{k}").id for k in range(len(tips))]
    mocap = [model.body(f"tip{k}").mocapid[0] for k in range(len(tips))]
    x_start = data.mocap_pos[mocap, 0].copy()

    depth, force, others, ncon = [], [], [], []
    t0 = time.perf_counter()
    if len(tips) > 1:                           # neighbours go in first, then stay
        target = np.atleast_1d(np.asarray(others_depth_mm, dtype=float)) + clear
        n_pre = int(round(1.0 / timestep_s))
        for i in range(n_pre + int(round(0.3 / timestep_s))):
            data.mocap_pos[mocap[1:], 0] = x_start[1:] + min((i + 1) / n_pre, 1.0) * target * MM
            mujoco.mj_step(model, data)
    for i in range(int(round((depth_mm + clear) / speed_mm_s / timestep_s))):
        travel = (i + 1) * speed_mm_s * timestep_s
        data.mocap_pos[mocap[0], 0] = x_start[0] + travel * MM
        mujoco.mj_step(model, data)
        depth.append(travel - clear)
        force.append(geom_contact_force(model, data, geoms[0]))
        others.append([geom_contact_force(model, data, g) for g in geoms[1:]])
        ncon.append(sum(geoms[0] in (c.geom[0], c.geom[1]) for c in data.contact[:data.ncon]))
    out = {"depth": np.array(depth), "force": np.array(force), "force_others": np.array(others),
           "ncon": np.array(ncon), "wall_s": time.perf_counter() - t0, "sim_s": float(data.time),
           "mesh": mesh, "nv": int(model.nv)}
    if return_model:
        out.update(model=model, data=data)
    return out


def fit_stiffness(depth, force, lo: float = 0.3, hi: float | None = None):
    """Least-squares slope [N/mm] of force against depth over lo <= depth <= hi, and its R^2."""
    depth, force = np.asarray(depth), np.asarray(force)
    sel = (depth >= lo) & (depth <= (hi if hi is not None else depth.max()))
    slope, icept = np.polyfit(depth[sel], force[sel], 1)
    resid = force[sel] - (slope * depth[sel] + icept)
    r2 = 1.0 - resid.var() / max(force[sel].var(), 1e-30)
    return float(slope), float(r2)

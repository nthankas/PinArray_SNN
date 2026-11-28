"""Gripper and fruit geometry.

World frame: origin at the gripper centre, fingers close along x (left finger at -x moving +x,
right finger at +x moving -x), pins slide along x, the pin grid lies in the (y, z) plane.
Pin index everywhere: finger * 25 + iz * 5 + iy, finger 0 = left.

The fruit is a tapered ellipsoid of revolution about its body z axis:
r(u) = (W/2) p(u) / max(p), p(u) = sqrt(1 - u^2) (1 + taper u), u = z / (L/2). taper = 0 is a
plain ellipsoid; larger values widen the +z (calyx) end. W is the true maximum diameter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def pin_grid(cfg: dict) -> np.ndarray:
    """(y, z) centres of one finger's pins [n*n, 2], centred on the face."""
    g = cfg["gripper"]
    n, pitch = int(g["pins_per_side"]), float(g["pitch_mm"])
    axis = np.arange(n) * pitch - (n - 1) * pitch / 2.0
    zz, yy = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack([yy.ravel(), zz.ravel()])


def _profile(u, taper):
    return np.sqrt(np.clip(1.0 - u * u, 0.0, None)) * (1.0 + taper * u)


def _profile_max(taper: float) -> float:
    if taper <= 0.0:
        return 1.0
    u_star = (-1.0 + np.sqrt(1.0 + 8.0 * taper * taper)) / (4.0 * taper)
    return float(_profile(u_star, taper))


def rotation(tilt_x: float, tilt_y: float) -> np.ndarray:
    """R = Rx(tilt_x) @ Ry(tilt_y); world = centre + R @ body."""
    cx, sx, cy, sy = np.cos(tilt_x), np.sin(tilt_x), np.cos(tilt_y), np.sin(tilt_y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return rx @ ry


@dataclass
class Fruit:
    width: float                      # max diameter [mm]
    length: float                     # along body z [mm]
    taper: float
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tilt: np.ndarray = field(default_factory=lambda: np.zeros(2))   # [rad] about x, y
    patch_centers: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))    # soft patches, body frame
    patch_radii: np.ndarray = field(default_factory=lambda: np.zeros(0))
    patch_factors: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float)
        self.tilt = np.asarray(self.tilt, dtype=float)
        self.rot = rotation(*self.tilt)
        self._scale = (self.width / 2.0) / _profile_max(self.taper)

    def radius(self, u):
        """Surface radius at normalised axial position u in [-1, 1]."""
        return self._scale * _profile(u, self.taper)

    def to_body(self, p_world):
        return (np.asarray(p_world) - self.center) @ self.rot

    def implicit(self, p_world):
        """< 0 inside the fruit, > 0 outside."""
        q = self.to_body(p_world)
        u = q[..., 2] / (self.length / 2.0)
        r2 = self._scale ** 2 * (1.0 - u * u) * (1.0 + self.taper * u) ** 2
        return q[..., 0] ** 2 + q[..., 1] ** 2 - r2

    def patch_factor(self, p_world):
        """Stiffness multiplier and in-patch flag for surface points [n, 3]; the softest patch wins."""
        p_world = np.atleast_2d(p_world)
        if len(self.patch_radii) == 0:
            return np.ones(len(p_world)), np.zeros(len(p_world), dtype=bool)
        dist = np.linalg.norm(self.to_body(p_world)[:, None, :] - self.patch_centers[None], axis=2)
        inside = dist < self.patch_radii[None]
        return np.where(inside, self.patch_factors[None], 1.0).min(axis=1), inside.any(axis=1)


def ray_cast_x(fruit: Fruit, y, z, n_coarse: int = 256, n_bisect: int = 30):
    """Surface x of rays parallel to x, seen from the left (x_lo) and right (x_hi); NaN where they miss.

    The implicit function is sampled on a coarse grid over the fruit's bounding sphere and the
    first and last sign changes are refined by bisection.
    """
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    bound = 0.5 * np.hypot(fruit.width, fruit.length) * 1.02
    s = fruit.center[0] + np.linspace(-bound, bound, n_coarse)
    pts = np.empty((len(y), n_coarse, 3))
    pts[..., 0], pts[..., 1], pts[..., 2] = s[None, :], y[:, None], z[:, None]
    inside = fruit.implicit(pts) < 0.0
    hit = inside.any(axis=1)
    x_lo, x_hi = np.full(len(y), np.nan), np.full(len(y), np.nan)
    if not hit.any():
        return x_lo, x_hi
    yh, zh = y[hit], z[hit]
    first = inside[hit].argmax(axis=1)
    last = n_coarse - 1 - inside[hit][:, ::-1].argmax(axis=1)

    def refine(s_out, s_in):
        for _ in range(n_bisect):
            mid = 0.5 * (s_out + s_in)
            is_in = fruit.implicit(np.column_stack([mid, yh, zh])) < 0.0
            s_in = np.where(is_in, mid, s_in)
            s_out = np.where(is_in, s_out, mid)
        return 0.5 * (s_out + s_in)

    x_lo[hit] = refine(s[first - 1], s[first])
    x_hi[hit] = refine(s[last + 1], s[last])
    return x_lo, x_hi


def sample_bands(rng: np.random.Generator, bands) -> float:
    """Uniform sample from a union of [lo, hi] bands, each picked with probability ~ its width."""
    bands = np.atleast_2d(np.asarray(bands, dtype=float))
    widths = bands[:, 1] - bands[:, 0]
    i = rng.choice(len(bands), p=widths / widths.sum()) if widths.sum() > 0 else 0
    return float(rng.uniform(bands[i, 0], bands[i, 1]))


def sample_fruit(rng: np.random.Generator, cfg: dict, ranges_key: str = "train") -> Fruit:
    """Random fruit geometry and pose; uses no ripeness information."""
    f = cfg["fruit"]
    r = f["ranges"][ranges_key]
    tilt_max = np.deg2rad(f["tilt_deg"])
    return Fruit(width=sample_bands(rng, r["width_mm"]), length=sample_bands(rng, r["length_mm"]),
                 taper=float(rng.uniform(*f["taper"])),
                 center=[sample_bands(rng, r[f"offset_{a}_mm"]) for a in "xyz"],
                 tilt=rng.uniform(-tilt_max, tilt_max, size=2))


def add_soft_patches(rng: np.random.Generator, cfg: dict, fruit: Fruit) -> None:
    """With the configured probability, attach circular soft patches to the fruit (in place)."""
    sp = cfg["fruit"]["soft_spots"]
    if rng.random() >= sp["probability"]:
        return
    n = int(rng.integers(sp["count"][0], sp["count"][1] + 1))
    u = rng.uniform(*sp["axial_range"], size=n)
    half = np.deg2rad(sp["azimuth_halfwidth_deg"])
    phi = rng.integers(0, 2, size=n) * np.pi + rng.uniform(-half, half, size=n)   # 0 faces the right finger
    rad = fruit.radius(u)
    fruit.patch_centers = np.column_stack([rad * np.cos(phi), rad * np.sin(phi), u * fruit.length / 2.0])
    fruit.patch_radii = rng.uniform(*sp["radius_mm"], size=n)
    fruit.patch_factors = rng.uniform(*sp["factor"], size=n)

"""Grasp simulation and dataset generation.

Dataset format (.npz), N grasps, P = 50 pins, T = longest grasp (zero padded):

    X                  [N, T, 51] float32  channels 0-49 = sensor reading per pin, in N: true sensed
                                           force + per-pin offset + drift + noise (NOT zeroed),
                                           channel 50 = finger travel d [mm]
    X_counts           [N, T, 51] float32  (only if sensor.save_counts) raw counts + travel
    lengths            [N]        int32    valid samples per grasp (X is zero beyond this)
    t                  [T]        float32  timestamps [s] from the start of the recording
    h                  [N, 50]    float32  first-touch travel per pin [mm] (NaN = ray misses)
    contact_idx        [N, 50]    int32    time index of first touch (-1 = never touched)
    finger_contact_idx [N, 2]     int32    first touch of the left / right finger
    both_contact_idx   [N]        int32    later of the two finger contacts
    hold_start_idx     [N]        int32    index at which closing stops and the hold begins
    peak_fruit_force   [N]        float32  true total force on the fruit when closing stops [N]
    fruit_force        [N, T]     float32  true force on the fruit at every sample [N]: the total over
                                           the pins of one finger, for whichever finger presses harder
    y                  [N]        int8     ripeness class id (see class_names), derived from fruit_k_f_base
    soft_mask          [N, 50]    uint8    1 if the pin touched the fruit inside a soft patch
    k_f_true           [N, 50]    float32  true local flesh stiffness [N/mm] (NaN = ray misses)
    fruit_*            [N, ...]            width, length, taper, offset(3), tilt(2), n_patches, and
                                           k_f_base = the fruit's firmness [N/mm] (the regression target)
    split              [N]        int8     0 train, 1 val, 2 test
    train_idx / val_idx / test_idx         index arrays for the three splits
    pin_yz             [25, 2]             pin centres on a finger face [mm]
    class_names, k_s, noise_sigma, dt, config_yaml   metadata

A different simulator (e.g. MuJoCo soft body) only has to produce the same keys.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .contact import closing_profile, contact_travel, pin_response_elastic, pin_response_kelvin_voigt
from .geometry import Fruit, add_soft_patches, pin_grid, sample_fruit
from .sensor import apply_sensor, force_to_counts

SPLITS = ("train", "val", "test")
_MAX_RESAMPLE = 100


# --------------------------------------------------------------------------- #
# Single grasp
# --------------------------------------------------------------------------- #
def grasp_is_valid(cfg: dict, h: np.ndarray) -> bool:
    """Both fingers must touch the fruit, and the fingers must not run out of travel."""
    p = len(h) // 2
    if not (np.isfinite(h[:p]).any() and np.isfinite(h[p:]).any()):
        return False
    d_stop = max(np.nanmin(h[:p]), np.nanmin(h[p:])) + cfg["closing"]["extra_travel_mm"]
    return d_stop < cfg["closing"]["open_gap_mm"] / 2.0 - 1.0


def class_bands_rel(cfg: dict) -> dict:
    """Relative stiffness band [lo, hi] of each ripeness class, from the range and the class edges."""
    f = cfg["fruit"]
    edges = [f["k_f_range_rel"][0], *f["class_edges_rel"], f["k_f_range_rel"][1]]
    names = f["class_names"]                 # stiffest first
    if len(edges) != len(names) + 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("class_edges_rel must be increasing, inside k_f_range_rel, one fewer than the classes")
    return {name: [edges[len(names) - 1 - i], edges[len(names) - i]] for i, name in enumerate(names)}


def ripeness_class(cfg: dict, k_rel):
    """Class id of a relative firmness (scalar or array). Class 0 is the stiffest."""
    edges = np.asarray(cfg["fruit"]["class_edges_rel"], dtype=float)
    return len(edges) - np.searchsorted(edges, k_rel, side="right")


def sample_firmness(rng: np.random.Generator, cfg: dict) -> float:
    """Fruit base stiffness [N/mm], log-uniform over the configured range."""
    f = cfg["fruit"]
    return float(f["k_f_reference"] * np.exp(rng.uniform(*np.log(f["k_f_range_rel"]))))


def sample_stiffness(rng: np.random.Generator, cfg: dict, k_base: float, fruit: Fruit, pts: np.ndarray):
    """Per-pin flesh stiffness for a fruit of base stiffness k_base.

    Returns (k_f [2P] with NaN on misses, in_patch [2P] bool).
    """
    pv = cfg["fruit"]["point_variation"]
    variation = np.clip(rng.normal(0.0, pv, size=len(pts)), -3 * pv, 3 * pv)
    hit = np.isfinite(pts[:, 0])
    factor, in_patch = fruit.patch_factor(np.nan_to_num(pts))
    k_f = np.where(hit, k_base * (1.0 + variation) * factor, np.nan)
    return k_f, in_patch & hit


def simulate_grasp(cfg: dict, h: np.ndarray, k_f: np.ndarray,
                   rng_noise: np.random.Generator | None = None) -> dict:
    """Simulate one closing + hold given first-touch travels h and stiffnesses k_f.

    The physics runs at `closing.sim_rate_hz`; the sensor then samples it at
    `sensor.sample_rate_hz` and adds offset, drift and noise. The recording
    starts `pre_contact_s` before the first pin contact. All returned arrays
    and time indices are at the sensor rate, relative to the start of the
    recording; an event index is the first sensor sample at or after the event.
    """
    g, c = cfg["gripper"], cfg["closing"]
    k_s, stroke = float(g["k_s"]), float(g["stroke_mm"])
    fs_sim = float(c["sim_rate_hz"])
    step = max(int(round(fs_sim / cfg["sensor"]["sample_rate_hz"])), 1)
    p = len(h) // 2
    hit = np.isfinite(h)

    # Stop condition: extra travel after the later of the two finger contacts.
    h_first = np.array([np.nanmin(h[:p]), np.nanmin(h[p:])])
    d_stop = h_first.max() + c["extra_travel_mm"]
    t, d, hold_start = closing_profile(d_stop, cfg)

    h_sim = np.where(hit, h, np.inf)
    k_sim = np.where(hit, k_f, 1.0)
    closing = d[:hold_start + 1]                      # strictly increasing
    contact_idx = np.searchsorted(closing, h_sim, side="left")
    contact_idx[contact_idx > hold_start] = -1
    finger_idx = np.searchsorted(closing, h_first, side="left")

    # Nothing touches before the first contact, so the physics starts at the recording start.
    i0 = max(int(finger_idx.min()) - int(round(c["pre_contact_s"] * fs_sim)), 0)
    t, d = t[i0:] - t[i0], d[i0:]
    # Symmetric closing: both fingers share d(t). Kept as two columns so an
    # asymmetric profile can be dropped in later.
    d_fingers = np.column_stack([d, d])
    gap = np.repeat(d_fingers, p, axis=1) - h_sim[None, :]

    visco = cfg["fruit"]["viscoelastic"]
    if visco["enabled"] and visco["tau_s"] > 0:
        x_pin, f_fruit = pin_response_kelvin_voigt(gap, k_sim, k_s, stroke, visco["tau_s"], 1.0 / fs_sim)
    else:
        x_pin, f_fruit = pin_response_elastic(gap, k_sim, k_s, stroke)
    at_stop = f_fruit[hold_start - i0]
    peak_fruit_force = float(max(at_stop[:p].sum(), at_stop[p:].sum()))

    keep = np.arange(0, len(d), step)                 # sensor sampling

    def to_sensor(idx):
        return -(-(idx - i0) // step)                 # ceil: first sensor sample at/after the event

    sensed = k_s * x_pin[keep]
    force = apply_sensor(sensed, t[keep], cfg, rng_noise) if rng_noise is not None else sensed
    return {
        "t": t[keep],
        "d": d[keep],
        "force": force,
        "force_clean": sensed,
        "f_fruit": f_fruit[keep],
        "fruit_force": np.maximum(f_fruit[keep, :p].sum(axis=1), f_fruit[keep, p:].sum(axis=1)),
        "contact_idx": np.where(contact_idx >= 0, to_sensor(contact_idx), -1),
        "finger_contact_idx": to_sensor(finger_idx),
        "both_contact_idx": int(to_sensor(finger_idx.max())),
        "hold_start_idx": int(to_sensor(hold_start)),
        "peak_fruit_force": peak_fruit_force,
        "d_both": float(h_first.max()),
        "d_stop": float(d_stop),
    }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def _split_sizes(n: int, fractions) -> list[int]:
    n_val = int(round(n * fractions[1]))
    n_test = int(round(n * fractions[2]))
    return [n - n_val - n_test, n_val, n_test]


def generate_grasp(cfg: dict, index: int, split: str, pin_yz: np.ndarray) -> dict:
    """Generate grasp number `index`. Fully determined by (cfg.seed, index).

    Independent random streams are used for the firmness, the geometry, the
    stiffness field and the noise, so firmness (and the ripeness label derived
    from it) carries no information about size, shape or pose.
    """
    seed = int(cfg["seed"])
    rng_label, rng_geom, rng_stiff, rng_noise = (np.random.default_rng([seed, index, s]) for s in range(4))
    k_base = sample_firmness(rng_label, cfg)
    label = int(ripeness_class(cfg, k_base / cfg["fruit"]["k_f_reference"]))

    ranges_key = "heldout" if split == "test" else "train"
    for _ in range(_MAX_RESAMPLE):          # reject fruits a finger would miss entirely
        fruit = sample_fruit(rng_geom, cfg, ranges_key)
        h, pts = contact_travel(fruit, pin_yz, cfg["closing"]["open_gap_mm"])
        if grasp_is_valid(cfg, h):
            break
    else:
        raise RuntimeError("could not sample a graspable fruit; check the config ranges")

    add_soft_patches(rng_stiff, cfg, fruit)
    k_f, in_patch = sample_stiffness(rng_stiff, cfg, k_base, fruit, pts)
    sim = simulate_grasp(cfg, h, k_f, rng_noise)
    sim.update(label=label, h=h, k_f=k_f, k_f_base=k_base, fruit=fruit,
               soft_mask=in_patch & (sim["contact_idx"] >= 0))
    return sim


def generate_dataset(cfg: dict, n_grasps: int | None = None, progress: bool = False) -> dict:
    """Generate the full dataset as a dict of arrays (see module docstring)."""
    n = int(n_grasps or cfg["dataset"]["n_grasps"])
    sizes = _split_sizes(n, cfg["dataset"]["split_fractions"])
    split = np.repeat(np.arange(3), sizes).astype(np.int8)
    pin_yz = pin_grid(cfg)
    n_pins = 2 * len(pin_yz)

    grasps = []
    for i in range(n):
        grasps.append(generate_grasp(cfg, i, SPLITS[split[i]], pin_yz))
        g = grasps[-1]                       # keep only what is stored, as float32
        g["x"] = np.column_stack([g.pop("force"), g.pop("d")]).astype(np.float32)
        del g["force_clean"], g["f_fruit"]
        if progress and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} grasps")

    lengths = np.array([len(g["x"]) for g in grasps], dtype=np.int32)
    t_max = int(lengths.max())
    X = np.zeros((n, t_max, n_pins + 1), dtype=np.float32)
    fruit_force = np.zeros((n, t_max), dtype=np.float32)
    for i, g in enumerate(grasps):
        X[i, :lengths[i]] = g["x"]
        fruit_force[i, :lengths[i]] = g["fruit_force"]

    fruits = [g["fruit"] for g in grasps]
    data = {
        "X": X,
        "lengths": lengths,
        "t": (np.arange(t_max) / cfg["sensor"]["sample_rate_hz"]).astype(np.float32),
        "h": np.array([g["h"] for g in grasps], dtype=np.float32),
        "contact_idx": np.array([g["contact_idx"] for g in grasps], dtype=np.int32),
        "finger_contact_idx": np.array([g["finger_contact_idx"] for g in grasps], dtype=np.int32),
        "both_contact_idx": np.array([g["both_contact_idx"] for g in grasps], dtype=np.int32),
        "hold_start_idx": np.array([g["hold_start_idx"] for g in grasps], dtype=np.int32),
        "peak_fruit_force": np.array([g["peak_fruit_force"] for g in grasps], dtype=np.float32),
        "fruit_force": fruit_force,
        "y": np.array([g["label"] for g in grasps], dtype=np.int8),
        "soft_mask": np.array([g["soft_mask"] for g in grasps], dtype=np.uint8),
        "k_f_true": np.array([g["k_f"] for g in grasps], dtype=np.float32),
        "fruit_width": np.array([f.width for f in fruits], dtype=np.float32),
        "fruit_length": np.array([f.length for f in fruits], dtype=np.float32),
        "fruit_taper": np.array([f.taper for f in fruits], dtype=np.float32),
        "fruit_offset": np.array([f.center for f in fruits], dtype=np.float32),
        "fruit_tilt": np.array([f.tilt for f in fruits], dtype=np.float32),
        "fruit_k_f_base": np.array([g["k_f_base"] for g in grasps], dtype=np.float32),
        "fruit_n_patches": np.array([len(f.patch_radii) for f in fruits], dtype=np.int8),
        "split": split,
        "train_idx": np.flatnonzero(split == 0),
        "val_idx": np.flatnonzero(split == 1),
        "test_idx": np.flatnonzero(split == 2),
        "pin_yz": pin_yz.astype(np.float32),
        "class_names": np.array(cfg["fruit"]["class_names"]),
        "k_s": np.float32(cfg["gripper"]["k_s"]),
        "noise_sigma": np.float32(cfg["sensor"]["noise_sigma_N"]),
        "dt": np.float32(1.0 / cfg["sensor"]["sample_rate_hz"]),
        "config_yaml": np.array(yaml.safe_dump(cfg)),
    }
    if cfg["sensor"]["save_counts"]:
        data["X_counts"] = counts_view(data, cfg)
    return data


def counts_view(data: dict, cfg: dict) -> np.ndarray:
    """Raw-counts version of X (force channels converted, travel channel unchanged)."""
    xc = data["X"].copy()
    xc[..., :-1] = force_to_counts(xc[..., :-1], cfg)
    valid = np.arange(xc.shape[1])[None, :] < data["lengths"][:, None]
    xc[~valid] = 0.0
    return xc


def save_dataset(data: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def load_dataset(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

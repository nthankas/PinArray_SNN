"""Grasp simulation and dataset generation. The dataset keys are listed in README.md."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .contact import closing_profile, contact_travel, pin_response_elastic, pin_response_kelvin_voigt
from .geometry import Fruit, add_soft_patches, pin_grid, sample_fruit
from .sensor import apply_sensor

SPLITS = ("train", "val", "test")


def grasp_is_valid(cfg: dict, h: np.ndarray) -> bool:
    """Both fingers must touch the fruit, and the fingers must not run out of travel."""
    p = len(h) // 2
    if not (np.isfinite(h[:p]).any() and np.isfinite(h[p:]).any()):
        return False
    if cfg["closing"].get("cage_gap_mm"):
        return True
    d_stop = max(np.nanmin(h[:p]), np.nanmin(h[p:])) + cfg["closing"]["extra_travel_mm"]
    return d_stop < cfg["closing"]["open_gap_mm"] / 2.0 - 1.0


def ripeness_class(cfg: dict, k_rel):
    """Class id of a relative firmness (scalar or array). Class 0 is the stiffest."""
    edges = np.asarray(cfg["fruit"]["class_edges_rel"], dtype=float)
    return len(edges) - np.searchsorted(edges, k_rel, side="right")


def sample_firmness(rng: np.random.Generator, cfg: dict) -> float:
    """Fruit base stiffness [N/mm], log-uniform over the configured range."""
    f = cfg["fruit"]
    return float(f["k_f_reference"] * np.exp(rng.uniform(*np.log(f["k_f_range_rel"]))))


def sample_stiffness(rng: np.random.Generator, cfg: dict, k_base: float, fruit: Fruit, pts: np.ndarray):
    """Per-pin flesh stiffness: (k_f [2P], NaN on misses; in_patch [2P] bool)."""
    pv = cfg["fruit"]["point_variation"]
    variation = np.clip(rng.normal(0.0, pv, size=len(pts)), -3 * pv, 3 * pv)
    hit = np.isfinite(pts[:, 0])
    factor, in_patch = fruit.patch_factor(np.nan_to_num(pts))
    k_f = np.where(hit, k_base * (1.0 + variation) * factor, np.nan)
    return k_f, in_patch & hit


def simulate_grasp(cfg: dict, h: np.ndarray, k_f: np.ndarray,
                   rng_noise: np.random.Generator | None = None) -> dict:
    """One closing and hold, given first-touch travels h and stiffnesses k_f.

    The physics runs at closing.sim_rate_hz and the sensor samples it at sensor.sample_rate_hz,
    from pre_contact_s before the first contact. Event indices are the first sensor sample at or
    after the event. Without rng_noise the readings are the noise-free sensed force.
    """
    g, c = cfg["gripper"], cfg["closing"]
    k_s, stroke = float(g["k_s"]), float(g["stroke_mm"])
    fs_sim = float(c["sim_rate_hz"])
    step = max(int(round(fs_sim / cfg["sensor"]["sample_rate_hz"])), 1)
    p = len(h) // 2
    hit = np.isfinite(h)

    h_first = np.array([np.nanmin(h[:p]), np.nanmin(h[p:])])
    d_stop = h_first.max() + c["extra_travel_mm"]
    t, d, hold_start = closing_profile(d_stop, cfg)

    h_sim = np.where(hit, h, np.inf)
    k_sim = np.where(hit, k_f, 1.0)
    closing = d[:hold_start + 1]                      # strictly increasing
    contact_idx = np.searchsorted(closing, h_sim, side="left")
    contact_idx[contact_idx > hold_start] = -1
    finger_idx = np.searchsorted(closing, h_first, side="left")

    # nothing touches before the first contact, so the physics starts at the recording start
    i0 = max(int(finger_idx.min()) - int(round(c["pre_contact_s"] * fs_sim)), 0)
    t, d = t[i0:] - t[i0], d[i0:]
    gap = np.repeat(np.column_stack([d, d]), p, axis=1) - h_sim[None, :]

    visco = cfg["fruit"]["viscoelastic"]
    if visco["enabled"] and visco["tau_s"] > 0:
        x_pin, f_fruit = pin_response_kelvin_voigt(gap, k_sim, k_s, stroke, visco["tau_s"], 1.0 / fs_sim)
    else:
        x_pin, f_fruit = pin_response_elastic(gap, k_sim, k_s, stroke)
    at_stop = f_fruit[hold_start - i0]
    keep = np.arange(0, len(d), step)

    def to_sensor(idx):
        return -(-(idx - i0) // step)

    sensed = k_s * x_pin[keep]
    return {
        "t": t[keep],
        "d": d[keep],
        "force": apply_sensor(sensed, t[keep], cfg, rng_noise) if rng_noise is not None else sensed,
        "force_clean": sensed,
        "f_fruit": f_fruit[keep],
        "fruit_force": np.maximum(f_fruit[keep, :p].sum(axis=1), f_fruit[keep, p:].sum(axis=1)),
        "contact_idx": np.where(contact_idx >= 0, to_sensor(contact_idx), -1),
        "finger_contact_idx": to_sensor(finger_idx),
        "both_contact_idx": int(to_sensor(finger_idx.max())),
        "hold_start_idx": int(to_sensor(hold_start)),
        "peak_fruit_force": float(max(at_stop[:p].sum(), at_stop[p:].sum())),
        "d_both": float(h_first.max()),
        "d_stop": float(d_stop),
    }


def _split_sizes(n: int, fractions) -> list[int]:
    n_val = int(round(n * fractions[1]))
    n_test = int(round(n * fractions[2]))
    return [n - n_val - n_test, n_val, n_test]


def generate_grasp(cfg: dict, index: int, split: str, pin_yz: np.ndarray) -> dict:
    """Grasp number `index`, fully determined by (cfg.seed, index).

    Firmness, geometry, stiffness field and noise come from separate random streams, so the
    ripeness label carries no information about size, shape or pose.
    """
    rng_label, rng_geom, rng_stiff, rng_noise = (np.random.default_rng([int(cfg["seed"]), index, s])
                                                 for s in range(4))
    k_base = sample_firmness(rng_label, cfg)
    label = int(ripeness_class(cfg, k_base / cfg["fruit"]["k_f_reference"]))
    for _ in range(100):                    # reject fruits a finger would miss entirely
        fruit = sample_fruit(rng_geom, cfg, "heldout" if split == "test" else "train")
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


def sensor_part(cfg: dict, data: dict, idx: np.ndarray) -> np.ndarray:
    """Offset, drift and noise in the readings of grasps idx of data, as the sensor settings of cfg would make them
    [n, T, P], zero padded. Both simulators draw them from the grasp's stream 3 and add them to the sensed force, so
    no physics is rerun and MuJoCo datasets work too."""
    out = np.zeros((len(idx), data["X"].shape[1], data["X"].shape[2] - 1), dtype=np.float32)
    for j, i in enumerate(idx):
        n = int(data["lengths"][i])
        out[j, :n] = apply_sensor(np.zeros((n, out.shape[2])), data["t"][:n], cfg,
                                  np.random.default_rng([int(cfg["seed"]), int(i), 3]))
    return out


def generate_dataset(cfg: dict, n_grasps: int | None = None) -> dict:
    """The dataset as a dict of arrays."""
    n = int(n_grasps or cfg["dataset"]["n_grasps"])
    split = np.repeat(np.arange(3), _split_sizes(n, cfg["dataset"]["split_fractions"])).astype(np.int8)
    pin_yz = pin_grid(cfg)
    grasps = []
    for i in range(n):
        g = generate_grasp(cfg, i, SPLITS[split[i]], pin_yz)
        g["x"] = np.column_stack([g.pop("force"), g.pop("d")]).astype(np.float32)
        del g["force_clean"], g["f_fruit"]
        grasps.append(g)

    lengths = np.array([len(g["x"]) for g in grasps], dtype=np.int32)
    t_max = int(lengths.max())
    X = np.zeros((n, t_max, 2 * len(pin_yz) + 1), dtype=np.float32)
    fruit_force = np.zeros((n, t_max), dtype=np.float32)
    for i, g in enumerate(grasps):
        X[i, :lengths[i]] = g["x"]
        fruit_force[i, :lengths[i]] = g["fruit_force"]

    def stack(key, dtype):
        return np.array([g[key] for g in grasps], dtype=dtype)

    fruits = [g["fruit"] for g in grasps]
    return {"X": X, "lengths": lengths, "t": (np.arange(t_max) / cfg["sensor"]["sample_rate_hz"]).astype(np.float32),
            "h": stack("h", np.float32), "contact_idx": stack("contact_idx", np.int32),
            **{k: stack(k, np.int32) for k in ("finger_contact_idx", "both_contact_idx", "hold_start_idx")},
            "peak_fruit_force": stack("peak_fruit_force", np.float32), "fruit_force": fruit_force,
            "y": stack("label", np.int8), "soft_mask": stack("soft_mask", np.uint8), "k_f_true": stack("k_f", np.float32),
            **{f"fruit_{k}": np.array([getattr(f, a) for f in fruits], dtype=np.float32)
               for k, a in (("width", "width"), ("length", "length"), ("taper", "taper"), ("offset", "center"), ("tilt", "tilt"))},
            "fruit_k_f_base": stack("k_f_base", np.float32),
            "fruit_n_patches": np.array([len(f.patch_radii) for f in fruits], dtype=np.int8),
            "split": split, **{f"{s}_idx": np.flatnonzero(split == i) for i, s in enumerate(SPLITS)},
            "pin_yz": pin_yz.astype(np.float32), "class_names": np.array(cfg["fruit"]["class_names"]),
            "k_s": np.float32(cfg["gripper"]["k_s"]), "noise_sigma": np.float32(cfg["sensor"]["noise_sigma_N"]),
            "dt": np.float32(1.0 / cfg["sensor"]["sample_rate_hz"]), "config_yaml": np.array(yaml.safe_dump(cfg))}


def save_dataset(data: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def load_dataset(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

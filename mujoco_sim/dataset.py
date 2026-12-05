"""Dataset generation with the MuJoCo simulator, in the format of sim/dataset.py (keys added: README.md).

Grasp i uses the random streams of sim.dataset.generate_grasp, so for the same seed it is the
same fruit and sensor noise as grasp i of the analytic dataset; only the physics differs. The
arrays are assembled by sim.dataset.generate_dataset itself, its per-grasp function swapped for
a lookup of the MuJoCo results, so the formats cannot drift apart. Training data is cached as
data/mujoco/grasps_seed<k>_<hash of the settings>.npz; the settings are stored in the file and
compared when it is loaded.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import sim.dataset as sim_dataset
from sim.config import ROOT, resolve
from sim.contact import contact_travel
from sim.geometry import add_soft_patches, pin_grid, sample_fruit

from .contact_fruit import ContactFruit, pin_stiffness
from .flex_fruit import run_flex_grasp
from .grasp import run_grasp


def brake_pressure(seed: int, index: int, pressures) -> float:
    """The brake pressure [kPa] of one grasp when mujoco.gripper.brake_pressure_range_kPa is set."""
    return float(np.random.default_rng([int(seed), index, 5]).uniform(*pressures))


def brake_pressures(cfg: dict, data: dict) -> np.ndarray:
    """The brake pressure [kPa] of every grasp of a dataset made with cfg (one pressure per grasp)."""
    g = cfg["mujoco"]["gripper"]
    if g.get("brake_pressure_range_kPa"):
        return np.array([brake_pressure(cfg["seed"], i, g["brake_pressure_range_kPa"]) for i in data["grasp_index"]], dtype=np.float32)
    return np.full(len(data["lengths"]), g["brake_pressure_kPa"], dtype=np.float32)


def generate_grasp(cfg: dict, index: int, split: str, pin_yz: np.ndarray, fruit: str = "rigid") -> dict:
    """Grasp number `index` in MuJoCo, fully determined by (cfg.seed, index)."""
    rng_label, rng_geom, rng_stiff, rng_noise = (np.random.default_rng([int(cfg["seed"]), index, s])
                                                 for s in range(4))
    k_base = sim_dataset.sample_firmness(rng_label, cfg)
    label = int(sim_dataset.ripeness_class(cfg, k_base / cfg["fruit"]["k_f_reference"]))
    for _ in range(100):                    # same rejection rule as the analytic simulator
        shape = sample_fruit(rng_geom, cfg, "heldout" if split == "test" else "train")
        if sim_dataset.grasp_is_valid(cfg, contact_travel(shape, pin_yz, cfg["closing"]["open_gap_mm"])[0]):
            break
    else:
        raise RuntimeError("could not sample a graspable fruit; check the config ranges")
    add_soft_patches(rng_stiff, cfg, shape)
    k_f, in_patch = pin_stiffness(rng_stiff, cfg, k_base, shape, pin_yz)
    speeds = cfg["closing"].get("slow_speed_range_mm_s")
    if speeds:                              # this grasp's closing speed, log-uniform over the range
        cfg = copy.deepcopy(cfg)
        cfg["closing"]["slow_speed_mm_s"] = float(np.exp(np.random.default_rng([int(cfg["seed"]), index, 4]).uniform(
            *np.log(speeds))))
    pressures = cfg["mujoco"]["gripper"].get("brake_pressure_range_kPa")
    if pressures:                           # this grasp's brake pressure, uniform over the range
        cfg = copy.deepcopy(cfg)
        cfg["mujoco"]["gripper"]["brake_pressure_kPa"] = brake_pressure(cfg["seed"], index, pressures)
    if fruit == "rigid":
        grasp = run_grasp(cfg, ContactFruit(cfg, shape, k_f), rng_noise)
    else:
        grasp = run_flex_grasp(cfg, shape, k_f, rng_noise)
    grasp.update(label=label, k_f=k_f, k_f_base=k_base, fruit=shape, soft_mask=in_patch & (grasp["contact_idx"] >= 0))
    return grasp


def _worker(args) -> dict:
    grasp = generate_grasp(*args)
    grasp["force"] = grasp["force"].astype(np.float32)
    grasp["force_clean"] = grasp["f_fruit"] = grasp["pin_slide"] = None     # keeps the parent's memory small
    return grasp


def generate_dataset(cfg: dict, n_grasps: int | None = None, workers: int | None = None,
                     progress: bool = False, fruit: str = "rigid", split: str | None = None) -> dict:
    """The dataset as a dict of arrays. n_grasps is the size of the full dataset, which fixes the
    split of every grasp; with `split` only that split's grasps are simulated and stored."""
    settings = cfg["mujoco"].get("dataset", {})
    n = int(n_grasps or settings["n_grasps"])
    workers = max(int(workers or settings.get("workers", 1)), 1)
    split_of = np.repeat(np.arange(3), sim_dataset._split_sizes(n, cfg["dataset"]["split_fractions"]))
    indices = np.arange(n) if split is None else np.flatnonzero(split_of == sim_dataset.SPLITS.index(split))
    pin_yz = pin_grid(cfg)
    run_cfg = copy.deepcopy(cfg)
    run_cfg["mujoco"]["gripper"]["visual"] = "none"        # nothing is drawn, so skip loading the CAD meshes
    tasks = [(run_cfg, int(i), sim_dataset.SPLITS[split_of[i]], pin_yz, fruit) for i in indices]

    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    results = pool.map(_worker, tasks, chunksize=1 if fruit == "deformable" else 4) if pool else map(_worker, tasks)
    grasps = []
    for i, grasp in enumerate(results):
        grasps.append(grasp)
        if progress and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(tasks)} grasps", flush=True)
    if pool:
        pool.shutdown()
    warnings = sum(g["n_warnings"] for g in grasps)
    if warnings:
        print(f"MuJoCo raised {warnings} warnings; check MUJOCO_LOG.TXT")

    original = sim_dataset.generate_grasp
    sim_dataset.generate_grasp = lambda _cfg, row, _split, _pin_yz: grasps[row]
    try:
        data = sim_dataset.generate_dataset(cfg, len(indices))
    finally:
        sim_dataset.generate_grasp = original
    if split is not None:
        data["split"][:] = sim_dataset.SPLITS.index(split)
        for s, name in enumerate(sim_dataset.SPLITS):
            data[f"{name}_idx"] = np.flatnonzero(data["split"] == s)
    d_measured = np.zeros(data["X"].shape[:2], dtype=np.float32)
    for row, g in enumerate(grasps):
        d_measured[row, :data["lengths"][row]] = g["d_measured"]
    data.update(d_measured=d_measured, h_measured=np.array([g["h_measured"] for g in grasps], dtype=np.float32),
                grasp_index=indices.astype(np.int32), fruit_model=np.array(fruit))
    return data


def write_datasets(cfg: dict, seeds, pattern: str, n=None, workers=None, fruit: str = "rigid", split=None) -> None:
    """Generate and save one dataset per seed ("{seed}" in pattern is replaced) and print what is in it."""
    if len(seeds) > 1 and "{seed}" not in pattern:
        raise SystemExit("with several seeds --out must contain {seed}")
    g = cfg["mujoco"]["gripper"]
    print(f"{fruit} fruit, brake pressure {g['brake_pressure_kPa']} kPa, lock {g['brake_lock_kPa']}, "
          f"slip force {g['slip_force_N']}, split {split or 'all'}")
    for seed in seeds:
        cfg["seed"] = seed
        out = resolve(pattern.replace("{seed}", str(seed)))
        t0 = time.time()
        d = generate_dataset(cfg, n, workers, progress=True, fruit=fruit, split=split)
        t_gen = time.time() - t0
        sim_dataset.save_dataset(d, out)
        names, limit, peak = [str(c) for c in d["class_names"]], cfg["force_budget"]["bruise_threshold_N"], d["peak_fruit_force"]
        print(f"\nseed {seed}: {len(d['y'])} grasps in {t_gen:.1f} s ({t_gen / len(d['y']):.2f} s per grasp) -> {out} "
              f"({out.stat().st_size / 1e6:.1f} MB)\nX shape {d['X'].shape}, grasp length {d['lengths'].min()}-"
              f"{d['lengths'].max()} samples")
        for name in sim_dataset.SPLITS:
            counts = np.bincount(d["y"][d[f"{name}_idx"]], minlength=len(names))
            print(f"  {name:5s}: {len(d[f'{name}_idx']):5d} grasps | " + ", ".join(f"{c} {k}" for c, k in zip(names, counts)))
        print(f"pins touching per grasp: mean {(d['contact_idx'] >= 0).sum(1).mean():.1f}, grasps with a touched soft "
              f"spot: {(d['soft_mask'].sum(1) > 0).mean():.1%}\npeak force on the fruit at the end of closing: median "
              f"{np.median(peak):.2f} N, max {peak.max():.2f} N, over the {limit:g} N bruise threshold in "
              f"{(peak > limit).mean():.1%} of grasps")


def rigid_config(cfg: dict) -> dict:
    """Copy of the merged config without the settings rigid-fruit grasps do not depend on (flex,
    dataset; scripts/train.py takes the size from the root config's dataset.n_grasps)."""
    out = copy.deepcopy(cfg)
    out["mujoco"] = {k: v for k, v in out["mujoco"].items() if k not in ("flex", "dataset")}
    return out


def data_settings(cfg: dict) -> dict:
    """What a cached dataset depends on: the config without the model settings, as plain JSON types."""
    return json.loads(json.dumps({k: v for k, v in cfg.items() if k != "models"}))


def cache_path(cfg: dict) -> Path:
    cfg = rigid_config(cfg)
    digest = hashlib.sha1(json.dumps(data_settings(cfg), sort_keys=True).encode()).hexdigest()[:10]
    return resolve("data/mujoco") / f"grasps_seed{int(cfg['seed'])}_{digest}.npz"


def cached_dataset(cfg: dict, workers: int = 8, log=print) -> tuple[dict, Path]:
    """Training dataset of scripts/train.py on the rigid fruit, from the cache or generated and cached."""
    cfg = rigid_config(cfg)
    wanted = data_settings(cfg)
    path = cache_path(cfg)
    if path.exists():
        data = sim_dataset.load_dataset(path)
        if "settings_json" in data and json.loads(str(data["settings_json"])) == wanted:
            log(f"MuJoCo dataset: {path.relative_to(ROOT)} (cached)")
            return data, path
        log(f"{path} holds other settings; generating it again")
    n = int(cfg["dataset"]["n_grasps"])
    log(f"MuJoCo dataset: generating {n} grasps with {workers} workers")
    t0 = time.time()
    data = generate_dataset(cfg, n, workers, progress=True)
    data["settings_json"] = np.array(json.dumps(wanted, sort_keys=True))
    partial = path.with_name(path.stem + "_partial.npz")
    sim_dataset.save_dataset(data, partial)
    os.replace(partial, path)                   # a run that stops while saving leaves no broken cache file
    log(f"  {n} grasps in {(time.time() - t0) / 60:.1f} min -> {path.relative_to(ROOT)}")
    return data, path

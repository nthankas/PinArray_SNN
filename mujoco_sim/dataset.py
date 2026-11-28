"""Dataset generation with the MuJoCo simulator, in the format of sim/dataset.py.

Grasp number i uses the same random streams as sim.dataset.generate_grasp, so
for the same seed it is the same fruit (size, pose, firmness, soft patches,
per-pin stiffness variation) and the same sensor noise as grasp i of the
analytic dataset; only the physics differs. The fruit is the rigid one
(contact_fruit.py; the training data) or the deformable one (flex_fruit.py;
for test sets only).

Fields that differ in meaning from the analytic dataset, and fields added:
    X[..., -1]   commanded finger travel [mm], as in the analytic dataset (see grasp.py)
    h            commanded travel at each pin's first touch; NaN for pins that never touched
                 during the grasp (analytic: ray-cast travel, NaN only if the ray misses)
    k_f_true     NaN for pins whose tip cannot reach the fruit (analytic: whose centre ray misses)
    d_measured   [N, T]  float32  measured finger travel [mm], zero padded like X
    h_measured   [N, 50] float32  measured finger travel at each pin's first touch [mm]
    grasp_index  [N]     int32    number of the grasp in the full dataset of N_full grasps; it
                                  differs from the row when only one split is generated
    fruit_model  str              "rigid" or "deformable"

The arrays are assembled and saved by sim.dataset itself (generate_dataset,
save_dataset); its per-grasp function is swapped for a lookup of the MuJoCo
results while it runs, so the format cannot drift apart.

Training data for scripts/run_seeds.py comes from cached_dataset: rigid fruit,
dataset.n_grasps of the root config, stored as data/mujoco/grasps_seed<k>_<id>.npz
where <id> is a hash of the settings the grasps depend on. The settings are also
stored in the file (`settings_json`) and compared when it is loaded, so a file
made with other settings is never used.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import sim.dataset as sim_dataset
from sim.config import ROOT, resolve
from sim.contact import contact_travel
from sim.geometry import add_soft_patches, pin_grid, sample_fruit

from .contact_fruit import ContactFruit, pin_stiffness
from .flex_fruit import run_flex_grasp
from .grasp import run_grasp

FRUITS = ("rigid", "deformable")
CACHE_DIR = "data/mujoco"


def generate_grasp(cfg: dict, index: int, split: str, pin_yz: np.ndarray, fruit: str = "rigid") -> dict:
    """Generate grasp number `index` in MuJoCo. Fully determined by (cfg.seed, index)."""
    seed = int(cfg["seed"])
    rng_label, rng_geom, rng_stiff, rng_noise = (np.random.default_rng([seed, index, s]) for s in range(4))
    k_base = sim_dataset.sample_firmness(rng_label, cfg)
    label = int(sim_dataset.ripeness_class(cfg, k_base / cfg["fruit"]["k_f_reference"]))

    ranges_key = "heldout" if split == "test" else "train"
    for _ in range(100):                    # same rejection rule as the analytic simulator
        shape = sample_fruit(rng_geom, cfg, ranges_key)
        h_ray, _ = contact_travel(shape, pin_yz, cfg["closing"]["open_gap_mm"])
        if sim_dataset.grasp_is_valid(cfg, h_ray):
            break
    else:
        raise RuntimeError("could not sample a graspable fruit; check the config ranges")

    add_soft_patches(rng_stiff, cfg, shape)
    k_f, in_patch = pin_stiffness(rng_stiff, cfg, k_base, shape, pin_yz)
    if fruit == "rigid":
        grasp = run_grasp(cfg, ContactFruit(cfg, shape, k_f), rng_noise)
    elif fruit == "deformable":
        grasp = run_flex_grasp(cfg, shape, k_f, rng_noise)
    else:
        raise ValueError(f"unknown fruit: {fruit} (one of {FRUITS})")
    grasp.update(label=label, k_f=k_f, k_f_base=k_base, fruit=shape,
                 soft_mask=in_patch & (grasp["contact_idx"] >= 0))
    return grasp


def _worker(args) -> dict:
    cfg, index, split, pin_yz, fruit = args
    grasp = generate_grasp(cfg, index, split, pin_yz, fruit)
    grasp["force"] = grasp["force"].astype(np.float32)
    # not stored; keeps the parent's memory small
    grasp["force_clean"] = grasp["f_fruit"] = grasp["pin_slide"] = None
    return grasp


@contextmanager
def _grasp_source(fn):
    """Make sim.dataset.generate_dataset take its grasps from `fn` instead of the analytic model."""
    original = sim_dataset.generate_grasp
    sim_dataset.generate_grasp = fn
    try:
        yield
    finally:
        sim_dataset.generate_grasp = original


def generate_dataset(cfg: dict, n_grasps: int | None = None, workers: int | None = None,
                     progress: bool = False, fruit: str = "rigid", split: str | None = None) -> dict:
    """Generate the dataset as a dict of arrays (see sim/dataset.py and the module docstring for the keys).

    n_grasps is the size of the full dataset; it fixes which grasps are train, val and test. With
    `split` ("train", "val" or "test") only that split's grasps are simulated and stored; they are
    the same grasps as in the full dataset (see `grasp_index`).
    """
    if fruit not in FRUITS:
        raise ValueError(f"unknown fruit: {fruit} (one of {FRUITS})")
    settings = cfg["mujoco"]["dataset"] if "dataset" in cfg["mujoco"] else {}
    n = int(n_grasps or settings["n_grasps"])
    workers = max(int(workers or settings.get("workers", 1)), 1)
    sizes = sim_dataset._split_sizes(n, cfg["dataset"]["split_fractions"])
    split_of = np.repeat(np.arange(3), sizes)
    indices = np.arange(n) if split is None else np.flatnonzero(split_of == sim_dataset.SPLITS.index(split))
    if not len(indices):
        raise ValueError(f"a dataset of {n} grasps has no {split} grasps")
    pin_yz = pin_grid(cfg)
    run_cfg = copy.deepcopy(cfg)
    run_cfg["mujoco"]["gripper"]["visual"] = "primitive"   # nothing is drawn, so skip loading the CAD meshes
    tasks = [(run_cfg, int(i), sim_dataset.SPLITS[split_of[i]], pin_yz, fruit) for i in indices]

    grasps, warnings = [], 0
    if workers == 1:
        results = map(_worker, tasks)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_worker, tasks, chunksize=1 if fruit == "deformable" else 4)
    for i, grasp in enumerate(results):
        warnings += grasp["n_warnings"]
        grasps.append(grasp)
        if progress and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(tasks)} grasps", flush=True)
    if workers > 1:
        pool.shutdown()
    if warnings:
        print(f"MuJoCo raised {warnings} warnings; check MUJOCO_LOG.TXT")

    with _grasp_source(lambda _cfg, row, _split, _pin_yz: grasps[row]):
        data = sim_dataset.generate_dataset(cfg, len(indices))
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


def rigid_config(cfg: dict) -> dict:
    """Copy of the merged config with only the MuJoCo settings that grasps on the rigid fruit depend on.

    Drops the deformable fruit's settings (flex) and the generator's (dataset: size, path, workers;
    run_seeds.py takes the size from the root config's dataset.n_grasps).
    """
    out = copy.deepcopy(cfg)
    out["mujoco"] = {k: v for k, v in out["mujoco"].items() if k not in ("flex", "dataset")}
    return out


def data_settings(cfg: dict) -> dict:
    """What a cached dataset depends on: the config without the model settings, as plain JSON types."""
    return json.loads(json.dumps({k: v for k, v in cfg.items() if k != "models"}))


def cache_path(cfg: dict) -> Path:
    """Where the cached training dataset of this config (seed included) lives."""
    cfg = rigid_config(cfg)
    digest = hashlib.sha1(json.dumps(data_settings(cfg), sort_keys=True).encode()).hexdigest()[:10]
    return resolve(CACHE_DIR) / f"grasps_seed{int(cfg['seed'])}_{digest}.npz"


def cached_dataset(cfg: dict, workers: int = 8, log=print) -> tuple[dict, Path]:
    """Training dataset of run_seeds.py on the rigid fruit: loaded from the cache, or generated and cached.

    Returns (data, path). The file is only used if the settings stored in it equal this config's.
    """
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

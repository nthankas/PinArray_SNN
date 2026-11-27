"""Dataset generation with the MuJoCo simulator, in the format of sim/dataset.py.

Grasp number i uses the same random streams as sim.dataset.generate_grasp, so
for the same seed it is the same fruit (size, pose, firmness, soft patches,
per-pin stiffness variation) and the same sensor noise as grasp i of the
analytic dataset; only the physics differs.

Two fields differ in meaning from the analytic dataset:
    h         measured finger travel at each pin's first touch; NaN for pins that never
              touched during the grasp (analytic: ray-cast travel, NaN only if the ray misses)
    k_f_true  NaN for pins whose tip cannot reach the fruit (analytic: whose centre ray misses)

The arrays are assembled and saved by sim.dataset itself (generate_dataset,
save_dataset); its per-grasp function is swapped for a lookup of the MuJoCo
results while it runs, so the format cannot drift apart.
"""
from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Callable

import numpy as np

import sim.dataset as sim_dataset
from sim.contact import contact_travel
from sim.geometry import Fruit, add_soft_patches, pin_grid, sample_fruit

from .contact_fruit import ContactFruit, pin_stiffness
from .grasp import FruitModel, run_grasp

FruitFactory = Callable[[dict, Fruit, np.ndarray], FruitModel]     # (cfg, shape, k_f per pin) -> plug-in


def generate_grasp(cfg: dict, index: int, split: str, pin_yz: np.ndarray,
                   make_fruit: FruitFactory = ContactFruit) -> dict:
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
    grasp = run_grasp(cfg, make_fruit(cfg, shape, k_f), rng_noise)
    grasp.update(label=label, k_f=k_f, k_f_base=k_base, fruit=shape,
                 soft_mask=in_patch & (grasp["contact_idx"] >= 0))
    return grasp


def _worker(args) -> dict:
    cfg, index, split, pin_yz, make_fruit = args
    grasp = generate_grasp(cfg, index, split, pin_yz, make_fruit)
    grasp["force"] = grasp["force"].astype(np.float32)
    grasp["force_clean"] = grasp["f_fruit"] = None          # not stored; keeps the parent's memory small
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
                     progress: bool = False, make_fruit: FruitFactory = ContactFruit) -> dict:
    """Generate the dataset as a dict of arrays (see sim/dataset.py for the keys)."""
    settings = cfg["mujoco"]["dataset"]
    n = int(n_grasps or settings["n_grasps"])
    workers = max(int(workers or settings["workers"]), 1)
    sizes = sim_dataset._split_sizes(n, cfg["dataset"]["split_fractions"])
    split = np.repeat(np.arange(3), sizes)
    pin_yz = pin_grid(cfg)
    run_cfg = copy.deepcopy(cfg)
    run_cfg["mujoco"]["gripper"]["visual"] = "primitive"   # nothing is drawn, so skip loading the CAD meshes
    tasks = [(run_cfg, i, sim_dataset.SPLITS[split[i]], pin_yz, make_fruit) for i in range(n)]

    grasps, warnings = [], 0
    if workers == 1:
        results = map(_worker, tasks)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_worker, tasks, chunksize=4)
    for i, grasp in enumerate(results):
        warnings += grasp["n_warnings"]
        grasps.append(grasp)
        if progress and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n} grasps")
    if workers > 1:
        pool.shutdown()
    if warnings:
        print(f"MuJoCo raised {warnings} warnings; check MUJOCO_LOG.TXT")

    with _grasp_source(lambda _cfg, index, _split, _pin_yz: grasps[index]):
        return sim_dataset.generate_dataset(cfg, n)

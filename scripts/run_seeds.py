#!/usr/bin/env python3
"""Repeat the physics baseline and a learned model over several seeds, and summarise.

    python scripts/run_seeds.py --name 06_snn_example --model snn --seeds 0 1 2
    python scripts/run_seeds.py --name 06_snn_example --model snn --seeds 0 1 2 3 4   (adds seeds 3 and 4)
    python scripts/run_seeds.py --name 07_lstm_mujoco --model lstm --seeds 0 1 2 --sim mujoco

An experiment is one set of settings, kept in outputs/experiments/<name>/. Names are a
two-digit number (a letter is added for variants run together), then a short description:
05c_snn_adlif_nobias. Each seed
generates its own dataset and starts the model from its own random weights, so the spread
covers both the data and the training. The baseline and the model are scored on the same
test grasps for each seed.

--sim picks the simulator that makes the data. analytic (the default): sim/, generated in
memory and not saved. mujoco: mujoco_sim/ with the rigid fruit and the settings of
mujoco_sim/config.yaml (its deformable-fruit and generator sections excepted), with
dataset.n_grasps of the root config and the same seed, so grasp i is the same fruit as in
the analytic dataset. MuJoCo data is slow to make and is cached per seed and settings in
data/mujoco/ (see mujoco_sim/dataset.py: cached_dataset), so the LSTM and the SNN of one
seed train on the same file.

Per seed it writes <name>/<model>_seed<k>.json holding the simulator, the full config (with
the MuJoCo settings under "mujoco"), the code version, the loss history and the results,
so a file can be read on its own later, and the trained weights as <name>/<model>_seed<k>.pt.
Everything printed also goes to <name>/<model>.log. Seeds that already have a file are not
rerun; delete the file to redo one. A name cannot be reused with different settings or
another simulator. Asking only for seeds that are already done just prints the summary again.

scripts/list_experiments.py lists every result file on disk.
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines.physics import peak_force_at, run_baseline, travel_cut_indices  # noqa: E402
from models.train import train_and_evaluate  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import generate_dataset  # noqa: E402

SIMULATORS = ("analytic", "mujoco")

METRICS = (("accuracy", "ripeness accuracy [%]"), ("k_f_median_rel_error", "median firmness error [%]"))


def code_version() -> dict:
    """Commit the code is at, and whether files differ from it. None when git is not available."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "--short", "HEAD"), "uncommitted_changes": None if status is None else bool(status)}


def settings(cfg: dict, simulator: str = "analytic") -> dict:
    """The simulator and the config without the seed: what has to match for two runs to belong to one experiment."""
    return {"simulator": simulator, **{k: v for k, v in cfg.items() if k != "seed"}}


def make_dataset(cfg: dict, simulator: str, log=print, workers: int = 8) -> tuple[dict, str | None]:
    """The dataset one seed trains and is scored on (cfg holds the seed).

    Returns (data, path of the cached file relative to the project, or None for analytic data).
    """
    if simulator == "analytic":
        return generate_dataset(cfg), None
    if simulator != "mujoco":
        raise ValueError(f"unknown simulator: {simulator}")
    from mujoco_sim.dataset import cached_dataset
    data, path = cached_dataset(cfg, workers, log)
    return data, str(path.relative_to(ROOT))


def run_dataset(run: dict, log=print) -> dict:
    """The dataset a saved run was trained on, from its result file."""
    return make_dataset(run["config"], run.get("simulator", "analytic"), log)[0]


def peak_forces(data: dict, fractions) -> list[dict]:
    """True peak force on the fruit up to each travel fraction, per split: mean and 95th percentile [N]."""
    rows = []
    for fraction in fractions:
        force = peak_force_at(data, travel_cut_indices(data, fraction))
        rows.append({"fraction": float(fraction), **{
            s: {"mean": float(force[data[f"{s}_idx"]].mean()), "p95": float(np.percentile(force[data[f"{s}_idx"]], 95))}
            for s in ("train", "val", "test")}})
    return rows


def run_seed(seed: int, kind: str, cfg: dict, simulator: str, workers: int, device: str, log,
             weights_path: Path) -> dict:
    cfg = dict(cfg, seed=seed)
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.time()
    data, data_path = make_dataset(cfg, simulator, log, workers)
    data_minutes = round((time.time() - t0) / 60, 1)
    keep = ("accuracy", "k_f_median_rel_error")
    base = [{"fraction": r["fraction"], **{s: {k: r[s][k] for k in keep} for s in ("train", "val", "test")}}
            for r in run_baseline(data, cfg)]
    model, mean, std, info = train_and_evaluate(kind, data, cfg, device, log)
    torch.save({"state_dict": model.state_dict(), "target_mean": mean, "target_std": std}, weights_path)
    return {
        "model": kind,
        "seed": seed,
        "simulator": simulator,
        "dataset": data_path,
        "started": started,
        "minutes": round((time.time() - t0) / 60, 1),
        "data_minutes": data_minutes,
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
        "code": code_version(),
        "parameters": info["parameters"],
        "best_epoch": info["best_epoch"],
        "best_val": info["best_val"],
        "fractions": [r["fraction"] for r in base],
        "results": {"baseline": base, "model": info["results"]},
        "peak_force_N": peak_forces(data, [r["fraction"] for r in base]),
        "spikes": info.get("spikes"),
        "history": info["history"],
        "config": cfg,
    }


def summarise(runs: list[dict], kind: str, log) -> None:
    fractions = runs[0]["fractions"]
    log(f"\nTest split, {len(runs)} seeds ({', '.join(str(r['seed']) for r in runs)}): mean +- standard deviation")
    for key, title in METRICS:
        log(f"\n{title}")
        log(f"{'travel':>7s} | {'baseline':>13s} | {kind:>13s} | {kind + ' - baseline':>17s} | seeds where {kind} is better")
        for j, f in enumerate(fractions):
            b = 100 * np.array([r["results"]["baseline"][j]["test"][key] for r in runs])
            m = 100 * np.array([r["results"]["model"][j]["test"][key] for r in runs])
            diff = m - b
            better = (diff > 0).sum() if key == "accuracy" else (diff < 0).sum()
            sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0  # noqa: E731
            log(f"{100 * f:6.0f}% | {b.mean():6.1f} +- {sd(b):4.1f} | {m.mean():6.1f} +- {sd(m):4.1f} | "
                f"{diff.mean():+8.1f} +- {sd(diff):4.1f} | {better} of {len(runs)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="experiment name: the folder under outputs/experiments/")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--model", default="lstm", choices=["lstm", "snn", "lstm_spikes"],
                    help="lstm_spikes: the LSTM on the SNN's spike input")
    ap.add_argument("--config", default=None, help="config file (default: config.yaml in the project root)")
    ap.add_argument("--sim", default="analytic", choices=SIMULATORS,
                    help="simulator that makes the data; mujoco: rigid fruit, mujoco_sim/config.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg, workers = load_config(args.config), 1
    if args.sim == "mujoco":
        from mujoco_sim.config import load_config as load_mujoco_config
        from mujoco_sim.dataset import rigid_config
        full = load_mujoco_config(args.config)
        workers = int(full["mujoco"]["dataset"]["workers"])
        cfg = rigid_config(full)
    out_dir = resolve("outputs/experiments") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(out_dir / f"{args.model}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # Before training anything new, check that the experiment's existing files used these settings.
    # With nothing left to train, the summary is printed whatever the current config says.
    if not all((out_dir / f"{args.model}_seed{seed}.json").exists() for seed in args.seeds):
        current = json.loads(json.dumps(settings(cfg, args.sim)))   # json round trip: tuples and lists compare equal
        for path in sorted(out_dir.glob("*_seed*.json")):
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            if settings(run["config"], run.get("simulator", "analytic")) != current:
                raise SystemExit(f"{path} was made with different settings or another simulator than the current "
                                 "config. Use a new --name for a new set of settings.")

    runs = []
    for seed in args.seeds:
        path = out_dir / f"{args.model}_seed{seed}.json"
        if path.exists():
            log(f"seed {seed}: already done ({path.name})")
        else:
            log(f"\n=== {args.name}: {args.model} seed {seed} ===")
            result = {"experiment": args.name,
                      **run_seed(seed, args.model, cfg, args.sim, workers, args.device, log, path.with_suffix(".pt"))}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            log(f"seed {seed} done in {result['minutes']} min")
            torch.cuda.empty_cache()
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    summarise(runs, args.model, log)


if __name__ == "__main__":
    main()

"""Saved experiments: result files and the datasets they were trained on."""
from __future__ import annotations

import json
from pathlib import Path

from models.train import make_dataset


def run_dataset(run: dict) -> dict:
    return make_dataset(run["config"], run.get("simulator", "analytic"))[0]


MODELS = ("lstm", "snn", "lstm_spikes")


def split_spec(spec: str) -> tuple[str, str]:
    """"<experiment>[/<model>]" -> (experiment, model or ""); the experiment may be a subfolder path."""
    name, _, last = spec.rstrip("/").rpartition("/")
    return (name, last) if last in MODELS else (spec.rstrip("/"), "")


def load_runs(experiments, spec: str, seeds=None, weights: bool = False) -> list[dict]:
    """Result files of "<experiment>" (every model) or "<experiment>/<model>", sorted by model and seed,
    each with "weights", the path of its .pt file; weights=True keeps only runs that have one."""
    name, model = split_spec(spec)
    runs = []
    for path in sorted((Path(experiments) / name).glob(f"{model or '*'}_seed*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if (seeds is None or run["seed"] in seeds) and (not weights or path.with_suffix(".pt").exists()):
            runs.append(dict(run, weights=path.with_suffix(".pt")))
    if not runs:
        raise SystemExit(f"no result files {'with weights ' if weights else ''}for {spec} in {experiments}")
    return sorted(runs, key=lambda r: (r["model"], r["seed"]))


def load_pair(experiments, snn: str, lstm: str, seeds=None) -> list[tuple[dict, dict]]:
    """(SNN run, LSTM run) with weights for every seed both experiments have."""
    snn_runs = {r["seed"]: r for r in load_runs(experiments, f"{snn}/snn", seeds, weights=True)}
    lstm_runs = {r["seed"]: r for r in load_runs(experiments, f"{lstm}/lstm", seeds, weights=True)}
    if not set(snn_runs) & set(lstm_runs):
        raise SystemExit("the two experiments have no seed in common")
    return [(snn_runs[s], lstm_runs[s]) for s in sorted(set(snn_runs) & set(lstm_runs))]

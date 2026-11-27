#!/usr/bin/env python3
"""List every result file under outputs/experiments/, one row per file.

    python scripts/list_experiments.py

Prints a short table and writes the full one to outputs/experiments/index.csv: what was
run (experiment, model, seed), when and on which code, the settings that differ between
experiments, and the test accuracy and firmness error at each travel fraction. Columns
for a travel fraction a run did not use are left empty.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.config import resolve  # noqa: E402

# Settings the code used before they became config keys (see EXPERIMENTS.md, experiments 04 and 05).
OLD_DEFAULTS = {"lstm": {"pool": "attention"},
                "snn": {"pool": "mean", "neuron": "lif", "bias": True, "init_rate": None}}


def text(value) -> str:
    """A value as it goes into a table cell: lists space-separated, missing values empty."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(f"{v:g}" for v in value)
    return str(value)


def column(prefix: str, fraction: float) -> str:
    return f"{prefix}_{round(100 * fraction):02d}"


def describe(path: Path) -> dict:
    """One table row for a result file. Keys an older file does not have come out empty."""
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    model = run.get("model", path.stem.split("_seed")[0])
    cfg = run.get("config", {})
    family = "snn" if model == "snn" else "lstm"          # lstm_spikes uses the LSTM's settings
    hp = {**OLD_DEFAULTS[family], **cfg.get("models", {}).get(family, {})}
    code = run.get("code") or {}
    row = {
        "experiment": path.parent.name,
        "model": model,
        "seed": run.get("seed"),
        "date": str(run.get("started", ""))[:10],
        "minutes": run.get("minutes"),
        "parameters": run.get("parameters"),
        "best_epoch": run.get("best_epoch"),
        "best_val": None if run.get("best_val") is None else round(run["best_val"], 4),
        "commit": code.get("commit"),
        "uncommitted_changes": code.get("uncommitted_changes"),
        "converted": "note" in run,                        # converted from the older file format
        "pool": hp.get("pool"),
        "neuron": hp.get("neuron") if family == "snn" else None,
        "bias": hp.get("bias") if family == "snn" else None,
        "init_rate": hp.get("init_rate") if family == "snn" else None,
        "hidden": hp.get("hidden"),
        "epochs": hp.get("epochs"),
        "batch_size": hp.get("batch_size"),
        "lr": hp.get("lr"),
        "travel_fractions": cfg.get("baseline", {}).get("travel_fractions", run.get("fractions")),
        "fraction_weights": cfg.get("models", {}).get("fraction_weights"),
        "file": f"{path.parent.name}/{path.name}",
    }
    if run.get("experiment") not in (None, path.parent.name):
        print(f"warning: {path} says experiment {run['experiment']!r} but is in folder {path.parent.name!r}")
    results = run.get("results", {})
    for prefix, who, key in (("acc", "model", "accuracy"), ("err", "model", "k_f_median_rel_error"),
                             ("base_acc", "baseline", "accuracy")):
        for r in results.get(who, []):
            row[column(prefix, r["fraction"])] = round(100 * r["test"][key], 1)
    return row


def main() -> None:
    folder = resolve("outputs/experiments")
    rows = []
    for path in sorted(folder.glob("[!_]*/*_seed*.json")):
        try:
            rows.append(describe(path))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"warning: skipped {path}: {type(error).__name__}: {error}")
    if not rows:
        raise SystemExit(f"no result files in {folder}")

    fixed = [k for k in rows[0] if not k.startswith(("acc_", "err_", "base_acc_"))]
    prefixes = ("acc", "err", "base_acc")
    per_fraction = sorted({k for row in rows for k in row} - set(fixed),
                          key=lambda k: (prefixes.index(k.rsplit("_", 1)[0]), int(k.rsplit("_", 1)[1])))
    fields = fixed[:-1] + per_fraction + ["file"]

    out = folder / "index.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: text(row.get(k)) for k in fields})

    acc = [k for k in per_fraction if k.startswith("acc_")]
    print("Test accuracy [%] at each travel fraction (acc_05 = 5% of the travel after both-finger contact).")
    print("'*' after the commit: files differed from that commit when the run started.\n")
    head = (f"{'experiment':22s} {'model':11s} {'seed':>4s} {'date':10s} {'min':>6s} {'params':>6s} {'best ep':>7s} "
            f"{'best val':>8s} {'commit':8s} {'pool':9s} {'neuron':6s} {'bias':5s} {'init':>5s} | "
            + " ".join(f"{k[4:] + '%':>5s}" for k in acc))
    print(head)
    print("-" * len(head))
    for row in rows:
        commit = text(row["commit"]) + ("*" if row["uncommitted_changes"] else "")
        print(f"{row['experiment']:22s} {row['model']:11s} {text(row['seed']):>4s} {row['date']:10s} "
              f"{text(row['minutes']):>6s} {text(row['parameters']):>6s} {text(row['best_epoch']):>7s} "
              f"{text(row['best_val']):>8s} {commit:8s} {text(row['pool']):9s} {text(row['neuron']):6s} "
              f"{text(row['bias']):5s} {text(row['init_rate']):>5s} | "
              + " ".join(f"{text(row.get(k)):>5s}" for k in acc))
    print(f"\n{len(rows)} result files in {len({row['experiment'] for row in rows})} experiments. "
          f"All columns (settings, firmness error, baseline accuracy) -> {out}")


if __name__ == "__main__":
    main()

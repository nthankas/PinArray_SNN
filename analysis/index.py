"""One row per result file: what was run, when, on which code, the settings that differ between
experiments, and the test accuracy and firmness error per travel fraction."""
from __future__ import annotations

import json
from pathlib import Path

from analysis.report import save, table

# Settings the code used before they became config keys (EXPERIMENTS.md, experiments 04 and 05).
OLD_DEFAULTS = {"lstm": {"pool": "attention"}, "snn": {"pool": "mean", "neuron": "lif", "bias": True, "init_rate": None}}
PREFIXES = ("acc", "err", "base_acc")


def text(value) -> str:
    return "" if value is None else " ".join(f"{v:g}" for v in value) if isinstance(value, (list, tuple)) else str(value)


def describe(path: Path, root: Path) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    name = path.parent.relative_to(root).as_posix()       # e.g. development/03_matched_equal
    model, cfg, code = run.get("model", path.stem.split("_seed")[0]), run.get("config", {}), run.get("code") or {}
    family = "snn" if model == "snn" else "lstm"          # lstm_spikes uses the LSTM's settings
    hp = {**OLD_DEFAULTS[family], **cfg.get("models", {}).get(family, {})}
    row = {"experiment": name, "model": model, "seed": run.get("seed"), "date": str(run.get("started", ""))[:10],
           **{k: run.get(k) for k in ("minutes", "parameters", "best_epoch")},
           "best_val": None if run.get("best_val") is None else round(run["best_val"], 4),
           "commit": code.get("commit"), "uncommitted_changes": code.get("uncommitted_changes"),
           "converted": "note" in run,                    # converted from the older file format
           "pool": hp.get("pool"), **{k: hp.get(k) if family == "snn" else None for k in ("neuron", "bias", "init_rate")},
           **{k: hp.get(k) for k in ("hidden", "epochs", "batch_size", "lr")},
           "travel_fractions": cfg.get("baseline", {}).get("travel_fractions", run.get("fractions")),
           "fraction_weights": cfg.get("models", {}).get("fraction_weights")}
    for prefix, who, key in (("acc", "model", "accuracy"), ("err", "model", "k_f_median_rel_error"),
                             ("base_acc", "baseline", "accuracy")):
        for r in run.get("results", {}).get(who, []):
            row[f"{prefix}_{round(100 * r['fraction']):02d}"] = round(100 * r["test"][key], 1)
    return row | {"file": f"{name}/{path.name}"}


def index(experiments) -> None:
    root = Path(experiments)
    paths = [p for p in sorted(root.rglob("*_seed*.json")) if not any(part.startswith("_") for part in p.relative_to(root).parts)]
    rows = [describe(p, root) for p in paths]
    if not rows:
        raise SystemExit(f"no result files in {experiments}")
    fixed = [k for k in rows[0] if not k.startswith(tuple(p + "_" for p in PREFIXES))]
    per_fraction = sorted({k for row in rows for k in row} - set(fixed),
                          key=lambda k: (PREFIXES.index(k.rsplit("_", 1)[0]), int(k.rsplit("_", 1)[1])))
    fields = fixed[:-1] + per_fraction + ["file"]
    acc, short = [k for k in per_fraction if k.startswith("acc_")], fixed[:9] + ["pool", "neuron", "bias", "init_rate"]
    print("Test accuracy [%] per travel fraction (acc_05: 5% of the travel after both-finger contact); '*' after the "
          "commit: files differed from it\n" + table(short + acc, [
              [text(row.get(k)) + ("*" if k == "commit" and row["uncommitted_changes"] else "") for k in short + acc]
              for row in rows]))
    save("index.csv", [{k: text(row.get(k)) for k in fields} for row in rows], [str(experiments)])

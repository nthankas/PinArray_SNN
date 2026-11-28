#!/usr/bin/env python3
"""Physics baseline under several force-sensor models and fruit firmness ranges (analytic simulator, no training).

    python scripts/sensor_models.py
    python scripts/sensor_models.py --n 600          # quicker, noisier

Shows how much the result depends on the sensor, whose real values are uncertain. Sensors:
  current assumption    the values in config.yaml (0.5 N/mm pin spring, 10 mm stroke, 0.11 N noise)
  colleague's sensor    best estimate from her workbook: same spring, about 3 mm before the coils
                        bind, noise about 0.04 N (the data allow 0.02 to 0.34 N)
  stiff force sensor    a generic stiffer element (5 N/mm, 3 mm, 0.02 N), like a small load cell
Fruit ranges are per-pin flesh stiffness; the three classes split each range in equal thirds
on a log scale. Nothing is saved except outputs/numbers/sensor_models.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.physics import peak_force_at, run_baseline, travel_cut_indices  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import generate_dataset  # noqa: E402

SENSORS = {
    "current assumption": {"k_s": 0.5, "stroke_mm": 10.0, "noise_sigma_N": 0.11},
    "colleague's sensor": {"k_s": 0.5, "stroke_mm": 3.0, "noise_sigma_N": 0.04},
    "stiff force sensor": {"k_s": 5.0, "stroke_mm": 3.0, "noise_sigma_N": 0.02},
}
FRUITS = {                                            # [lowest, highest] per-pin stiffness [N/mm]
    "current fruit": (0.075, 1.5),
    "strawberry-like": (0.5, 5.0),
}


def configure(base: dict, sensor: dict, fruit: tuple) -> dict:
    """Copy of the config with this sensor and this firmness range (three equal-log-width classes)."""
    cfg = copy.deepcopy(base)
    cfg["gripper"]["k_s"], cfg["gripper"]["stroke_mm"] = sensor["k_s"], sensor["stroke_mm"]
    cfg["sensor"]["noise_sigma_N"] = sensor["noise_sigma_N"]
    ref = cfg["fruit"]["k_f_reference"]
    lo, hi = fruit[0] / ref, fruit[1] / ref
    cfg["fruit"]["k_f_range_rel"] = [lo, hi]
    cfg["fruit"]["class_edges_rel"] = [lo * (hi / lo) ** (1 / 3), lo * (hi / lo) ** (2 / 3)]
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=None, help="grasps per setting (default: dataset.n_grasps)")
    args = ap.parse_args()
    base = load_config(args.config)

    rows = []
    for fruit_name, fruit in FRUITS.items():
        for sensor_name, sensor in SENSORS.items():
            cfg = configure(base, sensor, fruit)
            data = generate_dataset(cfg, args.n)
            results = run_baseline(data, cfg)
            test = data["test_idx"]
            rows.append({
                "fruit": fruit_name, "fruit_N_per_mm": list(fruit), "sensor": sensor_name, **sensor,
                "fractions": [r["fraction"] for r in results],
                "accuracy": [r["test"]["accuracy"] for r in results],
                "k_f_median_rel_error": [r["test"]["k_f_median_rel_error"] for r in results],
                "mean_peak_force_N": [float(peak_force_at(data, travel_cut_indices(data, r["fraction"]))[test].mean())
                                      for r in results],
            })
            del data

    fractions = rows[0]["fractions"]
    print("Physics baseline, test accuracy [%] (mean peak force on the fruit at that point [N])")
    print(f"{'fruit':16s} {'sensor':20s} " + " ".join(f"{100 * f:>11.0f}%" for f in fractions))
    for r in rows:
        cells = " ".join(f"{100 * a:5.1f} ({p:4.1f})" for a, p in zip(r["accuracy"], r["mean_peak_force_N"]))
        print(f"{r['fruit']:16s} {r['sensor']:20s} {cells}")

    out = resolve("outputs/numbers/sensor_models.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print(f"Numbers -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarise a single-channel CapSense log (raw counts vs time) and derive sensor-model numbers.

    python scripts/analyze_sensor_log.py [path/to/log.csv] [--quiet-until 7.4]

Expects the CapSense tuner CSV layout: a "Time" column and a "Raw_*" column.
Prints the sample rate, noise, drift, press amplitudes and how far the signal
fails to return after each release, then converts them to the simulator's
units under the stated assumption that a press is a full pin stroke.
The plot goes to outputs/figures/sensor_log.png.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from sim.config import load_config, resolve  # noqa: E402
from sim.plotstyle import ALERT, INK, MUTED, apply_style, plt  # noqa: E402

DEFAULT_LOG = "data/real/capsense_single_pin_2026-11-09.csv"
C_RAW = "#2a78d6"


def load_log(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    raw_col = next(i for i, name in enumerate(header) if name.startswith("Raw"))
    stamps = [datetime.strptime(r[0], "%Y-%m-%d %H:%M:%S.%f").timestamp() for r in rows[1:] if r and r[0]]
    t = np.array(stamps) - stamps[0]
    x = np.array([float(r[raw_col]) for r in rows[1:] if r and r[0]])
    return t, x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=DEFAULT_LOG)
    ap.add_argument("--quiet-until", type=float, default=7.4,
                    help="seconds of untouched signal at the start of the log (used for noise and drift)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, x = load_log(resolve(args.log))

    # ---- sample rate -----------------------------------------------------------
    dt = np.diff(t)
    print(f"\n{len(x)} samples over {t[-1]:.2f} s")
    print(f"sample rate: mean {(len(x) - 1) / t[-1]:.1f} Hz (interval median {1e3 * np.median(dt):.0f} ms, "
          f"range {1e3 * dt.min():.0f}-{1e3 * dt.max():.0f} ms -> irregular)")

    # ---- noise and drift in the untouched part -----------------------------------
    quiet = t < args.quiet_until
    rest = float(np.median(x[quiet & (t > args.quiet_until / 2)]))
    sigma = float(np.std(np.diff(x[quiet])) / np.sqrt(2))       # robust to slow drift
    resid = x[quiet] - np.polyval(np.polyfit(t[quiet], x[quiet], 2), t[quiet])
    lag1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    early = quiet & (t < 3.0)
    drift_rate = float(np.polyfit(t[early], x[early], 1)[0])
    print(f"\nuntouched signal (first {args.quiet_until:g} s):")
    print(f"  rest level            {rest:9.0f} counts")
    print(f"  peak-to-peak          {x[quiet].max() - x[quiet].min():9.0f} counts (includes drift)")
    print(f"  noise sigma           {sigma:9.1f} counts (sample-to-sample; lag-1 autocorrelation {lag1:+.2f} = white)")
    print(f"  drift, first 3 s      {drift_rate:9.1f} counts/s, then roughly flat")

    # ---- presses ---------------------------------------------------------------
    xs = np.convolve(x, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(xs, prominence=400, distance=10)
    troughs, _ = find_peaks(-xs, prominence=400, distance=10)
    start_levels = np.concatenate([[rest], xs[troughs]])[:len(peaks)]
    amplitude = xs[peaks] - start_levels
    residual = xs[troughs] - rest
    print(f"\n{len(peaks)} presses:")
    print("  peak above the level it started from [counts]: " + ", ".join(f"{a:.0f}" for a in amplitude))
    print("  level after release, above original rest [counts]: " + ", ".join(f"{r:.0f}" for r in residual))
    steps = np.diff(np.concatenate([[0.0], residual]))
    print(f"  -> the signal does not return to rest: per-release step mean {steps.mean():.0f}, "
          f"std {steps.std():.0f} counts")

    # ---- convert to simulator units ------------------------------------------------
    g = cfg["gripper"]
    full_scale_n = g["k_s"] * g["stroke_mm"]
    amp = float(np.median(amplitude))
    gain = amp / full_scale_n
    print(f"\nassuming each press is a full {g['stroke_mm']:g} mm stroke (= {full_scale_n:g} N at k_s = {g['k_s']:g} N/mm), "
          "linear response:")
    print(f"  gain                  {gain:9.0f} counts/N   ({amp / g['stroke_mm']:.0f} counts/mm, median press {amp:.0f} counts)")
    print(f"  noise sigma           {sigma / gain:9.3f} N        ({sigma / (amp / g['stroke_mm']):.2f} mm of pin travel)")
    print(f"  drift (first 3 s)     {drift_rate / gain:9.3f} N/s")
    print(f"  non-return per release{steps.std() / gain:9.2f} N (std), up to {residual.max() / gain:.1f} N accumulated")
    print(f"  signal / noise sigma  {amp / sigma:9.0f}         (signal / peak-to-peak noise "
          f"{amp / (x[quiet].max() - x[quiet].min()):.1f})")

    # ---- plot ------------------------------------------------------------------
    apply_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.6), height_ratios=[2, 1])
    ax1.plot(t, x, color=C_RAW, lw=1.2)
    ax1.axhline(rest, color=MUTED, lw=1.0, ls=":")
    ax1.text(t[-1], rest, "original rest level ", color=MUTED, ha="right", va="bottom", fontsize=9)
    ax1.plot(t[troughs], xs[troughs], "o", color=ALERT, ms=6, mec="white", mew=1.2,
             label="level after release (does not return to rest)")
    ax1.plot(t[peaks], xs[peaks], "o", color=INK, ms=6, mec="white", mew=1.2, label="press peak")
    ax1.set_ylabel("raw counts")
    ax1.set_xlabel("time [s]")
    ax1.set_title(f"Single-pin CapSense log: {len(peaks)} presses")
    ax1.legend(loc="upper left")

    ax2.plot(t[quiet], x[quiet], color=C_RAW, lw=1.0)
    ax2.plot(t[quiet], np.polyval(np.polyfit(t[quiet], x[quiet], 2), t[quiet]), color=INK, lw=1.2, ls="--")
    ax2.set_ylabel("raw counts")
    ax2.set_xlabel("time [s]")
    ax2.set_title(f"Untouched signal: noise sigma {sigma:.0f} counts around a slow drift (dashed)")
    fig.tight_layout()
    out = resolve("outputs/figures/sensor_log.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"\nPlot -> {out}")


if __name__ == "__main__":
    main()

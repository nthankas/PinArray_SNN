#!/usr/bin/env python3
"""Force budget: how far can the fingers close before the fruit bruises?

Quasi-static, noise-free, centred and untilted fruit. "Total force on the
fruit" is the compressive (squeeze) force, i.e. the sum of one finger's pin
forces; the larger of the two fingers is used. Flesh stiffness is absolute
(band * k_f_reference), so sweeping k_s does not change the fruit.

    python scripts/force_budget.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from sim.config import load_config, resolve  # noqa: E402
from sim.contact import contact_travel, pin_response_elastic  # noqa: E402
from sim.dataset import class_bands_rel  # noqa: E402
from sim.geometry import Fruit, pin_grid  # noqa: E402
from sim.plotstyle import ALERT, MUTED, apply_style, class_color, plt  # noqa: E402


def squeeze_force(cfg: dict, width: float, k_f: float, k_s: float, travel: np.ndarray) -> np.ndarray:
    """Total force on the fruit vs finger travel after both-finger contact."""
    fb = cfg["force_budget"]
    pin_yz = pin_grid(cfg)
    p = len(pin_yz)
    fruit = Fruit(width=width, length=fb["length_to_width"] * width, taper=fb["taper"])
    h, _ = contact_travel(fruit, pin_yz, cfg["closing"]["open_gap_mm"])
    d_both = max(np.nanmin(h[:p]), np.nanmin(h[p:]))
    gap = (d_both + travel)[:, None] - np.where(np.isfinite(h), h, np.inf)[None, :]
    _, f = pin_response_elastic(gap, np.full(2 * p, k_f), k_s, cfg["gripper"]["stroke_mm"])
    return np.maximum(f[:, :p].sum(axis=1), f[:, p:].sum(axis=1))


def travel_at(force: np.ndarray, travel: np.ndarray, limit: float) -> float:
    """Travel at which the (monotonic) force first reaches the limit; NaN if never."""
    if force[-1] < limit:
        return float("nan")
    return float(np.interp(limit, force, travel))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    fb, fr = cfg["force_budget"], cfg["fruit"]
    k_s0, limit = cfg["gripper"]["k_s"], fb["bruise_threshold_N"]
    extra = cfg["closing"]["extra_travel_mm"]
    names, widths = fr["class_names"], fb["widths_mm"]
    travel = np.linspace(0.0, fb["max_travel_mm"], 1001)
    bands = class_bands_rel(cfg)
    rel = {n: {"soft end": bands[n][0], "mid": float(np.sqrt(bands[n][0] * bands[n][1])),   # log-uniform: median
               "stiff end": bands[n][1]} for n in names}
    k_abs = lambda n, which: rel[n][which] * fr["k_f_reference"]  # noqa: E731

    apply_style()
    fig_dir, num_dir = resolve("outputs/figures"), resolve("outputs/numbers")
    fig_dir.mkdir(parents=True, exist_ok=True)
    num_dir.mkdir(parents=True, exist_ok=True)
    report = {"k_s": k_s0, "bruise_threshold_N": limit, "configured_extra_travel_mm": extra, "rows": []}

    # ---- 1. force vs travel at the nominal k_s -------------------------------
    print(f"\nForce budget at k_s = {k_s0} N/mm, bruise threshold {limit} N")
    print(f"(travel = per-finger travel after both-finger contact; configured extra travel = {extra} mm)\n")
    print(f"{'class':9s} {'width':>6s} | travel to reach {limit:g} N [mm]          | force at {extra:g} mm [N]")
    print(f"{'':9s} {'[mm]':>6s} | {'soft end':>9s} {'mid':>9s} {'stiff end':>9s} | {'mid':>7s} {'stiff end':>9s}")
    fig, axes = plt.subplots(1, len(widths), figsize=(4.3 * len(widths), 4.0), sharey=True)
    for ax, w in zip(np.atleast_1d(axes), widths):
        for ci, n in enumerate(names):
            curves = {which: squeeze_force(cfg, w, k_abs(n, which), k_s0, travel) for which in rel[n]}
            t_lim = {which: travel_at(c, travel, limit) for which, c in curves.items()}
            f_extra = {which: float(np.interp(extra, travel, c)) for which, c in curves.items()}
            report["rows"].append({"class": n, "width_mm": w, "travel_at_limit_mm": t_lim,
                                   "force_at_extra_travel_N": f_extra})
            print(f"{n:9s} {w:6.1f} | {t_lim['soft end']:9.2f} {t_lim['mid']:9.2f} {t_lim['stiff end']:9.2f} |"
                  f" {f_extra['mid']:7.2f} {f_extra['stiff end']:9.2f}")
            col = class_color(n, ci)
            ax.fill_between(travel, curves["soft end"], curves["stiff end"], color=col, alpha=0.15, lw=0)
            ax.plot(travel, curves["mid"], color=col, label=n)
            if np.isfinite(t_lim["mid"]):
                ax.plot([t_lim["mid"]], [limit], "o", color=col, ms=7, mec="white", mew=1.5, zorder=5)
                above = ci % 2 == 0          # alternate label sides so neighbours never collide
                ax.annotate(f"{t_lim['mid']:.1f} mm", (t_lim["mid"], limit), textcoords="offset points",
                            xytext=(-6, 7) if above else (6, -14), ha="right" if above else "left", fontsize=9)
        ax.axhline(limit, color=ALERT, lw=1.2, ls="--")
        ax.axvline(extra, color=MUTED, lw=1.0, ls=":")
        ax.set_title(f"fruit width {w:g} mm")
        ax.set_xlabel("finger travel after both-finger contact [mm]")
        ax.set_ylim(0, 2.5 * limit)
        ax.set_xlim(0, travel[-1])
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_ylabel("total force on fruit [N]")
    ax0.text(travel[-1] * 0.015, limit, f"bruise threshold {limit:g} N", color=ALERT, ha="left", va="bottom",
             fontsize=9)
    ax0.text(extra, 2.45 * limit, f" configured travel {extra:g} mm", color=MUTED, ha="left", va="top", fontsize=9)
    fig.legend(*ax0.get_legend_handles_labels(), loc="lower center", ncol=len(names), bbox_to_anchor=(0.5, -0.1),
               title="line = mid-band stiffness, shade = whole class band")
    fig.suptitle(f"Force budget at k_s = {k_s0:g} N/mm", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "force_budget.png")
    plt.close(fig)

    # ---- 2. k_s sweep --------------------------------------------------------
    lo, hi, n_pts = fb["k_s_sweep"]
    k_sweep = np.linspace(lo, hi, int(n_pts))
    w_mid = widths[len(widths) // 2]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sweep = {}
    print(f"\nMax allowable travel [mm] before {limit:g} N vs k_s (mid-band stiffness, width {w_mid:g} mm; "
          f"range over widths {min(widths):g}-{max(widths):g} mm in brackets)")
    print(f"{'k_s':>6s} | " + " | ".join(f"{n:^22s}" for n in names))
    for ci, n in enumerate(names):
        per_width = np.array([[travel_at(squeeze_force(cfg, w, k_abs(n, "mid"), k, travel), travel, limit)
                               for k in k_sweep] for w in widths])
        sweep[n] = per_width
        capped = np.where(np.isnan(per_width), fb["max_travel_mm"], per_width)   # for plotting only
        mid = capped[widths.index(w_mid)]
        col = class_color(n, ci)
        ax.fill_between(k_sweep, capped.min(axis=0), capped.max(axis=0), color=col, alpha=0.15, lw=0)
        ax.plot(k_sweep, mid, color=col, marker="o", ms=4, label=n)
    for j, k in enumerate(k_sweep):
        if j % 2 == 0:
            cells = []
            for n in names:
                col = sweep[n][:, j]
                lo, hi = (np.nanmin(col), np.nanmax(col)) if np.isfinite(col).any() else (np.nan, np.nan)
                cells.append(f"{sweep[n][widths.index(w_mid), j]:6.2f} [{lo:5.2f}-{hi:5.2f}]")
            print(f"{k:6.2f} | " + " | ".join(f"{c:^22s}" for c in cells))
    ax.axvline(k_s0, color=MUTED, lw=1.0, ls=":")
    ax.text(k_s0, fb["max_travel_mm"] * 1.04, f" nominal k_s = {k_s0:g}", color=MUTED, va="top", fontsize=9)
    ax.axhline(extra, color=MUTED, lw=1.0, ls=":")
    ax.text(k_sweep[-1], extra * 0.96, f"configured travel {extra:g} mm", color=MUTED, ha="right", va="top",
            fontsize=9)
    ax.set_xlabel("pin spring stiffness k_s [N/mm]")
    ax.set_ylabel(f"max travel before {limit:g} N [mm]")
    ax.set_title(f"Allowable travel vs pin spring stiffness\n(line: width {w_mid:g} mm, shade: "
                 f"{min(widths):g}-{max(widths):g} mm; curves capped at {fb['max_travel_mm']:g} mm)")
    ax.set_ylim(0, fb["max_travel_mm"] * 1.05)
    ax.legend(title="mid-band stiffness", loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "force_budget_ks_sweep.png")
    plt.close(fig)

    report["k_s_sweep"] = {"k_s": k_sweep.tolist(), "widths_mm": widths,
                           "max_travel_mm": {n: np.where(np.isnan(v), None, v).tolist() for n, v in sweep.items()}}
    with open(num_dir / "force_budget.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n(nan = {limit:g} N not reached within {fb['max_travel_mm']:g} mm)")
    print(f"Plots -> {fig_dir / 'force_budget.png'}, {fig_dir / 'force_budget_ks_sweep.png'}")
    print(f"Numbers -> {num_dir / 'force_budget.json'}")


if __name__ == "__main__":
    main()

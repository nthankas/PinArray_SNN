#!/usr/bin/env python3
"""Measure the deformable (flex) fruit with rigid tips: force against dent, and how two tips interact.

    python scripts/mujoco_flex_indent.py                       # default moduli, flat and domed tip
    python scripts/mujoco_flex_indent.py --young 0.1 0.5 --depth 1.5 --h-fine 1.5

Prints the per-pin stiffness for each modulus next to the half-space value
2 E a / (1 - nu^2), then the change in force when a second tip 7.5 mm away is
already pressed in. Saves outputs/mujoco/flex_indent.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mujoco_sim import flex_fruit as ff  # noqa: E402
from mujoco_sim.config import load_config  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.geometry import Fruit  # noqa: E402
from sim.plotstyle import INK, apply_style, plt  # noqa: E402

TIP_COLORS = {"flat": "#2a78d6", "sphere": "#eb6834"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--young", type=float, nargs="+", default=[0.05, 0.3, 1.0], help="Young's moduli [MPa]")
    ap.add_argument("--depth", type=float, default=2.0, help="dent [mm]")
    ap.add_argument("--width", type=float, default=32.5)
    ap.add_argument("--length", type=float, default=37.5)
    ap.add_argument("--h-fine", type=float, default=None, help="mesh spacing under the tip [mm] (default: config)")
    ap.add_argument("--out", default="outputs/mujoco", help="output folder")
    args = ap.parse_args()

    cfg = load_config()
    s = cfg["mujoco"]["flex"]
    radius = 0.5 * cfg["gripper"]["pin_diameter_mm"]
    pitch = cfg["gripper"]["pitch_mm"]
    fruit = Fruit(args.width, args.length, 0.0)            # untapered: the tip meets the surface squarely
    mesh_kw = dict(s["mesh"], pin=s["pin"], core_fraction=s["core_fraction"])
    if args.h_fine:
        mesh_kw["h_fine"] = args.h_fine
    mesh = ff.make_mesh(fruit, **mesh_kw)
    kw = dict(mesh=mesh, radius_mm=radius, timestep_s=1.0 / s["sim_rate_hz"], poisson=s["poisson"],
              material=s["material"], mass_ratio=s["mass_ratio"])
    print(f"fruit {args.width:g} x {args.length:g} mm, {len(mesh.points)} vertices, {len(mesh.tets)} tets, "
          f"material {s['material']}, Poisson {s['poisson']:g}")

    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    print("tip     E [MPa]  half-space  stiffness 0.1-0.5 mm  stiffness 0.3 mm-end  R^2    [N/mm]   s per simulated s")
    for tip in ("flat", "sphere"):
        for young in args.young:
            r = ff.indent(fruit, young, depth_mm=args.depth, tip_shape=tip, **kw)
            k_small, _ = ff.fit_stiffness(r["depth"], r["force"], 0.1, 0.5)
            k_all, r2 = ff.fit_stiffness(r["depth"], r["force"], 0.3)
            print(f"{tip:6s}  {young:6.3f}   {ff.punch_stiffness(young, s['poisson'], radius):8.3f}   {k_small:12.3f}"
                  f"   {k_all:18.3f}      {r2:.4f}          {r['wall_s'] / r['sim_s']:.1f}")
            ax.plot(r["depth"], r["force"] / young, color=TIP_COLORS[tip], lw=1.2)
    d = np.array([0.0, args.depth])
    ax.plot(d, ff.punch_stiffness(1.0, s["poisson"], radius) * d, color=INK, ls=":", lw=1.2)
    ax.set_xlim(-0.2, args.depth)
    ax.set_xlabel("dent [mm]")
    ax.set_ylabel("force / Young's modulus [N/MPa]")
    ax.set_title("One rigid 4 mm tip pressed into the flex fruit")
    ax.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=f"{t} tip") for t, c in TIP_COLORS.items()]
              + [plt.Line2D([], [], color=INK, ls=":", lw=1.2, label="flat punch on a half-space")], loc="upper left")
    out = resolve(args.out) / "flex_indent.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

    young, depth = args.young[len(args.young) // 2], min(args.depth, 1.0)
    a, b = (-pitch / 2.0, 0.0), (pitch / 2.0, 0.0)
    print(f"\ntwo tips {pitch:g} mm apart, both {depth:g} mm deep, E = {young:g} MPa")
    for tip in ("flat", "sphere"):
        alone = ff.indent(fruit, young, yz=a, depth_mm=depth, tip_shape=tip, **kw)
        both = ff.indent(fruit, young, yz=a, others_yz=[b], others_depth_mm=[depth], depth_mm=depth, tip_shape=tip, **kw)
        f_alone = np.interp(depth, alone["depth"], alone["force"])
        f_both = np.interp(depth, both["depth"], both["force"])
        held = both["force_others"][:, 0]
        before = held[both["depth"] < -0.05].mean()
        after = np.interp(depth, both["depth"], held)
        print(f"  {tip:6s} tip: {f_alone:.3f} N alone, {f_both:.3f} N next to a pressed neighbour "
              f"({100 * (f_both / f_alone - 1):+.0f} %); the neighbour's force goes {before:.3f} -> {after:.3f} N "
              f"({100 * (after / before - 1):+.0f} %)")
    print(f"Plot -> {out}")


if __name__ == "__main__":
    main()

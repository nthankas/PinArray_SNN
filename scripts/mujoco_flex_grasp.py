#!/usr/bin/env python3
"""Run one grasp on the deformable (flex) fruit and compare it with the analytic model.

    python scripts/mujoco_flex_grasp.py                           # medium fruit, centred
    python scripts/mujoco_flex_grasp.py --firmness 1.5 --width 38 --offset 0.5 2 -2
    python scripts/mujoco_flex_grasp.py --patch 6 0.3 --frames 4  # soft patch under the left finger, save frames
    python scripts/mujoco_flex_grasp.py --view                    # watch it in the MuJoCo viewer

Offscreen frames need an OpenGL context: set MUJOCO_GL=egl (or osmesa) if the default fails.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mujoco_sim.config import load_config  # noqa: E402
from mujoco_sim.flex_fruit import FlexFruit, flex_run_config  # noqa: E402
from mujoco_sim.grasp import run_grasp  # noqa: E402
from mujoco_sim.view import FrameRecorder, LiveViewer  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.contact import contact_travel  # noqa: E402
from sim.dataset import simulate_grasp  # noqa: E402
from sim.geometry import Fruit, pin_grid  # noqa: E402
from sim.plotstyle import FINGER_COLORS, INK, apply_style, plt  # noqa: E402


def plot_comparison(res: dict, ref: dict, title: str, out: Path) -> None:
    """Sensed force of every touched pin against finger travel: flex fruit (solid), analytic model (dashed)."""
    apply_style()
    n_pins = res["force_clean"].shape[1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for sim, style in ((res, "-"), (ref, "--")):
        end = sim["hold_start_idx"] + 1
        for p in np.flatnonzero(sim["contact_idx"] >= 0):
            finger = "left" if p < n_pins // 2 else "right"
            ax1.plot(sim["d"][:end], sim["force_clean"][:end, p], style, color=FINGER_COLORS[finger], lw=1.0)
        for finger, sl in (("left", slice(0, n_pins // 2)), ("right", slice(n_pins // 2, None))):
            ax2.plot(sim["d"][:end], sim["force_clean"][:end, sl].sum(axis=1), style, color=FINGER_COLORS[finger])
    lo = min(res["d_both"], ref["d_both"]) - 1.0
    for ax, name in ((ax1, "Each pin"), (ax2, "Sum over a finger")):
        ax.set_xlim(lo, None)
        ax.set_xlabel("finger travel [mm]")
        ax.set_ylabel("sensed force [N]")
        ax.set_title(name)
    handles = [plt.Line2D([], [], color=FINGER_COLORS[f], lw=2, label=f"{f} finger") for f in FINGER_COLORS]
    handles += [plt.Line2D([], [], color=INK, lw=1.2, ls=s, label=n) for s, n in (("-", "flex fruit"), ("--", "analytic"))]
    ax1.legend(handles=handles, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to the root config.yaml")
    ap.add_argument("--firmness", type=float, default=0.5, help="fruit stiffness k_f [N/mm]")
    ap.add_argument("--width", type=float, default=32.0, help="max diameter [mm]")
    ap.add_argument("--length", type=float, default=None, help="stem-to-tip length [mm] (default 1.15 x width)")
    ap.add_argument("--taper", type=float, default=0.3)
    ap.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"))
    ap.add_argument("--tilt", type=float, nargs=2, default=[0.0, 0.0], metavar=("ABOUT_X", "ABOUT_Y"), help="[deg]")
    ap.add_argument("--patch", type=float, nargs=2, default=None, metavar=("RADIUS_MM", "FACTOR"),
                    help="soft patch on the side facing the left finger")
    ap.add_argument("--tip", choices=("cylinder", "sphere"), default=None, help="pin tip shape (default: config)")
    ap.add_argument("--squeeze", type=float, default=None,
                    help="finger travel after both fingers touch [mm] (default closing.extra_travel_mm)")
    ap.add_argument("--hold", type=float, default=None, help="hold time after closing stops [s]")
    ap.add_argument("--two-stage", action="store_true",
                    help="sensing spring first, then the pin slides (mujoco_sim/config.yaml, gripper.pin_model)")
    ap.add_argument("--slip-force", type=float, default=None, help="two-stage: force at which a pin slides [N]")
    ap.add_argument("--primitive", action="store_true", help="draw boxes and cylinders instead of the CAD meshes")
    ap.add_argument("--view", action="store_true", help="play the grasp in the MuJoCo viewer")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer playback speed (1 = real time)")
    ap.add_argument("--frames", type=int, default=0, help="save this many rendered frames per view")
    ap.add_argument("--out", default="outputs/mujoco", help="output folder")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.squeeze is not None:
        cfg["closing"]["extra_travel_mm"] = args.squeeze
    if args.hold is not None:
        cfg["closing"]["hold_s"] = args.hold
    if args.two_stage or args.slip_force is not None:
        cfg["mujoco"]["gripper"]["pin_model"] = "two_stage"
        if args.slip_force is not None:
            cfg["mujoco"]["gripper"]["slip_force_N"] = args.slip_force
    if args.primitive:
        cfg["mujoco"]["gripper"]["visual"] = "primitive"
    if args.tip:
        cfg["mujoco"]["gripper"]["tip_shape"] = args.tip
    shape = Fruit(width=args.width, length=args.length or 1.15 * args.width, taper=args.taper,
                  center=args.offset, tilt=np.deg2rad(args.tilt))
    if args.patch:
        shape.patch_centers = np.array([[-shape.radius(0.0), 0.0, 0.0]])
        shape.patch_radii, shape.patch_factors = np.array([args.patch[0]]), np.array([args.patch[1]])

    pin_yz = pin_grid(cfg)
    h_ray, pts = contact_travel(shape, pin_yz, cfg["closing"]["open_gap_mm"])
    factor, _ = shape.patch_factor(np.nan_to_num(pts))
    k_f = np.where(np.isfinite(h_ray), args.firmness * factor, np.nan)
    ref = simulate_grasp(cfg, h_ray, k_f)

    out = resolve(args.out)
    callbacks = []
    if args.view:
        callbacks.append(LiveViewer(args.speed))
    if args.frames:
        c = cfg["closing"]                  # frames from just before the first touch to the end of the hold
        t_touch = (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0 / c["fast_speed_mm_s"] \
            + (np.nanmin(h_ray) - (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0) / c["slow_speed_mm_s"]
        t_stop = t_touch + ref["t"][ref["hold_start_idx"]] - c["pre_contact_s"] + 0.9 * c["hold_s"]
        callbacks.append(FrameRecorder(out, np.linspace(t_touch - 0.5, t_stop, args.frames),
                                       ("close", "oblique"), prefix="flex_grasp"))

    def on_step(model, data):
        for cb in callbacks:
            cb(model, data)

    t0 = time.perf_counter()
    fruit = FlexFruit(cfg, shape, k_f)
    res = run_grasp(flex_run_config(cfg), fruit, None, on_step if callbacks else None)
    wall = time.perf_counter() - t0
    for cb in callbacks:
        if isinstance(cb, LiveViewer):
            print("grasp finished; close the viewer window to continue")
            cb.wait_until_closed()
        cb.close()

    p = res["force_clean"].shape[1] // 2
    end_flex, end_ref = res["force_clean"][res["hold_start_idx"]], ref["force_clean"][ref["hold_start_idx"]]
    print(f"fruit: k_f {args.firmness:g} N/mm -> Young's modulus {fruit.young_mpa * 1e3:.0f} kPa, "
          f"{shape.width:g} x {shape.length:g} mm, {len(fruit.mesh.points)} vertices, {len(fruit.mesh.tets)} tets")
    print(f"simulation: {res['sim_steps']} steps in {wall:.1f} s, {res['n_warnings']} MuJoCo warnings")
    print(f"both fingers touch at travel {res['d_both']:.2f} mm (analytic {ref['d_both']:.2f}), "
          f"closing stops at {res['d_stop']:.2f} mm (analytic {ref['d_stop']:.2f})")
    print("sensed force when closing stops [N]       flex    analytic")
    for f, name in enumerate(("left", "right")):
        sl = slice(f * p, (f + 1) * p)
        print(f"  {name:5s} finger, sum over pins           {end_flex[sl].sum():6.3f}   {end_ref[sl].sum():6.3f}"
              f"     pins touched {int((res['contact_idx'][sl] >= 0).sum())} / {int((ref['contact_idx'][sl] >= 0).sum())}")
    print(f"  largest single pin                      {end_flex.max():6.3f}   {end_ref.max():6.3f}")

    fig_path = out / "flex_grasp_force.png"
    plot_comparison(res, ref, f"Flex fruit against the analytic model: k_f = {args.firmness:g} N/mm, "
                    f"width {shape.width:g} mm", fig_path)
    print(f"Plot -> {fig_path}")
    for cb in callbacks:
        if isinstance(cb, FrameRecorder):
            print("Frames -> " + ", ".join(str(q) for q in cb.saved))


if __name__ == "__main__":
    main()

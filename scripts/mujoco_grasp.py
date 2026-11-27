#!/usr/bin/env python3
"""Run one grasp in the MuJoCo simulator: summary, force plot, optional viewer and frames.

    python scripts/mujoco_grasp.py                               # medium fruit, centred
    python scripts/mujoco_grasp.py --firmness 0.1 --width 38 --offset 0.5 2 -2 --tilt 5 -3
    python scripts/mujoco_grasp.py --view                        # watch it in the MuJoCo viewer
    python scripts/mujoco_grasp.py --frames 3                    # also save rendered frames
    python scripts/mujoco_grasp.py --two-stage --squeeze 9       # sensing spring, then the pins slide in
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mujoco_sim.config import load_config  # noqa: E402
from mujoco_sim.contact_fruit import ContactFruit, pin_stiffness  # noqa: E402
from mujoco_sim.grasp import run_grasp  # noqa: E402
from mujoco_sim.view import FrameRecorder, LiveViewer  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.geometry import Fruit, add_soft_patches, pin_grid  # noqa: E402
from sim.plotstyle import FINGER_COLORS, INK, apply_style, plt  # noqa: E402


def plot_forces(res: dict, title: str, out: Path) -> None:
    """Every touched pin's reading against time, and the true force on the fruit."""
    apply_style()
    n_pins = res["force"].shape[1]
    n_zero = max(int(res["finger_contact_idx"].min()) // 2, 1)
    zeroed = res["force"] - res["force"][:n_zero].mean(axis=0)
    two_stage = bool(res["pin_slide"].any())
    fig, axes = plt.subplots(1, 3 if two_stage else 2, figsize=(15.5 if two_stage else 10.5, 4.0))
    ax1, ax2 = axes[0], axes[1]
    if two_stage:
        for p in np.flatnonzero(res["contact_idx"] >= 0):
            finger = "left" if p < n_pins // 2 else "right"
            axes[2].plot(res["t"], res["pin_slide"][:, p], color=FINGER_COLORS[finger], lw=1.2)
        axes[2].axvline(res["t"][res["hold_start_idx"]], color=INK, lw=1.0, ls=":")
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("pin pushed into the finger [mm]")
        axes[2].set_title("Pin slide (after the sensing spring)")
    for p in np.flatnonzero(res["contact_idx"] >= 0):
        finger = "left" if p < n_pins // 2 else "right"
        ax1.plot(res["t"], zeroed[:, p], color=FINGER_COLORS[finger], lw=0.8, alpha=0.5)
        ax1.plot(res["t"], res["force_clean"][:, p], color=FINGER_COLORS[finger], lw=1.2)
    ax1.axvline(res["t"][res["hold_start_idx"]], color=INK, lw=1.0, ls=":")
    ax1.set_xlabel("time [s]")
    ax1.set_ylabel("pin force [N]")
    ax1.set_title("Pins: sensed force (thick) and reading (thin)")
    handles = [plt.Line2D([], [], color=FINGER_COLORS[f], lw=2, label=f"{f}-finger pins") for f in FINGER_COLORS]
    handles.append(plt.Line2D([], [], color=INK, lw=1, ls=":", label="closing stops"))
    ax1.legend(handles=handles, loc="upper left")

    p = n_pins // 2
    for finger, sl in (("left", slice(0, p)), ("right", slice(p, None))):
        ax2.plot(res["t"], res["f_fruit"][:, sl].sum(axis=1), color=FINGER_COLORS[finger], label=f"{finger} finger")
    ax2.axvline(res["t"][res["hold_start_idx"]], color=INK, lw=1.0, ls=":")
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("total force on the fruit [N]")
    ax2.set_title("True force on the fruit, per finger")
    ax2.legend(loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to the root config.yaml")
    ap.add_argument("--firmness", type=float, default=0.3, help="fruit stiffness k_f [N/mm]")
    ap.add_argument("--width", type=float, default=32.0, help="max diameter [mm]")
    ap.add_argument("--length", type=float, default=None, help="stem-to-tip length [mm] (default 1.15 x width)")
    ap.add_argument("--taper", type=float, default=0.3)
    ap.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                    help="fruit centre [mm]")
    ap.add_argument("--tilt", type=float, nargs=2, default=[0.0, 0.0], metavar=("ABOUT_X", "ABOUT_Y"),
                    help="fruit tilt [deg]")
    ap.add_argument("--seed", type=int, default=0, help="seed of the stiffness variation, soft patches and noise")
    ap.add_argument("--uniform", action="store_true", help="same stiffness under every pin, no soft patches")
    ap.add_argument("--squeeze", type=float, default=None,
                    help="finger travel after both fingers touch [mm] (default closing.extra_travel_mm)")
    ap.add_argument("--hold", type=float, default=None, help="hold time after closing stops [s]")
    ap.add_argument("--two-stage", action="store_true",
                    help="two-stage pins: a short sensing spring, then the pin slides into the finger")
    ap.add_argument("--sense-range", type=float, default=None, help="two-stage: sensing spring range [mm]")
    ap.add_argument("--slip-force", type=float, default=None,
                    help="two-stage: force at which the pin slides [N] (default k_s x sensing range)")
    ap.add_argument("--brake-pressure", type=float, nargs="+", default=None, metavar="KPA",
                    help="two-stage: brake air pressure [kPa]; the slip force then comes from the measured "
                         "table. Pairs 'squeeze_mm kPa ...' change it during closing, e.g. 0 31 2 0")
    ap.add_argument("--brake-lock", type=float, default=None, help="brake pressure once closing has stopped [kPa]")
    ap.add_argument("--no-relaxation", action="store_true", help="keep the brake force at F_move after stopping")
    ap.add_argument("--tip-friction", type=float, default=None,
                    help="friction coefficient between pin tips and fruit (the paper's rubber caps: 0.4)")
    ap.add_argument("--primitive", action="store_true", help="draw boxes and cylinders instead of the CAD meshes")
    ap.add_argument("--view", action="store_true", help="play the grasp in the MuJoCo viewer in real time")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer playback speed (1 = real time)")
    ap.add_argument("--view-seconds", type=float, default=None, help="close the viewer after this long")
    ap.add_argument("--frames", type=int, default=0, help="save this many rendered frames per view")
    ap.add_argument("--out", default="outputs/mujoco", help="output folder")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.squeeze is not None:
        cfg["closing"]["extra_travel_mm"] = args.squeeze
    if args.hold is not None:
        cfg["closing"]["hold_s"] = args.hold
    if args.primitive:
        cfg["mujoco"]["gripper"]["visual"] = "primitive"
    if args.tip_friction is not None:
        cfg["mujoco"]["contact_fruit"]["friction"] = args.tip_friction
    if args.brake_pressure is not None:
        bp = args.brake_pressure
        if len(bp) > 1 and len(bp) % 2:
            ap.error("--brake-pressure takes one pressure or pairs of squeeze_mm kPa")
        cfg["mujoco"]["gripper"]["brake_pressure_kPa"] = bp[0] if len(bp) == 1 else \
            [[bp[i], bp[i + 1]] for i in range(0, len(bp), 2)]
        cfg["mujoco"]["gripper"]["brake_lock_kPa"] = args.brake_lock
        if args.no_relaxation:
            cfg["mujoco"]["gripper"]["brake"]["relaxation"] = False
    if args.two_stage or args.brake_pressure is not None or args.sense_range is not None \
            or args.slip_force is not None:
        cfg["mujoco"]["gripper"]["pin_model"] = "two_stage"
    if args.sense_range is not None:
        cfg["mujoco"]["gripper"]["sense_range_mm"] = args.sense_range
    if args.slip_force is not None:
        cfg["mujoco"]["gripper"]["slip_force_N"] = args.slip_force
    two_stage = cfg["mujoco"]["gripper"]["pin_model"] == "two_stage"
    shape = Fruit(width=args.width, length=args.length or 1.15 * args.width, taper=args.taper,
                  center=args.offset, tilt=np.deg2rad(args.tilt))
    rng_stiff, rng_noise = (np.random.default_rng([args.seed, s]) for s in range(2))
    if args.uniform:
        k_f = np.full(2 * len(pin_grid(cfg)), args.firmness)
    else:
        add_soft_patches(rng_stiff, cfg, shape)
        k_f, _ = pin_stiffness(rng_stiff, cfg, args.firmness, shape, pin_grid(cfg))

    out = resolve(args.out)
    callbacks = []
    if args.view:
        callbacks.append(LiveViewer(args.speed, args.view_seconds))
    if args.frames:
        # the grasp length is not known in advance: spread the frames over the slow zone
        c = cfg["closing"]
        t_fast = (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0 / c["fast_speed_mm_s"]
        t_end = t_fast + (c["slow_zone_gap_mm"] - args.width) / 2.0 / c["slow_speed_mm_s"] + c["extra_travel_mm"]
        callbacks.append(FrameRecorder(out, np.linspace(0.0, t_end, args.frames), ("oblique", "front", "close"),
                                       prefix="grasp"))

    def on_step(model, data):
        for cb in callbacks:
            cb(model, data)

    res = run_grasp(cfg, ContactFruit(cfg, shape, k_f), rng_noise, on_step if callbacks else None)
    for cb in callbacks:
        if isinstance(cb, LiveViewer):
            print("grasp finished; close the viewer window to continue")
            cb.wait_until_closed()
        cb.close()

    p = res["force"].shape[1] // 2
    touched = res["contact_idx"] >= 0
    t = res["t"]
    print(f"fruit: k_f {args.firmness:g} N/mm, {shape.width:g} x {shape.length:g} mm, taper {shape.taper:g}, "
          f"offset {shape.center.tolist()} mm, tilt {np.rad2deg(shape.tilt).round(1).tolist()} deg, "
          f"{len(shape.patch_radii)} soft patches")
    print(f"recording: {len(t)} samples, {t[-1]:.2f} s; {res['sim_steps']} MuJoCo steps, "
          f"{res['n_warnings']} warnings")
    for f, name in enumerate(("left", "right")):
        sl = slice(f * p, (f + 1) * p)
        print(f"  {name:5s} finger: first contact at {t[res['finger_contact_idx'][f]]:.2f} s, "
              f"{int(touched[sl].sum())} pins touched, "
              f"sensed total at the end {res['force_clean'][-1, sl].sum():.3f} N, "
              f"force on the fruit {res['f_fruit'][-1, sl].sum():.3f} N (peak {res['f_fruit'][:, sl].sum(axis=1).max():.3f} N)"
              + (f", pins pushed in up to {res['pin_slide'][-1, sl].max():.2f} mm "
                 f"({int((res['pin_slide'][-1, sl] > 0.1).sum())} slid)" if two_stage else ""))
    print(f"both fingers in contact at {t[res['both_contact_idx']]:.2f} s (travel {res['d_both']:.2f} mm), "
          f"closing stops at {t[res['hold_start_idx']]:.2f} s (travel {res['d_stop']:.2f} mm)")
    print(f"peak force on the fruit {res['peak_fruit_force']:.3f} N, "
          f"largest single-pin sensed force {res['force_clean'].max():.3f} N")

    fig_path = out / "grasp_force.png"
    plot_forces(res, f"MuJoCo grasp: k_f = {args.firmness:g} N/mm, width {shape.width:g} mm", fig_path)
    print(f"Plot -> {fig_path}")
    for cb in callbacks:
        if isinstance(cb, FrameRecorder):
            print("Frames -> " + ", ".join(str(q) for q in cb.saved))


if __name__ == "__main__":
    main()

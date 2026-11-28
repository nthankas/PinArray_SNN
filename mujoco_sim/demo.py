"""One grasp in MuJoCo to look at (scripts/simulate.py grasp): summary, force plot, viewer, frames.

The deformable fruit's grasp is drawn against the analytic model's grasp of the same fruit.
"""
from __future__ import annotations

import time

import numpy as np

from sim.config import resolve
from sim.contact import contact_travel
from sim.dataset import simulate_grasp
from sim.geometry import Fruit, add_soft_patches, pin_grid
from sim.plotstyle import FINGER_COLORS, INK, apply_style, plt

from .contact_fruit import ContactFruit, pin_stiffness
from .flex_fruit import FlexFruit, flex_run_config
from .grasp import run_grasp
from .view import FrameRecorder, LiveViewer

OUT = resolve("outputs/demo")
FINGERS = (("left", slice(0, 25)), ("right", slice(25, None)))


def colour(pin: int) -> str:
    return FINGER_COLORS["left" if pin < 25 else "right"]


def plot(res: dict, ref: dict | None, title: str, name: str) -> None:
    """Rigid: readings, true force on the fruit and pin slides against time. Deformable: sensed force
    per pin and per finger against travel, flex fruit (solid) and analytic model (dashed)."""
    apply_style()
    fig, axes = plt.subplots(1, 3 if ref is None else 2, figsize=(15.5, 4.0) if ref is None else (10.5, 4.0))
    lines = [plt.Line2D([], [], color=FINGER_COLORS[f], lw=2, label=f"{f} finger") for f in FINGER_COLORS]
    if ref is None:
        t, stop = res["t"], res["t"][res["hold_start_idx"]]
        zeroed = res["force"] - res["force"][:max(int(res["finger_contact_idx"].min()) // 2, 1)].mean(axis=0)
        for p in np.flatnonzero(res["contact_idx"] >= 0):
            axes[0].plot(t, zeroed[:, p], color=colour(p), lw=0.8, alpha=0.5)
            axes[0].plot(t, res["force_clean"][:, p], color=colour(p), lw=1.2)
            axes[2].plot(t, res["pin_slide"][:, p], color=colour(p), lw=1.2)
        for finger, sl in FINGERS:
            axes[1].plot(t, res["f_fruit"][:, sl].sum(axis=1), color=FINGER_COLORS[finger])
        for ax, ylabel, name_ in zip(axes, ("pin force [N]", "total force on the fruit [N]", "pin pushed into the finger [mm]"),
                                     ("Pins: sensed force (thick) and reading (thin)", "True force on the fruit, per finger",
                                      "Pin slide (after the tip spring)")):
            ax.axvline(stop, color=INK, lw=1.0, ls=":")
            ax.set(xlabel="time [s]", ylabel=ylabel, title=name_)
        lines.append(plt.Line2D([], [], color=INK, lw=1, ls=":", label="closing stops"))
    else:
        for sim, style in ((res, "-"), (ref, "--")):
            end = sim["hold_start_idx"] + 1
            for p in np.flatnonzero(sim["contact_idx"] >= 0):
                axes[0].plot(sim["d"][:end], sim["force_clean"][:end, p], style, color=colour(p), lw=1.0)
            for finger, sl in FINGERS:
                axes[1].plot(sim["d"][:end], sim["force_clean"][:end, sl].sum(axis=1), style, color=FINGER_COLORS[finger])
        for ax, name_ in zip(axes, ("Each pin", "Sum over a finger")):
            ax.set(xlim=(min(res["d_both"], ref["d_both"]) - 1.0, None), xlabel="finger travel [mm]", ylabel="sensed force [N]",
                   title=name_)
        lines += [plt.Line2D([], [], color=INK, lw=1.2, ls=s, label=n) for s, n in (("-", "flex fruit"), ("--", "analytic"))]
    axes[0].legend(handles=lines, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"Plot -> {OUT / name}")


def grasp(cfg: dict, args) -> None:
    """One grasp on the fruit given by the options of scripts/simulate.py grasp."""
    rigid = args.fruit == "rigid"
    firmness = args.firmness if args.firmness is not None else (0.3 if rigid else 0.5)
    shape = Fruit(width=args.width, length=1.15 * args.width, taper=0.3, center=args.offset, tilt=np.deg2rad(args.tilt))
    c, ref, rng_noise = cfg["closing"], None, None
    d_fast = (c["open_gap_mm"] - c["slow_zone_gap_mm"]) / 2.0
    if rigid:
        rng_stiff, rng_noise = (np.random.default_rng([args.seed, s]) for s in range(2))
        if args.uniform:
            k_f = np.full(2 * len(pin_grid(cfg)), firmness)
        else:
            add_soft_patches(rng_stiff, cfg, shape)
            k_f, _ = pin_stiffness(rng_stiff, cfg, firmness, shape, pin_grid(cfg))
        # the grasp length is not known in advance: spread the frames over the slow zone
        times = np.linspace(0.0, d_fast / c["fast_speed_mm_s"] + (c["slow_zone_gap_mm"] - args.width) / 2.0 / c["slow_speed_mm_s"]
                            + c["extra_travel_mm"], args.frames)
        views, fruit, run_cfg = ("oblique", "front", "close"), ContactFruit(cfg, shape, k_f), cfg
    else:
        if args.patch:          # one soft patch on the side facing the left finger
            shape.patch_centers = np.array([[-shape.radius(0.0), 0.0, 0.0]])
            shape.patch_radii, shape.patch_factors = np.array([args.patch[0]]), np.array([args.patch[1]])
        h_ray, pts = contact_travel(shape, pin_grid(cfg), c["open_gap_mm"])
        k_f = np.where(np.isfinite(h_ray), firmness * shape.patch_factor(np.nan_to_num(pts))[0], np.nan)
        ref = simulate_grasp(cfg, h_ray, k_f)
        # frames from just before the first touch to the end of the hold
        t_touch = d_fast / c["fast_speed_mm_s"] + (np.nanmin(h_ray) - d_fast) / c["slow_speed_mm_s"]
        times = np.linspace(t_touch - 0.5, t_touch + ref["t"][ref["hold_start_idx"]] - c["pre_contact_s"] + 0.9 * c["hold_s"],
                            args.frames)
        t0, views = time.perf_counter(), ("close", "oblique")
        fruit, run_cfg = FlexFruit(cfg, shape, k_f), flex_run_config(cfg)
    callbacks = [LiveViewer(args.speed, args.view_seconds)] if args.view else []
    callbacks += [FrameRecorder(OUT, times, views, prefix=f"grasp_{args.fruit}")] if args.frames else []
    res = run_grasp(run_cfg, fruit, rng_noise, (lambda m, d: [cb(m, d) for cb in callbacks]) if callbacks else None)
    for cb in callbacks:
        if isinstance(cb, LiveViewer):
            print("grasp finished; close the viewer window to continue")
            cb.wait_until_closed()
        cb.close()

    t, stop, touched = res["t"], res["hold_start_idx"], res["contact_idx"] >= 0
    if rigid:
        print(f"fruit: k_f {firmness:g} N/mm, {shape.width:g} x {shape.length:g} mm, taper {shape.taper:g}, offset "
              f"{shape.center.tolist()} mm, tilt {np.rad2deg(shape.tilt).round(1).tolist()} deg, {len(shape.patch_radii)} soft patches")
        print(f"recording: {len(t)} samples, {t[-1]:.2f} s; {res['sim_steps']} MuJoCo steps, {res['n_warnings']} warnings")
        for f, (name, sl) in enumerate(FINGERS):
            print(f"  {name:5s} finger: first contact at {t[res['finger_contact_idx'][f]]:.2f} s, {int(touched[sl].sum())} pins "
                  f"touched, sensed total at the end {res['force_clean'][-1, sl].sum():.3f} N, force on the fruit "
                  f"{res['f_fruit'][-1, sl].sum():.3f} N (peak {res['f_fruit'][:, sl].sum(axis=1).max():.3f} N), pins pushed "
                  f"in up to {res['pin_slide'][-1, sl].max():.2f} mm ({int((res['pin_slide'][-1, sl] > 0.1).sum())} slid)")
        print(f"both fingers in contact at {t[res['both_contact_idx']]:.2f} s (travel {res['d_both']:.2f} mm), closing stops "
              f"at {t[stop]:.2f} s (travel {res['d_stop']:.2f} mm)\npeak force on the fruit {res['peak_fruit_force']:.3f} N, "
              f"largest single-pin sensed force {res['force_clean'].max():.3f} N")
    else:
        end, end_ref = res["force_clean"][stop], ref["force_clean"][ref["hold_start_idx"]]
        print(f"fruit: k_f {firmness:g} N/mm -> Young's modulus {fruit.young_mpa * 1e3:.0f} kPa, {shape.width:g} x "
              f"{shape.length:g} mm, {len(fruit.mesh.points)} vertices, {len(fruit.mesh.tets)} tets\nsimulation: "
              f"{res['sim_steps']} steps in {time.perf_counter() - t0:.1f} s, {res['n_warnings']} MuJoCo warnings")
        print(f"both fingers touch at travel {res['d_both']:.2f} mm (analytic {ref['d_both']:.2f}), closing stops at "
              f"{res['d_stop']:.2f} mm (analytic {ref['d_stop']:.2f})\nsensed force when closing stops [N]       flex    analytic")
        for name, sl in FINGERS:
            print(f"  {name:5s} finger, sum over pins           {end[sl].sum():6.3f}   {end_ref[sl].sum():6.3f}"
                  f"     pins touched {int(touched[sl].sum())} / {int((ref['contact_idx'][sl] >= 0).sum())}")
        print(f"  largest single pin                      {end.max():6.3f}   {end_ref.max():6.3f}")
    plot(res, ref, f"MuJoCo grasp, {args.fruit} fruit: k_f = {firmness:g} N/mm, width {shape.width:g} mm",
         f"grasp_{args.fruit}_force.png")
    for cb in callbacks:
        if isinstance(cb, FrameRecorder):
            print("Frames -> " + ", ".join(str(q) for q in cb.saved))

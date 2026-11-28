"""The brake test of the gripper paper in simulation (Huh et al., IEEE RA-L 2026, Fig. 6).

One finger closes at constant speed until its pins have been pushed 10 mm against a rigid plate,
then stops; the force on the plate is recorded. The pins also carry the tip spring, which the
paper's pins did not have.
"""
from __future__ import annotations

import copy

import mujoco
import numpy as np

from sim.config import resolve
from sim.plotstyle import INK, apply_style, plt

from .contact_fruit import contact_solref
from .grasp import build_model, pin_contact_forces
from .gripper import MM

SINGLE_KPA = [4.0, 11.0, 17.0, 24.0, 31.0, 37.0, 44.0, 51.0, 57.0]      # Fig. 6b, one pin at 5 mm/s
# Fig. 6d, all 25 pins at 10 mm/s, read off the figure (10.9 px per N): kPa -> (plateau, after stopping) [N]
ARRAY_PAPER = {4.0: (0.28, 0.27), 11.0: (4.46, 2.07), 17.0: (12.65, 6.35), 24.0: (15.9, 9.7)}
PUSH_MM, CENTRE, GAP_MM = 10.0, 12, 1.0
PLATE_STIFFNESS = 20.0       # [N/mm] per pin: rigid next to the pin spring


class Plate:
    """Fruit plug-in: a rigid plate GAP_MM in front of the left finger, touched by the given pins."""

    def __init__(self, pins):
        self.pins = list(pins)

    def add_to_spec(self, spec: mujoco.MjSpec, gripper) -> None:
        body = spec.worldbody.add_body(name="plate", pos=[(-gripper.open_gap / 2.0 + GAP_MM) * MM + 0.01, 0.0, 0.0])
        body.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.03, 0.03], contype=0, conaffinity=0)
        for p in self.pins:
            pair = spec.add_pair(name=f"plate_{p}", geomname1=gripper.tip_geoms[p], geomname2="plate")
            pair.condim, pair.solimp = 1, [0.95, 0.95, 0.001, 0.5, 2.0]

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, gripper) -> None:
        for p in self.pins:
            stiffness, damping = contact_solref(PLATE_STIFFNESS, 0.003, 0.95, model.body_invweight0[gripper.pin_bodies[p], 0])
            model.pair_solref[model.pair(f"plate_{p}").id] = [-stiffness, -damping]


def push(cfg: dict, pressure: float, pins, speed: float, hold_s: float = 3.0) -> dict:
    """Push the pins PUSH_MM into the plate at `speed` [mm/s], stop and hold: push [mm], time since
    stopping [s] (negative while closing), force on the plate [N], the middle pin's slide [mm]."""
    cfg = copy.deepcopy(cfg)
    cfg["mujoco"]["gripper"].update(visual="none", brake_pressure_kPa=pressure)
    model, data, gripper = build_model(cfg, Plate(pins))
    dt = model.opt.timestep
    n_close = int(round((GAP_MM + PUSH_MM) / speed / dt))
    rows = []
    for i in range(n_close + int(round(hold_s / dt))):
        data.ctrl[gripper.actuators[0]] = speed * dt * min(i + 1, n_close) * MM
        gripper.step_brake(model, data, dt, holding=i >= n_close)
        mujoco.mj_step(model, data)
        rows.append((data.qpos[gripper.finger_qpos[0]] / MM - GAP_MM, (i + 1 - n_close) * dt,
                     pin_contact_forces(model, data, gripper).sum(), data.qpos[gripper.carrier_qpos[pins[len(pins) // 2]]] / MM))
    r = np.array(rows)
    closing = r[:, 1] <= 0
    return {"push": r[:, 0], "t_stop": r[:, 1], "force": r[:, 2], "slide": r[:, 3], "closing": closing,
            "plateau": float(r[closing & (r[:, 0] > 5.0), 2].mean()), "warnings": int(sum(w.number for w in data.warning))}


def brake_test(cfg: dict) -> None:
    table = cfg["mujoco"]["gripper"]["brake"]["table"]
    paper = {kpa: tuple(np.interp(kpa, table["pressure_kPa"], table[k]) for k in ("f_move_N", "f_stop_N")) for kpa in SINGLE_KPA}
    runs = {"single": {kpa: push(cfg, kpa, [CENTRE], 5.0) for kpa in SINGLE_KPA},
            "array": {kpa: push(cfg, kpa, list(range(25)), 10.0) for kpa in ARRAY_PAPER}}
    for name, title, ref in (("single", "Single pin at 5 mm/s (paper: Fig. 6b)", paper),
                             ("array", "All 25 pins at 10 mm/s (paper: Fig. 6d)", ARRAY_PAPER)):
        print(f"\n{title}\n   kPa | plateau sim / paper [N] | peak sim [N] | 3 s after stopping sim / paper [N] | pin slide [mm]")
        for kpa, r in runs[name].items():
            print(f"  {kpa:4.0f} | {r['plateau']:7.3f} / {ref[kpa][0]:5.2f}        | {r['force'].max():7.3f}      |"
                  f" {r['force'][-1]:7.3f} / {ref[kpa][1]:5.2f}                   | {r['slide'][-1]:6.2f}")
    print(f"warnings: {sum(r['warnings'] for group in runs.values() for r in group.values())}")

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    stop_x = PUSH_MM + 3.0                                   # where "after stopping" is drawn, as in the paper
    for ax, (name, title, ref) in zip(axes, (("single", "Single pin, 5 mm/s (paper: Fig. 6b)", paper),
                                             ("array", "All 25 pins, 10 mm/s (paper: Fig. 6d)", ARRAY_PAPER))):
        for (kpa, r), colour in zip(runs[name].items(), plt.cm.viridis(np.linspace(0.92, 0.0, len(runs[name])))):
            ax.plot(r["push"][r["closing"]], r["force"][r["closing"]], color=colour, lw=1.6, label=f"{kpa:g} kPa")
            ax.plot(PUSH_MM + r["t_stop"][~r["closing"]], r["force"][~r["closing"]], color=colour, lw=1.6, ls=":")
            ax.plot([5.0, PUSH_MM], [ref[kpa][0]] * 2, color=INK, lw=0.9, ls="--")
            ax.plot(stop_x, ref[kpa][1], marker="o", ms=5, mfc="none", color=INK, ls="none")
        ax.axvspan(PUSH_MM, stop_x + 0.3, color="#e4e3df", zorder=0)
        ax.set(xlim=(-0.5, stop_x + 0.3), xlabel="push distance [mm]", ylabel="force on the plate [N]", title=title)
        ax.set_ylim(top=1.45 * ax.get_ylim()[1])             # room for the legend
        ax.set_xticks([0, 5, 10, stop_x], ["0", "5", "10", "3 s after\nstopping"])
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=INK, lw=0.9, ls="--"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="none")]
    axes[0].legend(handles[::-1], (labels + ["paper: plateau while moving", "paper: after stopping"])[::-1], loc="upper left",
                   fontsize=8, ncol=2)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Brake test: simulated pins (lines; dotted = time after stopping, 1 mm per second) against the paper's levels",
                 fontsize=11)
    fig.tight_layout()
    path = resolve("outputs/demo/brake_test.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"\nPlot -> {path}")

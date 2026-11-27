#!/usr/bin/env python3
"""Repeat the brake test of the gripper paper in simulation: pins pushed against a rigid plate.

One finger closes at constant speed until the pins have been pushed 10 mm against a flat
rigid plate, then stops; the force on the plate is recorded (Huh et al., IEEE RA-L 2026,
Fig. 6). The simulated pins are the two-stage pins with the brake model of
mujoco_sim/gripper.py, so they also carry the sensing spring, which the pins of the paper
did not have.

    python scripts/mujoco_brake_test.py          # table + outputs/mujoco/brake/brake_test.png
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from mujoco_sim.config import load_config  # noqa: E402
from mujoco_sim.contact_fruit import contact_solref  # noqa: E402
from mujoco_sim.grasp import build_model, pin_contact_forces  # noqa: E402
from mujoco_sim.gripper import MM  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.plotstyle import INK, apply_style, plt  # noqa: E402

SINGLE_KPA = [4.0, 11.0, 17.0, 24.0, 31.0, 37.0, 44.0, 51.0, 57.0]      # Fig. 6b, 5 mm/s
# Fig. 6d, all 25 pins at 10 mm/s, read off the figure (10.9 px per N): kPa -> (plateau, after stopping) [N]
ARRAY_PAPER = {4.0: (0.28, 0.27), 11.0: (4.46, 2.07), 17.0: (12.65, 6.35), 24.0: (15.9, 9.7)}
PUSH_MM = 10.0
CENTRE = 12
PLATE_STIFFNESS = 20.0       # [N/mm] per pin: rigid next to the pin spring


class Plate:
    """Fruit plug-in: a rigid plate in front of the left finger, touched by the given pins."""

    def __init__(self, cfg: dict, pins, gap: float = 1.0):
        self.cfg, self.pins, self.gap = cfg, list(pins), gap

    def add_to_spec(self, spec: mujoco.MjSpec, gripper) -> None:
        face = (-gripper.open_gap / 2.0 + self.gap) * MM
        body = spec.worldbody.add_body(name="plate", pos=[face + 0.01, 0.0, 0.0])
        body.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.03, 0.03],
                      rgba=[0.6, 0.6, 0.65, 1.0], contype=0, conaffinity=0)
        for p in self.pins:
            pair = spec.add_pair(name=f"plate_{p}", geomname1=gripper.tip_geoms[p], geomname2="plate")
            pair.condim = 1
            pair.solimp = [0.95, 0.95, 0.001, 0.5, 2.0]

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, gripper) -> None:
        for p in self.pins:
            stiffness, damping = contact_solref(PLATE_STIFFNESS, 0.003, 0.95,
                                                model.body_invweight0[gripper.pin_bodies[p], 0])
            model.pair_solref[model.pair(f"plate_{p}").id] = [-stiffness, -damping]


def push(cfg: dict, pressure: float, pins, speed: float, hold_s: float = 3.0) -> dict:
    """Push the pins `PUSH_MM` into the plate at `speed` [mm/s], stop and hold.

    Returns push distance [mm], time since stopping [s] (negative while closing), total force on
    the plate [N], sensed force (sum of the spring forces) [N] and the centre pin's slide [mm].
    """
    cfg = copy.deepcopy(cfg)
    cfg["mujoco"]["gripper"].update(pin_model="two_stage", visual="primitive", brake_pressure_kPa=pressure)
    plate = Plate(cfg, pins)
    model, data, gripper = build_model(cfg, plate)
    dt = model.opt.timestep
    n_close = int(round((plate.gap + PUSH_MM) / speed / dt))
    rows = []
    for i in range(n_close + int(round(hold_s / dt))):
        travel = speed * dt * min(i + 1, n_close)
        data.ctrl[gripper.actuators[0]] = travel * MM
        gripper.step_brake(model, data, dt, holding=i >= n_close)
        mujoco.mj_step(model, data)
        rows.append((data.qpos[gripper.finger_qpos[0]] / MM - plate.gap, (i + 1 - n_close) * dt,
                     pin_contact_forces(model, data, gripper).sum(),
                     gripper.k_s * data.qpos[gripper.pin_qpos[pins]].sum() / MM,
                     data.qpos[gripper.carrier_qpos[pins[len(pins) // 2]]] / MM))
    r = np.array(rows)
    return {"push": r[:, 0], "t_stop": r[:, 1], "force": r[:, 2], "sensed": r[:, 3], "slide": r[:, 4],
            "warnings": int(sum(w.number for w in data.warning))}


def summary(run: dict) -> tuple[float, float, float]:
    """(mean force between 5 and 10 mm of push, peak force, force 3 s after stopping)."""
    closing = run["t_stop"] <= 0
    plateau = run["force"][closing & (run["push"] > 5.0)].mean()
    return float(plateau), float(run["force"].max()), float(run["force"][-1])


def plot(single: dict, array: dict, table: dict, out: Path) -> None:
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    stop_x = PUSH_MM + 3.0                                   # where "after stopping" is drawn, as in the paper

    def draw(ax, run, colour, label):
        closing = run["t_stop"] <= 0
        ax.plot(run["push"][closing], run["force"][closing], color=colour, lw=1.6, label=label)
        ax.plot(PUSH_MM + run["t_stop"][~closing], run["force"][~closing], color=colour, lw=1.6, ls=":")

    colours = plt.cm.viridis(np.linspace(0.92, 0.0, len(single)))
    for (kpa, run), colour in zip(single.items(), colours):
        draw(ax1, run, colour, f"{kpa:g} kPa")
        f_move = np.interp(kpa, table["pressure_kPa"], table["f_move_N"])
        f_stop = np.interp(kpa, table["pressure_kPa"], table["f_stop_N"])
        ax1.plot([5.0, PUSH_MM], [f_move, f_move], color=INK, lw=0.9, ls="--")
        ax1.plot(stop_x, f_stop, marker="o", ms=5, mfc="none", color=INK, ls="none")
    ax1.set_title("Single pin, 5 mm/s (paper: Fig. 6b)")
    colours = plt.cm.viridis(np.linspace(0.92, 0.0, len(array)))
    for (kpa, run), colour in zip(array.items(), colours):
        draw(ax2, run, colour, f"{kpa:g} kPa")
        ax2.plot([5.0, PUSH_MM], [ARRAY_PAPER[kpa][0]] * 2, color=INK, lw=0.9, ls="--")
        ax2.plot(stop_x, ARRAY_PAPER[kpa][1], marker="o", ms=5, mfc="none", color=INK, ls="none")
    ax2.set_title("All 25 pins, 10 mm/s (paper: Fig. 6d)")
    for ax in (ax1, ax2):
        ax.axvspan(PUSH_MM, stop_x + 0.3, color="#e4e3df", zorder=0)
        ax.set_xlim(-0.5, stop_x + 0.3)
        ax.set_ylim(top=1.45 * ax.get_ylim()[1])             # room for the legend
        ax.set_xticks([0, 5, 10, stop_x], ["0", "5", "10", "3 s after\nstopping"])
        ax.set_xlabel("push distance [mm]")
        ax.set_ylabel("force on the plate [N]")
    handles, labels = ax1.get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=INK, lw=0.9, ls="--"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="none")]
    labels += ["paper: plateau while moving", "paper: after stopping"]
    ax1.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=8, ncol=2)
    ax2.legend(loc="upper left", fontsize=8)
    fig.suptitle("Brake test: simulated two-stage pins (lines; dotted = time after stopping, 1 mm per second) "
                 "against the paper's levels", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to the root config.yaml")
    ap.add_argument("--out", default="outputs/mujoco/brake/brake_test.png")
    args = ap.parse_args()
    cfg = load_config(args.config)
    table = cfg["mujoco"]["gripper"]["brake"]["table"]

    single = {kpa: push(cfg, kpa, [CENTRE], 5.0) for kpa in SINGLE_KPA}
    print("Single pin at 5 mm/s (paper values: table read off Fig. 6b)")
    print("   kPa | plateau sim / paper [N] | peak sim [N] | 3 s after stopping sim / paper [N] | pin slide [mm]")
    for kpa, run in single.items():
        plateau, peak, stop = summary(run)
        print(f"  {kpa:4.0f} | {plateau:7.3f} / {np.interp(kpa, table['pressure_kPa'], table['f_move_N']):5.2f}        |"
              f" {peak:7.3f}      | {stop:7.3f} / {np.interp(kpa, table['pressure_kPa'], table['f_stop_N']):5.2f}"
              f"                   | {run['slide'][-1]:6.2f}")

    array = {kpa: push(cfg, kpa, list(range(25)), 10.0) for kpa in ARRAY_PAPER}
    print("\nAll 25 pins at 10 mm/s (paper values read off Fig. 6d)")
    print("   kPa | plateau sim / paper [N] | peak sim [N] | 3 s after stopping sim / paper [N]")
    for kpa, run in array.items():
        plateau, peak, stop = summary(run)
        print(f"  {kpa:4.0f} | {plateau:7.2f} / {ARRAY_PAPER[kpa][0]:5.2f}        | {peak:7.2f}      |"
              f" {stop:7.2f} / {ARRAY_PAPER[kpa][1]:5.2f}")
    print(f"warnings: {sum(r['warnings'] for r in list(single.values()) + list(array.values()))}")

    out = resolve(args.out)
    plot(single, array, table, out)
    print(f"\nPlot -> {out}")


if __name__ == "__main__":
    main()

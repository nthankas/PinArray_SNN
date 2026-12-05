"""The six report figures -> outputs/figures/, numbered in the order the report uses them.
Runs: mujoco_robust_change24 (SNN), mujoco_robust_lstm (LSTM), mujoco_robust_lstmchange (LSTM on the SNN's input).
Reads their result files and the analyses in outputs/short_grasps (stop_*.json, sweep_seed*.json, stopping_*.pkl,
energy_inputs24.json). Usage: python -m scripts.short_grasps.figures"""
import glob, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUT = "outputs/short_grasps/", "outputs/figures/"
SNN, LSTM, LSTMC = "mujoco_robust_change24", "mujoco_robust_lstm", "mujoco_robust_lstmchange"
STYLE = {"baseline": ("Physics formula", "#257de0", "o", "-"), "lstm": ("LSTM", "#f47230", "s", "--"),
         "snn": ("SNN", "#00b894", "^", "-."), "lstmc": ("LSTM on the SNN's input", "#8e5bd9", "D", ":")}
THREE = ("baseline", "lstm", "snn")
INK, SOFT, GRID, SHADE = "#191919", "#666666", "#e7e7e7", "#efefef"
WIDE, NARROW = 7.0, 4.6           # figure widths in inches: two columns / one column
ACC = "Test accuracy [%]"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "figure.titlesize": 9.5, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
                     "savefig.dpi": 300, "figure.constrained_layout.use": True})

def figure(width, height, ncols=1, title=None, **kw):
    """One-column figures take the title here and the legend inside the axes; wide ones use legend_on_top."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), **kw)
    if title:
        fig.suptitle(title, x=0.012, ha="left", fontweight="bold")
    return fig, axes

def legend_on_top(fig, ax, title):
    """Title with the legend in a row under it, both flush left above the axes."""
    leg = fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncol=4, handlelength=2.6, columnspacing=1.8,
                     title=title, title_fontsize=9, alignment="left", borderpad=0.2)
    leg.get_title().set_fontweight("bold")

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}{name}.{ext}")
    plt.close(fig)

def lines(ax, x, series, err=None):
    for j, (m, y) in enumerate(series.items()):
        label, color, marker, dash = STYLE[m]
        dx = 0 if err is None else 0.07 * (j - (len(series) - 1) / 2)      # error bars side by side
        ax.errorbar(x + dx, y, yerr=None if err is None else err[m], label=label, color=color, marker=marker, linestyle=dash,
                    capsize=2, elinewidth=1, markeredgecolor="white", markeredgewidth=0.8)

def chance(ax):
    ax.axhline(100 / 3, color=SOFT, linewidth=0.8, linestyle=":", zorder=0.5)

# 1. accuracy against travel, 5 seeds
runs = {m: [json.load(open(f)) for f in sorted(glob.glob(f"outputs/experiments/{exp}/{kind}_seed*.json"))]
        for m, exp, kind in (("lstm", LSTM, "lstm"), ("snn", SNN, "snn"), ("lstmc", LSTMC, "lstm_spikes"))}
acc = {m: 100 * np.array([[r["test"]["accuracy"] for r in run["results"]["model"]] for run in rs]) for m, rs in runs.items()}
acc = {"baseline": 100 * np.array([[r["test"]["accuracy"] for r in run["results"]["baseline"]] for run in runs["lstm"]]), **acc}
fr = runs["lstm"][0]["fractions"]
assert all(run["fractions"] == fr for rs in runs.values() for run in rs)
fig, ax = figure(NARROW, 3.3, title=f"Accuracy through the grasp (mean and sd, {len(acc['snn'])} seeds)")
lines(ax, np.arange(len(fr)), {m: a.mean(0) for m, a in acc.items()}, {m: a.std(0, ddof=1) for m, a in acc.items()})
ax.set_xticks(np.arange(len(fr)), [f"{100 * f:.0f}%" for f in fr[:-1]] + ["whole\ngrasp"])
ax.set_xlabel("Finger travel used"); ax.set_ylabel(ACC); ax.legend(loc="lower right")
save(fig, "fig1_accuracy_travel")

# 2 and 4. shifted test sets, read when the fingers stop; brake pressure through the grasp
stops = [json.load(open(f)) for f in sorted(glob.glob(f"{D}stop_{SNN}_seed*.json"))]
FR = stops[0]["fractions"]
def stop_acc(name, m):      # [seeds with this set, read-out points]
    return 100 * np.array([s["results"][name][m]["accuracy"] for s in stops if name in s["results"]])
sets = [("as trained", "As\ntrained"), ("24kPa", "Brake\n24 kPa"), ("17kPa", "Brake\n17 kPa"), ("speed0.5", "Speed\n0.5 mm/s"),
        ("speed2", "Speed\n2 mm/s"), ("spring0.4", "Pin spring\n0.4 N/mm"), ("rate20", "Sample rate\n20 Hz"), ("noise 2x", "Noise\n2x")]
fig, ax = figure(WIDE, 3.2)
for j, m in enumerate(THREE):
    a = [stop_acc(k, m)[:, FR.index(0.999)] for k, _ in sets]
    bars = ax.bar(np.arange(len(sets)) + 0.27 * (j - 1), [v.mean() for v in a], 0.25, yerr=[v.std(ddof=1) for v in a],
                  color=STYLE[m][1], label=STYLE[m][0], error_kw={"elinewidth": 1, "ecolor": SOFT, "capsize": 1.5})
    for b, v in zip(bars, a):
        ax.text(b.get_x() + b.get_width() / 2, v.mean() + v.std(ddof=1) + 1, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=7)
chance(ax); ax.text(1.005, 100 / 3, "chance", color=SOFT, fontsize=8, va="center", transform=ax.get_yaxis_transform())
ax.set_xticks(np.arange(len(sets)), [n for _, n in sets]); ax.set_xlim(-0.55, len(sets) - 0.45)
ax.set_ylim(30, 100); ax.set_yticks(range(30, 101, 10)); ax.grid(axis="x", visible=False); ax.tick_params(axis="x", length=0)
ax.set_ylabel(ACC); legend_on_top(fig, ax, f"Conditions not trained on, read when the fingers stop (mean and sd, {len(stops)} seeds)")
save(fig, "fig2_shifted_conditions")

fig, axes = figure(WIDE, 3.0, 3, sharey=True)
for ax, (k, title) in zip(axes, (("43kPa", "43 kPa (as trained)"), ("24kPa", "24 kPa"), ("17kPa", "17 kPa"))):
    lines(ax, np.arange(len(FR)), {m: stop_acc(k, m).mean(0) for m in THREE})
    ax.axvspan(3, 4, color=SHADE, zorder=0); ax.text(3.5, 32, "1 s hold", ha="center", fontsize=8, color=SOFT)
    ax.set_xticks(np.arange(len(FR)), ["20%", "40%", "80%", "fingers\nstop", "hold\nends"])
    ax.set_title(title, loc="left", color=SOFT); ax.set_ylim(30, 100)
axes[0].set_ylabel(ACC); axes[1].set_xlabel("Finger travel used, then the hold")
legend_on_top(fig, axes[0], f"Accuracy through the grasp and the hold, by brake pressure (mean of {len(stops)} seeds)")
save(fig, "fig4_hold_brake")

# 3. sweeps over brake pressure, closing speed and sample rate, read when the fingers stop (sweep_seed*.json)
sw = [json.load(open(f))["results"] for f in sorted(glob.glob(f"{D}sweep_seed*.json"))]
panels = [("Brake pressure [kPa]", [11, 14, 17, 20, 24, 31, 37, 43, 51, 57], "{}kPa", (43, 43)),
          ("Closing speed [mm/s]", [0.5, 1, 2, 3, 4], "speed{}", (0.5, 2)), ("Sample rate [Hz]", [10, 20, 30, 40], "rate{}", (40, 40))]
fig, axes = figure(WIDE, 3.0, 3, sharey=True, gridspec_kw={"width_ratios": [1.9, 1, 1]})
for ax, (xlabel, xs, key, (lo, hi)) in zip(axes, panels):
    names = ["43kPa" if (key != "{}kPa" and x in (1, 40)) else key.format(x) for x in xs]   # 43kPa: 1 mm/s at 40 Hz
    for m, (label, color, marker, dash) in STYLE.items():
        ax.plot(xs, [100 * np.mean([r[n][m]["accuracy"][3] for r in sw]) for n in names], color=color, marker=marker,
                linestyle=dash, label=label, markersize=5, markeredgecolor="white", markeredgewidth=0.8)
    pad = 0.025 * (xs[-1] - xs[0])
    ax.axvspan(lo - pad, hi + pad, color=SHADE, zorder=0)
    ax.text(hi + pad if lo == hi else (lo + hi) / 2, 96, "trained", ha="right" if lo == hi else "center", fontsize=8, color=SOFT)
    chance(ax); ax.set_xticks(xs, [f"{x:g}" for x in xs]); ax.set_xlabel(xlabel); ax.set_ylim(28, 100)
axes[0].set_ylabel(ACC); axes[0].text(57, 100 / 3 + 1.5, "chance", color=SOFT, fontsize=8, ha="right")
legend_on_top(fig, axes[0], f"Outside the training conditions, read when the fingers stop (mean of {len(sw)} seeds)")
save(fig, "fig3_sweeps")

# 5. energy per grasp
e = json.load(open(D + "energy_inputs24.json"))["mean"]
fig, ax = figure(NARROW, 1.8, title="Estimated energy per grasp (mean of 5 seeds)")
names, vals = ["LSTM", "SNN"], [e["LSTM, readings"]["uJ_per_grasp"], e["SNN, changes per travel step"]["uJ_per_grasp"]]
ax.barh(names, vals, 0.5, color=[STYLE["lstm"][1], STYLE["snn"][1]])
for i, v in enumerate(vals):
    ax.text(v + 15, i, f"{v:.0f} µJ" + ("" if i == 0 else f"  ({vals[0] / v:.0f}x less)"), va="center", fontsize=8)
ax.invert_yaxis(); ax.set_xlim(0, 1500); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=INK)
ax.set_xlabel("Energy [µJ], event-driven, 45 nm operation counts")
save(fig, "fig5_energy")

# 6. accuracy against force on the fruit
res = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{D}stopping_{SNN}_seed*.pkl"))]
fig, ax = figure(NARROW, 3.3, title=f"Accuracy against force, stopping early (mean of {len(res)} seeds)")
for m in THREE:
    label, color, marker, dash = STYLE[m]
    pts = np.array([np.mean([np.mean(r[k], 0) for r in res], 0) for k in sorted(res[0]) if k[0] == m])
    ax.plot(pts[:, 1], pts[:, 0], color=color, marker=marker, linestyle=dash, label=label, markeredgecolor="white", markeredgewidth=0.8)
ax.set_xlabel("Mean peak force on the fruit [N]"); ax.set_ylabel(ACC); ax.legend(loc="lower right")
save(fig, "fig6_accuracy_force")
print("figures written to", OUT)

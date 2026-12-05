"""Figures for the caging grasps -> outputs/figures/cage_*. Reads outputs/caging/pin_force_seed0.npz (pin_force.py),
{cage,cage43}_pressures_seed*.json (score_pressures.py) and the cage10_* result files. Plot style as in
scripts/short_grasps/figures.py. Usage: python -m scripts.caging.figures"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUT = "outputs/caging/", "outputs/figures/"
INK, SOFT, GRID, BLUE, RED = "#191919", "#666666", "#e7e7e7", "#257de0", "#d6455d"
WIDE = 7.0
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "figure.titlesize": 9.5, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
                     "savefig.dpi": 300, "figure.constrained_layout.use": True})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}{name}.{ext}")
    plt.close(fig)

f = np.load(D + "pin_force_seed0.npz")
pressure, grid = f["pressure"], f["grid"]
P = np.unique(pressure)
n = int((pressure == P[0]).sum())

# Force per pin and on the whole fruit against brake pressure
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.0))
fig.suptitle(f"Force on the fruit in a caging grasp, by brake pressure ({n} test grasps each, seed 0)", x=0.012, ha="left", fontweight="bold")
for ax, values, label in ((a, [f["pin_peak"][pressure == p].ravel() for p in P], "Peak force of one pin [N]"),
                          (b, [f["total_by_travel"][pressure == p][:, -1] for p in P], "Peak force of one finger on the fruit [N]")):
    mid = np.array([np.nanmedian(v) for v in values]); lo, hi = (np.array([np.nanpercentile(v, q) for v in values]) for q in (5, 95))
    if ax is a:                                        # the hardest-pushing pins sit at the brake's cap; at 43 kPa most never reach it
        ax.plot(P, hi, color=BLUE, marker="o", label="Hardest-pushing pins (95th percentile)")
        ax.plot(P, mid, color="#8fbcf0", marker="s", label="Median pin")
    else:
        ax.fill_between(P, lo, hi, color=BLUE, alpha=0.18, linewidth=0, label="5th to 95th percentile of grasps")
        ax.plot(P, mid, color=BLUE, marker="o", label="Median grasp")
    ax.set_xlabel("Brake pressure [kPa]"); ax.set_ylabel(label); ax.set_xticks([0, 7, 10, 14, 17, 24, 43]); ax.set_ylim(0, None)
a.set_title("Each pin: capped by what the brake holds", loc="left", color=SOFT)
b.set_title("Whole finger: the cap times the pins touching", loc="left", color=SOFT)
b.axhline(8.0, color=RED, linewidth=1.2, linestyle="--"); b.text(28, 8.4, "bruise limit 8 N", color=RED, fontsize=8)
a.legend(loc="upper left"); b.legend(loc="upper left")
save(fig, "cage_force_by_pressure")

# How the force on the fruit builds up as the cage closes
show = [p for p in (10, 13, 14, 17, 24, 43) if p in P]
shades = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(show)))
fig, ax = plt.subplots(figsize=(WIDE, 3.2))
fig.suptitle(f"Force on the fruit as the cage closes (mean of {n} test grasps, seed 0)", x=0.012, ha="left", fontweight="bold")
for p, c in zip(show, shades):
    y = f["total_by_travel"][pressure == p].mean(0)
    ax.plot(100 * grid, y, color=c)
    ax.text(101, y[-1], f"{p:g} kPa", color=INK, fontsize=8, va="center")
ax.axhline(8.0, color=RED, linewidth=1.2, linestyle="--"); ax.text(1, 8.3, "bruise limit 8 N", color=RED, fontsize=8)
ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_ylim(0, None)
ax.set_xlabel("Travel after both fingers touch [% of the way to the caged position]"); ax.set_ylabel("Peak force of one finger so far [N]")
save(fig, "cage_force_by_travel")
print("saved")

# ---- Accuracy: cage10_* runs (brake 10 to 24 kPa per grasp) and the fixed-pressure test sets, every finished seed
import glob, json
STYLE = {'baseline': ('Physics formula', '#257de0', 'o', '-'), 'lstm': ('LSTM', '#f47230', 's', '--'),
         'snn': ('SNN', '#00b894', '^', '-.'), 'lstmc': ('LSTM on the SNN\'s input', '#8e5bd9', 'D', ':')}
RUNS = {'lstm': 'cage10_lstm/lstm', 'snn': 'cage10_snn/snn', 'lstmc': 'cage10_lstmchange/lstm_spikes'}
KEYS = {'baseline': 'formula, slip-aware', 'lstm': 'lstm, trained 10-24', 'lstmc': 'lstm on changes, trained 10-24', 'snn': 'snn, trained 10-24'}
ACC = 'Test accuracy [%]'

def legend_on_top(fig, ax, title):
    leg = fig.legend(*ax.get_legend_handles_labels(), loc='outside upper left', ncol=4, handlelength=2.6, columnspacing=1.8,
                     title=title, title_fontsize=9, alignment='left', borderpad=0.2)
    leg.get_title().set_fontweight('bold')

def draw(ax, x, series, sd=None):
    for m, y in series.items():
        name, colour, marker, dash = STYLE[m]
        ax.plot(x, y, color=colour, marker=marker, linestyle=dash, label=name)
        if sd is not None and np.any(sd[m] > 0):
            ax.fill_between(x, y - sd[m], y + sd[m], color=colour, alpha=0.12, linewidth=0)

# 1. accuracy through the caging grasp, pooled over 10 to 24 kPa
runs = {m: [json.load(open(p)) for p in sorted(glob.glob(f'outputs/experiments/{r}_seed*.json'))] for m, r in RUNS.items()}
seeds = sorted(set.intersection(*[{r['seed'] for r in v} for v in runs.values()]))
table = {m: 100 * np.array([[c['test']['accuracy'] for c in r['results']['model']] for r in v if r['seed'] in seeds]) for m, v in runs.items()}
table['baseline'] = 100 * np.array([[c['test']['accuracy'] for c in r['results']['baseline']] for r in runs['lstm'] if r['seed'] in seeds])
fr = 100 * np.array(runs['lstm'][0]['fractions'])
fig, ax = plt.subplots(figsize=(WIDE, 3.2))
order = ('baseline', 'lstm', 'lstmc', 'snn')
draw(ax, fr, {m: table[m].mean(0) for m in order}, {m: table[m].std(0) for m in order})
ax.set_xticks(fr); ax.set_xlabel('Travel after both fingers touch [% of the way to the caged position]'); ax.set_ylabel(ACC); ax.set_ylim(30, 100)
legend_on_top(fig, ax, f'Ripeness accuracy through a caging grasp, brake 10 to 24 kPa (mean and sd, {len(seeds)} seeds)')
save(fig, 'cage_accuracy_travel')
print('accuracy through the grasp, seeds', seeds); [print(' %-9s' % m, np.round(table[m].mean(0), 1)) for m in order]

# 2. accuracy at each fixed brake pressure, and 3. through the grasp at single pressures
sets = [json.load(open(p)) for p in sorted(glob.glob(D + 'cage_pressures_seed*.json'))]
sets = [s for s in sets if all(k in s['accuracy'] and len(s['accuracy'][k]) == len(sets[0]['pressures']) for k in KEYS.values())]
kpa, FR = np.array(sets[0]['pressures']), sets[0]['fractions']
acc = {m: 100 * np.array([s['accuracy'][k] for s in sets]) for m, k in KEYS.items()}          # [seeds, pressures, fractions]
fig, axes = plt.subplots(1, 2, figsize=(WIDE, 3.2), sharey=True)
for ax, j, title in zip(axes, (FR.index(0.4), FR.index(0.999)), ('Read at 40% of the travel', 'Read when the fingers stop')):
    draw(ax, np.arange(len(kpa)), {m: acc[m][:, :, j].mean(0) for m in order}, {m: acc[m][:, :, j].std(0) for m in order})
    ax.set_xticks(np.arange(len(kpa)), ['free' if p == 0 else f'{p:g}' for p in kpa]); ax.set_xlabel('Brake pressure [kPa]')
    ax.set_title(title, loc='left', color=SOFT); ax.set_ylim(30, 100)
    ax.axvspan(list(kpa).index(10), list(kpa).index(24), color='#efefef', zorder=0)
axes[0].set_ylabel(ACC); axes[0].text(list(kpa).index(10) + 0.1, 96, 'trained range', color=SOFT, fontsize=8)
legend_on_top(fig, axes[0], f'Ripeness accuracy at each brake pressure, full caging grasp ({len(sets)} seed{"s" * (len(sets) > 1)})')
save(fig, 'cage_accuracy_pressure')

show = [p for p in (12, 13, 14, 17, 24, 43) if p in kpa]
fig, axes = plt.subplots(2, 3, figsize=(WIDE, 4.6), sharex=True, sharey=True)
cuts = [FR.index(v) for v in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.999)]
for ax, p in zip(axes.ravel(), show):
    i = list(kpa).index(p)
    draw(ax, 100 * np.array([FR[c] for c in cuts]).round(2), {m: acc[m][:, i][:, cuts].mean(0) for m in order})
    force = np.mean([s['peak_force_N'][i][0] for s in sets])
    ax.set_title(f'{p:g} kPa' + (' (not trained)' if p > 24 else '') + f': {force:.1f} N on fruit', loc='left', color=SOFT); ax.set_ylim(30, 100)
for ax in axes[-1]: ax.set_xlabel('Travel [%]')
for ax in axes[:, 0]: ax.set_ylabel(ACC)
legend_on_top(fig, axes[0, 0], f'Accuracy through the grasp at single brake pressures ({len(sets)} seed{"s" * (len(sets) > 1)})')
save(fig, 'cage_accuracy_travel_by_pressure')
print('fixed pressures, seeds', len(sets))

# 4. does training on the wider brake range (10 to 43 kPa, cage43_*) fix the drop at 43 kPa?
wide = [json.load(open(p)) for p in sorted(glob.glob(D + 'cage43_pressures_seed*.json'))]
if wide:
    j, x = FR.index(0.4), np.arange(len(kpa))
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 3.2), sharey=True)
    for ax, m, key in ((axes[0], 'lstm', 'lstm, trained 10-43'), (axes[1], 'lstmc', 'lstm on changes, trained 10-43')):
        name, colour, marker, _ = STYLE[m]
        ax.plot(x, acc[m][:, :, j].mean(0), color=colour, marker=marker, linestyle='--', alpha=0.55, label='Trained on 10 to 24 kPa')
        ax.plot(x, 100 * np.mean([s['accuracy'][key] for s in wide], 0)[:, j], color=colour, marker=marker, label='Trained on 10 to 43 kPa')
        ax.plot(x, acc['snn'][:, :, j].mean(0), color=STYLE['snn'][1], marker='^', linestyle='-.', label='SNN, trained on 10 to 24 kPa')
        ax.set_xticks(x, ['free' if p == 0 else f'{p:g}' for p in kpa]); ax.set_xlabel('Brake pressure [kPa]')
        ax.set_title(name, loc='left', color=SOFT); ax.set_ylim(30, 100); ax.legend(loc='upper left' if m == 'lstm' else 'lower right')
    axes[0].set_ylabel(ACC)
    fig.suptitle(f'Accuracy at 40% of the travel: does training up to 43 kPa help? ({len(sets)} and {len(wide)} seeds)', x=0.012, ha='left', fontweight='bold')
    save(fig, 'cage_accuracy_wide_range')

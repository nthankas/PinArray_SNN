'''A caging grasp as an animated GIF with the networks' running stiffness estimate: the rendered grasp, the estimate
of the SNN and of the LSTM on the SNN's input against finger travel (class bands shaded), and the force on the
fruit. The networks are the cage10_* ones of a seed; the fruit has the given stiffness. Writes
outputs/figures/grasp_<name>_<kPa>kPa.gif.
Usage: MUJOCO_GL=egl python -m scripts.caging.grasp_gif <stiffness N/mm> [brake kPa = 17] [seed = 0]'''
import sys, numpy as np, torch, mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import mujoco_sim.dataset as ds
from models.data import cut_table, snn_inputs
from models.nets import load_model
from models.train import predict
from mujoco_sim.config import load_config
from mujoco_sim.contact_fruit import ContactFruit, pin_stiffness
from mujoco_sim.grasp import run_grasp
from mujoco_sim.view import camera
from sim.geometry import add_soft_patches, pin_grid

C = 'configs/'; k_true = float(sys.argv[1]); kpa = float(sys.argv[2]) if len(sys.argv) > 2 else 17.0
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
NETS = (('SNN', 'snn', 'cage10_snn', '#d6455d'), ("LSTM on the SNN's input", 'lstm_spikes', 'cage10_lstmchange', '#257de0'))
cfg = load_config(C + 'cage10_lstm_config.yaml'); cfg['seed'] = seed
cfg['mujoco']['gripper'].pop('brake_pressure_range_kPa', None); cfg['mujoco']['gripper']['brake_pressure_kPa'] = kpa
cfg['closing'].pop('slow_speed_range_mm_s', None)
edges = np.array(cfg['fruit']['class_edges_rel']) * cfg['fruit']['k_f_reference']           # overripe | ripe | unripe [N/mm]
k_lo, k_hi = (v * cfg['fruit']['k_f_reference'] for v in cfg['fruit']['k_f_range_rel'])
NAMES = ('overripe', 'ripe', 'unripe'); name = lambda k: NAMES[int((k >= edges).sum())]

pin_yz = pin_grid(cfg); rng_geom, rng_stiff, rng_noise = (np.random.default_rng([seed, 0, s]) for s in (1, 2, 3))
while True:                                                 # a fruit shape as in the training data
    shape = ds.sample_fruit(rng_geom, cfg, 'train')
    if ds.sim_dataset.grasp_is_valid(cfg, ds.contact_travel(shape, pin_yz, cfg['closing']['open_gap_mm'])[0]): break
add_soft_patches(rng_stiff, cfg, shape)
k_f, _ = pin_stiffness(rng_stiff, cfg, k_true, shape, pin_yz)

frames, state = [], {'next': 0.0, 'renderer': None}
def record(model, data):                                    # a close-up every 0.15 s of simulated time
    if data.time < state['next']: return
    state['next'] += 0.15
    r = state['renderer'] = state['renderer'] or mujoco.Renderer(model, height=480, width=640)
    r.update_scene(data, camera('close')); frames.append((data.time, r.render().copy()))
res = run_grasp(cfg, ContactFruit(cfg, shape, k_f), rng_noise, record)

t, d, both, stop = res['t'], res['d'], int(res['both_contact_idx']), int(res['hold_start_idx'])
travel = np.clip(d - d[both], 0, None); span = float(d[stop] - d[both])
half = res['f_fruit'].shape[1] // 2
force = np.maximum(res['f_fruit'][:, :half].sum(1), res['f_fruit'][:, half:].sum(1))        # the finger that presses harder
sub = {'X': np.column_stack([res['force'], d]).astype(np.float32)[None], 'lengths': np.array([len(t)]),
       'both_contact_idx': np.array([both]), 'hold_start_idx': np.array([stop])}
FR = list(np.linspace(0.03, 0.999, 60)); est = {}
for label, kind, conf, color in NETS:                       # each network's estimate using the data up to each travel fraction
    c = load_config(f'{C}{conf}_config.yaml')
    model, mean, std = load_model('snn' if kind == 'snn' else 'lstm', f'outputs/experiments/{conf}/{kind}_seed{seed}.pt', 50, 'cpu')
    est[label] = np.exp(predict(model, torch.as_tensor(snn_inputs(sub, c)), torch.as_tensor(cut_table(sub, FR, c)), 1).numpy()[0] * std + mean)
x_est = np.array(FR) * span
print(f'{name(k_true)} fruit, {k_true:g} N/mm, brake {kpa:g} kPa: ' + ', '.join(f'{l} {e[-1]:.2f} N/mm ({name(e[-1])})' for l, e in est.items())
      + f', peak force {force[:stop + 1].max():.1f} N, {len(frames)} frames', flush=True)

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(11, 5.4), dpi=70)
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1.5, 1])
im, ax1, ax2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
t0 = frames[-1][0] - t[-1]                                  # simulated time of sample 0
frames = [f for f in frames if f[0] - t0 >= t[both] - 1.0]
shown = im.imshow(frames[0][1]); im.set_axis_off()
for lo, hi, n, shade in ((k_lo, edges[0], 'overripe', '#f3e3d3'), (edges[0], edges[1], 'ripe', '#dcefdc'), (edges[1], k_hi, 'unripe', '#e3e8f3')):
    ax1.axhspan(lo, hi, color=shade, lw=0); ax1.text(span * 1.01, np.sqrt(lo * hi), n, va='center', fontsize=10, color='#555555')
ax1.axhline(k_true, color='black', ls='--', lw=1, label='true stiffness')
lines = {l: ax1.plot([], [], color=c, lw=2, label=l)[0] for l, _, _, c in NETS}
ax1.set(yscale='log', xlim=(0, span), ylim=(k_lo, k_hi), ylabel='Estimated stiffness [N/mm]'); ax1.legend(loc='upper right' if k_true < 0.2 else 'lower right', frameon=False, fontsize=9)   # clear of the curves
ax1.set_title('What each network has concluded so far', loc='left')
ax2.plot(travel[both:stop + 1], force[both:stop + 1], color='#444444'); cursor = ax2.axvline(0, color='black', lw=1.2)
ax2.axhline(8.0, color='#d6455d', ls='--', lw=1); ax2.text(span, 8.3, 'bruise limit 8 N', color='#d6455d', fontsize=9, ha='right')
ax2.set(xlim=(0, span), ylim=(0, max(9.5, 1.1 * force.max())), xlabel='Finger travel after both fingers touch [mm]', ylabel='Force on fruit [N]')
head = fig.suptitle('', x=0.01, ha='left', fontweight='bold', fontsize=12)
fig.tight_layout(rect=(0, 0, 0.97, 0.9))
out = f'outputs/figures/grasp_{name(k_true)}_{kpa:g}kPa.gif'
writer = PillowWriter(fps=12)
with writer.saving(fig, out, dpi=70):
    for time, shot in frames + [frames[-1]] * 12:           # hold the last frame for a second
        i = min(int(np.searchsorted(t, time - t0)), len(t) - 1); x = min(float(travel[i]), span); n = int((x_est <= x).sum())
        shown.set_data(shot); cursor.set_xdata([x, x])
        for l in lines: lines[l].set_data(x_est[:n], est[l][:n])
        says = '   |   '.join(f'{l}: {name(est[l][n - 1])}' for l in lines) if n else 'waiting for contact'
        head.set_text(f'{name(k_true).capitalize()} fruit ({k_true:g} N/mm), brake {kpa:g} kPa, {force[:i + 1].max():.1f} N on the fruit so far\n{says}')
        writer.grab_frame()
print('saved', out)

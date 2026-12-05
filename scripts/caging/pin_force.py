'''True force of every pin on the fruit in caging grasps, by brake pressure. The test sets keep only the total, so
this re-runs the first N test fruits of a seed (indices from test_cage_14kPa_seed<seed>.npz) at each pressure and
keeps the noise-free per-pin forces. Writes outputs/caging/pin_force_seed<seed>.npz.
Usage: python -m scripts.caging.pin_force <seed> <n_grasps> <workers>'''
import sys, numpy as np
from multiprocessing import Pool
from mujoco_sim.config import load_config
from mujoco_sim.dataset import generate_grasp, pin_grid, rigid_config
D = 'outputs/caging/'; C = 'configs/'; seed, n, workers = (int(a) for a in sys.argv[1:4])
PRESSURES = [0, 7, 10, 11, 12, 13, 14, 17, 24, 43]
GRID = np.linspace(0.0, 1.0, 101)                      # fraction of the travel from both-finger contact to the stop

def one(task):
    p, index = task
    cfg = rigid_config(load_config(C + 'cage10_lstm_config.yaml')); cfg['seed'] = seed
    cfg['mujoco']['gripper']['brake_pressure_range_kPa'] = [p + 1e-9, p + 1e-9]
    g = generate_grasp(cfg, index, 'test', pin_grid(cfg))
    f, hold, both = g['f_fruit'], g['hold_start_idx'], g['both_contact_idx']
    side = f.shape[1] // 2
    frac = (g['d'][both:hold + 1] - g['d'][both]) / (g['d'][hold] - g['d'][both])
    total = np.maximum(f[:, :side].sum(1), f[:, side:].sum(1))[both:hold + 1]
    largest = f[both:hold + 1].max(1)
    return (p, index, np.where(g['contact_idx'] >= 0, f[:hold + 1].max(0), np.nan), np.where(g['contact_idx'] >= 0, f[hold], np.nan),
            np.interp(GRID, frac, np.maximum.accumulate(total)), np.interp(GRID, frac, np.maximum.accumulate(largest)), g['label'], g['k_f_base'])

if __name__ == '__main__':
    index = np.load(f'data/mujoco/test_cage_14kPa_seed{seed}.npz')['grasp_index'][:n]
    with Pool(workers) as pool:
        rows = pool.map(one, [(p, int(i)) for p in PRESSURES for i in index], chunksize=1)
    keys = ('pressure', 'index', 'pin_peak', 'pin_at_stop', 'total_by_travel', 'largest_pin_by_travel', 'label', 'k_f_base')
    np.savez(f'{D}pin_force_seed{seed}.npz', grid=GRID, **{k: np.array([r[i] for r in rows]) for i, k in enumerate(keys)})
    for p in PRESSURES:
        peak = np.array([r[2] for r in rows if r[0] == p]); tot = np.array([r[4][-1] for r in rows if r[0] == p])
        print('%2d kPa: pins touching per grasp %.1f, peak force per pin median %.2f N, 95th pct %.2f N, largest %.2f N; '
              'peak total on one side mean %.2f N' % (p, np.isfinite(peak).sum(1).mean(), np.nanmedian(peak), np.nanpercentile(peak, 95),
                                                      np.nanmax(peak), tot.mean()), flush=True)

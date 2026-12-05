'''Stopping rule on the caging grasps (brake 10 to 24 kPa per grasp): stop at the first read-out point where log k
is at least m from both class boundaries, else decide when the fingers stop. m is the smallest margin whose
validation accuracy is within 1 point of deciding when the fingers stop. Reports test accuracy, mean travel fraction
and mean peak force on the fruit at the decision. CPU. Writes outputs/caging/stop_margin_seed<seed>.json.
Usage: python -m scripts.caging.stop_margin <seed> [formula]'''
import json, sys, numpy as np, torch
from pathlib import Path
from baselines.physics import estimate_pins, fit_thresholds, fruit_stiffness, peak_force_at, stiffness_order, travel_cut_indices
from models.data import cut_table, lstm_inputs, snn_inputs
from models.nets import load_model
from models.train import predict
from mujoco_sim.config import load_config
from mujoco_sim.dataset import cache_path
from sim.dataset import load_dataset
torch.set_num_threads(2)
D = 'outputs/caging/'; C = 'configs/'; seed = int(sys.argv[1])
FR = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.999]; MARGINS = np.arange(0, 1.51, 0.05)
cfg = load_config(C + 'cage10_lstm_config.yaml'); cfg['seed'] = seed
data = load_dataset(cache_path(cfg)); order = stiffness_order(cfg)
va, te, tr = data['val_idx'], data['test_idx'], data['train_idx'][:300]
rows = np.concatenate([va, te, tr]); nv, ne = len(va), len(va) + len(te)
sub = {k: data[k][rows] for k in ('X', 'lengths', 'both_contact_idx', 'hold_start_idx', 'fruit_force')}
y = data['y'].astype(int)[rows]; k_s, sigma = float(data['k_s']), float(data['noise_sigma']); del data   # memory
rank = np.argsort(order)[y]                                         # 0 = softest class
force = np.stack([peak_force_at(sub, travel_cut_indices(sub, f)) for f in FR], 1); del sub['fruit_force']
edges = np.log(np.array(cfg['fruit']['class_edges_rel']) * cfg['fruit']['k_f_reference'])

def rule(logk, bounds):
    '''logk [N, F], bounds [F, 2] -> dict of test results at the margin chosen on validation.'''
    pred = (logk[:, :, None] >= bounds[None]).sum(2); ok = pred == rank[:, None]
    dist = np.abs(logk[:, :, None] - bounds[None]).min(2)
    def at(m):
        sure = dist >= m; sure[:, -1] = True
        return sure.argmax(1)
    acc = lambda i, s: float(ok[s, i[s]].mean())
    V, T = slice(0, nv), slice(nv, ne); n = np.arange(len(logk))
    m = np.inf
    for cand in MARGINS:                                            # smallest margin that meets the target
        if acc(at(cand), V) >= ok[V, -1].mean() - 0.01: m = cand; break
    i = at(m)
    return {'margin': float(m), 'accuracy': acc(i, T), 'travel': float(np.array(FR)[i[T]].mean()), 'force_N': float(force[n, i][T].mean()),
            'accuracy_at_stop': float(ok[T, -1].mean()), 'force_at_stop_N': float(force[T, -1].mean()),
            'accuracy_by_point': ok[T].mean(0).tolist(), 'force_by_point_N': force[T].mean(0).tolist(),
            'curve': [[float(c), acc(at(c), T), float(np.array(FR)[at(c)[T]].mean()), float(force[n, at(c)][T].mean())] for c in MARGINS]}

out = {}
for name, kind, conf in (('lstm', 'lstm', 'cage10_lstm'), ('lstm on changes', 'lstm_spikes', 'cage10_lstmchange'), ('snn', 'snn', 'cage10_snn')):
    w = Path(f'outputs/experiments/{conf}/{kind}_seed{seed}.pt')
    if not w.exists(): continue
    c = load_config(f'{C}{conf}_config.yaml')
    x = lstm_inputs(sub, c) if kind == 'lstm' else snn_inputs(sub, c)
    model, mean, std = load_model('snn' if kind == 'snn' else 'lstm', w, sub['X'].shape[2] - 1, 'cpu')
    logk = predict(model, torch.as_tensor(x), torch.as_tensor(cut_table(sub, FR, None if kind == 'lstm' else c)), 16).numpy() * std + mean
    out[name] = rule(logk, np.tile(edges, (len(FR), 1)))
    print('%-16s margin %.2f: accuracy %.1f at %.0f%% travel, %.2f N  |  fingers stop: %.1f, %.2f N' % (
        name, out[name]['margin'], 100 * out[name]['accuracy'], 100 * out[name]['travel'], out[name]['force_N'],
        100 * out[name]['accuracy_at_stop'], out[name]['force_at_stop_N']), flush=True)
    json.dump(out, open(f'{D}stop_margin_seed{seed}.json', 'w'))
if len(sys.argv) > 2:                                               # the formula: thresholds per point from 300 train grasps
    logk, bounds = [], []
    for f in FR:
        k = fruit_stiffness(*estimate_pins(sub['X'], travel_cut_indices(sub, f), k_s, sigma, cfg['baseline'], chunk=24))
        bounds.append(np.log(fit_thresholds(k[ne:], y[ne:], order)))
        logk.append(np.log(np.nan_to_num(k, nan=1e-6).clip(1e-6)))
    out['formula'] = rule(np.stack(logk, 1), np.stack(bounds))
    print('formula          margin %.2f: accuracy %.1f at %.0f%% travel, %.2f N  |  fingers stop: %.1f, %.2f N' % (
        out['formula']['margin'], 100 * out['formula']['accuracy'], 100 * out['formula']['travel'], out['formula']['force_N'],
        100 * out['formula']['accuracy_at_stop'], out['formula']['force_at_stop_N']), flush=True)
    json.dump(out, open(f'{D}stop_margin_seed{seed}.json', 'w'))

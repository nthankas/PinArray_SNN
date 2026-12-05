'''Caging grasps at fixed brake pressures (test_cage_<p>kPa_seed<seed>.npz, the fruits of the seed's test split):
test accuracy of the slip-aware formula (thresholds from the 10-24 kPa train split; tag cage10 only) and of every
<tag>_* network that has weights. Nothing refitted. CPU. Writes outputs/caging/cage_pressures_seed<seed>.json
(cage10) or <tag>_pressures_seed<seed>.json. Usage: python -m scripts.caging.score_pressures <seed> [tag, default cage10]'''
import json, sys, numpy as np, torch
from pathlib import Path
from analysis.cross_sim import match_rows
from baselines.physics import classify, estimate_pins, fit_thresholds, fruit_stiffness, peak_force_at, stiffness_order, travel_cut_indices
from models.data import cut_table, lstm_inputs, snn_inputs
from models.nets import load_model
from models.train import predict
from mujoco_sim.config import load_config
from mujoco_sim.dataset import cache_path
from sim.dataset import load_dataset, ripeness_class
torch.set_num_threads(2)
D = 'outputs/caging/'; C = 'configs/'; seed = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else 'cage10'   # cage43: networks only
FR = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.999, 1.0]; PRESSURES = [p for p in (0, 7, 10, 11, 12, 13, 14, 17, 24, 43) if Path(f'data/mujoco/test_cage_{p}kPa_seed{seed}.npz').exists()]
cfg = load_config(C + 'cage10_lstm_config.yaml'); cfg['seed'] = seed
data = load_dataset(cache_path(cfg)); y = data['y'].astype(int); tr, te = data['train_idx'], data['test_idx']
order = stiffness_order(cfg); k_s, sigma = float(data['k_s']), float(data['noise_sigma'])
thresholds = []
for f in FR if tag == 'cage10' else []:
    k = fruit_stiffness(*estimate_pins(data['X'], travel_cut_indices(data, f), k_s, sigma, cfg['baseline'], chunk=24))
    thresholds.append(fit_thresholds(k[tr], y[tr], order))
    print('thresholds at %.3f fitted' % f, flush=True)
split = {k: v for k, v in data.items() if k not in ('X', 'fruit_force', 'd_measured')}; del data
NETS = [(f'{name}, trained {rng}', kind, exp + conf) for exp, rng in ((tag + '_', '10-24' if tag.startswith('cage10') else '10-43'),)
        for name, kind, conf in (('lstm', 'lstm', 'lstm'), ('lstm on changes', 'lstm_spikes', 'lstmchange'), ('snn', 'snn', 'snn'))]
out = {'fractions': FR, 'pressures': PRESSURES, 'accuracy': {}, 'peak_force_N': []}
for p in PRESSURES:
    other = load_dataset(f'data/mujoco/test_cage_{p}kPa_seed{seed}.npz')
    rows = match_rows(split, te, other); sub = {k: other[k][rows] for k in ('X', 'lengths', 'both_contact_idx', 'hold_start_idx')}
    peak = peak_force_at(other, travel_cut_indices(other, 0.999))[rows]
    out['peak_force_N'].append([float(peak.mean()), float(np.percentile(peak, 95))])
    acc = {'formula, slip-aware': [float((classify(fruit_stiffness(*estimate_pins(sub['X'], travel_cut_indices(sub, f), k_s, sigma, cfg['baseline'], chunk=24)),
                                                    t, order) == y[te]).mean()) for f, t in zip(FR, thresholds)]} if thresholds else {}
    for name, kind, conf in NETS:
        w = Path(f'outputs/experiments/{conf}/{kind}_seed{seed}.pt')
        if not w.exists(): continue
        c = load_config(f'{C}{conf}_config.yaml')
        x = lstm_inputs(sub, c) if kind == 'lstm' else snn_inputs(sub, c)
        model, mean, std = load_model('snn' if kind == 'snn' else 'lstm', w, sub['X'].shape[2] - 1, 'cpu')
        k = np.exp(predict(model, torch.as_tensor(x), torch.as_tensor(cut_table(sub, FR, None if kind == 'lstm' else c)), 16).numpy() * std + mean)
        acc[name] = (ripeness_class(c, k / c['fruit']['k_f_reference']) == y[te][:, None]).mean(0).tolist()
    for name, a in acc.items(): out['accuracy'].setdefault(name, []).append(a)
    print('\n%2d kPa: peak force on the fruit mean %.2f N, 95th percentile %.2f N' % (p, *out['peak_force_N'][-1]))
    for name, a in acc.items(): print('  %-34s' % name + ' '.join('%5.1f' % (100 * v) for v in a), flush=True)
    json.dump(out, open(f'{D}{"cage" if tag == "cage10" else tag}_pressures_seed{seed}.json', 'w'))

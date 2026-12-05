'''Caging grasps at fixed brake pressures (test_cage_<p>kPa_seed<seed>.npz, the fruits of the seed's test split): test
accuracy and median stiffness error of the networks trained on 10 to 43 kPa (plain cage43_*, told the pressure
brake43_*, final final_*), and the mean peak force on the fruit up to each travel fraction. Nothing refitted. CPU.
Writes outputs/caging/final_pressures_seed<seed>.json. Usage: python -m scripts.caging.score_final <seed>'''
import json, sys, numpy as np, torch
from pathlib import Path
from analysis.cross_sim import match_rows
from baselines.physics import peak_force_at, travel_cut_indices
from models.data import cut_table, lstm_inputs, snn_inputs
from models.nets import load_model
from models.train import predict
from mujoco_sim.config import load_config
from mujoco_sim.dataset import cache_path
from sim.dataset import load_dataset, ripeness_class
torch.set_num_threads(2)
D = 'outputs/caging/'; C = 'configs/'; seed = int(sys.argv[1])
FR = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.999, 1.0]; PRESSURES = [p for p in (0, 7, 10, 11, 12, 13, 14, 17, 24, 43) if Path(f'data/mujoco/test_cage_{p}kPa_seed{seed}.npz').exists()]
cfg = load_config(C + 'cage10_lstm_config.yaml'); cfg['seed'] = seed
data = load_dataset(cache_path(cfg)); y = data['y'].astype(int); te = data['test_idx']
split = {k: v for k, v in data.items() if k not in ('X', 'fruit_force', 'd_measured')}; del data
k_true = split['fruit_k_f_base'][te]
NETS = [('lstm on changes', 'lstm_spikes', 'cage43_lstmchange'), ('snn', 'snn', 'cage43_snn'),
        ('lstm on changes, told the pressure', 'lstm_spikes', 'brake43_lstmchange'),
        ('final lstm on changes', 'lstm_spikes', 'final_grid_lstmchange'), ('final snn', 'snn', 'final_snn')]
out = {'fractions': FR, 'pressures': PRESSURES, 'accuracy': {}, 'k_error': {}, 'peak_force_N': []}
for p in PRESSURES:
    other = load_dataset(f'data/mujoco/test_cage_{p}kPa_seed{seed}.npz')
    rows = match_rows(split, te, other); sub = {k: other[k][rows] for k in ('X', 'lengths', 'both_contact_idx', 'hold_start_idx')}; sub['brake_kPa'] = np.full(len(rows), p, np.float32)
    out['peak_force_N'].append([float(peak_force_at(other, travel_cut_indices(other, f))[rows].mean()) for f in FR])
    acc, err = {}, {}
    for name, kind, conf in NETS:
        w = Path(f'outputs/experiments/{conf}/{kind}_seed{seed}.pt')
        if not w.exists(): continue
        c = load_config(f'{C}{conf}_config.yaml')
        x = lstm_inputs(sub, c) if kind == 'lstm' else snn_inputs(sub, c)
        model, mean, std = load_model('snn' if kind == 'snn' else 'lstm', w, sub['X'].shape[2] - 1, 'cpu')
        k = np.exp(predict(model, torch.as_tensor(x), torch.as_tensor(cut_table(sub, FR, None if kind == 'lstm' else c)), 16).numpy() * std + mean)
        acc[name] = (ripeness_class(c, k / c['fruit']['k_f_reference']) == y[te][:, None]).mean(0).tolist()
        err[name] = np.median(np.abs(k / k_true[:, None] - 1), axis=0).tolist()
    for name, a in acc.items(): out['accuracy'].setdefault(name, []).append(a); out['k_error'].setdefault(name, []).append(err[name])
    print('\n%2d kPa: mean peak force on the fruit [N] ' % p + ' '.join('%5.2f' % v for v in out['peak_force_N'][-1]))
    for name, a in acc.items(): print('  %-34s' % name + ' '.join('%5.1f' % (100 * v) for v in a), flush=True)
    json.dump(out, open(f'{D}final_pressures_seed{seed}.json', 'w'))

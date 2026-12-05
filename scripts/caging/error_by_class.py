'''Signed error of log stiffness by true class, and predicted class shares, of the cage10_* networks on the
24 and 43 kPa test sets (data/mujoco/test_cage_<p>kPa_seed<seed>.npz). CPU, nothing refitted.
Usage: python -m scripts.caging.error_by_class <seed>'''
import sys, numpy as np, torch
from pathlib import Path
from analysis.cross_sim import match_rows
from baselines.physics import travel_cut_indices
from models.data import cut_table, lstm_inputs, snn_inputs
from models.nets import load_model
from models.train import predict
from mujoco_sim.config import load_config
from mujoco_sim.dataset import cache_path
from sim.dataset import load_dataset, ripeness_class
torch.set_num_threads(2)
D = 'outputs/caging/'; C = 'configs/'; seed = int(sys.argv[1])
FR = [0.1, 0.2, 0.4, 0.6, 0.999]
cfg = load_config(C + 'cage10_lstm_config.yaml'); cfg['seed'] = seed
data = load_dataset(cache_path(cfg)); y = data['y'].astype(int); te = data['test_idx']
split = {k: v for k, v in data.items() if k not in ('X', 'fruit_force', 'd_measured')}; del data
kt = split['fruit_k_f_base'][te]; yt = y[te]
print('class of true k: ', [(int(c), round(float(kt[yt == c].mean()), 3), int((yt == c).sum())) for c in np.unique(yt)])
NETS = [('lstm raw', 'lstm', 'cage10_lstm'), ('lstm changes', 'lstm_spikes', 'cage10_lstmchange'), ('snn', 'snn', 'cage10_snn')]
for p in (24, 43):
    other = load_dataset(f'data/mujoco/test_cage_{p}kPa_seed{seed}.npz')
    rows = match_rows(split, te, other); sub = {k: other[k][rows] for k in ('X', 'lengths', 'both_contact_idx', 'hold_start_idx')}
    del other
    print('\n%d kPa   [per travel fraction %s] signed log error by true class c0 c1 c2 | predicted share c0 c1 c2 | acc' % (p, FR))
    for name, kind, conf in NETS:
        c = load_config(f'{C}{conf}_config.yaml')
        x = lstm_inputs(sub, c) if kind == 'lstm' else snn_inputs(sub, c)
        model, mean, std = load_model('snn' if kind == 'snn' else 'lstm', f'outputs/experiments/{conf}/{kind}_seed{seed}.pt', sub['X'].shape[2] - 1, 'cpu')
        lk = predict(model, torch.as_tensor(x), torch.as_tensor(cut_table(sub, FR, None if kind == 'lstm' else c)), 16).numpy() * std + mean
        pred = ripeness_class(c, np.exp(lk) / c['fruit']['k_f_reference'])
        for j, f in enumerate(FR):
            err = lk[:, j] - np.log(kt)
            print('  %-13s %.3f  ' % (name, f) + ' '.join('%+5.2f' % err[yt == q].mean() for q in np.unique(yt)) + '  sd %.2f | ' % lk[:, j].std()
                  + ' '.join('%4.0f' % (100 * (pred[:, j] == q).mean()) for q in np.unique(yt)) + ' | %5.1f' % (100 * (pred[:, j] == yt).mean()), flush=True)

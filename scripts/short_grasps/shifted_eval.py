'''Every method read when the fingers stop (end of the squeeze) and at the end of the hold, on the training
conditions, every shifted test set and more sensor noise. Nothing refitted, except baseline thresholds for the new
read-out point, fitted on the training grasps. Writes outputs/short_grasps/stop_<snn experiment>_seed<seed>.json.
Usage: python -m scripts.short_grasps.shifted_eval <seed> [snn experiment] [lstm experiment]'''
import copy, json, sys, numpy as np, torch
from analysis.runs import load_pair
from analysis.robustness import Evaluator
from analysis.cross_sim import match_rows
from baselines.physics import travel_cut_indices
from sim.config import resolve
from sim.dataset import load_dataset, sensor_part
seed = int(sys.argv[1]); exp = sys.argv[2] if len(sys.argv) > 2 else 'mujoco_robust_change24'
FR = [0.2, 0.4, 0.8, 0.999, 1.0]                      # 0.999: the sample at which the fingers stop
lstm = sys.argv[3] if len(sys.argv) > 3 else 'mujoco_robust_lstm'
(s, l), = load_pair('outputs/experiments', exp, lstm, [seed])
for run in (s, l): run['config']['baseline']['travel_fractions'] = FR
ev = Evaluator(s, l, 'cuda' if torch.cuda.is_available() else 'cpu'); cfg, data, te = ev.cfg, ev.data, ev.test_idx
out = {'as trained': ev(data['X'][te])}
for name in '43kPa 31kPa 24kPa 17kPa speed0.5 speed2 spring0.4 spring0.6 drift0.16 rate20 deformcal'.split():
    if not resolve(f'data/mujoco/test_{name}_seed{seed}.npz').exists(): continue
    other = load_dataset(resolve(f'data/mujoco/test_{name}_seed{seed}.npz'))
    rows = match_rows(data, te, other); lengths = other['lengths'][rows]
    out[name] = ev(other['X'][rows, :int(lengths.max())], lengths, np.stack([travel_cut_indices(other, f) for f in FR], 1)[rows])
sensor = sensor_part(cfg, data, te)
for factor in (1.5, 2.0, 3.0):
    noisy = copy.deepcopy(cfg); noisy['sensor']['noise_sigma_N'] = cfg['sensor']['noise_sigma_N'] * factor
    X = data['X'][te].copy(); X[..., :-1] += sensor_part(noisy, data, te) - sensor
    out[f'noise {factor:g}x'] = ev(X)
json.dump({'seed': seed, 'snn': exp, 'fractions': FR, 'results': out}, open(f'outputs/short_grasps/stop_{exp}_seed{seed}.json', 'w'))
print(f'seed {seed}: accuracy %% at 20 / 40 / 80 / fingers stop / end of hold')
for name, r in out.items():
    print(f'{name:11}| ' + ' | '.join(m + ' ' + ' '.join('%5.1f' % (100 * a) for a in r[m]['accuracy']) for m in ('baseline', 'lstm', 'snn')))

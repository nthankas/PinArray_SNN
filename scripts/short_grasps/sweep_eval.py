'''Baseline, LSTM, SNN (mujoco_robust_lstm, mujoco_robust_change24) and the LSTM on the SNN's input ("lstmc",
mujoco_robust_lstmchange) on every test set that exists for the seed: brake pressures, closing speeds, sample
rates, pin springs, drift, deformable fruit, more noise. Read at 20 / 40 / 80% travel, when the fingers stop and
after the hold. Nothing refitted. Needs CUDA. Writes outputs/short_grasps/sweep_seed<seed>.json.
Usage: python -m scripts.short_grasps.sweep_eval <seed>'''
import copy, json, sys, numpy as np, torch
from analysis.runs import load_pair, load_runs
from analysis.robustness import Evaluator
from analysis.cross_sim import match_rows
from baselines.physics import travel_cut_indices
from models.data import snn_inputs, travel_steps
from models.nets import load_model
from models.train import predict
from sim.config import resolve
from sim.dataset import load_dataset, ripeness_class, sensor_part
seed = int(sys.argv[1]); D = 'outputs/short_grasps/'
FR = [0.2, 0.4, 0.8, 0.999, 1.0]                      # 0.999: the sample at which the fingers stop
(s, l), = load_pair('outputs/experiments', 'mujoco_robust_change24', 'mujoco_robust_lstm', [seed])
for run in (s, l): run['config']['baseline']['travel_fractions'] = FR
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; ev = Evaluator(s, l, DEV); cfg, data, te = ev.cfg, ev.data, ev.test_idx
extra = load_runs('outputs/experiments', 'mujoco_robust_lstmchange/lstm_spikes', [seed], weights=True)
lstmc = load_model('lstm', extra[0]['weights'], data['X'].shape[2] - 1, DEV) if extra else None

def score(X, lengths=None, cut=None):
    out = ev(X, lengths, cut)
    if lstmc:                                         # the LSTM on the SNN's input, read at the SNN's steps
        lengths, cut = ev.lengths if lengths is None else lengths, ev.cut if cut is None else cut
        x = snn_inputs({'X': X, 'lengths': lengths}, cfg)
        c = np.take_along_axis(travel_steps(X, lengths, cfg), cut, axis=1)
        model, mean, std = lstmc
        k = np.exp(predict(model, torch.as_tensor(x, device=DEV), torch.as_tensor(c, device=DEV), ev.batch).cpu().numpy() * std + mean)
        out['lstmc'] = ev.score(k, ripeness_class(cfg, k / cfg['fruit']['k_f_reference']))
    return out

out = {'as trained': score(data['X'][te])}
names = ('11kPa 14kPa 17kPa 20kPa 24kPa 31kPa 37kPa 43kPa 51kPa 57kPa speed0.5 speed2 speed3 speed4 rate10 rate20 rate30 '
         'spring0.4 spring0.6 drift0.16 deformcal').split()
for name in names:
    path = resolve(f'data/mujoco/test_{name}_seed{seed}.npz')
    if not path.exists(): continue
    other = load_dataset(path)
    rows = match_rows(data, te, other); lengths = other['lengths'][rows]
    out[name] = score(other['X'][rows, :int(lengths.max())], lengths, np.stack([travel_cut_indices(other, f) for f in FR], 1)[rows])
    torch.cuda.empty_cache()
sensor = sensor_part(cfg, data, te)
for factor in (1.5, 2.0, 3.0):
    noisy = copy.deepcopy(cfg); noisy['sensor']['noise_sigma_N'] = cfg['sensor']['noise_sigma_N'] * factor
    X = data['X'][te].copy(); X[..., :-1] += sensor_part(noisy, data, te) - sensor
    out[f'noise {factor:g}x'] = score(X)
json.dump({'seed': seed, 'fractions': FR, 'results': out}, open(f'{D}sweep_seed{seed}.json', 'w'))
print(f'seed {seed}: accuracy %% at 20 / 40 / 80 / fingers stop / end of hold')
for name, r in out.items():
    print(f'{name:11}| ' + ' | '.join(m + ' ' + ' '.join('%5.1f' % (100 * a) for a in r[m]['accuracy'])
                                     for m in ('baseline', 'lstm', 'snn', 'lstmc') if m in r))

'''Caging grasps with the brake drawn per grasp from 10 to 24 kPa (the range in which the springs compress
before the pins slide), slip-aware formula. Writes configs/cage10_{lstm,lstmchange,snn}_config.yaml, simulates
the grasps once and copies the cache to the SNN config's cache path.
Usage: python -m scripts.caging.make_data <seed> <workers> [<tag> <highest kPa>]'''
import json, shutil, sys, numpy as np, yaml
from models.train import make_dataset
from mujoco_sim.config import load_config
from mujoco_sim.dataset import cache_path, data_settings, rigid_config
D = 'outputs/caging/'; C = 'configs/'; seed, workers = int(sys.argv[1]), int(sys.argv[2])
tag, high = (sys.argv[3], float(sys.argv[4])) if len(sys.argv) > 3 else ('cage10', 24.0)   # other brake range: <tag> <highest kPa>
for name in ('lstm', 'lstmchange', 'snn'):
    c = yaml.safe_load(open(f'{C}cage_{name}_config.yaml'))
    c['mujoco']['gripper']['brake_pressure_range_kPa'] = [10.0, high]
    c['baseline'].update(slip_widths=6, n_candidates=128)
    yaml.safe_dump(c, open(f'{C}{tag}_{name}_config.yaml', 'w'), sort_keys=False)
cfg = load_config(C + tag + '_lstm_config.yaml'); cfg['seed'] = seed
data, path = make_dataset(cfg, 'mujoco', print, workers)
other = load_config(C + tag + '_snn_config.yaml'); other['seed'] = seed
target = cache_path(other)
if not target.exists():
    data = dict(data, settings_json=np.array(json.dumps(data_settings(rigid_config(other)), sort_keys=True)))
    np.savez(target.with_name('tmp_' + target.name), **data); shutil.move(target.with_name('tmp_' + target.name), target)
print('done', path, target)

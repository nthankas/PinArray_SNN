'''Simulate the caging grasps of a seed once (configs/<tag>_lstm.yaml) and copy the cache to the SNN config's
cache path, which differs only in settings the grasps do not depend on.
Usage: python -m scripts.caging.make_data <seed> <workers> [<tag>, default cage10]'''
import json, shutil, sys, numpy as np
from models.train import make_dataset
from mujoco_sim.config import load_config
from mujoco_sim.dataset import cache_path, data_settings, rigid_config
C = 'configs/'; seed, workers = int(sys.argv[1]), int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else 'cage10'
cfg = load_config(C + tag + '_lstm.yaml'); cfg['seed'] = seed
data, path = make_dataset(cfg, 'mujoco', print, workers)
other = load_config(C + tag + '_snn.yaml'); other['seed'] = seed
target = cache_path(other)
if not target.exists():
    data = dict(data, settings_json=np.array(json.dumps(data_settings(rigid_config(other)), sort_keys=True)))
    np.savez(target.with_name('tmp_' + target.name), **data); shutil.move(target.with_name('tmp_' + target.name), target)
print('done', path, target)

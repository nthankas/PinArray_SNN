'''Deformable fruit in full caging grasps, brake pressure per grasp as in the cage43 data (10 to 43 kPa, so grasp i
is the rigid test grasp i with a soft fruit): N fruits of a seed's test split from number START, fine mesh over the
whole contact area. About 46 CPU minutes per grasp, so each finished grasp is saved at once
(outputs/caging/soft_grasps/r43_seed<seed>_<index>.pkl); "assemble" builds data/mujoco/test_cage_soft_seed<seed>.npz.
Usage: python -m scripts.caging.soft_fruit_data <seed> <start> <n_grasps> <workers>   |   ... <seed> assemble'''
import copy, glob, os, pickle, sys, numpy as np, yaml
from concurrent.futures import ProcessPoolExecutor, as_completed
import sim.config, sim.dataset as sim_dataset
from mujoco_sim.config import load_config
from mujoco_sim.dataset import _worker, pin_grid
D = 'outputs/caging/'; C = 'configs/'; seed = int(sys.argv[1]); os.makedirs(D + 'soft_grasps', exist_ok=True)
c = sim.config.load_config(C + 'cage43_lstm.yaml')
c['mujoco'] = {'gripper': {'brake_pressure_range_kPa': [10.0, 43.0], 'visual': 'none'}, 'flex': {'mesh': {'reach': 20.0}}}
yaml.safe_dump(c, open(f'{D}soft43_seed{seed}.yaml', 'w'), sort_keys=False)
cfg = load_config(f'{D}soft43_seed{seed}.yaml'); cfg['seed'] = seed

if sys.argv[2] == 'assemble':
    paths = sorted(glob.glob(f'{D}soft_grasps/r43_seed{seed}_*.pkl'))
    grasps = [pickle.load(open(p, 'rb')) for p in paths]
    index = np.array([int(p.split('_')[-1][:-4]) for p in paths])
    original = sim_dataset.generate_grasp
    sim_dataset.generate_grasp = lambda _cfg, row, _split, _pin_yz: grasps[row]
    try:
        data = sim_dataset.generate_dataset(cfg, len(grasps))
    finally:
        sim_dataset.generate_grasp = original
    data['split'][:] = 2
    data.update(train_idx=np.zeros(0, int), val_idx=np.zeros(0, int), test_idx=np.arange(len(grasps)),
                grasp_index=index.astype(np.int32), fruit_model=np.array('deformable'))
    sim_dataset.save_dataset(data, f'data/mujoco/test_cage_soft_seed{seed}.npz')
    print(f'{len(grasps)} soft-body grasps -> test_cage_soft_seed{seed}.npz, MuJoCo warnings {sum(g["n_warnings"] for g in grasps)}')
else:
    start, n = int(sys.argv[2]), int(sys.argv[3])
    todo = [int(i) for i in np.load(f'data/mujoco/test_cage_14kPa_seed{seed}.npz')['grasp_index'][start:start + n]
            if not os.path.exists(f'{D}soft_grasps/r43_seed{seed}_{i}.pkl')]
    with ProcessPoolExecutor(max_workers=int(sys.argv[4])) as pool:
        jobs = {pool.submit(_worker, (copy.deepcopy(cfg), i, 'test', pin_grid(cfg), 'deformable')): i for i in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            pickle.dump(job.result(), open(f'{D}soft_grasps/r43_seed{seed}_{jobs[job]}.pkl', 'wb'))
            print(f'{n}/{len(todo)} done (grasp {jobs[job]})', flush=True)

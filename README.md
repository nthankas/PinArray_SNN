# PinArray_SNN: fruit ripeness from a sensing pin-array gripper (simulation)

A gripper with two fingers of 5 x 5 sliding pins cages a fruit. A pneumatic brake holds the pins, and each pin tip
carries a small spring with a force sensor. This repo simulates that gripper in MuJoCo and compares three ways of
turning the 50 force signals of one grasp into the fruit's stiffness and a ripeness class (unripe, ripe,
overripe): a physics formula, an LSTM, and a spiking network (SNN) of the same size. Each is scored at several
points through the grasp and at several brake pressures, with the force on the fruit at each.

![a simulated grasp with the running estimates](outputs/figures/grasp_ripe_17kPa.gif)

The paper is in [paper/](paper/main.tex) and every run, with its settings and numbers, in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Everything runs on a GPU or on the CPU (`--device cpu`; an SNN seed is slow on the CPU). If
`torch.cuda.is_available()` is false on a machine with an NVIDIA GPU, install the torch build for the driver's
CUDA version, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu129`.

## Use

Run from the repo root; every command has `--help`.

```bash
# one grasp: summary, force plot in outputs/demo/, --view opens the MuJoCo viewer
python scripts/simulate.py grasp --config cage10_snn --brake-pressure 17 --firmness 0.3 --view

# train: the experiment name picks configs/<name>.yaml and the model (snn, lstm, or lstm_spikes for *_lstmchange)
python scripts/train.py cage10_snn --seeds 0

# score every method of a seed at fixed brake pressures (needs the test sets, see EXPERIMENTS.md)
python -m scripts.caging.score_pressures 0
```

The grasps of a seed are simulated once (8 processes) and cached in `data/mujoco/`. On a laptop
RTX 5050 a caging seed then takes 30 to 50 minutes for an LSTM and about 5.5 hours for the SNN. Seeds that already
have a result file are skipped.

| More commands | |
|---|---|
| `python scripts/simulate.py data --split test --seed 0 --brake-pressure 31 --out <file>` | a test set: the fruits of that seed's test split under other conditions (`--fruit deformable` for the finite-element fruit) |
| `python scripts/simulate.py brake-test` | the brake test of the gripper paper, in simulation |
| `python scripts/evaluate.py compare <exp>/lstm <exp>/snn` | accuracy, stiffness error and peak force through the grasp |
| `python scripts/evaluate.py robustness --lstm <exp> --snn <exp>` | more sensor noise and dead pins, nothing refitted |
| `python scripts/evaluate.py cross-sim --lstm <exp> --snn <exp> --data <files>` | saved models on other simulations of the same test grasps |
| `python scripts/evaluate.py energy` / `latency` / `index` | operation counts, decision time, one row per result file |
| `MUJOCO_GL=egl python -m scripts.caging.grasp_gif 0.33 [kPa] [seed]` | the animation above for a fruit of that stiffness [N/mm] |

The scripts in `scripts/caging/` and `scripts/short_grasps/` make the paper's tables and figures; each one's first
lines say what it reads and writes.

## Layout

```
config.yaml           every parameter, with comments; mujoco_sim/config.yaml for the MuJoCo model
configs/<name>.yaml   one experiment each: a base config and the keys it changes
mujoco_sim/           the simulator the results use: CAD gripper, two-stage pins, brake, rigid or deformable fruit
sim/                  an earlier analytic simulator; also the sensor model and the dataset format
models/               the two networks, the SNN's input code, the physics formula, training
analysis/, scripts/   evaluation code and the command-line entry points
tests/                unit tests
paper/                the paper (IEEE LaTeX) and its figures
outputs/experiments/<name>/   <model>_seed<k>.json (scores, config, code version, loss history), .pt, .log
        experiments/earlier/, development/   superseded runs and the first runs on the analytic simulator
        caging/, short_grasps/               scores of the two grasp protocols (scripts/caging, scripts/short_grasps)
        report/                              tables and figures of scripts/evaluate.py
        figures/, demo/                      the paper's figures; plots and frames of scripts/simulate.py
data/                 simulated grasps (35 GB), generated, not committed
```

Experiments: `cage10_*` (brake drawn per grasp from 10 to 24 kPa), `cage43_*` (10 to 43 kPa),
`brake43_lstmchange` and `final_*` (told the pressure), `cage10reg*_lstmchange` (dropout); on short 2 mm grasps
`mujoco_robust_lstm`, `mujoco_robust_lstmchange` and `mujoco_robust_change24` (the SNN). Values in the configs
tagged PLACEHOLDER are guesses waiting for measurements. Everything is seeded: the same config gives the same data.

## Dataset format

A dataset is a dict of arrays (`sim.dataset.load_dataset("data/mujoco/<file>.npz")`). `N` grasps, `T` = longest
grasp; shorter grasps are zero padded, use `lengths`. Pin index = `finger * 25 + iz * 5 + iy` (finger 0 = left).

| Key | Shape | Meaning |
|---|---|---|
| `X` | `[N, T, 51]` float32 | 50 pin readings in N (force + offset + drift + noise, not zeroed), then finger travel [mm] |
| `lengths`, `t` | `[N]`, `[T]` | valid samples per grasp; timestamps [s] |
| `h`, `contact_idx` | `[N, 50]` | first-touch travel per pin [mm] (NaN if never) and its time index (-1 if never) |
| `finger_contact_idx`, `both_contact_idx` | `[N, 2]`, `[N]` | first contact of each finger, and the later of the two |
| `hold_start_idx` | `[N]` | closing stops, hold begins |
| `fruit_force`, `peak_fruit_force` | `[N, T]`, `[N]` | true force on the fruit [N] (the finger that presses harder), and its value when closing stops |
| `fruit_k_f_base`, `y` | `[N]` | the fruit's stiffness [N/mm] (the regression target) and its class: 0 unripe, 1 ripe, 2 overripe |
| `soft_mask`, `k_f_true` | `[N, 50]` | pin touched inside a soft patch; true local stiffness [N/mm] |
| `fruit_*` | | width, length, taper, offset (3), tilt (2), n_patches |
| `split`, `train_idx`, `val_idx`, `test_idx` | | 70 / 15 / 15; the test split uses held-out fruit sizes and positions |
| `pin_yz`, `class_names`, `k_s`, `noise_sigma`, `dt`, `config_yaml` | | metadata and the complete config |
| `d_measured`, `h_measured` | `[N, T]`, `[N, 50]` | MuJoCo only: measured finger travel (`X[..., -1]` is the commanded one) |
| `grasp_index`, `fruit_model` | `[N]`, str | MuJoCo only: number of the grasp in the full dataset; `rigid` or `deformable` |

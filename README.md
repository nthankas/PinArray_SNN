# PinArray_SNN: fruit ripeness from a sensing pin-array gripper (simulation)

A parallel gripper whose two fingers each carry a 5 x 5 array of sliding pins cages a fruit. The pins are held
by a pneumatic brake, and each pin tip carries a small spring with a force sensor. This repo simulates that
gripper and compares three ways of turning the 50 force signals of one grasp into the fruit's stiffness and a
ripeness class (unripe, ripe, overripe): a physics formula (the series-spring model per pin, no training), an
LSTM, and a spiking network (SNN) of the same size. Each method is scored at several points through the grasp
and at several brake pressures, with the force on the fruit at each: how early, and with how little force, can
the ripeness be read? Results are in [EXPERIMENTS.md](EXPERIMENTS.md).

There are two simulators. `mujoco_sim/` is the one the results use: MuJoCo with the CAD gripper, two-stage
pins (tip spring, then the pin slides against the brake) and a rigid fruit on a compliant contact or a
deformable (finite-element) fruit. `sim/` is an earlier analytic model (a spring per pin contact) that also
holds the shared sensor model and dataset format. Parameters are in [config.yaml](config.yaml) and
[mujoco_sim/config.yaml](mujoco_sim/config.yaml); values tagged PLACEHOLDER are guesses waiting for
measurements. Everything is seeded: the same config gives the same data.

| Folder | Contents |
|---|---|
| `sim/`, `mujoco_sim/` | the two simulators |
| `encoding/`, `models/` | the SNN's input code, the two networks, training |
| `baselines/` | the physics formula |
| `analysis/`, `scripts/` | evaluation code and the command-line entry points |
| `configs/`, `outputs/` | the config and the results of each experiment |
| `tests/` | unit tests |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Training and scoring run on a GPU or on the CPU (`--device cpu`; an SNN seed is slow on the CPU). If
`torch.cuda.is_available()` is false on a machine with an NVIDIA GPU, install the torch build for the driver's
CUDA version, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu129`.

## Run

Run from the repo root. Each command has `--help`.

| Command | What it does |
|---|---|
| `python scripts/train.py --sim mujoco --name cage10_snn --model snn --seeds 0 --config configs/cage10_snn_config.yaml` | trains the formula's thresholds and one network (`lstm`, `snn`, or `lstm_spikes` = the LSTM on the SNN's input) per seed into `outputs/experiments/<name>/`; seeds that already have a result file are skipped |
| `python -m scripts.caging.score_pressures 0` | scores every method of a seed at fixed brake pressures (the other scripts in `scripts/caging/` and `scripts/short_grasps/` are run the same way; each header says what it reads and writes) |
| `python scripts/evaluate.py compare mujoco_robust_lstm/lstm mujoco_robust_change24/snn` | accuracy, stiffness error and peak force per travel fraction |
| `python scripts/evaluate.py robustness --lstm mujoco_robust_lstm --snn mujoco_robust_change24` | accuracy with more sensor noise and with dead pins, nothing refitted |
| `python scripts/evaluate.py cross-sim --lstm <exp> --snn <exp> --data <files, {seed} allowed>` | saved models scored on other simulations of the same test grasps (other brake pressures, deformable fruit) |
| `python scripts/evaluate.py energy <exp>/lstm <exp>/snn` | operations and energy per time step (dense and event-driven); SNNs with time-step spike input only |
| `python scripts/evaluate.py latency --lstm <exp> --snn <exp>` | when each method's class settles after both fingers touch |
| `python scripts/evaluate.py index` | one row per result file |
| `python scripts/simulate.py grasp [--config configs/cage10_lstm_config.yaml] [--view] [--fruit deformable]` | one MuJoCo grasp: summary, force plot, viewer |
| `python scripts/simulate.py data --split test --seed 0 [--brake-pressure 31] [--fruit deformable] --out <file>` | a MuJoCo dataset; with `--split test` and a training run's seed, the same fruits as its test split |
| `MUJOCO_GL=egl python -m scripts.caging.grasp_gif 0.33 [brake kPa] [seed]` | an animated grasp of a fruit of that stiffness [N/mm] with the running stiffness estimate and class of the SNN and the LSTM on its input (`outputs/figures/grasp_*.gif`) |
| `python scripts/simulate.py brake-test` | the brake test of the gripper paper in simulation |

On a laptop RTX 5050, one caging seed takes about 30 to 50 minutes for an LSTM and about 5.5 hours for the SNN.
The grasps of a seed are simulated once (8 processes) and cached in `data/mujoco/`.

## Outputs

`outputs/` holds the results and is committed; `data/` (simulated grasps, 35 GB) is generated and is not.

```
outputs/experiments/<name>/   one folder per experiment: <model>_seed<k>.json (results, config, code
                              version, loss history), <model>_seed<k>.pt (weights), <model>.log
outputs/experiments/earlier/  superseded experiments, same layout; passed as earlier/<name>
outputs/experiments/development/   experiments 01 to 06 on the analytic simulator; passed as development/<name>
outputs/caging/               caging grasps: scores at fixed brake pressures, stopping rule (scripts/caging/)
outputs/short_grasps/         2 mm grasps: test-condition sweeps, energy, stopping (scripts/short_grasps/)
outputs/figures/              figures of both
outputs/report/, report_change24/, old/   figures and tables of scripts/evaluate.py (old/: superseded)
outputs/demo/                 plots and frames of scripts/simulate.py
configs/                      the config of each caging experiment, <experiment>_config.yaml
data/mujoco/                  cached MuJoCo grasps
```

Current experiments, caging grasps (brake pressure drawn per grasp): `cage10_*` (10 to 24 kPa), `cage43_*`
(10 to 43 kPa), `brake43_lstmchange` (told the pressure), `final_*`, `cage10reg_lstmchange` (dropout). Short
grasps (2 mm, 43 kPa): `mujoco_robust_change24` (SNN), `mujoco_robust_lstm` (LSTM), `mujoco_robust_lstmchange`
(LSTM on the SNN's input). The scripts in `scripts/caging/` and `scripts/short_grasps/` are run from the repo
root, e.g. `python -m scripts.caging.score_pressures 0`.

## Dataset format

A dataset is a dict of arrays (`sim.dataset.generate_dataset`, saved as `.npz`). `N` grasps,
`T` = longest grasp; shorter grasps are zero padded, use `lengths`. Pin index =
`finger * 25 + iz * 5 + iy` (finger 0 = left).

| Key | Shape | Meaning |
|---|---|---|
| `X` | `[N, T, 51]` float32 | 50 pin readings in N (force + offset + drift + noise, not zeroed), then finger travel [mm] |
| `lengths` | `[N]` | valid samples per grasp |
| `t` | `[T]` | timestamps [s] from the start of the recording |
| `h` | `[N, 50]` | first-touch travel per pin [mm], NaN if the pin never touches |
| `contact_idx` | `[N, 50]` | time index of first touch, -1 if never touched |
| `finger_contact_idx`, `both_contact_idx` | `[N, 2]`, `[N]` | first contact of the left / right finger, and the later of the two |
| `hold_start_idx` | `[N]` | closing stops, hold begins |
| `peak_fruit_force` | `[N]` | true total force on the fruit when closing stops [N] |
| `fruit_force` | `[N, T]` | true force on the fruit [N], over the pins of the finger that presses harder |
| `y` | `[N]` | class id: 0 unripe, 1 ripe, 2 overripe (`class_names`), from `fruit_k_f_base` |
| `soft_mask`, `k_f_true` | `[N, 50]` | pin touched inside a soft patch; true local flesh stiffness [N/mm] |
| `fruit_k_f_base` | `[N]` | the fruit's firmness [N/mm]: the regression target |
| `fruit_*` | | width, length, taper, offset (3), tilt (2), n_patches |
| `split`, `train_idx`, `val_idx`, `test_idx` | | 70 / 15 / 15; the test split uses held-out fruit sizes and positions |
| `pin_yz`, `class_names`, `k_s`, `noise_sigma`, `dt`, `config_yaml` | | metadata and the complete config |
| `d_measured`, `h_measured` | `[N, T]`, `[N, 50]` | MuJoCo only: measured finger travel (`X[..., -1]` is the commanded one) |
| `grasp_index`, `fruit_model` | `[N]`, str | MuJoCo only: number of the grasp in the full dataset; `rigid` or `deformable` |

```python
from sim.dataset import load_dataset
d = load_dataset("data/mujoco/test_seed0.npz")
x_train, y_train = d["X"][d["train_idx"]], d["y"][d["train_idx"]]
```

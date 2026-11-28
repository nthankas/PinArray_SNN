# PinArraySNN - fruit firmness from a pin-array gripper (simulation)

Simulates a parallel gripper whose two fingers each carry a 5 x 5 array of
spring-loaded pins closing on a strawberry, and compares three ways of estimating the
fruit's firmness from the pin signals: a physics baseline, an LSTM and a spiking
network (SNN). Results are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The simulator, baseline and encoder need only numpy, scipy, matplotlib and pyyaml.
`torch` is needed for `models/` and for training. `snntorch` is used by one test only.
If `torch.cuda.is_available()` is false on a machine with an NVIDIA GPU, the default
torch build is newer than the GPU driver: install the build for the driver's CUDA
version instead, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu129 --extra-index-url https://pypi.org/simple`.

Every parameter lives in [config.yaml](config.yaml). Values tagged `PLACEHOLDER`
are guesses waiting for measurements (listed at the bottom of this file).
Everything is seeded: the same config gives bit-identical data.

## Run

Run from the project root. Steps 3 and 4 need the dataset from step 1.

| Step | Command | Output |
|---|---|---|
| 1. Dataset + sanity plot | `python deprecated/generate_data.py` | `data/grasps.npz`, `outputs/figures/sanity_forces.png` |
| 2. Force budget | `python deprecated/force_budget.py` | `outputs/figures/force_budget.png`, `force_budget_ks_sweep.png`, `outputs/numbers/force_budget.json` |
| 3. Physics baseline | `python deprecated/run_physics_baseline.py` | `outputs/figures/baseline_accuracy_vs_travel.png`, `outputs/numbers/baseline_results.json` |
| 4. Spike encoding + rasters | `python deprecated/encode_and_plot.py` | `data/spikes.npz`, `outputs/figures/spike_rasters.png` |
| 5. Train and score a model | `python scripts/run_seeds.py --name <experiment> --model snn --seeds 0 1 2` | `outputs/experiments/<experiment>/` |
| 6. Force needed for an accuracy | `python scripts/force_vs_accuracy.py <experiment>` | printed table, `outputs/experiments/<experiment>/force_vs_accuracy.png` |
| 7. Compare runs | `python scripts/compare_models.py 03_matched_equal/lstm 05c_snn_adlif_nobias/snn` | `outputs/figures/model_comparison.png` |
| 8. List all results | `python scripts/list_experiments.py` | printed table, `outputs/experiments/index.csv` |
| Tests | `python -m pytest` | |
| Real sensor log summary (optional) | `python deprecated/analyze_sensor_log.py [log.csv]` | printed numbers, `outputs/figures/sensor_log.png` |

`generate_data.py` takes `--n`, `--seed`, `--out`; scripts that read the config take
`--config`. 3000 grasps generate in about 30 s. The dataset is about 240 MB
(3000 x 387 x 51 float32).

**Training.** `run_seeds.py` is the only way to train. `--model` is `lstm`, `snn` or
`lstm_spikes` (the LSTM on the SNN's spike input). For each seed it generates that seed's
dataset in memory, runs the baseline and trains the model on it; it does not read
`data/grasps.npz` or `data/spikes.npz`. An experiment is one set of settings: the script
refuses to add seeds to a folder whose files were made with a different config. For other
settings, edit a copy of `config.yaml`, pass it with `--config` and use a new `--name`.
The SNN values in `config.yaml` are the best found so far (experiment 05c). One SNN seed
takes about 2.5 hours on a laptop RTX 5050, one LSTM seed about 10 minutes.

**MuJoCo.** `mujoco_sim/` simulates the gripper in MuJoCo (settings in
`mujoco_sim/config.yaml`): two-stage pins (tip spring with a 3 mm sensing range, then the
pin slides against the pneumatic brake, 43 kPa by default) on a rigid soft-contact fruit
or a deformable one. Its datasets have the format above, with the commanded finger
travel in `X[..., -1]` (the measured one is `d_measured`). `run_seeds.py --sim mujoco`
trains on rigid-fruit MuJoCo data, made with 8 processes and cached per seed and settings
in `data/mujoco/`; result files record the simulator, and analytic and MuJoCo runs cannot
share an experiment folder. Other brake pressures and the deformable fruit are for test
sets only: `scripts/mujoco_generate_data.py --split test --seed <k> [--brake-pressure 31]
[--deformable] --out <file>` makes one (same fruits as the training data of that seed), and
`scripts/cross_simulator.py --snn <exp> --lstm <exp> --data <file, {seed} allowed>` scores
saved models on it without refitting.

The sensor values in the config (sample rate, noise, offset, counts gain) come from one
real single-pin CapSense log, `data/real/capsense_single_pin_2026-11-09.csv`, summarised
by `analyze_sensor_log.py`. `data/` is not committed.

## Layout

```
config.yaml          all parameters
EXPERIMENTS.md       experiment log: question, settings, results and findings of every run
sim/geometry.py      pin grid, tapered-ellipsoid fruit, ray casting, soft patches
sim/contact.py       series-spring contact, stroke limit, Kelvin-Voigt, closing profile
sim/sensor.py        force noise, force -> raw counts
sim/dataset.py       single-grasp simulation, dataset generation, save/load
baselines/physics.py series-formula inversion, thresholds, soft-spot flagging
encoding/delta.py    ON/OFF delta spike encoding
models/data.py       model inputs, targets, pin symmetries
models/nets.py       the LSTM and the SNN
models/train.py      training loop and evaluation shared by both
mujoco_sim/          MuJoCo gripper, rigid and deformable fruit, grasp runner, datasets
scripts/             the entry points above
tests/               unit tests
```

## Outputs

`data/` and `outputs/` are generated and not committed.

```
data/grasps.npz                 the dataset (step 1)
data/spikes.npz                 its spike encoding (step 4)
data/mujoco/                    cached MuJoCo training data of run_seeds.py --sim mujoco
data/real/                      real sensor logs
outputs/figures/                plots from steps 1 to 4 and 7, and the sensor log plot
outputs/numbers/                the numbers behind those plots, as JSON
outputs/experiments/<name>/     one folder per experiment (step 5)
outputs/experiments/index.csv   one row per result file (step 8)
outputs/archive/                superseded files, with a README saying what each is
```

Naming: lowercase with underscores, dates as `YYYY-MM-DD`.
- Figures and numbers have fixed names and are overwritten when the script is rerun.
- Experiments are `<two-digit number><optional letter>_<short description>`, e.g.
  `05c_snn_adlif_nobias`. The letter marks variants run together.
- Inside an experiment folder: `<model>_seed<k>.json` (results, config, code version),
  `<model>_seed<k>.pt` (weights), `<model>.log`, `config.yaml` if the run did not use the
  root config, and a `README.md` with the question, status and caveats.
- Other datasets are `data/grasps_<what>.npz`; real logs are
  `data/real/<sensor>_<setup>_<date>.csv`.
- Result files are not deleted. What is replaced moves to `outputs/archive/`.

## Model

**Frame.** Fingers close along x. Left finger at -x moving +x, right finger at +x
moving -x. Pins slide along x only. Pin index = `finger * 25 + iz * 5 + iy`
(finger 0 = left), so channels 0-24 are the left finger and 25-49 the right.

**Fruit.** Tapered ellipsoid of revolution (`taper = 0` is a plain ellipsoid, larger
is more conical), fixed in space. Size, taper, x/y/z offset and tilt are drawn from a
random stream that is separate from the one that draws the firmness, so geometry cannot
predict the label.

**Contact.** For each pin a ray along x from the pin centre gives `h_i`, the finger
travel at first touch (a miss means the pin never touches). Past contact the travel
`g = d - h_i` splits between pin slide `x_i` and fruit dent `delta_i` with equal force:

```
free pin:      F_i = k_eff * g,   k_eff = k_s * k_f,i / (k_s + k_f,i)
bottomed out:  x_i = stroke,      F_fruit,i = k_f,i * (g - stroke)
```

The pin bottoms out at `g* = stroke * (1 + k_s / k_f,i)`, where both expressions equal
`k_s * stroke`, so the force is continuous. (The brief's
`k_f * (d - h - stroke) + k_s * stroke` double-counts `k_s * stroke` and would jump
there.) The **sensed** force is `k_s * x_i`, because the sensor measures pin
displacement, so it saturates at `k_s * stroke` while the force on the fruit keeps
rising. The dataset stores the sensed force in `X` and the true force on the fruit in
`fruit_force`.

**Flesh stiffness.** Each fruit draws one firmness `k_f`, log-uniform over
`k_f_range_rel` times `k_f_reference` (0.5 N/mm, the nominal `k_s`), i.e. 0.075 to
1.5 N/mm. Each contact point varies by a few percent, and soft patches multiply `k_f`
locally. The reference is absolute so that sweeping `k_s` in the force budget does not
change the fruit.

**Targets.** The firmness is the primary target (`fruit_k_f_base`, a number). The
ripeness class `y` is derived from it with two edges (`class_edges_rel`): the classes
tile the firmness range with no gap, so a fruit near an edge can only be classified as
well as its firmness can be estimated.

**Viscoelasticity** (on by default). Kelvin-Voigt damper `c_i = tau * k_f,i` in
parallel with each flesh spring. Force is slightly higher while closing and relaxes to
the elastic value during the hold.

**Closing.** Fast approach, slow zone, stop `extra_travel_mm` after the later of the
two finger contacts, then hold. Recording starts `pre_contact_s` before the first
contact, so grasps have different lengths.

**Travel fractions.** Every method is scored at seven points of the squeeze: 5, 10, 20,
40, 60, 80 and 100% of the travel after both fingers touch
(`baseline.travel_fractions`). Below 100% only the samples up to that point are used; at
100% the hold is included. This answers "how early, and at how little force, can we tell?".

**Sensor.** The physics runs at 1 kHz; the sensor samples it at `sensor.sample_rate_hz`
(40 Hz) and each pin reads

```
reading = true sensed force + offset (constant per pin per grasp) + drift * t + white noise
```

The offset stands in for the real sensor not returning to its rest level after a
release; the stored data is **not zeroed**, so anything using absolute values must zero
each pin on its pre-contact samples first. At the measured noise (0.11 N per sample) a
single sample is about as noisy as a soft fruit's entire signal, which is why the
closing is slow (1 mm/s) and why the baseline fits whole ramps instead of thresholding
samples.

**Simplifications to keep in mind.**
- Contact is ray-cast from the pin centre; the 4 mm tip diameter is ignored.
- Winkler foundation: pins do not interact through the flesh.
- The fruit does not move. With an x offset the first finger travels `2 * |offset_x|`
  further than the second before closing stops, so its force is higher than the
  force-budget numbers (which use a centred fruit). `generate_data.py` prints the peak
  force actually reached per class.
- The stop condition uses the true contact time, not one detected from noisy signals.
- Sensor offset and drift are electrical only: a pin that "did not return" is not
  modelled as physically sitting further back. Sampling is regular; the real log's
  interval varied from 17 to 70 ms. Hysteresis during unloading is not modelled (the
  simulated grasp only loads and holds).

## Dataset format (`data/grasps.npz`)

`N` grasps, `T` = longest grasp. Shorter grasps are zero padded; use `lengths`.

| Key | Shape | Meaning |
|---|---|---|
| `X` | `[N, T, 51]` float32 | 50 pin readings in N (force + offset + drift + noise, not zeroed), then finger travel [mm] |
| `lengths` | `[N]` | valid samples per grasp |
| `t` | `[T]` | timestamps [s] from the start of the recording |
| `h` | `[N, 50]` | first-touch travel per pin [mm], NaN if the ray misses |
| `contact_idx` | `[N, 50]` | time index of first touch, -1 if never touched |
| `finger_contact_idx` | `[N, 2]` | first contact of the left / right finger |
| `both_contact_idx` | `[N]` | later of the two |
| `hold_start_idx` | `[N]` | closing stops, hold begins |
| `peak_fruit_force` | `[N]` | true total force on the fruit when closing stops [N] |
| `fruit_force` | `[N, T]` | true force on the fruit at every sample [N]: the total over one finger's pins, for whichever finger presses harder. Used for the peak force at each travel fraction |
| `y` | `[N]` | class id: 0 unripe, 1 ripe, 2 overripe (`class_names`), derived from `fruit_k_f_base` |
| `soft_mask` | `[N, 50]` | 1 if the pin touched inside a soft patch |
| `k_f_true` | `[N, 50]` | true local flesh stiffness [N/mm] |
| `fruit_k_f_base` | `[N]` | the fruit's firmness [N/mm]: the regression target |
| `fruit_*` | | width, length, taper, offset (3), tilt (2), n_patches |
| `split`, `train_idx`, `val_idx`, `test_idx` | | 70 / 15 / 15 split |
| `pin_yz`, `class_names`, `k_s`, `noise_sigma`, `dt` | | metadata |
| `config_yaml` | | the complete config the file was generated with, as YAML text |

A file generated before `fruit_force` was added does not have that key; regenerating
with the same config gives the same data plus the key. The **test split uses held-out ranges**: fruit sizes and y/z/x offsets outside the
train/val ranges (`fruit.ranges.heldout` in the config).

Raw counts: set `sensor.save_counts: true` to also store `X_counts`, or convert on the
fly with `sim.dataset.counts_view(data, cfg)` / `sim.sensor.force_to_counts`.

```python
from sim.dataset import load_dataset
d = load_dataset("data/grasps.npz")
x_train, y_train = d["X"][d["train_idx"]], d["y"][d["train_idx"]]   # [n, T, 51], [n]
len_train = d["lengths"][d["train_idx"]]                            # mask the padding with this
```

Spikes (`data/spikes.npz`): `spikes [N, T, 102]` uint8, channels 0-50 = ON (50 pins,
travel), 51-101 = OFF (same order), plus `thresholds` and the labels, splits and
contact indices copied from the dataset. The file does not store its config. A signal
spikes when it has changed by more than its threshold since its last spike. Because the
readings are noisy, the force channels first pass through a causal moving average
(`encoding.smooth_samples`); the per-pin offset has no effect, since only changes are
encoded. The force threshold is one sigma of the smoothed noise, so noise alone fires
each pin about 3 times a second, ON and OFF alike; the signal is the surplus of ON over
OFF spikes. A threshold four times higher looks cleaner but throws the signal away with
the noise.

To swap in another simulator, produce an `.npz` with the same keys; the baseline, the
encoder and the models only read these keys.

## Physics baseline

Per pin, a ramp `reading = b + a * max(d - h, 0)` is fitted over a grid of candidate
contact travels `h`; a pin counts as touching only if its ramp is `detect_sigma` noise
sigmas strong. The zero level `b` is then the mean reading before contact and a straight
line through the samples after contact gives the slope and `h_i`. Each pin is also given
a straight-line drift term (`baseline.fit_drift`), solved together with the slope. The
slope is `F_i / (d - h_i)`, the effective stiffness; nothing comes from the ground truth.
The series formula is inverted to get `k_f,i`, and the fruit stiffness is the
travel-weighted mean `sum (d - h_i) k_f,i / sum (d - h_i)`. Two thresholds on that value
(fitted on train) give the class. A pin is flagged as a soft spot when its slope is
clearly below the rest of the same fruit: more than `z` standard errors below, and below
a ratio of, the precision-weighted mean over the fruit's pins (both chosen on train).
All of this is repeated at each travel fraction.

Two things make soft-spot detection work at all with the measured sensor noise:

- **Drift must be fitted.** A pin that never touches but drifts looks exactly like a
  soft pin that touched. Drift and a contact ramp can only be told apart by the flat
  signal before contact and during the hold, which is why the recording starts 3 s
  before contact and holds for 1 s.
- **Pins are compared with the whole fruit, not just their neighbours**, and each pin's
  own uncertainty is taken into account. A neighbour-only ratio test was far too noisy.

The baseline inverts the simulator's own formula, so this simulator favours it.

## Learned models

Both models estimate the fruit's log firmness at every time step; the ripeness class is
read off the estimate with the config's class edges. They share one layout
([models/nets.py](models/nets.py)): the same small recurrent network runs on every pin
(that pin's signal plus the finger travel), the pins are pooled, and a readout gives the
estimate. Sharing weights across pins is what lets them handle fruit positions outside
the training range.

- **LSTM**: reads the readings directly, each pin zeroed on its first second.
- **SNN**: leaky integrate-and-fire neurons reading the delta spikes, trained with a
  surrogate gradient. Per pin there is a spiking layer and a recurrent spiking layer; the
  pooled spikes feed a third spiking layer, and the output is the membrane potential of a
  neuron without a threshold. The neuron is written out by hand in `models/nets.py`
  (faster than calling snnTorch at every step); `tests/test_models.py` checks that it
  gives the same spikes and gradients as `snntorch.Leaky`.

Options, set per model under `models` in the config:

| Key | Values | Meaning |
|---|---|---|
| `pool` (both) | `attention`, `mean` | how the pins are combined. Attention is a weighted average whose weights the model computes; it needs a division across pins, which is not a plain spiking operation |
| `neuron` (SNN) | `lif`, `adlif` | `adlif` gives every neuron a second, slower variable (adaptation), so it remembers for longer |
| `bias` (SNN) | `true`, `false` | `false` removes the constant input of the spiking layers, so a neuron can only fire in response to spikes |
| `init_rate` (SNN) | number or `null` | with `bias: false`: scale the starting weights until each layer fires about this often per step. Without it a bias-free SNN starts almost silent and does not train |

Training ([models/train.py](models/train.py)) takes the loss at the cut index of all
seven travel fractions at once (weighted by `models.fraction_weights`), mirrors the pin
grid at random (firmness does not depend on orientation), and keeps the weights with the
lowest validation loss.

**Results** are in [EXPERIMENTS.md](EXPERIMENTS.md), one entry per experiment. In short:
the LSTM is 1 to 4 points ahead of the baseline at 20 to 80% travel and behind it at full
travel (five seeds). The best SNN so far (attention pooling, adaptive neurons, no biases;
one seed) is within half a point of the LSTM at full travel and 3 to 5 points behind it
earlier.

## PLACEHOLDER values to replace with measurements

| Config key | Current value | What to measure |
|---|---|---|
| `gripper.stroke_mm` | 10 | pin stroke before it bottoms out |
| `fruit.ranges.*.width_mm`, `length_mm` | 25-40, 30-45 mm overall | strawberry size distribution |
| `fruit.ranges.*.offset_x/y/z_mm` | up to ±1 / ±3 / ±3 mm | grasp positioning error |
| `fruit.taper`, `fruit.tilt_deg` | 0.15-0.45, ±8° | fruit shape and orientation spread |
| `fruit.k_f_range_rel` | 0.15-3.0 (x 0.5 N/mm) | softest and stiffest fruit flesh |
| `fruit.class_edges_rel` | 0.41, 1.1 (x 0.5 N/mm) | firmness at which overripe becomes ripe, and ripe becomes unripe |
| `fruit.point_variation` | 0.05 | point-to-point stiffness spread on one fruit |
| `fruit.soft_spots.probability`, `radius_mm`, `factor` | 0.4, 4-8 mm, 0.2-0.5 | soft-spot prevalence, size, softening |
| `fruit.viscoelastic.tau_s` | 0.03 s | relaxation time from a hold test |
| `closing.open_gap_mm`, `slow_zone_gap_mm` | 56, 48 mm | gripper opening and where the slow zone starts |
| `closing.fast_speed_mm_s`, `slow_speed_mm_s` | 10, 1 mm/s per finger | closing speeds |
| `closing.extra_travel_mm` | 2 mm | squeeze depth after both-finger contact |
| `closing.hold_s` | 1 s | hold time |
| `sensor.drift_sigma_N_per_s` | 0.03 N/s | baseline drift during a grasp |
| `sensor.counts.nonlinearity`, `gap0_mm` | linear, 12 mm | shape of the counts-vs-displacement curve |
| `force_budget.widths_mm`, `length_to_width`, `taper` | 25 / 32.5 / 40 mm, 1.15, 0.3 | representative fruit for the force budget |

Rough values taken from one hand-pressed single-pin log (tagged `MEASURED` in the
config); redo them with a calibration run at known displacements or loads:

| Config key | Current value | Basis |
|---|---|---|
| `sensor.sample_rate_hz` | 40 Hz | log averaged 39 Hz |
| `sensor.noise_sigma_N` | 0.11 N | 44 counts at 400 counts/N |
| `sensor.offset_sigma_N` | 0.7 N | signal stayed 0.66 N (std) higher after each release |
| `sensor.counts.gain_counts_per_N`, `offset_counts` | 400, 50670 | median press 2000 counts, assumed to be a full 10 mm stroke (5 N) |

Taken from the finger CAD: 5 x 5 pins at 7.5 mm pitch, 4 mm tip collar on a 3 mm rod.
`k_s = 0.5 N/mm` is the measured constant of the 0.4 x 5 x 30 mm spring. The 8 N bruise
threshold is from the brief.

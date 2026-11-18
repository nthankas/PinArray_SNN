# PinArraySNN — fruit firmness from a pin-array gripper (simulation)

Simulates a parallel gripper whose two fingers each carry a 5 x 5 array of
spring-loaded pins closing on a strawberry. Contains a simple physics simulator, a
force-budget check, a physics-only baseline, a delta spike encoder, and two learned
models (an LSTM and a spiking network) that estimate fruit firmness from the pin
signals.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The simulator, baseline and encoder need only numpy, scipy, matplotlib and pyyaml.
`torch` and `snntorch` are needed for `models/` only. If `torch.cuda.is_available()` is
false on a machine with an NVIDIA GPU, the default torch build is newer than the GPU
driver: install the build for the driver's CUDA version instead, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu129 --extra-index-url https://pypi.org/simple`.

Every parameter lives in [config.yaml](config.yaml). Values tagged `PLACEHOLDER`
are guesses waiting for measurements (listed at the bottom of this file).
Everything is seeded: the same config gives bit-identical data.

## Run

Run from the project root, in this order (steps 3 to 5 need the dataset from step 1):

| Step | Command | Output |
|---|---|---|
| 1. Dataset + sanity plot | `python scripts/generate_data.py` | `data/grasps.npz`, `outputs/sanity_forces.png` |
| 2. Force budget | `python scripts/force_budget.py` | `outputs/force_budget.png`, `outputs/force_budget_ks_sweep.png`, `outputs/force_budget.json` |
| 3. Physics baseline | `python scripts/run_physics_baseline.py` | `outputs/baseline_accuracy_vs_travel.png`, `outputs/baseline_results.json` |
| 4. Spike encoding + rasters | `python scripts/encode_and_plot.py` | `data/spikes.npz`, `outputs/spike_rasters.png` |
| 5. Train the LSTM / the SNN | `python scripts/train_model.py --model lstm` (or `snn`) | `outputs/<model>_results.json`, `outputs/<model>.pt` |
| 6. Compare the three methods | `python scripts/compare_models.py` | `outputs/model_comparison.png` |
| Tests | `python -m pytest` | |
| Real sensor log summary (optional) | `python scripts/analyze_sensor_log.py [log.csv]` | printed numbers, `outputs/sensor_log.png` |

`generate_data.py` takes `--n`, `--seed`, `--out`; every script takes `--config`.
3000 grasps generate in about 30 s. The dataset is about 240 MB (3000 x 387 x 51 float32).

The sensor values in the config (sample rate, noise, offset, counts gain) come from one
real single-pin CapSense log, summarised by `analyze_sensor_log.py`. The log itself is
kept in `data/real/`, which is not committed.

## Layout

```
config.yaml          all parameters
sim/geometry.py      pin grid, tapered-ellipsoid fruit, ray casting, soft patches
sim/contact.py       series-spring contact, stroke limit, Kelvin-Voigt, closing profile
sim/sensor.py        force noise, force -> raw counts
sim/dataset.py       single-grasp simulation, dataset generation, save/load
baselines/physics.py series-formula inversion, thresholds, soft-spot flagging
encoding/delta.py    ON/OFF delta spike encoding
models/data.py       model inputs, targets, pin symmetries
models/nets.py       the LSTM and the SNN
models/train.py      training loop and evaluation shared by both
scripts/             the entry points above
tests/               unit tests
```

## Model

**Frame.** Fingers close along x. Left finger at -x moving +x, right finger at +x
moving -x. Pins slide along x only. Pin index = `finger * 25 + iz * 5 + iy`
(finger 0 = left), so channels 0-24 are the left finger and 25-49 the right.

**Fruit.** Tapered ellipsoid of revolution (`taper = 0` is a plain ellipsoid, larger
is more conical), fixed in space. Size, taper, x/y/z offset and tilt are drawn from a
random stream that is separate from the one that draws the ripeness label, so
geometry cannot predict the label.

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
there.) The **sensed** force is `k_s * x_i` — the sensor measures pin displacement —
so it saturates at `k_s * stroke` while the force on the fruit keeps rising. The dataset
stores the sensed force.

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
| `y` | `[N]` | class id: 0 unripe, 1 ripe, 2 overripe (`class_names`), derived from `fruit_k_f_base` |
| `soft_mask` | `[N, 50]` | 1 if the pin touched inside a soft patch |
| `k_f_true` | `[N, 50]` | true local flesh stiffness [N/mm] |
| `fruit_k_f_base` | `[N]` | the fruit's firmness [N/mm]: the regression target |
| `fruit_*` | | width, length, taper, offset (3), tilt (2), n_patches |
| `split`, `train_idx`, `val_idx`, `test_idx` | | 70 / 15 / 15 split |
| `pin_yz`, `k_s`, `noise_sigma`, `dt`, `config_yaml` | | metadata |

The **test split uses held-out ranges**: fruit sizes and y/z/x offsets outside the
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
contact indices copied from the dataset. A signal spikes when it has changed by more
than its threshold since its last spike. Because the readings are noisy, the force
channels first pass through a causal moving average (`encoding.smooth_samples`); the
per-pin offset has no effect, since only changes are encoded. The force threshold is
one sigma of the smoothed noise, so noise alone fires each pin about 3 times a second,
ON and OFF alike; the signal is the surplus of ON over OFF spikes. A threshold four
times higher looks cleaner but throws the signal away with the noise.

To swap in another simulator (e.g. a MuJoCo soft body), produce an `.npz` with the
same keys; the baseline and the encoder only read this file.

## Physics baseline

Per pin, a ramp `reading = b + a * max(d - h, 0)` is fitted over a grid of candidate
contact travels `h`; a pin counts as touching only if its ramp is `detect_sigma` noise
sigmas strong. The zero level `b` is then the mean reading before contact and a straight
line through the samples after contact gives the slope and `h_i`. Each pin is also given
a straight-line drift term (`baseline.fit_drift`), solved together with the slope. The
slope is `F_i / (d - h_i)`, the effective stiffness; nothing comes from the ground truth. The series
formula is inverted to get `k_f,i`, and the fruit stiffness is the travel-weighted mean
`sum (d - h_i) k_f,i / sum (d - h_i)`. Two thresholds on that value (fitted on train)
give the class. A pin is flagged as a soft spot when its slope is clearly below the
rest of the same fruit: more than `z` standard errors below, and below a ratio of, the
precision-weighted mean over the fruit's pins (both chosen on train). The evaluation
repeats all of this using only the first 20-100 % of the travel after both-finger
contact; at 100 % the hold is used as well.

Two things make soft-spot detection work at all with the measured sensor noise:

- **Drift must be fitted.** A pin that never touches but drifts looks exactly like a
  soft pin that touched. Drift and a contact ramp can only be told apart by the flat
  signal before contact and during the hold, which is why the recording starts 3 s
  before contact and holds for 1 s.
- **Pins are compared with the whole fruit, not just their neighbours**, and each pin's
  own uncertainty is taken into account. A neighbour-only ratio test was far too noisy.

## Learned models

Both models estimate the fruit's log firmness at every time step; the ripeness class is
read off the estimate with the config's class edges. They share one layout
([models/nets.py](models/nets.py)): the same small recurrent network runs on every pin
(that pin's signal plus the finger travel), the pins are pooled, and a readout gives the
estimate. Sharing weights across pins is what lets them handle fruit positions outside
the training range.

- **LSTM**: reads the readings directly, each pin zeroed on its first second.
- **SNN**: leaky integrate-and-fire neurons (snnTorch, surrogate gradient) reading the
  delta spikes. The output is the membrane potential of a neuron without a threshold.

Training ([models/train.py](models/train.py)) takes the loss at the cut index of all five
travel fractions at once, mirrors the pin grid at random (firmness does not depend on
orientation), and keeps the weights with the lowest validation loss. Hyperparameters are
under `models` in the config.

Test split, one training run each (450 grasps, so about 1.5 points of sampling error):

| Travel used | Baseline accuracy | LSTM accuracy | Baseline firmness error | LSTM firmness error |
|---|---|---|---|---|
| 20 % | 84.0 % | 83.3 % | 15.2 % | 16.4 % |
| 40 % | 84.4 % | 88.4 % | 14.1 % | 14.5 % |
| 60 % | 85.8 % | 88.9 % | 12.8 % | 12.9 % |
| 80 % | 89.1 % | 90.0 % | 10.7 % | 11.7 % |
| 100 % | 93.1 % | 90.2 % | 7.0 % | 10.3 % |

The LSTM is level with the baseline for most of the squeeze and behind it once the hold
is included. The baseline inverts the simulator's own formula, so this simulator favours
it. The SNN has not had a full training run yet; a 15-epoch trial reached 84 % at full
travel.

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

Rough values taken from one hand-pressed single-pin log (tagged `MEASURED` in the
config); redo them with a calibration run at known displacements or loads:

| Config key | Current value | Basis |
|---|---|---|
| `sensor.sample_rate_hz` | 40 Hz | log averaged 39 Hz |
| `sensor.noise_sigma_N` | 0.11 N | 44 counts at 400 counts/N |
| `sensor.offset_sigma_N` | 0.7 N | signal stayed 0.66 N (std) higher after each release |
| `sensor.counts.gain_counts_per_N`, `offset_counts` | 400, 50670 | median press 2000 counts, assumed to be a full 10 mm stroke (5 N) |
| `force_budget.widths_mm`, `length_to_width`, `taper` | 25 / 32.5 / 40 mm, 1.15, 0.3 | representative fruit for the budget |

Taken from the finger CAD: 5 x 5 pins at 7.5 mm pitch, 4 mm tip collar on a 3 mm rod.
`k_s = 0.5 N/mm` is the measured constant of the 0.4 x 5 x 30 mm spring. The 8 N bruise
threshold is from the brief.

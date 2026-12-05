# Experiment log

## Summary (2026-12-04)

Main protocol: caging grasps with the brake pressure drawn per grasp. Earlier protocol: short grasps (2 mm
after contact, 43 kPa in training), which have more seeds and more test conditions. Mean +- standard deviation
over seeds; differences are per seed, with the number of seeds on which the first method is ahead.

| Finding | Evidence | Status |
|---|---|---|
| The SNN beats the usual LSTM when the brake pressure varies | Caging, 4 seeds: 11 to 32 points ahead from 12 kPa up, every seed. Short grasps tested at 14 to 20 kPa, 5 seeds: 6 to 18 ahead, every seed | Supported |
| That gap is the input, not the spiking | An LSTM on the SNN's input (changes per travel step) is level with the SNN or ahead at every trained pressure (4 + 3 seeds caging, 5 seeds short) | Supported |
| The formula matches the networks on clean data | Caging 14 to 24 kPa: formula 89 to 91, LSTM on changes 86 to 89, SNN 84 to 86; differences within the seed spread | Supported |
| Below about 12 kPa nothing can be read | Every method at 33 to 53% at 10 kPa, 4 seeds. The pin slides at 0.11 N, the sensor noise | Observed; the cause is an argument |
| More pressure adds force, not accuracy | 14 kPa 4.0 N, 17 kPa 5.8 N, 24 kPa 8.5 N, 43 kPa 13.6 N; accuracy flat from 14 kPa | Supported |
| Outside the trained pressures the SNN holds up better than the LSTM on its input | Caging trained 10 to 24, tested 43 kPa: +10.3 +- 9.0 (4 of 4, paired t p about 0.1). Short grasps trained 43, tested 14 / 17 / 20 kPa: +5.2 (5 of 5), +7.8 (4 of 5), +1.6 (4 of 5) | Supported with moderate evidence; the cause is a hypothesis |
| Telling the network the brake pressure helps | Validation loss 0.077 to 0.088 against 0.097 to 0.114, 3 seeds; 2 to 3 points at every read-out point | Supported |
| The SNN copes with untrained closing speeds | 3 mm/s: SNN 44, LSTMs 68, formula 89 (short grasps, 5 seeds) | Not supported: the SNN is the worst |
| The SNN uses less energy | Operation count, event-driven: 47 against 579 uJ per grasp for the LSTM on the same input (5 seeds). 8-bit weights keep its accuracy | Supported as an estimate |

## Caging grasps, more seeds and a wider brake range (2026-12-02 to 12-04)

Files: `configs/`, `outputs/caging/`, scripts in `scripts/caging/`. Networks as in the cage10 section below.

**Trained on 10 to 24 kPa (cage10_*), 4 seeds, fixed brake pressures, nothing refitted.** Accuracy [%] when the
fingers stop (`python -m scripts.caging.seed_spread`):

| brake [kPa] | force [N] | formula | LSTM | LSTM on changes | SNN | SNN - LSTM on changes |
|---|---|---|---|---|---|---|
| 10 | 1.7 | 42.8 +- 2.1 | 33.1 +- 2.1 | 53.1 +- 3.1 | 39.1 +- 5.1 | -14.0 +- 2.9 (0 of 4) |
| 12 | 2.7 | 69.2 +- 2.3 | 37.7 +- 4.1 | 78.3 +- 2.9 | 64.2 +- 14.0 | -14.1 +- 16.1 (1 of 4) |
| 13 | 3.4 | 86.2 +- 1.3 | 45.6 +- 7.5 | 84.7 +- 2.3 | 77.7 +- 9.9 | -7.0 +- 11.5 (1 of 4) |
| 14 | 4.0 | 89.6 +- 1.6 | 55.4 +- 5.7 | 86.3 +- 2.6 | 83.6 +- 5.2 | -2.7 +- 7.4 (2 of 4) |
| 17 | 5.8 | 89.4 +- 1.2 | 72.1 +- 6.6 | 88.9 +- 2.9 | 86.1 +- 1.9 | -2.9 +- 3.6 (1 of 4) |
| 24 | 8.5 | 91.3 +- 1.6 | 75.6 +- 3.1 | 88.7 +- 4.7 | 86.2 +- 1.5 | -2.5 +- 5.6 (1 of 4) |
| 43 (not trained) | 13.6 | 90.1 +- 1.8 | 63.7 +- 7.9 | 74.0 +- 8.0 | 84.3 +- 2.4 | +10.3 +- 9.0 (4 of 4) |

At 43 kPa per seed: SNN 86.4, 84.9, 80.9, 84.9; LSTM on changes 73.3, 81.3, 78.2, 63.1. Seed 4 of cage10_snn
was stopped before it finished and is not used.

Loss at the chosen epoch (train / validation, range over seeds): LSTM on changes 0.134 to 0.147 / 0.137 to
0.162, SNN 0.163 to 0.193 / 0.166 to 0.187, LSTM 0.209 to 0.312 / 0.219 to 0.281. No validation curve turns
upward.

**Error by class at 43 kPa** (`scripts/caging/error_by_class.py`, seeds 0 and 3): mean signed error of log k
for unripe fruit at 10 / 20 / 40 / 60% travel / fingers stop. LSTM on changes: -0.08, -0.17, -0.48, -0.62,
-0.56 (seed 0) and -0.07, -0.13, -0.36, -0.42, -0.46 (seed 3). SNN: -0.15 to -0.19 throughout (seed 0); drifts
to -0.31 at 60% and back to -0.09 (seed 3). The LSTM reads firm fruit as soft once the ramp outlasts the longest
firm-fruit ramp of the trained pressures. Hypothesis, not tested: it uses ramp length as a cue.

**Trained on 10 to 43 kPa (cage43_*), 3 seeds (SNN 1 seed), brake drawn per grasp.** Accuracy [%] at 5 / 10 /
20 / 40 / 60 / 80% travel / end of the hold:

| | 5 | 10 | 20 | 40 | 60 | 80 | end |
|---|---|---|---|---|---|---|---|
| formula | 74.6 | 81.6 | 86.1 | 89.3 | 89.5 | 89.0 | 80.8 |
| LSTM | 73.7 | 77.6 | 78.7 | 78.7 | 78.1 | 78.6 | 81.0 |
| LSTM on changes | 79.9 | 83.6 | 86.7 | 88.2 | 89.1 | 89.7 | 87.8 |
| LSTM on changes, told the pressure (brake43_lstmchange) | 82.0 | 85.7 | 89.4 | 91.4 | 91.5 | 90.9 | 90.4 |
| SNN, seed 0 | 67.6 | 77.3 | 83.6 | 88.4 | 89.6 | 91.1 | 87.3 |
| SNN told the pressure, pin-grid input, learned thresholds (final_snn), 2 seeds | 76.4 | 83.6 | 85.6 | 88.2 | 87.2 | 85.3 | 83.2 |

With the test pressure inside the trained range the SNN's lead over the LSTM on changes is gone (one SNN seed).
The formula's estimate as an extra network input did not lower the validation loss (final_phys_lstmchange,
under `earlier/`).

**Stopping rule** (`scripts/caging/stop_margin.py`, cage10 networks, brake 10 to 24 kPa per grasp): stop at the
first read-out point where log k is at least m from both class boundaries; m is the smallest margin whose
validation accuracy is within 1 point of deciding when the fingers stop. Test accuracy [%] / mean peak force [N]
with the rule, against deciding when the fingers stop (5.5 N). Seeds 0 / 1 / 2 / 3, LSTM on changes: 80.4 / 4.2 , 86.9 / 4.6 , 86.0 / 4.9 , 83.6 / 4.8 against 81.3 / 88.2 / 87.1 / 83.8; SNN: 79.2 / 5.0 , 73.2 / 4.1 , 82.2 / 4.9 , 82.4 / 5.1 against 79.3 / 72.2 / 83.1 / 82.9.
A fixed read-out at 40% of the travel (3.7 N) is at least as accurate and gentler in 7 of these 8 cases
(LSTM on changes 82.4 / 88.0 / 87.6 / 85.8, SNN 79.8 / 80.7 / 82.0 / 85.6), so the rule as tuned (to match the accuracy at the stop) does not beat a fixed point.

**Second regularized run of seed 0 (cage10reg2_lstmchange, 2026-12-04).** The same data and settings with other
initial weights (`models.init_seed: 1000`; unset, the seed is used as before). It converged: best validation loss
0.167 at epoch 141; 17 / 24 / 43 kPa when the fingers stop 86.9 / 87.6 / 85.1. With this run for seed 0 the
regularized LSTM is at 82.6 +- 3.2 at 43 kPa (85.1, 85.1, 78.4, 81.8), above the unregularized one on 4 of 4 seeds
(by 0.2 to 18.7), and the SNN is ahead by 1.7 +- 1.5 (3 of 4 seeds). One of the five regularized runs failed.

**Check of the equal SNN errors at 24 and 43 kPa (seed 0, 2026-12-04).** The two test sets differ (33.7 % of the
input entries, mean |dF| 0.04 N). Per firm fruit, 43 minus 24 kPa in log k at 10 / 20 / 40 / 60 % / stop, mean
|change| (max): SNN 0.013 / 0.019 / 0.036 / 0.051 / 0.057 (0.22), LSTM on changes 0.057 / 0.126 / 0.357 / 0.443 /
0.310 (0.89). So the equal class means are not the same data scored twice.

**Energy, checked 2026-12-04.** `scripts/short_grasps/energy_inputs.py` already counts the first layer of the
changes-input SNN (a multiply-add per weight per step, 2 x 83 x 50 at 4.6 pJ = 38 nJ, under "analog input into layer
1"); the stored `input_spikes_per_step` of 0 only means no input spikes. The stored 320.5 nJ per step cannot be
reached without that term (the every-step parts sum to 166 nJ plus at most 32 nJ for layer 3's input, against 218
stored). So 47 uJ per grasp and 12 times less than the LSTM on the same input (579 uJ) stand. A note here earlier
today added the 38 nJ a second time (52 uJ, 11 times); that was a double count.

**Regularized LSTM on changes (cage10reg_lstmchange, 2026-12-04).** Is the drop of the LSTM on changes at 43 kPa
overfitting that regularization removes? `configs/cage10reg_lstmchange.yaml` is cage10_lstmchange with
dropout 0.3 on the LSTM outputs and weight decay 1e-2 instead of 1e-4 (fixed in advance, not searched), seeds 0
to 3, scored by `python -m scripts.caging.score_pressures <seed> cage10reg`. Test accuracy [%] when the fingers
stop, per seed 0 / 1 / 2 / 3:

| | best val. loss | 17 kPa | 24 kPa | 43 kPa | 43 kPa mean |
|---|---|---|---|---|---|
| LSTM on changes | 0.158 / 0.147 / 0.162 / 0.137 | 84.9 / 91.6 / 90.2 / 89.1 | 82.4 / 93.8 / 88.7 / 90.0 | 73.3 / 81.3 / 78.2 / 63.1 | 74.0 +- 8.0 |
| regularized | 0.306 / 0.146 / 0.164 / 0.138 | 58.7 / 91.8 / 90.9 / 88.0 | 59.1 / 92.4 / 89.6 / 90.7 | 58.9 / 85.1 / 78.4 / 81.8 | 76.1 +- 11.8 |
| SNN | | 86.2 / 84.7 / 88.7 / 84.7 | 86.4 / 84.7 / 88.2 / 85.6 | 86.4 / 84.9 / 80.9 / 84.9 | 84.3 +- 2.4 |

Seed 0 of the regularized run did not converge (validation loss stalls at 0.306 from epoch 34; about 59 % at
every pressure). On seeds 1 to 3 the validation loss is unchanged and 43 kPa is 81.8 +- 3.3 against 74.2
unregularized and 83.6 +- 2.3 for the SNN: SNN minus regularized LSTM 1.8 +- 1.8 (2 of 3 seeds). Most of the gain
is seed 3 (63.1 to 81.8). So regularization removes most of the SNN's lead outside the trained range when it
trains; the SNN held its accuracy on 4 of 4 seeds without it.

**Deformable fruit in caging grasps**: not done (46 CPU minutes per grasp; 4 grasps exist).

## Claims and evidence on the short grasps (2026-12-01)

Written before the caging grasps; the summary above supersedes it where they differ.

Thesis: an SNN matches or beats an LSTM and a physics baseline at estimating fruit firmness
from the pin forces, decides earlier, uses less energy and responds faster.

| Claim | Evidence | Status |
|---|---|---|
| A learned model beats the physics baseline early in the squeeze | LSTM 1 to 4 points ahead at 20 to 80% travel in 5 of 5 seeds (01); holds with a less noisy sensor (06) and on MuJoCo data | Supported (LSTM) |
| Learned models generalise better than the physics inversion | Trained on analytic data, tested on MuJoCo: baseline loses up to 4.4 points, LSTM none (cross-simulator test) | Supported (LSTM, 1 seed) |
| Deciding earlier allows a gentler grasp | Robust recipe, 5 seeds, batch 24: about 87.3% needs 1.51 N with the LSTM, 2.07 N with the changes-input SNN and 2.09 N with the baseline (3 seeds: 1.49, 2.04, 2.34). With batch 48 the SNN was the gentlest (88% at 1.64 N, LSTM stopped at 86.6%). Earlier recipes: LSTM 25 to 33% less peak force than the baseline (01), SNN no better than the baseline | Supported for the LSTM. The SNN is no gentler than the baseline on 5 seeds |
| The SNN matches the LSTM on accuracy | Robust recipe, changes-input SNN, 5 seeds, batch 24 for both: 6.4 to 6.6 points behind up to 40% travel, 2.3 behind at 80%, level for the whole grasp (+0.2; 3 seeds ahead, 2 behind). Against the LSTM on the same input (changes per travel step): 3.2 to 5.3 behind at every cut, every seed from 10% on. With batch 48: 3 to 5.5 behind up to 40%, level from 80% on. With spike input 2 to 8 behind (mujoco_robust); original recipe 2.2 to 6.8 behind | Only the usual LSTM, only for the whole grasp |
| The SNN matches the physics baseline | Robust recipe, 5 seeds: 3 to 7 points behind on clean test grasps, 5 for the whole grasp. Ahead with more sensor noise and at 17 kPa during the squeeze | Not on clean data |
| The SNN holds up when the brake is softer | Robust recipe, 5 seeds, 17 kPa, either batch size: SNN 82 to 83 at 80% travel, baseline and LSTM 66 to 68, the LSTM on the SNN's input 77. In the hold the networks fail (forces relax); read when the fingers stop the SNN keeps 80 to 83, 17 points ahead of the LSTM on every seed and 7.8 ahead of the LSTM on its input (4 of 5). No difference from 24 kPa up; all at chance at 11 kPa. Original recipe: as before, SNN best from 40% on | Supported for the squeeze at 17 kPa (one simulator) |
| The SNN uses less energy | Event-driven hardware, standard 45 nm figures: the changes-input SNN uses 12x less than the LSTM per step and 27x less per grasp (it takes half the steps), 5 seeds (26x on 3 seeds at either batch size); 12x less per grasp than the LSTM on the same input (579 uJ, 5 seeds); the spike-input SNNs 13 to 15x per step. No saving on a CPU or GPU (dense count) | Supported, with caveats |
| The SNN decides and responds faster | The K-steps stopping rule is uninformative and GPU timings are not a fair streaming comparison (mujoco_rigid_43kpa) | Not supported |
| Robust to sensor faults | Robust recipe, 5 seeds, batch 24: with 2x noise the LSTM keeps 84.7 and the SNN 79.2 at 80% travel, the baseline 46.4; the LSTM is ahead of the SNN on every seed. 10 of 50 pins dead cost at most 4.6 points (5 seeds). Without noise training the SNN fell to 51 to 65% at 2x | Supported for networks trained with noise; the LSTM more than the SNN |
| Works on a deformable fruit | With the stiffness ratio calibrated (deformcal), robust recipe, 5 seeds, when the fingers stop: LSTM 90.6, baseline 88.4, SNN 86.9, each within 3 points of its rigid-fruit score. Before calibration all fell to 42 to 56% | Supported in simulation after calibration |
| The networks cope with other speeds and sample rates | Robust recipe, 5 seeds, batch 24, when the fingers stop. 2 mm/s: SNN 82.6, LSTM 76.5, LSTM on the SNN's input 87.9, baseline 90.4. 3 and 4 mm/s (not trained): SNN 44 to 50, LSTMs 64 to 68, baseline 87 to 89. 20 Hz: LSTM 44.0, SNN 69.6, LSTM on the SNN's input 75.4, baseline 88.1. 10 Hz: networks 41 to 53, baseline 82.5 | Only the baseline copes. The travel-step input helps at 20 to 30 Hz and 2 mm/s, for an LSTM more than for the SNN; the SNN is the worst beyond the trained speeds |
| The SNN's robustness comes from spiking | Control (mujoco_robust_lstmchange, 5 seeds): an LSTM on the SNN's input is ahead of the SNN at 20 Hz, 30 Hz and 2 mm/s by 5 to 6 points and on the training conditions by 3 to 5. The SNN stays ahead only at 17 kPa (+7.8, 4 of 5 seeds) and with the softer pin spring (+2.8, 3 of 5) | Mostly not: the input code, except at low brake pressure |

Not modelled in any result so far: the pneumatic brake during sensing (pins held fixed in the
analytic simulator), the real sensor's calibration, rubber tip caps, a moving fruit.

## How the log works

One entry per experiment: the current one first, then the earlier ones, oldest first. An experiment is one set of settings run over
several seeds with `scripts/train.py --name <name>`. Its files are in
`outputs/experiments/<name>/`.
Experiments 01 to 06 (analytic simulator) are in `outputs/experiments/development/`, superseded MuJoCo
experiments in `outputs/experiments/earlier/`; pass them to `scripts/evaluate.py` as `development/<name>`
or `earlier/<name>`. Under `earlier/`: mujoco_rigid_43kpa, mujoco_rigid_43kpa_noiseaug, mujoco_robust,
mujoco_robust_change, _clock, _direct, _directlr, _lstm48, _travel, cage_lstm, cage_lstmchange, cage_snn,
final_phys_lstmchange.
`python scripts/evaluate.py index` prints one line per result file and writes the
same, with all settings and per-fraction results, to `outputs/report/index.csv`.

All numbers are on the test split (fruit sizes and positions not seen in training),
mean over seeds. "Travel" is the fraction of the squeeze after both fingers touch (2 mm at
1 mm/s, so 5% is 100 ms after contact and 80% is 1.6 s). "100%" or "full travel" is the whole
grasp: the squeeze plus the 1 s hold after the fingers stop. Differences that appear only at
100% therefore come from the hold.

Experiments 02 to 05 have one seed per model (02: two for the LSTM). Only 01 has five.

## What a result file holds

`outputs/experiments/<name>/<model>_seed<k>.json`:

| Key | Meaning |
|---|---|
| `experiment`, `model`, `seed` | which run this is |
| `started`, `minutes`, `device` | when, how long, on what |
| `code` | git commit, and whether files differed from it |
| `config` | the complete config used, including this seed |
| `parameters` | number of trainable weights |
| `history` | train and validation loss per epoch |
| `best_epoch`, `best_val` | the epoch whose weights were kept, and its validation loss |
| `fractions` | the travel fractions the results are listed for |
| `results.baseline`, `results.model` | per fraction and split: `accuracy`, `k_f_median_rel_error` (model also `confusion`) |
| `peak_force_N` | per fraction and split: mean and 95th percentile of the true peak force on the fruit up to that point |
| `spikes` | SNN only, from experiment 04 on: spikes per time step of the input and of each layer, and the share of neurons that never fire |
| `note` | only in files converted from the older format (01 and 02) |

`<model>.log` in the same folder is everything the run printed, and `<model>_seed<k>.pt`
holds the trained weights (from experiment 03's LSTM runs onward).
`scripts/evaluate.py compare <name>` prints the force each method needs for a given accuracy.
`scripts/evaluate.py compare <name>/<model> ...` plots runs from different experiments together.
Files in `01` and `02` were converted from an older format: their `history` has the first
and every tenth epoch only, and `best_val` is the rounded value from the log (see the
`note` key in each file).
Configs stored before experiment 04 have no `pool` key, and before 05 no `neuron`, `bias`
or `init_rate` keys: the code then had LSTM attention and SNN mean pooling fixed, and only
plain neurons with biases.
All runs so far record commit 7e6568f with uncommitted changes; those changes were
committed afterwards as 43ae493.

## Caging grasps, first runs: cage_* and cage10_*, seed 0 (2026-12-01 to 12-02)

Scope of everything below this section: the fingers stopped 2 mm after both touched the fruit
(`closing.extra_travel_mm`), with about 4 pins per finger in contact and 0.8 N on the fruit. That is
the first part of a grasp, not the caging grasp of the paper. The runs in this section close until
the fruit is caged: `closing.cage_gap_mm: 3.0`, the fingers stop when the pins that miss the fruit
are 3 mm apart (about 14 mm past contact, about 19 pins per finger touching, median 744 samples).
Otherwise the robust recipe (speeds 0.5 to 2 mm/s, noise and drift training, detrend 80 samples).
The brake pressure is drawn per grasp (`mujoco.gripper.brake_pressure_range_kPa`). Seed 0,
450 test grasps; the section above has 4 seeds. The cage_* runs are under `earlier/`.

Baseline change (a053926): with `baseline.slip_widths` the ramp fit also tries ramps that go flat
after some travel (the pin slides against the brake). Without it the baseline assumes the force
rises for as long as the pin is pushed and gets worse as the cage closes. cage10_* configs use
`slip_widths: 6, n_candidates: 128`; "baseline" below is this slip-aware fit unless stated.

**Brake 0 to 24 kPa per grasp (cage_lstm, cage_lstmchange, cage_snn).** Test accuracy [%], all
pressures pooled:

| travel | baseline as before | baseline slip-aware | LSTM | LSTM on changes | SNN |
|---|---|---|---|---|---|
| 10% | 61.1 | 62.9 | 38.4 | 42.0 | 42.2 |
| 40% | 49.1 | 68.7 | 38.4 | 51.6 | 46.4 |
| 80% | 44.9 | 68.7 | 38.2 | 48.2 | 49.3 |
| 100% | 38.4 | 65.8 | 38.0 | 55.6 | 45.3 |

By pressure band the slip-aware baseline is at 35 to 49% below 12 kPa (chance) and at 86 to 93%
from 12 kPa up once 20% of the travel is done; the LSTM on changes 65 to 77% from 12 kPa up, the
LSTM about 50%. Half of the training grasps carry no signal, and the networks do not learn the
rest well. Training minutes: LSTM on changes 13, LSTM 46, SNN 289.

**Brake 10 to 24 kPa per grasp (cage10_lstm, cage10_lstmchange, cage10_snn).** Test accuracy [%]:

| travel | baseline | LSTM | LSTM on changes | SNN |
|---|---|---|---|---|
| 5% | 70.2 | 64.4 | 73.6 | 68.4 |
| 10% | 77.6 | 69.1 | 75.6 | 77.1 |
| 20% | 81.6 | 69.3 | 80.4 | 81.3 |
| 40% | 84.4 | 68.7 | 82.4 | 79.8 |
| 60% | 83.6 | 68.7 | 84.4 | 79.1 |
| 80% | 84.7 | 69.1 | 84.2 | 81.3 |
| 100% | 81.6 | 66.2 | 82.2 | 80.0 |

**Fixed brake pressures, the cage10_* models and the baseline with thresholds from the 10 to 24 kPa
train split, nothing refitted** (`test_cage_<p>kPa_seed0.npz`, the fruits of the test split).
Accuracy [%] at 40% travel / when the fingers stop; peak force on the fruit, mean / 95th percentile:

| brake [kPa] | peak force [N] | baseline | LSTM | LSTM on changes | SNN |
|---|---|---|---|---|---|
| 0 (free) and 4 | 0.18 / 0.23 | 36.0 / 36.0 | 35.8 / 35.8 | 35.3 / 34.2 | 35.8 / 35.8 |
| 7 | 0.97 / 1.32 | 35.3 / 35.1 | 35.8 / 35.8 | 35.3 / 36.7 | 35.8 / 35.8 |
| 10 | 1.71 / 2.38 | 46.0 / 44.0 | 36.0 / 35.6 | 48.4 / 51.8 | 42.4 / 41.1 |
| 11 | 1.95 / 2.73 | 54.0 / 50.9 | 36.0 / 35.6 | 55.8 / 58.2 | 49.6 / 46.7 |
| 14 | 3.99 / 5.94 | 88.2 / 87.6 | 63.3 / 59.6 | 84.0 / 83.3 | 84.7 / 85.3 |
| 17 | 5.75 / 9.07 | 86.4 / 88.9 | 80.7 / 78.2 | 88.9 / 84.9 | 84.4 / 86.2 |
| 24 | 8.43 / 14.64 | 89.8 / 90.4 | 81.3 / 77.6 | 85.8 / 82.4 | 84.9 / 86.4 |
| 43 (not trained) | 13.55 / 27.89 | 90.4 / 90.4 | 56.9 / 61.3 | 74.0 / 73.3 | 84.9 / 86.4 |

Reading: up to 7 kPa nothing can be read (the pin slides before the spring force exceeds the
0.11 N sensor noise); 10 to 11 kPa is partly readable; from 14 kPa every method except the LSTM is
at 84 to 90%, at 4 N on the fruit (bruise limit 8 N). More pressure adds force, not accuracy. At
43 kPa, outside the trained range, the SNN keeps its accuracy and both LSTMs lose 10 to 25 points.
One seed: differences under about 4 points are not established.

## Earlier results on a 2 mm squeeze: mujoco_robust and the SNN's input (2026-11-28 to 12-01)

The reported results are the batch-24 runs, 5 seeds each: `mujoco_robust_change24` (SNN), `mujoco_robust_lstm` (LSTM)
and `mujoco_robust_lstmchange` (LSTM on the SNN's input). Their tables are in the three subsections headed "Reported".

### Setting, and accuracy through the grasp for every run

Question: with the fixes for speed, drift and noise trained in, how do the three methods compare, and what
should the SNN's input be? Robust recipe, MuJoCo rigid fruit at 43 kPa: closing speed drawn from 0.5 to 2 mm/s
per grasp, train and val noise x U(1, 2.5) and drift x U(0, 6), inputs detrended on the first 80 samples; test
grasps clean, mixed speeds. 3000 grasps per seed (450 test: one grasp is 0.22 points, one seed about +-2).
All models 150 epochs, batch 48, lr 0.001, about 22k weights; the LSTM's batch runs as two halves
(`batch_parts: 2`, the same gradients) to fit the GPU. Configs are scratch copies of `config.yaml` with the
settings below; each result file holds its full config.

Test accuracy %, at 5 / 20 / 40 / 80% travel / whole grasp:

| Method | Experiment | Seeds | Accuracy | min per seed |
|---|---|---|---|---|
| Physics baseline | (stored with every run) | 5 | 75.2 / 79.5 / 83.6 / 89.2 / 93.1 | |
| LSTM, readings | mujoco_robust_lstm48 | 5 | 73.7 / 77.7 / 83.7 / 85.8 / 86.9 | 18 |
| LSTM, readings, batch 24 | mujoco_robust_lstm | 5 | 74.8 / 80.2 / 86.6 / 88.6 / 89.6 | 13 |
| LSTM, time-step spikes | mujoco_robust_lstm48 (`lstm_spikes`) | 3 | 66.4 / 70.7 / 77.9 / 77.3 / 81.6 | 16 |
| SNN, time-step spikes | mujoco_robust | 3 | 65.5 / 69.9 / 75.1 / 77.4 / 84.0 | 122 |
| SNN, travel-step spikes | mujoco_robust_travel | 5 | 67.2 / 72.4 / 79.1 / 84.1 / 87.5 | 52 |
| SNN, changes per travel step | mujoco_robust_change | 5 | 68.2 / 74.4 / 80.7 / 86.1 / 88.2 | 45 |
| SNN, changes per travel step, batch 24 | mujoco_robust_change24 | 5 | 68.4 / 73.6 / 80.3 / 86.4 / 89.7 | 98 |
| SNN, readings as current, lr 0.001 | mujoco_robust_direct | 1 | 51.1 / 55.6 / 60.2 / 69.3 / 74.0 | 107 |
| SNN, readings as current, lr 0.0003 | mujoco_robust_directlr | 1 | 52.0 / 58.7 / 63.6 / 71.1 / 77.3 | 110 |
| SNN, changes, no steps in the hold | mujoco_robust_clock | 1 | 63.3 / 68.4 / 75.3 / 86.9 / 84.7 | 42 |

The SNN inputs, all with the same network and training settings:
- Time-step spikes: the delta encoder of the earlier experiments (16-sample smoothing, one step per sample).
- Travel-step spikes (`encoding.travel_step_mm: 0.05`, `travel_step_max_samples: 4`, `smooth_samples: 8`,
  `travel_threshold_mm: 0.02`): one step per 0.05 mm of finger travel (mean reading per step), at least one per
  4 samples. The squeeze is 40 steps at any speed and sequences are about half as long.
- Changes (`models.snn.input: changes`, on travel steps): each signal's change since the last step, in spike
  thresholds, as input current; the encoder without its threshold. No spikes at the input.
- Readings as current (`input: readings`): the LSTM's input. Training collapsed at both learning rates (train loss
  0.37 -> 0.61 after epoch 20 to 26 and flat at 0.47 from there). Seed 0 repeated for 32 epochs with diagnostics on 24
  validation grasps (scratch, 2026-11-30): layer 1 does not saturate (its input current and rate, 0.04 spikes per
  step, stay flat; no neuron fires on more than half the steps). The gradient norm before clipping is 70 to 750
  per epoch (median; up to 3500, clip 1.0). From epoch 28 to 30 the predictions lose their relation to the target
  (correlation +0.71 to about 0, spread a quarter) and by epoch 32 the layer-3 neurons that never fire go from 20
  to 41%. So: unstable training that ends with part of layer 3 dead, not input saturation. The changes-input SNN
  has gradient norms of the same size in its first 8 epochs (25 to 240 against 30 to 270), so large gradients do
  not set this input apart; what makes it unstable is not established.

Findings:
- The headline SNN was picked by validation loss on seed 0, before looking at test accuracy: changes 0.2057,
  travel-step spikes 0.2371, time-step spikes 0.2381, readings 0.310.
- The SNN's gap to the LSTM was its input code: on the same time-step spikes the LSTM is no better than the SNN.
- Changes-input SNN against the LSTM, 5 seeds paired: 5.5 points behind at 5% travel, 3 behind at 20 and 40%,
  level at 80% (+0.3), +1.3 for the whole grasp (3 seeds ahead, 2 behind). Seed sd 2 to 4 points for the SNN.
- Neither network beats the baseline on these clean test grasps; it is 5 to 6 points ahead for the whole grasp.
- Batch 24 (twice the updates), 5 seeds: the LSTM gains 1.1 to 2.9 points at every cut (every seed from 20%
  travel on); the SNN gains 1.5 for the whole grasp and nothing before it (-0.8 to +0.3). Mean validation loss
  LSTM 0.174 against 0.184, SNN 0.214 against 0.216. See "Batch 24 for both networks" below.
- The stored baseline scores use thresholds fitted on the training grasps as generated (the test noise level), not on
  the noisier grasps the networks train on (checked 2026-11-30: refitting reproduces the stored scores on all 5
  seeds; fitted on the noisier grasps the baseline would lose 1 to 2 points on average). The baseline has no handicap.

### Batch 48, seeds 0 to 2: shifted test sets and more noise (superseded by the batch-24 table below)

Shifted test sets and more noise, seeds 0 to 2, nothing refitted (`evaluate.py cross-sim` and `robustness`;
changes-input SNN and mujoco_robust_lstm48). The shifted sets close at 1 mm/s. Accuracy % at 20 / 80% travel /
when the fingers stop / whole grasp (after the 1 s hold):

| Test set | Baseline | LSTM | SNN |
|---|---|---|---|
| as trained | 79.5 / 88.6 / 89.9 / 92.7 | 77.8 / 86.1 / 86.5 / 86.6 | 75.3 / 87.9 / 89.9 / 90.0 |
| 43 kPa, 1 mm/s | 82.4 / 88.1 / 91.0 / 93.6 | 81.5 / 88.6 / 88.7 / 89.4 | 77.5 / 87.9 / 87.6 / 90.5 |
| brake 31 kPa | 82.4 / 87.8 / 90.5 / 92.4 | 81.5 / 88.4 / 88.7 / 85.1 | 77.5 / 87.9 / 87.6 / 89.9 |
| brake 24 kPa | 82.1 / 84.1 / 86.1 / 88.9 | 81.2 / 87.3 / 87.8 / 65.4 | 76.8 / 87.2 / 87.9 / 87.3 |
| brake 17 kPa | 73.2 / 67.0 / 63.2 / 76.3 | 72.4 / 67.5 / 65.1 / 41.3 | 71.1 / 82.4 / 79.9 / 62.1 |
| speed 0.5 mm/s | 80.4 / 88.7 / 91.0 / 93.6 | 73.1 / 84.0 / 86.4 / 84.0 | 73.0 / 88.4 / 90.1 / 87.0 |
| speed 2 mm/s | 77.1 / 88.0 / 91.5 / 92.1 | 67.7 / 71.9 / 70.4 / 81.9 | 68.1 / 84.1 / 85.1 / 87.6 |
| pin spring 0.4 N/mm | 76.2 / 79.1 / 81.2 / 83.7 | 77.4 / 88.1 / 88.7 / 85.0 | 74.1 / 85.0 / 85.8 / 81.7 |
| pin spring 0.6 N/mm | 81.9 / 89.3 / 91.7 / 93.3 | 80.8 / 86.4 / 85.3 / 88.1 | 77.6 / 85.6 / 85.6 / 89.7 |
| drift 0.16 N/s | 82.4 / 88.1 / 91.0 / 93.6 | 81.5 / 88.6 / 88.7 / 89.4 | 77.5 / 88.0 / 87.6 / 90.4 |
| sensor at 20 Hz | 76.5 / 85.3 / 88.7 / 91.4 | 38.2 / 39.7 / 40.8 / 50.6 | 51.8 / 68.0 / 72.5 / 74.4 |
| deformable fruit (deformcal) | 73.5 / 83.6 / 88.0 / 90.1 | 74.8 / 88.7 / 89.0 / 88.3 | 71.3 / 87.8 / 87.0 / 88.8 |
| noise 1.5x | 55.4 / 67.9 / 72.1 / 85.7 | 72.4 / 86.5 / 86.2 / 86.3 | 69.0 / 84.3 / 85.6 / 87.6 |
| noise 2x | 41.0 / 45.4 / 47.3 / 71.4 | 65.0 / 83.1 / 84.4 / 84.1 | 63.0 / 79.6 / 80.9 / 84.7 |
| noise 3x | 35.6 / 35.8 / 36.3 / 53.4 | 54.1 / 73.0 / 76.0 / 74.1 | 51.2 / 68.4 / 71.2 / 76.5 |

- The "fingers stop" column is a scratch analysis (travel fraction 0.999; the baseline gets thresholds for that
  point, fitted on the training grasps like its others). The other columns are `evaluate.py` output.
- Drift no longer matters to any method, and a slower closing speed costs the networks 0 to 8 points. The recipe
  fixed what it was made for, except the sample rate: at 20 Hz the LSTM is at chance and the SNN loses 16 to 26
  points.
- Softer brake: the SNN is the most accurate method during the squeeze at 17 kPa (82.4 at 80% travel against 67
  for both others) and level with the LSTM at 24 kPa. In the hold the pin forces relax at low pressure (the 8
  most loaded pins lose 1.1 to 1.25 thresholds at 17 kPa and gain 0.9 to 1.0 at 43 kPa, seeds 0 to 2), and both networks read that
  as a softer fruit: the SNN falls to 62.1 in the last half second, the LSTM to 41.3 from the start of the hold.
  Read when the fingers stop, the SNN keeps 79.9 at 17 kPa (LSTM 65.1, baseline 63.2) for nothing on the
  training conditions (89.9 against 90.0). That is the read-out to use for the networks.
- An SNN trained without steps in the hold (mujoco_robust_clock, seed 0) keeps 82.2 at 17 kPa for the whole
  grasp but is 6 points worse at 20% travel on the training conditions; one seed, not continued.
- Faster closing (2 mm/s): SNN 84.1 at 80% travel, LSTM 71.9.
- More noise: the baseline, with its noise setting unchanged, falls to 45% at 80% travel with 2x noise and
  needs the hold to recover to 71%; the networks, trained with up to 2.5x, keep 80 to 84%. The LSTM is 2 to 5
  points ahead of the SNN during the squeeze, the SNN 0.6 to 2.4 ahead for the whole grasp.
- Softer pin spring: the LSTM is best (88.1 at 80% travel, SNN 85.0, baseline 79.1).
- Dead pins: with 10 of 50 dead the baseline loses at most 2.2 points, the LSTM 4.6, the SNN 3.2.
- Deformable fruit with the calibrated stiffness ratio: the networks are within 2 points of the rigid fruit from
  80% travel on, the baseline 3 to 4.5 behind it.

### Batch 48, seeds 0 to 2: energy (superseded by the batch-24 numbers below)

Energy by the operation counts of `models/operations.py` and the 45 nm figures of `evaluate.py energy` (scratch
analysis: that command does not know travel steps or an analog input), test grasps, seeds 0 to 2. The SNN is
counted event-driven; the changes input as 2 multiply-adds per pin, neuron and step:

| Model | nJ per step | Steps per grasp | uJ per grasp | LSTM / model, per grasp |
|---|---|---|---|---|
| LSTM, readings | 3985 | 312 | 1243 | 1 |
| SNN, time-step spikes | 300 | 312 | 94 | 13 |
| SNN, travel-step spikes | 271 | 145 | 39 | 32 |
| SNN, changes per travel step | 324 | 145 | 47 | 26 |

- The analog input is 38 nJ of the changes-input SNN's 324 per step. Stepping by travel halves the steps per
  grasp. The LSTM was not tried on travel steps.
- The caveats of the earlier energy entry hold: a convention that flatters SNNs, no saving on a CPU or GPU.

### Batch 48, seeds 0 to 2: force needed for a given accuracy (superseded by the batch-24 numbers below)

Force needed for a given accuracy (scratch analysis as for mujoco_rigid_43kpa: stop where the firmness estimate
is z validation standard deviations from every class boundary, else when the fingers stop; seeds 0 to 2).
Test accuracy % / mean peak force on the fruit [N] / mean stop [% of the squeeze]:

| z | Baseline | LSTM | SNN, changes |
|---|---|---|---|
| 0.5 | 80.0 / 1.13 / 26 | 78.5 / 1.07 / 17 | 78.5 / 1.10 / 21 |
| 0.75 | 83.9 / 1.43 / 42 | 82.8 / 1.27 / 29 | 85.4 / 1.38 / 38 |
| 1.0 | 85.3 / 1.72 / 56 | 85.6 / 1.51 / 43 | 88.0 / 1.64 / 52 |
| 1.5 | 86.8 / 2.09 / 73 | 86.4 / 1.88 / 63 | 89.5 / 2.03 / 71 |
| 2.0 | 87.9 / 2.34 / 84 | 86.6 / 2.18 / 77 | 90.0 / 2.29 / 82 |
| 3.0 | 88.4 / 2.60 / 94 | 86.6 / 2.58 / 95 | 89.9 / 2.56 / 94 |

- 85%: the SNN needs 1.38 N, the LSTM about 1.5, the baseline 1.72. 88%: the SNN 1.64 N, the baseline about
  2.4 (30% less force for the SNN); the LSTM does not reach it.
- With the hold the baseline still ends highest (92.7% for the whole grasp); this rule stops before the hold.

### Reported: batch 24 for both networks, shifted test sets, force, energy, dead pins (2026-11-30 to 12-01)

Batch 24 for both networks (mujoco_robust_change24 and mujoco_robust_lstm, 2026-11-30). Paired over 5 seeds the
SNN is 6.4, 6.6 and 6.4 points behind the LSTM at 5, 20 and 40% travel (behind on every seed), 2.3 behind at 80%
(every seed) and level for the whole grasp (+0.2; 3 seeds ahead, 2 behind). With batch 48 it was level from 80%
on. Shifted test sets and more noise as above, seeds 0 to 4 (the test sets of seeds 3 and 4 simulated 2026-11-30;
the deformable fruit seeds 0 to 2 only). Accuracy % at 20 / 80% travel / when the fingers stop / whole grasp, and
the paired SNN - LSTM difference when the fingers stop (seeds where the SNN is ahead):

| Test set | Baseline | LSTM | SNN | SNN - LSTM |
|---|---|---|---|---|
| as trained | 79.5 / 89.2 / 90.5 / 93.1 | 80.2 / 88.6 / 88.1 / 89.6 | 73.6 / 86.4 / 87.2 / 89.7 | -0.8 (1 of 5) |
| 43 kPa, 1 mm/s | 82.1 / 88.7 / 91.5 / 93.6 | 82.4 / 89.6 / 89.8 / 91.2 | 77.1 / 87.2 / 87.6 / 90.0 | -2.2 (0 of 5) |
| brake 31 kPa | 82.1 / 88.3 / 90.7 / 92.4 | 82.5 / 89.6 / 90.0 / 87.7 | 77.1 / 87.2 / 87.5 / 89.9 | -2.5 (0 of 5) |
| brake 24 kPa | 81.8 / 84.2 / 86.2 / 88.9 | 82.4 / 88.8 / 88.9 / 66.8 | 76.5 / 86.8 / 87.6 / 88.4 | -1.3 (2 of 5) |
| brake 17 kPa | 72.1 / 66.1 / 62.6 / 76.2 | 72.1 / 68.3 / 65.5 / 44.4 | 71.6 / 82.7 / 82.9 / 68.6 | +17.5 (5 of 5) |
| speed 0.5 mm/s | 81.1 / 88.8 / 90.9 / 93.2 | 78.2 / 87.3 / 87.9 / 86.8 | 73.2 / 86.9 / 89.0 / 87.5 | +1.1 (4 of 5) |
| speed 2 mm/s | 76.7 / 87.7 / 90.4 / 92.3 | 71.0 / 77.6 / 76.5 / 82.2 | 66.0 / 79.9 / 82.6 / 86.2 | +6.1 (3 of 5) |
| pin spring 0.4 N/mm | 74.6 / 78.2 / 81.0 / 83.5 | 77.3 / 88.8 / 90.0 / 87.7 | 72.8 / 85.4 / 85.9 / 82.1 | -4.0 (0 of 5) |
| pin spring 0.6 N/mm | 82.3 / 90.0 / 91.7 / 92.9 | 81.7 / 86.7 / 85.2 / 88.8 | 76.7 / 84.6 / 84.0 / 90.3 | -1.2 (1 of 5) |
| drift 0.16 N/s | 82.1 / 88.6 / 91.5 / 93.6 | 82.4 / 89.6 / 89.8 / 91.2 | 77.2 / 87.2 / 87.5 / 89.9 | -2.3 (0 of 5) |
| sensor at 20 Hz | 76.2 / 85.9 / 88.1 / 91.9 | 42.6 / 43.0 / 44.0 / 57.4 | 54.2 / 66.6 / 69.6 / 76.1 | +25.6 (5 of 5) |
| deformable fruit (deformcal), 3 seeds | 73.5 / 83.6 / 88.0 / 90.1 | 75.4 / 90.4 / 91.0 / 91.0 | 70.9 / 85.3 / 85.3 / 87.9 | -5.6 (0 of 3) |
| noise 1.5x | 57.6 / 68.7 / 73.2 / 86.5 | 74.2 / 87.3 / 88.1 / 88.3 | 66.7 / 83.9 / 84.4 / 86.7 | -3.6 (0 of 5) |
| noise 2x | 41.2 / 46.4 / 47.7 / 72.1 | 67.9 / 84.7 / 85.9 / 86.7 | 62.2 / 79.2 / 79.5 / 83.8 | -6.4 (0 of 5) |
| noise 3x | 36.6 / 36.9 / 37.2 / 53.6 | 57.2 / 74.2 / 75.4 / 74.3 | 52.0 / 67.6 / 68.2 / 76.1 | -7.2 (0 of 5) |

- Holds at both batch sizes, on every seed: when the fingers stop the SNN is 17 points ahead of the LSTM at 17 kPa
  and 26 to 29 ahead at 20 Hz. For the whole grasp at 24 kPa it is 22 ahead (the LSTM fails in the hold).
- At 2 mm/s the SNN is 6.1 ahead when the fingers stop (3 of 5 seeds) with batch 24, 12.5 (5 of 5) with batch 48.
- The LSTM is ahead on every seed with more noise (3.6 to 7.2 points), the softer pin spring (4.0) and the
  deformable fruit (5.6), and by 1 to 2.5 points on the sets close to the training conditions.
- For the whole grasp the baseline is the most accurate method on every set except the softer pin spring, the
  deformable fruit and more noise (the LSTM there). When the fingers stop it is also behind at 24 and 17 kPa.
- The batch-48 pair on the same 5 seeds, SNN - LSTM when the fingers stop: 17 kPa +16.7 (5 of 5), 20 Hz +29.3
  (5 of 5), 2 mm/s +12.5 (5 of 5), noise 2x -3.4 (0 of 5), pin spring 0.4 -4.7 (1 of 5).
- Energy as above for the batch-24 models, seeds 0 to 2: LSTM 3985 nJ per step and 1243 uJ per grasp, SNN 331
  and 48 (12x per step, 26x per grasp). Unchanged.
- Force for a given accuracy as above for the batch-24 models, seeds 0 to 2 (accuracy % / mean peak force [N] /
  mean stop [% of the squeeze]; the baseline as above):

  | z | LSTM | SNN, changes |
  |---|---|---|
  | 0.5 | 80.7 / 1.07 / 17 | 76.3 / 1.09 / 20 |
  | 0.75 | 85.3 / 1.27 / 29 | 83.5 / 1.37 / 36 |
  | 1.0 | 87.6 / 1.49 / 42 | 85.9 / 1.63 / 50 |
  | 1.5 | 87.8 / 1.85 / 61 | 87.8 / 2.04 / 70 |
  | 2.0 | 88.0 / 2.14 / 76 | 87.4 / 2.31 / 83 |
  | 3.0 | 88.0 / 2.53 / 93 | 87.3 / 2.62 / 96 |

  The SNN's force advantage of the batch-48 models does not hold: the LSTM reaches 87.6% with 1.49 N, the SNN
  needs 2.04 N for 87.8%, the baseline 2.34 N for 87.9%. Both networks still need less force than the baseline.
- Force and energy repeated on seeds 0 to 4 (2026-12-01). Force (accuracy % / mean peak force [N]): at z = 1.0 the
  LSTM 87.3 / 1.51, the SNN 86.3 / 1.65, the baseline 85.2 / 1.71; at z = 1.5 the LSTM 88.0 / 1.88, the SNN 87.6 /
  2.07, the baseline 87.2 / 2.09. About 87.3% needs 1.51 N with the LSTM and 2.07 to 2.09 N with the SNN or the
  baseline: on 5 seeds only the LSTM is gentler than the baseline. Energy: LSTM 3985 nJ per step and 1246 uJ per
  grasp, SNN 321 and 47 (12x per step, 27x per grasp).
- Dead pins for the batch-24 pair, seeds 0 to 4, 10 draws each: with 10 of 50 dead the baseline loses 2.2 / 1.0 /
  0.5 points at 20 / 80% travel / whole grasp, the LSTM 4.6 / 1.3 / 2.1, the SNN 3.3 / 0.3 / 2.2. With 1 or 2 dead
  every method loses under 1 point. As with batch 48.

### Reported: the LSTM on the SNN's input (control, 2026-11-30)

Is the SNN's robustness from its input (changes per 0.05 mm travel step) or from spiking? `mujoco_robust_lstmchange`:
the LSTM (`--model lstm_spikes`) on the SNN's input, batch 24, everything else as `mujoco_robust_lstm`. Seeds 0 to
4, 6.7 min per seed. Test accuracy % at 5 / 10 / 20 / 40 / 60 / 80% travel / whole grasp:

| Model | Accuracy | sd |
|---|---|---|
| LSTM, readings per sample | 74.8 / 77.6 / 80.2 / 86.6 / 87.6 / 88.6 / 89.6 | 0.5 to 1.4 |
| LSTM, changes per travel step | 72.9 / 75.3 / 78.9 / 85.3 / 87.9 / 89.6 / 93.2 | 1.7 to 2.9 |
| SNN, changes per travel step | 68.4 / 70.3 / 73.6 / 80.3 / 84.7 / 86.4 / 89.7 | 1.6 to 3.2 |

- With the same input the LSTM is 3.2 to 5.3 points ahead of the SNN at every cut (every seed from 10% on).
- Against the usual LSTM it is 1.3 to 2.3 behind up to 40% travel (4 of 5 seeds) and 3.7 ahead for the whole
  grasp (5 of 5), level with the baseline (93.1).
- Energy, same count: 3985 nJ per step, 145 steps per grasp, 579 uJ per grasp. The SNN's 48 uJ is 12x less.

### Reported: sweeps over brake pressure, speed and sample rate (2026-12-01)

New test sets, seeds 0 to 4, grasps matched to the test split: brake 11, 37, 51, 57 kPa (seeds 3 and 4 new);
closing speed 3 and 4 mm/s; sensor at 10 and 30 Hz; the deformable fruit for seeds 3 and 4. Batch-24 pair and
the LSTM on the SNN's input ("LSTM-c"), nothing refitted. Accuracy % at 80% travel / when the fingers stop / end
of the hold; paired differences when the fingers stop (seeds where the SNN is ahead):

| Test set | Baseline | LSTM | SNN | LSTM-c | SNN - LSTM | SNN - LSTM-c |
|---|---|---|---|---|---|---|
| as trained | 89.2 / 90.5 / 93.1 | 88.6 / 88.1 / 89.6 | 86.4 / 87.2 / 89.7 | 89.6 / 90.9 / 93.2 | -0.8 (1 of 5) | -3.7 (0 of 5) |
| brake 11 kPa | 33.4 / 33.4 / 33.3 | 32.5 / 32.4 / 32.4 | 33.6 / 32.5 / 32.4 | 32.3 / 32.7 / 32.4 | +0.1 | -0.2 |
| brake 14 kPa | 46.1 / 42.4 / 52.0 | 48.8 / 46.3 / 32.8 | 57.8 / 56.9 / 46.3 | 52.5 / 51.7 / 43.1 | +10.6 (5 of 5) | +5.2 (5 of 5) |
| brake 17 kPa | 66.1 / 62.6 / 76.2 | 68.3 / 65.5 / 44.4 | 82.7 / 82.9 / 68.6 | 77.2 / 75.2 / 60.0 | +17.5 (5 of 5) | +7.8 (4 of 5) |
| brake 20 kPa | 77.2 / 76.3 / 83.1 | 81.5 / 81.0 / 55.1 | 85.2 / 87.3 / 83.9 | 84.3 / 85.6 / 77.8 | +6.3 (5 of 5) | +1.6 (4 of 5) |
| brake 24 kPa | 84.2 / 86.2 / 88.9 | 88.8 / 88.9 / 66.8 | 86.8 / 87.6 / 88.4 | 88.0 / 89.1 / 88.7 | -1.3 (2 of 5) | -1.5 (1 of 5) |
| brake 31 kPa | 88.3 / 90.7 / 92.4 | 89.6 / 90.0 / 87.7 | 87.2 / 87.5 / 89.9 | 89.6 / 90.5 / 92.0 | -2.5 (0 of 5) | -3.1 (0 of 5) |
| brake 37 kPa | 88.7 / 91.5 / 93.5 | 89.6 / 89.8 / 91.2 | 87.2 / 87.6 / 89.9 | 90.0 / 90.9 / 92.8 | -2.2 (0 of 5) | -3.3 (0 of 5) |
| brake 43 kPa, 1 mm/s | 88.7 / 91.5 / 93.6 | 89.6 / 89.8 / 91.2 | 87.2 / 87.6 / 90.0 | 90.0 / 91.0 / 93.1 | -2.2 (0 of 5) | -3.5 (0 of 5) |
| brake 51 and 57 kPa | 88.7 / 91.5 / 93.6 | 89.6 / 89.8 / 91.0 | 87.2 / 87.6 / 90.0 | 90.0 / 91.0 / 93.1 | -2.2 (0 of 5) | -3.5 (0 of 5) |
| speed 0.5 mm/s | 88.8 / 90.9 / 93.2 | 87.3 / 87.9 / 86.8 | 86.9 / 89.0 / 87.5 | 89.8 / 91.1 / 92.5 | +1.1 (4 of 5) | -2.1 (1 of 5) |
| speed 2 mm/s | 87.7 / 90.4 / 92.3 | 77.6 / 76.5 / 82.2 | 79.9 / 82.6 / 86.2 | 86.0 / 87.9 / 91.4 | +6.1 (3 of 5) | -5.2 (0 of 5) |
| speed 3 mm/s | 86.0 / 89.1 / 91.2 | 67.1 / 67.5 / 77.2 | 44.9 / 44.4 / 59.3 | 67.7 / 68.4 / 79.7 | -23.0 (0 of 5) | -24.0 (1 of 5) |
| speed 4 mm/s | 83.2 / 86.6 / 89.3 | 63.3 / 65.6 / 65.6 | 51.9 / 50.4 / 50.8 | 62.3 / 63.9 / 65.3 | -15.2 (0 of 5) | -13.5 (1 of 5) |
| sensor at 10 Hz | 81.6 / 82.5 / 82.0 | 41.6 / 40.8 / 42.0 | 37.6 / 41.9 / 43.3 | 49.2 / 52.7 / 50.5 | +1.2 (3 of 5) | -10.8 (1 of 5) |
| sensor at 20 Hz | 85.9 / 88.1 / 91.9 | 43.0 / 44.0 / 57.4 | 66.6 / 69.6 / 76.1 | 70.9 / 75.4 / 80.0 | +25.6 (5 of 5) | -5.8 (1 of 5) |
| sensor at 30 Hz | 89.2 / 91.1 / 94.1 | 74.1 / 77.3 / 85.9 | 79.5 / 81.1 / 87.6 | 84.3 / 87.2 / 89.5 | +3.8 (4 of 5) | -6.1 (0 of 5) |
| pin spring 0.4 N/mm | 78.2 / 81.0 / 83.5 | 88.8 / 90.0 / 87.7 | 85.4 / 85.9 / 82.1 | 82.7 / 83.2 / 83.6 | -4.0 (0 of 5) | +2.8 (3 of 5) |
| pin spring 0.6 N/mm | 90.0 / 91.7 / 92.9 | 86.7 / 85.2 / 88.8 | 84.6 / 84.0 / 90.3 | 89.5 / 90.4 / 92.1 | -1.2 (1 of 5) | -6.3 (0 of 5) |
| deformable fruit (deformcal) | 83.2 / 88.4 / 90.4 | 90.0 / 90.6 / 91.0 | 86.7 / 86.9 / 89.2 | 87.1 / 89.0 / 90.3 | -3.6 (0 of 5) | -2.1 (1 of 5) |
| noise 2x | 46.4 / 47.7 / 72.1 | 84.7 / 85.9 / 86.7 | 79.2 / 79.5 / 83.8 | 82.4 / 84.3 / 87.9 | -6.4 (0 of 5) | -4.8 (0 of 5) |
| noise 3x | 36.9 / 37.2 / 53.6 | 74.2 / 75.4 / 74.3 | 67.6 / 68.2 / 76.1 | 68.4 / 70.5 / 79.1 | -7.2 (0 of 5) | -2.4 (1 of 5) |

- Most of the SNN's robustness to sample rate and to 2 mm/s comes from its input, not from spiking: the LSTM on
  that input is ahead of the SNN there by 5 to 6 points (20 Hz, 30 Hz, 2 mm/s) and ahead of the usual LSTM by 10
  to 31.
- The SNN is ahead of the LSTM on its input only at 14 to 20 kPa (14 and 20 kPa added 2026-12-01: +5.2, +7.8 and
  +1.6; best of the four methods at all three) and with the softer pin spring (+2.8, 3 of 5).
- The travel-step input also removes the LSTM's failure in the hold at 24 kPa (88.7 at the end of the hold
  against 66.8), not at 17 kPa.
- Outside the trained speeds (0.5 to 2 mm/s) the SNN fails first: 44 to 50% at 3 and 4 mm/s, both LSTMs 64 to
  68%, the baseline 87 to 89%.
- At 10 Hz every network is at 41 to 53%, the baseline at 82.5. At 11 kPa every method is at chance. From 31 kPa
  up the brake pressure does not matter.
- Deformable fruit on 5 seeds, when the fingers stop: baseline 88.4, LSTM 90.6, SNN 86.9, LSTM-c 89.0.
- Where the SNN is the method to use: on event-driven hardware, where it needs 12x less energy per grasp than an
  LSTM on the same input and 26x less than the usual LSTM, at a cost of 3 to 5 points; and at low brake pressure.
  With a conventional processor the baseline or the LSTM on travel-step changes is the better choice.

Not done for the changes-input SNN: latency.

## History: earlier experiments, oldest first

None of these uses the reported setting. The claims table still cites some of them.

### 01_lstm_5cuts_equal (2026-11-18)

Question: does the LSTM beat the physics baseline, and is the difference larger than the
seed-to-seed spread?

Settings: LSTM hidden 64, 150 epochs, batch 48, lr 0.001 (21,698 parameters). Travel
fractions 20/40/60/80/100%, equal loss weights. Seeds 0 to 4.

| Travel | Baseline acc % | LSTM acc % | LSTM better in | Baseline err % | LSTM err % |
|---|---|---|---|---|---|
| 20% | 82.1 ± 1.3 | 85.1 ± 0.9 | 5 of 5 | 15.6 | 15.2 |
| 40% | 86.2 ± 1.1 | 89.1 ± 0.3 | 5 of 5 | 14.8 | 13.9 |
| 60% | 87.2 ± 2.0 | 91.2 ± 1.5 | 5 of 5 | 12.3 | 12.4 |
| 80% | 90.9 ± 1.2 | 92.2 ± 1.2 | 5 of 5 | 10.4 | 11.8 |
| 100% | 95.0 ± 1.3 | 92.9 ± 2.0 | 0 of 5 | 6.4 | 10.0 |

Mean peak force on the fruit needed to reach an accuracy (from the seed-averaged curves;
the force at 20/40/60/80/100% travel is 1.07/1.42/1.82/2.27/2.74 N on average and
2.9 to 6.1 N at the 95th percentile):

| Target accuracy | Baseline | LSTM |
|---|---|---|
| 85% | 1.32 N | 1.07 N or less (reached at the first cut) |
| 88% | 1.92 N | 1.32 N |
| 90% | 2.16 N | 1.59 N |
| 92% | 2.40 N | 2.17 N |

Findings:
- The LSTM classifies better at 20 to 80% travel in every seed, by 1 to 4 points.
- The baseline is better at full travel in every seed, on both accuracy and firmness error.
- On firmness error the LSTM has no clear advantage at any travel.
- For 88 to 90% accuracy the LSTM needs about a quarter to a third less peak force than
  the baseline. Above about 93% only the baseline gets there.

### 02_7cuts_early2x (2026-11-18)

Question: is the LSTM's advantage larger very early (5%, 10% travel), and does weighting
the early cuts in the loss help? First SNN run.

Settings: travel fractions 5/10/20/40/60/80/100%, loss weights 2/2/2/1/1/1/1.
LSTM as in 01, seeds 0 and 1. SNN hidden 64, 80 epochs, batch 128, lr 0.003
(12,994 parameters), seed 0 only.

| Travel | Baseline acc % | LSTM acc % | Baseline err % | LSTM err % |
|---|---|---|---|---|
| 5% | 77.3 | 79.6 | 17.9 | 18.7 |
| 10% | 78.3 | 80.6 | 17.5 | 18.0 |
| 20% | 83.0 | 84.9 | 15.3 | 16.7 |
| 40% | 85.7 | 88.3 | 14.6 | 15.3 |
| 60% | 87.6 | 89.9 | 12.7 | 14.3 |
| 80% | 90.6 | 90.7 | 10.6 | 13.7 |
| 100% | 94.6 | 92.1 | 6.6 | 10.4 |

Seed 0 only:

| Travel | Baseline acc % | LSTM acc % | SNN acc % | Baseline err % | LSTM err % | SNN err % |
|---|---|---|---|---|---|---|
| 5% | 77.6 | 78.4 | 49.6 | 17.0 | 17.7 | 48.6 |
| 10% | 76.0 | 79.3 | 48.2 | 17.8 | 18.6 | 49.0 |
| 20% | 84.0 | 82.9 | 51.1 | 15.2 | 16.8 | 49.2 |
| 40% | 84.4 | 86.0 | 52.9 | 14.1 | 16.8 | 49.6 |
| 60% | 85.8 | 87.8 | 53.1 | 12.8 | 15.5 | 55.5 |
| 80% | 89.1 | 88.4 | 49.3 | 10.7 | 15.1 | 74.5 |
| 100% | 93.1 | 90.0 | 80.0 | 7.0 | 9.9 | 24.6 |

Findings:
- The LSTM's advantage at 5% and 10% travel is about 2 points, no larger than later. The
  baseline still reaches 77% at 5% travel.
- Weighting the early cuts made the LSTM worse at every cut compared with 01 on the same
  two seeds: about 1 point of accuracy (within seed spread) and 1 to 3 points of firmness
  error.
- The SNN result is not a fair comparison and not a usable result. It had 60% of the
  LSTM's parameters and 1,360 weight updates against 6,600. Its training loss rose to 0.81
  at epoch 30, near the learning-rate peak (0.44 is the level of always predicting the
  mean), then recovered; best validation loss 0.278 at epoch 64 against 0.117 for the LSTM.

A second SNN run with the same settings on seed 2 (Colab T4, interrupted at epoch 70, no
file saved) behaved the same: training loss rose to 0.58 at epoch 20, best validation
loss 0.275.

### 03_matched_equal (2026-11-18)

Question: with the SNN matched to the LSTM in size and training budget, and a lower
learning rate, is training stable and how close does it get?

Settings: travel fractions as in 02, equal loss weights. SNN hidden 83, 150 epochs,
batch 48, lr 0.001 (21,582 parameters). LSTM as in 01 (21,698 parameters). "LSTM on
spikes" is the same LSTM fed the SNN's spike input (22,210 parameters). Seed 0 only.

Accuracy %:

| Travel | Peak force N | Baseline | LSTM | LSTM on spikes | SNN |
|---|---|---|---|---|---|
| 5% | 0.86 | 77.6 | 79.3 | 77.6 | 63.6 |
| 10% | 0.93 | 76.0 | 80.7 | 78.9 | 64.7 |
| 20% | 1.08 | 84.0 | 83.8 | 81.1 | 63.6 |
| 40% | 1.43 | 84.4 | 87.1 | 86.0 | 70.4 |
| 60% | 1.83 | 85.8 | 88.9 | 85.1 | 73.1 |
| 80% | 2.27 | 89.1 | 89.1 | 86.7 | 72.2 |
| 100% | 2.73 | 93.1 | 91.1 | 88.0 | 87.6 |

Median firmness error %:

| Travel | Baseline | LSTM | LSTM on spikes | SNN |
|---|---|---|---|---|
| 5% | 17.0 | 17.2 | 19.8 | 35.7 |
| 20% | 15.2 | 15.9 | 18.4 | 32.2 |
| 60% | 12.8 | 13.1 | 14.2 | 24.7 |
| 100% | 7.0 | 8.7 | 11.9 | 17.5 |

Best validation loss: LSTM 0.091, LSTM on spikes 0.112, SNN 0.213.

Findings:
- SNN training was stable: no sustained rise in training loss at the learning-rate peak (one
  epoch, 25, reached 0.55 against a plateau of 0.46, then recovered).
- The SNN is better than in 02 (accuracy up 12 to 23 points before full travel) but 6 to
  20 points below the baseline at every cut.
- SNN training and validation loss ended almost equal (0.211 and 0.217), so it is not
  overfitting: it cannot fit the training grasps either.
- The spike encoding is not the main limit. The LSTM loses only 1 to 4 points of accuracy
  when given spikes instead of readings. The gap is in the SNN network itself.
- An untrained SNN fires at the same rate with no input at all (layer 1: 0.13 spikes per
  step with or without input). Its activity at the start of training comes from the
  neurons' bias terms, not from the input. Not yet known how much of this remains after
  training.
- 75 minutes for the SNN seed on the RTX 5050, 10 to 12 for each LSTM.

### 04_pooling_swapped (2026-11-18)

Question: is the way the pins are combined what holds the SNN back? Up to 03 the LSTM
used attention over pins and the SNN a plain mean. Here they are swapped.

Settings: as 03, but LSTM with mean pooling (21,633 parameters) and SNN with attention
pooling (21,666 parameters). Seed 0.

Accuracy % (03 columns repeated for comparison):

| Travel | Baseline | LSTM attention (03) | LSTM mean (04) | SNN mean (03) | SNN attention (04) |
|---|---|---|---|---|---|
| 5% | 77.6 | 79.3 | 38.2 | 63.6 | 68.0 |
| 10% | 76.0 | 80.7 | 39.3 | 64.7 | 70.9 |
| 20% | 84.0 | 83.8 | 42.4 | 63.6 | 74.7 |
| 40% | 84.4 | 87.1 | 45.1 | 70.4 | 81.8 |
| 60% | 85.8 | 88.9 | 53.8 | 73.1 | 83.3 |
| 80% | 89.1 | 89.1 | 59.8 | 72.2 | 84.4 |
| 100% | 93.1 | 91.1 | 64.0 | 87.6 | 85.1 |

Best validation loss: LSTM mean 0.327 (epoch 18), SNN attention 0.159 (epoch 102);
from 03: LSTM attention 0.091, SNN mean 0.213.

Findings:
- With mean pooling the LSTM's training collapsed: it reached 0.327 at epoch 18, then
  returned to the level of always predicting the mean (0.445) and stayed there. Its
  numbers above are from epoch 18 and describe a failed run, not what mean pooling can do.
- Attention pooling improved the SNN by 4 to 12 points at every cut before full travel,
  and lowered its firmness error from 21-36% to 19-29% there. At full travel it was 2.5
  points worse than with the mean.
- The SNN is still 2 to 10 points below the baseline and 5 to 11 below the LSTM.
- The attention SNN fires a lot: 0.22 and 0.35 spikes per neuron per step in layers 1 and
  2 (input: 0.035). 75% of layer-3 neurons never fire.
- Attention needs a division across pins, which is not a plain spiking operation.
- 87 minutes for the SNN seed.

### 05a_snn_adlif, 05b_snn_nobias, 05c_snn_adlif_nobias (2026-11-19)

Question: do adaptive neurons, bias-free spiking layers, or both improve the attention SNN?

Settings: as 04's SNN, each with its own config.yaml in its folder. 05a: adaptive (adLIF)
neurons (22,413 parameters). 05b: no biases in the spiking layers, starting weights scaled
so each layer fires about 0.05 times per step (21,417 parameters). 05c: both (22,164
parameters). Seed 0.

Accuracy % (baseline, LSTM and 04 repeated for comparison):

| Travel | Baseline | LSTM (03) | SNN 04 | 05a adaptive | 05b no bias | 05c both |
|---|---|---|---|---|---|---|
| 5% | 77.6 | 79.3 | 68.0 | 72.0 | 72.2 | 74.4 |
| 10% | 76.0 | 80.7 | 70.9 | 72.9 | 73.1 | 76.9 |
| 20% | 84.0 | 83.8 | 74.7 | 76.7 | 77.8 | 79.8 |
| 40% | 84.4 | 87.1 | 81.8 | 84.2 | 84.0 | 83.3 |
| 60% | 85.8 | 88.9 | 83.3 | 86.7 | 84.9 | 86.0 |
| 80% | 89.1 | 89.1 | 84.4 | 85.8 | 87.1 | 86.4 |
| 100% | 93.1 | 91.1 | 85.1 | 86.4 | 90.0 | 90.7 |

Median firmness error %:

| Travel | Baseline | LSTM (03) | SNN 04 | 05a adaptive | 05b no bias | 05c both |
|---|---|---|---|---|---|---|
| 5% | 17.0 | 17.2 | 29.2 | 26.9 | 27.8 | 24.8 |
| 20% | 15.2 | 15.9 | 25.0 | 19.6 | 21.9 | 18.9 |
| 60% | 12.8 | 13.1 | 19.5 | 16.6 | 18.4 | 14.9 |
| 100% | 7.0 | 8.7 | 18.0 | 15.6 | 12.7 | 11.6 |

Best validation loss and spikes per neuron per time step on the test split (input: 0.035).
These rates average over the zero padding after shorter grasps, so they read low: over valid
steps only, layer 2 of 05c fires 0.243 times per step, not 0.198 (`scripts/evaluate.py energy`).

| Run | Best val (epoch) | Layer 1 | Layer 2 | Layer 3 | Layer-3 neurons that never fire |
|---|---|---|---|---|---|
| SNN 04 | 0.159 (102) | 0.219 | 0.346 | 0.051 | 75% |
| 05a adaptive | 0.135 (146) | 0.127 | 0.246 | 0.059 | 78% |
| 05b no bias | 0.140 (146) | 0.065 | 0.253 | 0.210 | 25% |
| 05c both | 0.117 (135) | 0.052 | 0.198 | 0.145 | 19% |
| LSTM (03) | 0.091 (137) | | | | |

Findings:
- Both changes help and they add up. Validation loss fell from 0.159 to 0.135 (adaptive),
  0.140 (no bias) and 0.117 (both). The LSTM is at 0.091.
- 05c is the best SNN so far at 5 to 20% travel and at full travel: 5 to 6 points of
  accuracy above 04 there. It is within 0.5 points of the LSTM at full travel and 3 to 5
  points below it earlier. It beats the baseline at 10% and 60% travel only.
- Firmness error is still the weak point: 11.6 to 24.8% for 05c against 8.7 to 17.2% for
  the LSTM.
- Removing the biases cut layer-1 firing by about three quarters (0.219 to 0.065 and
  0.052) and brought most of layer 3 into use. Layer 2 still fires about 0.2 to 0.25 times
  per step, six to seven times the input rate.
- 05a and 05b kept their best weights from epoch 146 of 150 and all three ended with
  training loss equal to validation loss, so they had not finished improving and are not
  overfitting. Longer training or a larger network has not been tried.
- One seed each. The seed-to-seed spread in 01 was 1 to 2 points, so differences of that
  size between the three variants are not established.
- Run times: 05c alone took 156 minutes (87 for 04). 05a and 05b ran at the same time, so
  their 188 and 114 minutes are not comparable.

### 06_lstm_mira_sensor (2026-11-27)

Question: does the LSTM's early advantage over the baseline survive a less noisy sensor? The
sensor values are the best estimate from the colleague's workbook (pin travel before the coils
bind about 3 mm; noise about 0.04 N, which is uncertain: the data allow 0.02 to 0.34 N).

Settings: as 03's LSTM, with `gripper.stroke_mm` 3.0 and `sensor.noise_sigma_N` 0.04 (the only
two changes; `config.yaml` in the folder). Seed 0.

| Travel | Baseline acc % | LSTM acc % |
|---|---|---|
| 5% | 85.6 | 88.0 |
| 10% | 87.1 | 89.3 |
| 20% | 87.6 | 91.6 |
| 40% | 92.9 | 93.6 |
| 60% | 92.2 | 93.1 |
| 80% | 93.3 | 94.2 |
| 100% | 95.3 | 92.7 |

Best validation loss 0.036. Median firmness error at 60/80/100%: baseline 5.5/3.9/4.1%,
LSTM 6.9/7.5/7.3%.

Findings:
- Both methods do better than with the 0.11 N noise of 01 to 05.
- Same pattern as 01: the LSTM is ahead at 5 to 20% travel (by 2 to 4 points) and behind at
  full travel; on firmness error it is behind from 60% on. One seed.

### Cross-simulator test: analytic-trained models on MuJoCo rigid-fruit grasps (2026-11-27)

Question: do the methods hold up on physics that is not the analytic model's formula? Nothing
was trained or refitted: baseline thresholds from the analytic train split, LSTM from 03 seed 0,
SNN from 05c seed 0. Test data: 450 MuJoCo rigid-fruit test grasps (`mujoco_sim`, domed 4 mm
tips, one soft contact per pin), with the same fruits, labels and sensor noise as the analytic
test split (`data/mujoco_contact/grasps_n3000.npz`, made with `scripts/simulate.py data`).

Accuracy %, analytic / MuJoCo:

| Travel | Baseline | LSTM | SNN |
|---|---|---|---|
| 5% | 77.6 / 77.1 | 79.3 / 79.3 | 74.4 / 66.0 |
| 10% | 76.0 / 76.0 | 80.7 / 81.3 | 76.9 / 69.6 |
| 20% | 84.0 / 79.6 | 83.8 / 84.0 | 79.8 / 74.7 |
| 40% | 84.4 / 84.2 | 87.1 / 88.9 | 83.3 / 80.9 |
| 60% | 85.8 / 81.8 | 88.9 / 89.6 | 86.0 / 83.3 |
| 80% | 89.1 / 84.7 | 89.1 / 91.3 | 86.4 / 85.3 |
| 100% | 93.1 / 90.0 | 91.1 / 92.0 | 90.7 / 86.7 |

Median firmness error at 100%: baseline 7.0 / 13.3%, LSTM 8.7 / 9.2%, SNN 11.6 / 18.3%.

Findings:
- The baseline loses up to 4.4 points and its full-travel firmness error doubles: the domed
  tips and oblique contacts break the series formula it inverts.
- The LSTM does not lose anything (0 to +2.2 points). On MuJoCo data it is ahead of the
  baseline at every travel fraction, including full travel.
- The SNN loses 1 to 8 points, most early in the squeeze.
- One seed per model.

Why the SNN drops (channel swap, same test grasps, analytic cut points). SNN accuracy % at
5/10/20/40/60/80/100% travel:

| Input | SNN |
|---|---|
| analytic | 74.4 76.9 79.8 83.3 86.0 86.4 90.9 |
| MuJoCo | 65.6 68.7 74.4 81.3 83.8 85.1 87.1 |
| analytic forces + MuJoCo travel | 65.1 68.4 74.2 79.1 82.2 82.7 89.3 |
| MuJoCo forces + analytic travel | 75.8 75.8 79.6 86.7 87.3 86.7 89.8 |

- The whole drop comes from the finger-travel channel. With MuJoCo's pin forces and the
  analytic travel, the SNN does as well as on analytic data or better.
- MuJoCo's travel is the measured finger position, which lags the commanded one by 0.03 mm on
  average (sd 0.02 mm, at most 0.18 mm). After delta encoding (threshold 0.05 mm) this gives 9%
  fewer travel spikes (0.316 against 0.347 per step). Force spike rates are unchanged.
- The LSTM is unaffected by the same swap: it reads travel as a number, not as spikes. The SNN
  depends on the timing of travel spikes, so a small, realistic lag in the measured finger
  position is enough to move its estimate.
- A correction lag = a + tau * speed, fitted on the train grasps, removes nothing (tau about 0,
  lag spread 23.5 to 23.4 um): the lag does not follow the speed. Feeding the commanded travel
  instead of the measured one restores the SNN (75.8 / 79.6 / 87.3 / 89.8% at 5 / 20 / 60 /
  100%); the robot knows its commanded position exactly.

### mujoco_rigid_43kpa (2026-11-27)

Question: the three methods trained and tested on MuJoCo data. Rigid fruit with calibrated soft
contacts, the two-stage pins (tip spring, pin held by the brake at 43 kPa), commanded finger
travel as the travel input, sensor noise as before (0.11 N). LSTM and SNN settings as 03 and
05c. Seeds 0, 1, 2 (`scripts/train.py --sim mujoco`; LSTM about 15 min, SNN 158 to 182 min per
seed, best epochs 126 to 136 and 141 to 148). Test sets in `data/mujoco/`: the same test grasps
at 17, 24 and 31 kPa, and on the deformable fruit (seed 0). Figures and CSVs in `outputs/report/`
(`evaluate.py all`, `cross-sim`, `latency`).

Test accuracy % / median firmness error %, mean of 3 seeds:

| Travel | Baseline | LSTM | SNN |
|---|---|---|---|
| 5% | 77.0 / 18.7 | 79.7 / 17.5 | 73.3 / 23.6 |
| 10% | 77.9 / 17.6 | 81.3 / 16.4 | 74.5 / 22.5 |
| 20% | 81.0 / 16.3 | 85.9 / 15.1 | 81.0 / 19.3 |
| 40% | 84.1 / 16.2 | 88.5 / 14.1 | 85.0 / 18.7 |
| 60% | 87.0 / 14.4 | 90.4 / 12.4 | 86.5 / 16.6 |
| 80% | 88.7 / 12.7 | 91.3 / 12.1 | 87.6 / 15.8 |
| 100% | 94.5 / 12.8 | 93.1 / 10.1 | 90.9 / 12.1 |

SNN per seed, 5 / 20 / 80 / 100%: 73.1 / 78.2 / 87.1 / 89.1, 75.1 / 82.7 / 90.9 / 94.0,
71.8 / 82.2 / 84.9 / 89.6.

- The LSTM is 2.6 to 4.9 points ahead of the baseline at 5 to 80% travel, a larger margin than
  on analytic data (01), and has the lowest firmness error at every travel.
- The SNN is level with the baseline at 20 to 80% travel (-1.1 to +0.9 points) and behind it at
  5 to 10% (-3.4 to -3.7) and for the whole grasp (-3.6). It is 2.2 to 6.8 points behind the
  LSTM everywhere; its firmness error
  is the highest up to 80% travel. Its input is the commanded travel, so this is not the travel
  lag of the cross-simulator test.
- The baseline keeps the best whole-grasp accuracy.
- Peak force needed for 85% / 90% accuracy: baseline 1.55 / 2.38 N, LSTM 1.05 / 1.74 N, SNN
  1.44 / 2.61 N.

Other brake pressures, 3 seeds (`evaluate.py cross-sim`, nothing refitted), change in test
accuracy for the whole grasp from the 43 kPa test set (range over 5 to 80% travel in brackets):

| Brake | Baseline | LSTM | SNN |
|---|---|---|---|
| 31 kPa | -1.7 (-0.4 to 0) | -8.8 (-0.4 to 0) | +0.4 (-0.2 to +0.1) |
| 24 kPa | -5.3 (-4.1 to -0.4) | -25.8 (-4.4 to -0.2) | -0.4 (-1.0 to +0.1) |
| 17 kPa | -18.3 (-20.7 to -7.2) | -40.7 (-22.8 to -7.3) | -9.1 (-10.4 to -5.2) |

- With a softer brake the pins slip earlier and the force plateaus lower. The baseline and the
  LSTM lose most late in the squeeze and in the hold. At 31 kPa only the LSTM's whole-grasp
  result changes much; at 24 kPa from 60% travel on, and at 17 kPa at every travel, the SNN
  loses least. At 17 kPa it is the most accurate method from 40% travel on (81 to 82% at 60 to 100%, against 68
  to 76% for the baseline and 52 to 71% for the LSTM). A likely reason, not tested: the LSTM
  reads force levels, while the SNN's input spikes encode changes in force.
- Wider sweep, same models (2026-11-28): at 37, 51 and 57 kPa nothing changes (largest change
  -2.1 points, the LSTM's whole grasp at 37 kPa): at 43 kPa the pins already hold through the
  squeeze, so a stiffer brake gives the same grasps. At 11 kPa (F_move 0.12 N) the pins slide
  almost at once and all three are at chance (33 to 40%). The SNN's advantage is confined to
  17 to 31 kPa, where the pins hold for part of the squeeze and then slip.

Sensor faults, 3 seeds (`evaluate.py robustness`, nothing refitted), test accuracy %:
- Dead pins (offset, drift and noise, no force): 10 of the 50 dead costs each method at most
  5.2 points; 1 or 2 dead cost under 1 point.
- Noise 2x: baseline 38 to 46% at 5 to 80% travel (76% whole grasp), LSTM 63 to 83% (88%), SNN
  51 to 65% (56%). At 3x the SNN and the baseline are near chance before the hold; the LSTM
  keeps 51 to 70%.
- The SNN gets worse in the hold under extra noise (seed 0: median estimate / true firmness for
  the whole grasp 1.01, 1.35, 2.09 at 1, 1.5, 2x noise, against 0.92 to 1.05 at 80% travel).
  The delta encoder's threshold was set on the training noise; at 2x noise the input spike rate
  is 2.5x (0.048 to 0.121 per channel per step), and during the hold, when the true force barely
  changes, these extra spikes read as stiffness.
- Scaling each grasp's force threshold with the noise measured in its first second (before
  contact) does not help; it makes things worse (3 seeds, nothing retrained; scratch analysis,
  not in the repo). SNN accuracy at 20 / 80% travel / whole grasp:

  | Noise | Fixed threshold | Scaled threshold |
  |---|---|---|
  | 1x | 81.0 / 87.6 / 90.9 | 80.4 / 87.3 / 90.1 |
  | 1.5x | 69.5 / 80.4 / 81.0 | 45.3 / 50.8 / 49.0 |
  | 2x | 55.6 / 65.0 / 56.0 | 35.0 / 36.1 / 34.8 |

  A higher threshold also removes spikes from real force changes, and the SNN was trained on
  the spike counts the training threshold gives. Training with varied noise is the likelier
  fix; not tried.

Energy per 25 ms step (`evaluate.py energy`, 45 nm figures, same convention as before): LSTM
3985 nJ, SNN dense 3509 nJ, SNN event-driven 265 nJ (15x less than the LSTM; 211 nJ in the hold).

Decision time (`evaluate.py latency`): the stopping rule (decide when the class has been the
same for K steps) is not informative. With K = 2, 4 or 8 the LSTM and the SNN usually decide
as early as the rule allows, K - 1 steps after contact (median 25, 75, 175 ms), at 69 to 85%
accuracy, while the
baseline's K counts 5% grid points, so the times are not comparable. Compute per step on the
GPU (batch 1) is not a fair streaming measure either: the LSTM runs the whole sequence in one
cuDNN call (0.002 ms per step), the SNN loops over steps in Python (0.6 to 0.7 ms per step).
No speed claim is made.

Deformable fruit, seed 0: all three fall to 42 to 56% (chance 33%). The firmness estimates are
about 2x too low (baseline estimate / true: median 0.90 on the rigid test fruit, 0.45 on the
deformable one): the flex modulus is calibrated for one pin pressed alone, and pins 7.5 mm apart
pressing together share the flesh's deformation, so each sees about half the stiffness. The
rigid fruit (and the analytic model) treat the pins as independent springs. With one scale
factor per method fitted on 50 of the deformable grasps (about x2) and scored on the other 400
(scratch analysis, not in the repo), 100% travel: baseline 52 -> 80, LSTM 51 -> 87, SNN 55 -> 85;
20% travel: 47 -> 73, 43 -> 71, 42 -> 63.

### mujoco_rigid_43kpa_noiseaug (2026-11-28)

Question: does training on noisier data fix the SNN's noise fragility? Settings as
mujoco_rigid_43kpa, seed 0, LSTM and SNN. The white noise of each train and val grasp was
multiplied by a factor drawn from U(1, 2.5); test grasps unchanged. Scratch wrapper around
`scripts/train.py`, not in the repo (the experiment folder's config does not show the
augmentation). The stored baseline scores in this folder use thresholds fitted on the noisy
training grasps; the numbers below refit them on clean ones, as `evaluate.py` does.

Test accuracy %, seed 0, at 5 / 20 / 80% travel / whole grasp, original -> noise-trained:

| Noise | LSTM | SNN |
|---|---|---|
| 1x | 80.2 / 85.1 / 89.8 / 91.1 -> 76.2 / 81.8 / 89.1 / 90.7 | 73.1 / 78.2 / 87.1 / 89.1 -> 68.4 / 74.9 / 83.8 / 85.3 |
| 2x | 66.4 / 72.0 / 83.1 / 86.4 -> 68.4 / 76.4 / 86.7 / 86.4 | 50.7 / 53.6 / 63.8 / 40.4 -> 59.8 / 66.7 / 77.3 / 84.9 |
| 3x | 52.4 / 54.0 / 70.4 / 76.4 -> 62.9 / 69.6 / 83.1 / 81.8 | 39.6 / 42.2 / 49.6 / 34.0 -> 50.2 / 54.4 / 66.4 / 74.9 |

- The SNN no longer breaks down in the hold under noise (whole grasp at 2x: 40 -> 85%) and gains
  9 to 14 points at 2x before it. It pays 3 to 5 points on clean data.
- The LSTM gains less (it was already robust) and pays 0.4 to 4 points on clean data.
- Dead pins: unchanged (at most 4.6 points lost with 10 dead).
- Brake at 17 kPa, change from 43 kPa at 5 to 80% travel: SNN -5.1 to -9.3, LSTM -7.1 to
  -22.7, as without noise training; the LSTM's whole-grasp collapse (-41.6) remains.
- One seed. Worth a config option and three seeds if the robustness result is to be presented.

### Other changes the models were not trained on (2026-11-28)

mujoco_rigid_43kpa models, seeds 0 to 2, nothing refitted (`evaluate.py cross-sim`; test sets
`data/mujoco/test_<change>_seed{seed}.npz`, the same test grasps with one setting changed).
Test accuracy % at 40% travel / whole grasp:

| Test set | Baseline | LSTM | SNN |
|---|---|---|---|
| as trained | 84.1 / 94.5 | 88.5 / 93.1 | 85.0 / 90.9 |
| closing speed 0.5 mm/s (trained 1) | 82.1 / 93.0 | 58.1 / 64.7 | 47.5 / 45.8 |
| closing speed 2 mm/s | 82.4 / 92.3 | 48.2 / 62.1 | 41.0 / 52.7 |
| sensor at 20 Hz (trained 40) | 82.8 / 91.5 | 57.5 / 69.0 | 37.6 / 50.5 |
| drift 0.16 N/s (trained 0.03) | 84.1 / 94.4 | 35.3 / 35.3 | 52.1 / 57.7 |
| pin spring 0.4 N/mm (trained 0.5) | 75.5 / 84.4 | 84.6 / 86.7 | 75.6 / 84.7 |
| pin spring 0.6 N/mm | 85.7 / 93.6 | 87.4 / 91.0 | 86.1 / 90.4 |

- Both learned models depend on the timing they were trained with: a different closing speed or
  sample rate costs them 25 to 50 points. The baseline works on force against travel and loses
  at most 7.
- Drift: 0.16 N/s is what the real sensor log showed in its first 3 s (`sensor.drift_sigma_N_per_s`
  is a placeholder 0.03). The LSTM falls to chance: it zeroes each pin on its first second only.
  The baseline fits and removes each pin's drift before contact and loses nothing.
- A softer pin spring costs all three 4 to 10 points; a stiffer one about nothing.
- Fixes in the code since (`models.detrend_samples`, `train_drift_factor`, `train_noise_factor`,
  `closing.slow_speed_range_mm_s`); trained as mujoco_robust.

LSTM on the SNN's spike input (`--model lstm_spikes`, same experiment folder, 3 seeds, 8 min per
seed): is the SNN's brake robustness from its input code or from its neurons? Accuracy % at
5 / 20 / 40 / 60 / 80% travel / whole grasp:

| | 43 kPa (as trained) | 17 kPa |
|---|---|---|
| LSTM, readings | 79.7 / 85.9 / 88.5 / 90.4 / 91.3 / 93.1 | 72.4 / 74.2 / 72.9 / 70.6 / 68.4 / 52.4 |
| LSTM, spikes | 77.0 / 83.9 / 87.5 / 88.0 / 88.5 / 90.4 | 71.0 / 75.0 / 74.3 / 76.7 / 77.0 / 62.5 |
| SNN | 73.3 / 81.0 / 85.0 / 86.5 / 87.6 / 90.9 | 67.6 / 73.0 / 74.6 / 81.3 / 82.1 / 81.8 |

- Both matter. The spike input halves the LSTM's loss at 17 kPa; the SNN loses less still from
  60% travel on and in the hold (whole grasp at 24 kPa: LSTM on spikes -6.2, SNN -0.4).
- The LSTM on spikes is more accurate than the SNN on the training conditions (by 1 to 4 points
  up to 80% travel, level for the whole grasp), so the SNN's accuracy gap is not only its input
  code.
- It is as fragile as the others to closing speed, sample rate and drift (35 to 50% on those
  test sets).

Weights rounded to fewer bits after training (scratch analysis, one scale per row, nothing
retrained), test accuracy % at 20 / 80% travel / whole grasp, 3 seeds:

| Bits | LSTM | SNN |
|---|---|---|
| 32 | 85.9 / 91.3 / 93.1 | 81.0 / 87.6 / 90.9 |
| 8 | 85.6 / 91.5 / 93.0 | 79.6 / 87.6 / 91.3 |
| 6 | 85.3 / 91.3 / 92.9 | 54.2 / 57.9 / 69.6 |
| 4 | 81.6 / 85.6 / 81.6 | 35.3 / 35.9 / 43.7 |

The SNN keeps its accuracy with 8-bit weights (the precision of e.g. Loihi 2 synapses) but not
below; the LSTM tolerates 6 bits.

## Code changes that affect comparisons

- 2026-11-18, after 02: the SNN forward pass was rewritten without `snntorch.Leaky`. It
  gives identical outputs and the same initial weights for a given seed (gradients agree
  to about 1e-5 relative), so SNN results before and after are comparable. One training
  step takes 0.47 s instead of 0.85 s on the RTX 5050.
- 2026-11-27: the `models.snn` values in the root `config.yaml` were changed from 04's SNN
  (`neuron: lif`, `bias: true`, `init_rate: null`) to 05c's (`adlif`, `false`, `0.05`), so
  the default config now reproduces 05c and seeds can be added to it without `--config`.
  No code in `sim/`, `baselines/`, `encoding/` or `models/` changed.
- 2026-11-28: the SNN forward pass runs the layers one after another over all steps instead of
  all layers step by step (training 1.3x faster). The stored results of mujoco_rigid_43kpa
  reproduce to 2.4e-7.
- 2026-11-28: `mujoco.flex.stiffness_ratio` 1.45 -> 0.74 (calibrated for pins pressing
  together). Deformable test sets made before (`test_deformable_*`) and after
  (`test_deformcal_*`) are different fruits' stiffness scales; the rigid fruit is unchanged.
- 2026-11-28: new optional settings (`models.train_noise_factor`, `train_drift_factor`,
  `detrend_samples`, `closing.slow_speed_range_mm_s`). Unset, nothing changes.
- 2026-11-28: the SNN's neuron update is one function (`models.nets.neuron_step`), and `scripts/train.py --compile`
  compiles it for the training steps: a step is 1.6x faster, with the same outputs on a test batch (gradients agree
  to 3e-9 relative). Evaluation always runs the uncompiled function: over a whole test split the compiled one can
  flip a spike. Off by default. The stored results of mujoco_rigid_43kpa reproduce to 2.4e-7.
- 2026-11-29: `models.batch_parts` (a batch as several forward passes, the same gradients), `encoding.travel_step_mm`
  and `travel_step_max_samples`, `models.snn.input` (`changes`, `readings`). Unset, nothing changes.
- 2026-11-29: `analysis.robustness.Evaluator` scores in batches of 12 instead of 48 (at 48 the LSTM needed about
  7.8 GB of GPU memory on the longest grasps; at 12 the shifted test sets peak at 6.1 GB), reads an SNN that uses
  travel steps at the step of each cut, and no longer requires the two experiments' `encoding` settings to match
  (the LSTM does not use them). Stored results reproduce exactly.
- 2026-11-29: `deprecated/` removed (in git up to 4a68c47).

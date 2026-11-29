# Experiment log

## Claims and evidence (updated 2026-11-28)

Thesis: an SNN matches or beats an LSTM and a physics baseline at estimating fruit firmness
from the pin forces, decides earlier, uses less energy and responds faster.

| Claim | Evidence | Status |
|---|---|---|
| A learned model beats the physics baseline early in the squeeze | LSTM 1 to 4 points ahead at 20 to 80% travel in 5 of 5 seeds (01); holds with a less noisy sensor (06) and on MuJoCo data | Supported (LSTM) |
| Learned models generalise better than the physics inversion | Trained on analytic data, tested on MuJoCo: baseline loses up to 4.4 points, LSTM none (cross-simulator test) | Supported (LSTM, 1 seed) |
| Deciding earlier allows a gentler grasp | LSTM reaches 88 to 90% with 25 to 33% less peak force than the baseline (01); on MuJoCo 85% with 1.05 N against 1.55 N. The SNN needs about the baseline's force | Supported (LSTM), not for the SNN |
| The SNN matches the LSTM on accuracy | 2.2 to 6.8 points behind on MuJoCo data (3 seeds), 3 to 5 behind on analytic data (05c, 1 seed) | Not supported |
| The SNN matches the physics baseline | MuJoCo, 3 seeds: level at 20 to 80% travel, 3.4 to 3.7 points behind at 5 to 10% and for the whole grasp; behind on analytic data | Partly |
| The SNN holds up when the brake is softer | Trained at 43 kPa, tested at 17 kPa: SNN loses 5 to 10 points, baseline and LSTM 7 to 23 at 5 to 80% travel, and the SNN is the most accurate from 40% on (3 seeds). Stiffer brakes change nothing; at 11 kPa all are at chance | Supported for 17 to 31 kPa (one simulator) |
| The SNN uses less energy | About 15x less than the LSTM per step on event-driven hardware (standard 45 nm figures, MuJoCo models); no saving on a CPU or GPU (dense count) | Supported, with caveats |
| The SNN decides and responds faster | The K-steps stopping rule is uninformative and GPU timings are not a fair streaming comparison (mujoco_rigid_43kpa) | Not supported |
| Robust to sensor faults | All three lose at most about 5 points with 10 of 50 pins dead; with 2x noise the SNN falls to 51 to 65%, the LSTM to 63 to 83% (MuJoCo, 3 seeds). Trained with noisier data, the SNN keeps 60 to 85% at 2x, for 3 to 5 points on clean data (1 seed, noiseaug) | Weak for the SNN; fixable by noise training (1 seed) |
| Works on a deformable fruit | Trained on rigid fruit: all fall to 42 to 56%; firmness about 2x underestimated because neighbouring pins share the flesh's deformation (1 seed) | Not supported without recalibration |

Not modelled in any result so far: the pneumatic brake during sensing (pins held fixed in the
analytic simulator), the real sensor's calibration, rubber tip caps, a moving fruit.

## How the log works

One entry per experiment, newest last. An experiment is one set of settings run over
several seeds with `scripts/train.py --name <name>`. Its files are in
`outputs/experiments/<name>/` (not in git; the numbers that matter are copied here).
Experiments 01 to 06 (analytic simulator) are in `outputs/experiments/development/`; pass them to
`scripts/evaluate.py` as `development/<name>`.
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

## 01_lstm_5cuts_equal (2026-11-18)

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

## 02_7cuts_early2x (2026-11-18)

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

## 03_matched_equal (2026-11-18)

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

## 04_pooling_swapped (2026-11-18)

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

## 05a_snn_adlif, 05b_snn_nobias, 05c_snn_adlif_nobias (2026-11-19)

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

## 06_lstm_mira_sensor (2026-11-27)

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

## Cross-simulator test: analytic-trained models on MuJoCo rigid-fruit grasps (2026-11-27)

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

## mujoco_rigid_43kpa (2026-11-27)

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

## mujoco_rigid_43kpa_noiseaug (2026-11-28)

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

## Other changes the models were not trained on (2026-11-28)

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

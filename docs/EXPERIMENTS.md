# Experiments log

Every training run we try, what changed, and how it moved validation loss and accuracy. This is the
"log what you tried and how it changed loss/accuracy" part of the assignment. Model choices are made
from this table and [RESULTS.md](RESULTS.md); **all numbers here are validation numbers. The test
split is not used for anything in this file.**

Two tables:

1. **Runs before the tuning runner existed** (A0, A1, B1, C1). Written by hand, copied from the
   committed comparison files named under the table.
2. **The tuning log** at the bottom. Rows are appended automatically by
   `python -m drone_rf.cli tune` (one row per run, including crashed and interrupted runs). Do not
   edit those rows by hand; if a row is wrong, fix the code and rerun.

Frozen split for every row: `ddfcbce03785a3af`.

## 1. Earlier runs (validation, all 26 SNR levels)

Source: `artifacts/results/compare_val_all_snr.csv` (accuracy, macro-F1, best epoch, wall time) and
`docs/RESULTS.md` (epochs run). Validation loss is not in a committed file for these runs (it is in
`runs/<run>/epochs.jsonl`, which is git-ignored), so it is left out rather than retyped from memory.
1,671 validation images, 98 groups. Laptop CPU.

| Run | Model | Trained on | Change vs. previous step | Epochs run (best) | Val accuracy | Val macro-F1 | Wall time (min) |
|---|---|---|---|---|---|---|---|
| A0 energy | 39 brightness numbers + logistic regression | SNR 10–20 dB | reference point | — | 0.671 | 0.670 | — |
| A1 | Scratch CNN | SNR 10–20 dB | first network, no augmentation | 18 (13) | 0.713 | 0.708 | 43.0 |
| B1 | Pretrained ResNet18 | SNR 10–20 dB | pretrained model instead of scratch CNN | 3 head + 6 fine-tune (5) | 0.675 | 0.672 | 23.8 |
| A0 energy | same baseline | all SNR levels | baseline refitted on all SNR levels | — | 0.911 | 0.898 | — |
| C1 | Scratch CNN | all SNR levels | training data: all SNR levels instead of 10–20 dB | 10 (10) | 0.962 | 0.957 | 175.7 (part of it asleep) |

What it taught us (details in RESULTS.md): the training data mattered far more than the choice of
network. Clean-only training fails on noisy images for both networks; training the scratch CNN on all
SNR levels lifted validation accuracy from 0.713 to 0.962. That is why the tuning sets below start
from C1's setup.

## 2. The tuning sets (planned, not yet run)

Defined in `configs/tuning/sets.yaml`. Every config starts from `t0_baseline.yaml` (`base:`) and
changes **one** setting, so each row can be read as "this change did that".

| Set | Run | Config | What changes vs. T0 | Why try it |
|---|---|---|---|---|
| augment, hparams | T0 | `t0_baseline.yaml` | nothing: C1's settings with a fixed 6-epoch budget and no early stopping | the reference every other row is compared with |
| augment | T1 | `t1_aug_crop.yaml` | random crop with padding, up to 8 px of 224 on each axis | a burst a little earlier/later or on a neighbouring channel is still the same class |
| augment | T2 | `t2_aug_mask_x.yaml` | up to 2 masked column bands, each ≤ 24 px | time or frequency masking (SpecAugment): do not rely on one narrow strip |
| augment | T3 | `t3_aug_mask_y.yaml` | up to 2 masked row bands, each ≤ 24 px | the same along the other axis (which axis is time is UNKNOWN, so we try both) |
| augment | T4 | `t4_aug_combined.yaml` | T1 + T2 + T3 together | do the effects add up, or is it too much for 6 epochs? |
| hparams | T5 | `t5_lr_low.yaml` | learning rate 0.001 → 0.0003 | steadier but slower learning |
| hparams | T6 | `t6_lr_high.yaml` | learning rate 0.001 → 0.003 | faster but jumpier learning |
| hparams | T7 | `t7_weight_decay_high.yaml` | weight decay 0.0001 → 0.01 | stronger pull towards small weights (less overfitting) |
| hparams | T8 | `t8_batch_64.yaml` | batch size 32 → 64 | smoother gradient, half as many steps per epoch |
| models | C1, C1b | `../noise_robustness*.yaml` | scratch CNN vs. pretrained ResNet18, both on all SNR levels, same machine | the comparison of the two required models that matters |

Not tried on purpose: flips and 90° rotations (a flipped frequency axis swaps low and high
frequencies, a flipped time axis plays the recording backwards), colour jitter (the images are
one-channel power maps), brightness (gain) changes (overall brightness is the confound cue the
baselines use, so changing it would muddle the confound analysis), and pixel-noise augmentation (pixel noise is not the RF noise the dataset
adds; the data already contains 26 real noise levels). The reasons are in
[qa/CONCEPTS_QA.md](qa/CONCEPTS_QA.md) Part 6.

**Expected time on the laptop CPU (ESTIMATE).** C1's awake epochs over all 7,195 training images
took about 8 minutes (RESULTS.md), so one 6-epoch tuning run should take about 50 minutes:

| Command | Runs | Expected time |
|---|---|---|
| `tune --set augment` | T0–T4 | about 4 hours |
| `tune --set hparams --skip-existing` (T0 already done) | T5–T8 | about 3.5 hours |
| `tune --set models --skip-existing` (C1 already done) | C1b | about 2 hours: B1's fine-tuning epochs took about 4 minutes on 1,616 images, so about 18 minutes on 7,195 |

Plug the laptop in and stop it from sleeping: C1 lost time to sleep. A GPU (the Colab notebook,
`notebooks/train_on_colab.ipynb`) should be much faster; its speed has not been measured.

**What this short budget can and cannot tell us.** Six epochs are a screening budget. C1 was still
improving at epoch 10, and its validation macro-F1 jumped between epochs (0.870 → 0.638 → 0.868 at
epochs 3–5), so a difference of a point or two between two tuning rows can be noise. A winner should
be rerun at full length (10 epochs) as run C2 before we call it better. Each row is one seed.

How to read a row: *Change vs. set baseline* is computed from the full configs, so it is the exact
difference, not a description. *Val loss at best epoch* is the validation cross-entropy of the epoch
whose checkpoint was kept. *Val accuracy by SNR* pools the validation images of three SNR bands:
≤ −20 dB (bursts mostly buried), −18 to −2 dB (where models differ), ≥ 0 dB (clean). *Status* is
`finished`, `crashed` (with the error in `artifacts/results/tuning_log.csv`) or `interrupted`.

## 3. Tuning log (appended automatically)

Also written to `artifacts/results/tuning_log.csv`, which adds drone recall, false-positive rate,
validation image count, split hash and the error message of a crashed run.

<!-- tuning-log: rows below are appended by `python -m drone_rf.cli tune`; do not edit by hand -->

| Date (UTC) | Set | Run | Status | Change vs. set baseline | Epochs run (best) | Val loss at best epoch | Val accuracy | Val macro-F1 | Val accuracy by SNR: ≤−20 / −18…−2 / ≥0 dB | Wall time (min) | Device | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

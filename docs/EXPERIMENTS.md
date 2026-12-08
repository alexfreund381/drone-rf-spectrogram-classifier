# Experiments log

Every training run we try, what changed, and how it moved validation loss and accuracy. This is the
"log what you tried and how it changed loss/accuracy" part of the assignment. Model choices are made
from this table and [RESULTS.md](RESULTS.md); **all numbers here are validation numbers. The test
split is not used for anything in this file.**

Three parts:

1. **Runs before the tuning runner existed** (A0, A1, B1, C1 on the laptop CPU) and the three A0
   baselines refitted on Colab. Written by hand, copied from the committed comparison files named
   under the table.
2. **The tuning sets** (T0–T8), their design, and what the Colab results taught us.
   Followed by **2b, the final model choice** (RECORDED 2026-12-08: the one place where the team records which
   runs go to the test split).
3. **The tuning log** at the bottom. Rows are appended automatically by
   `python -m drone_rf.cli tune` (one row per run, including crashed and interrupted runs). Do not
   edit those rows by hand; if a row is wrong, fix the code and rerun.

**Two machines.** Section 1 (except its last three rows) was run on the development laptop's CPU.
Everything in the tuning log, and the last three rows of section 1, was run on one Colab GPU on
2026-12-03 (commit `de6ba4b`). GPU and CPU numbers differ slightly, so Colab runs are compared with
Colab runs. The Colab files are in `artifacts/runs_colab/<run>/` (config, meta, per-epoch log,
validation metrics and predictions; no checkpoints).

Frozen split for every row: `ddfcbce03785a3af`.

## 1. Earlier runs (validation, all 26 SNR levels)

Source: `artifacts/results/compare_val_all_snr.csv` (accuracy, macro-F1, best epoch, wall time) and
`docs/RESULTS.md` (epochs run); the three "(Colab)" rows come from
`artifacts/results/compare_val_colab.csv`. Validation loss is not in a committed file for these runs (it is in
`runs/<run>/epochs.jsonl`, which is git-ignored), so it is left out rather than retyped from memory.
1,671 validation images, 98 groups. Laptop CPU.

| Run | Model | Trained on | Change vs. previous step | Epochs run (best) | Val accuracy | Val macro-F1 | Wall time (min) |
|---|---|---|---|---|---|---|---|
| A0 energy | 39 brightness numbers + logistic regression | SNR 10–20 dB | reference point | — | 0.671 | 0.670 | — |
| A1 | Scratch CNN | SNR 10–20 dB | first network, no augmentation | 18 (13) | 0.713 | 0.708 | 43.0 |
| B1 | Pretrained ResNet18 | SNR 10–20 dB | pretrained model instead of scratch CNN | 3 head + 6 fine-tune (5) | 0.675 | 0.672 | 23.8 |
| A0 energy | same baseline | all SNR levels | baseline refitted on all SNR levels | — | 0.911 | 0.898 | — |
| C1 | Scratch CNN | all SNR levels | training data: all SNR levels instead of 10–20 dB | 10 (10) | 0.962 | 0.957 | 175.7 (part of it asleep) |
| A0 majority (Colab) | always predicts the training majority class | all SNR levels | baseline refitted on Colab | — | 0.684 | 0.406 | — |
| A0 brightness (Colab) | 1 brightness number + logistic regression | all SNR levels | baseline refitted on Colab | — | 0.684 | 0.408 | — |
| A0 energy (Colab) | 39 brightness numbers + logistic regression | all SNR levels | baseline refitted on Colab; same numbers as the laptop row above, as expected for a deterministic fit | — | 0.911 | 0.898 | — |

What it taught us (details in RESULTS.md): the training data mattered far more than the choice of
network. Clean-only training fails on noisy images for both networks; training the scratch CNN on all
SNR levels lifted validation accuracy from 0.713 to 0.962. That is why the tuning sets below start
from C1's setup.

## 2. The tuning sets (run on Colab, 2026-12-03)

All eleven runs of the sets below finished (none crashed or was interrupted); their rows are in
section 3. Defined in `configs/tuning/sets.yaml`. Every config starts from `t0_baseline.yaml` (`base:`) and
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

### What the runs showed (validation, one seed each; numbers in section 3 and `RESULTS.md` Table 5)

- **Nothing beat the baseline.** T0 reaches macro-F1 0.940. The closest change is T7 (weight decay
  0.01), 0.937, which is inside the noise (the 95% intervals overlap almost completely). T1 (crop)
  is 0.932. Masking (T2, T3), the combination (T4), both learning-rate changes (T5, T6) and batch
  size 64 (T8) are lower, 0.888–0.927.
- **The lower rows trade false alarms for fewer misses.** T2–T6 all raise drone recall (0.986–0.996
  against 0.976) but their false-positive rate also rises (0.163–0.273 against 0.110): they call more
  images "drone" and are wrong more often on background.
- **The epoch budget probably mattered more than any single setting.** C1 (the same network, 10 epochs,
  early stopping allowed) has macro-F1 0.961 against T0's 0.940 at 6 epochs; the two runs differ only in
  budget and early stopping, but each is one seed, so this is a pointer, not a proof. Four of the nine tuning runs
  (T2, T3, T6, T7) had their best epoch at the last epoch, so they may still have been improving when the budget
  ended; a longer run could change the order.
- **So no change is chosen yet.** The plan above said the best change would be rerun at full length as
  run C2. With no change ahead of the baseline, there is nothing to promote; if the team wants C2 it
  would be T7 at 10 epochs (the only one within noise of T0), and that has **not** been run.
- C1b was not tuned: it has one configuration (2 head epochs then fine-tuning at learning rate 0.0001,
  8 epochs run, best epoch 7).

Not tried on purpose: flips and 90° rotations (a flipped frequency axis swaps low and high
frequencies, a flipped time axis plays the recording backwards), colour jitter (the images are
one-channel power maps), brightness (gain) changes (overall brightness is the confound cue the
baselines use, so changing it would muddle the confound analysis), and pixel-noise augmentation (pixel noise is not the RF noise the dataset
adds; the data already contains 26 real noise levels). The reasons are in
[qa/CONCEPTS_QA.md](qa/CONCEPTS_QA.md) Part 6.

**Measured time on the Colab GPU (VERIFIED, `artifacts/results/tuning_log.csv`).** Each 6-epoch tuning
run took 1.6–1.8 minutes; C1 took 2.9 and C1b 2.8 minutes. The CPU estimates below were made before
the Colab run and have not been checked on the laptop; they are kept so the team can plan a laptop
rerun.

**Expected time on the laptop CPU (ESTIMATE).** C1's awake epochs over all 7,195 training images
took about 8 minutes (RESULTS.md), so one 6-epoch tuning run should take about 50 minutes:

| Command | Runs | Expected time |
|---|---|---|
| `tune --set augment` | T0–T4 | about 4 hours |
| `tune --set hparams --skip-existing` (T0 already done) | T5–T8 | about 3.5 hours |
| `tune --set models --skip-existing` (C1 already done) | C1b | about 2 hours: B1's fine-tuning epochs took about 4 minutes on 1,616 images, so about 18 minutes on 7,195 |

Plug the laptop in and stop it from sleeping: C1 lost time to sleep. The Colab notebook
(`notebooks/train_on_colab.ipynb`) is far faster: C1 took 2.9 minutes on the GPU against 175.7 minutes
(part of it asleep; ESTIMATE about 80 minutes awake, from 10 epochs of about 8 minutes) on the laptop.

**What this short budget can and cannot tell us.** Six epochs are a screening budget. C1 was still
improving at epoch 10, and its validation macro-F1 jumped between epochs (0.870 → 0.638 → 0.868 at
epochs 3–5), so a difference of a point or two between two tuning rows can be noise. A winner should
be rerun at full length (10 epochs) as run C2 before we call it better. Each row is one seed.

How to read a row: *Change vs. set baseline* is computed from the full configs, so it is the exact
difference, not a description. *Val loss at best epoch* is the validation cross-entropy of the epoch
whose checkpoint was kept. *Val accuracy by SNR* pools the validation images of three SNR bands:
≤ −20 dB (bursts mostly buried), −18 to −2 dB (where models differ), ≥ 0 dB (clean). *Status* is
`finished`, `crashed` (with the error in `artifacts/results/tuning_log.csv`) or `interrupted`.

## 2b. Final model choice (RECORDED)

**Status: RECORDED (2026-12-08).** The team recorded its choice in the block below, **before anyone
opened the test split**. The Colab notebook's test-set section reads the block below and
refuses to run unless `Status` is `RECORDED` and `Chosen runs` is exactly the list the notebook is
about to evaluate.

How it was filled in (one person, in a pull request, after the team agreed):

1. Choose from **validation results only** ([RESULTS.md](RESULTS.md) Table 4 and §3 below). The
   obvious option is both required models, C1 (scratch CNN) and C1b (pretrained ResNet18), as trained
   on all SNR levels on Colab. Any other choice (for example a tuning run) must also be a run folder
   on Drive and must also be written in `CHOSEN_RUNS` at the top of the notebook's test-set section.
2. In the block, change `Status: PENDING` to `Status: RECORDED`, list the run folder names after
   `Chosen runs:` separated by commas, and fill in the date, who decided and the reason. Quote
   validation numbers only.
3. Merge that pull request. The notebook clones `main` (see its `BRANCH` setting), so a choice that is
   not merged is not seen by the Colab session.

Do not edit the two marker lines or rename the `Status:` and `Chosen runs:` labels; the notebook looks
for them.

<!-- final-model-choice:start (the Colab test-set cell reads the Status and Chosen runs lines between these markers) -->
Status: RECORDED
Chosen runs: c1_scratch_cnn_all_snr, c1b_resnet18_all_snr
Decided on: 2026-12-08
Decided by: the team
Reason, from validation results only: these are the two models the assignment requires, both trained on all SNR levels on Colab (RESULTS.md Table 4). On the validation split C1b reached 0.982 accuracy and 0.979 macro-F1 (95% interval 0.971-0.987) and C1 reached 0.966 accuracy and 0.961 macro-F1 (0.946-0.971). None of the tuning runs T0-T8 beat the T0 settings (Table 5), so none is promoted, and the laptop-only runs have no Colab run folder.
<!-- final-model-choice:end -->

After the one test evaluation these runs are final. Nothing is retrained, re-tuned or re-chosen
because of a test number (if the test result is disappointing, we report it as it is).

## 3. Tuning log (appended automatically)

Also written to `artifacts/results/tuning_log.csv`, which adds drone recall, false-positive rate,
validation image count, split hash and the error message of a crashed run. These 11 rows were written
by `tune` on Colab (device `cuda`, commit `de6ba4b`) and copied here unchanged; the "Val accuracy by
SNR" column is in three bands: ≤ −20 dB, −18 to −2 dB, ≥ 0 dB.

<!-- tuning-log: rows below are appended by `python -m drone_rf.cli tune`; do not edit by hand -->

| Date (UTC) | Set | Run | Status | Change vs. set baseline | Epochs run (best) | Val loss at best epoch | Val accuracy | Val macro-F1 | Val accuracy by SNR: ≤−20 / −18…−2 / ≥0 dB | Wall time (min) | Device | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03 14:18 | models | c1_scratch_cnn_all_snr | finished | none (this is the baseline) | 10 (10) | 0.121 | 0.966 | 0.961 | 0.886 / 0.986 / 0.992 | 2.9 | cuda | de6ba4b |
| 2026-12-03 14:22 | models | c1b_resnet18_all_snr | finished | model.dropout: 0.3 → —; model.name: scratch_cnn → resnet18; model.pretrained: — → True; model.widths: [32, 64, 128, 256] → —; train.epochs: 10 → 6; train.head_epochs: 0 → 2; train.lr: 0.001 → 0.0001; train.scheduler: cosine → none | 8 (7) | 0.056 | 0.982 | 0.979 | 0.937 / 0.991 / 0.999 | 2.8 | cuda | de6ba4b |
| 2026-12-03 14:25 | augment | t0_baseline | finished | none (this is the baseline) | 6 (5) | 0.171 | 0.949 | 0.940 | 0.831 / 0.968 / 0.996 | 1.7 | cuda | de6ba4b |
| 2026-12-03 14:28 | augment | t1_aug_crop | finished | augment.crop_x: — → 8; augment.crop_y: — → 8 | 6 (5) | 0.196 | 0.941 | 0.932 | 0.786 / 0.981 / 0.990 | 1.8 | cuda | de6ba4b |
| 2026-12-03 14:31 | augment | t2_aug_mask_x | finished | augment.mask_x: — → 24; augment.n_masks: — → 2 | 6 (6) | 0.169 | 0.924 | 0.907 | 0.794 / 0.926 / 0.990 | 1.7 | cuda | de6ba4b |
| 2026-12-03 14:33 | augment | t3_aug_mask_y | finished | augment.mask_y: — → 24; augment.n_masks: — → 2 | 6 (6) | 0.176 | 0.939 | 0.927 | 0.815 / 0.949 / 0.996 | 1.7 | cuda | de6ba4b |
| 2026-12-03 14:36 | augment | t4_aug_combined | finished | augment.crop_x: — → 8; augment.crop_y: — → 8; augment.mask_x: — → 24; augment.mask_y: — → 24; augment.n_masks: — → 2 | 6 (5) | 0.213 | 0.914 | 0.893 | 0.735 / 0.928 / 0.996 | 1.8 | cuda | de6ba4b |
| 2026-12-03 14:39 | hparams | t5_lr_low | finished | train.lr: 0.001 → 0.0003 | 6 (5) | 0.216 | 0.919 | 0.899 | 0.780 / 0.923 / 0.988 | 1.7 | cuda | de6ba4b |
| 2026-12-03 14:42 | hparams | t6_lr_high | finished | train.lr: 0.001 → 0.003 | 6 (6) | 0.192 | 0.911 | 0.888 | 0.762 / 0.905 / 0.993 | 1.7 | cuda | de6ba4b |
| 2026-12-03 14:45 | hparams | t7_weight_decay_high | finished | train.weight_decay: 0.0001 → 0.01 | 6 (6) | 0.166 | 0.946 | 0.937 | 0.825 / 0.963 / 0.996 | 1.7 | cuda | de6ba4b |
| 2026-12-03 14:47 | hparams | t8_batch_64 | finished | train.batch_size: 32 → 64 | 6 (5) | 0.210 | 0.917 | 0.904 | 0.733 / 0.961 / 0.978 | 1.6 | cuda | de6ba4b |

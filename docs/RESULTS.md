# Results

**State on 2026-12-10: the one test-set evaluation of the two chosen models (C1 and C1b) is done
and reported in "Test results" below. Everything else on this page is validation data:** validation results for the baselines (A0), the scratch CNN (A1) and the
pretrained ResNet18 (B1) trained on clean images (SNR 10–20 dB) and for the scratch CNN trained on
all SNR levels (C1), all run on the laptop CPU (Tables 1–3); plus the Colab GPU runs of 2026-12-03:
C1 and the pretrained ResNet18 trained on all SNR levels (C1b), the nine tuning runs T0–T8, the A0
baselines, and the error galleries for C1 and C1b (Tables 4–5 and "Error galleries").
**The test split was used once per chosen model, on 2026-12-10, after the choice was recorded.**

**Short version.** On clean images everything, including a 39-number brightness baseline, is
essentially perfect, so clean images cannot rank the models. Trained on all SNR levels, the scratch
CNN reaches 0.962 validation accuracy across all 26 levels on the laptop (0.966 on Colab) and beats
the same baseline trained the same way (0.911). On Colab the pretrained ResNet18 trained the same way
reaches 0.982 accuracy and 0.979 macro-F1 against 0.961 for the scratch CNN, with fewer errors in
every noise band; its 95% interval barely overlaps the scratch CNN's, so we call it a consistent edge
on one seed, not a proven gap. None of the eight tuning changes beat the T0 baseline. More than half
of the remaining errors of each network are at −30 and −28 dB. See Tables 3–5. Everything here may change
the choice of models; **nothing here is a final result. The models were chosen on 2026-12-08 from
these validation numbers (EXPERIMENTS.md §2b) and then evaluated once on the test split on
2026-12-10.** On the test split (1,541 images, 98 groups) C1b reaches 0.990 accuracy and 0.989
macro-F1 and C1 0.962 and 0.956, close to their validation numbers; C1b's lead is largest at −30 to
−26 dB. See "Test results".

All numbers are from real images (the 10,407-image pilot sample), frozen split `ddfcbce03785a3af`.
Tables 1–3 were made on the laptop CPU; Tables 4–5 and the galleries on one Colab GPU. GPU and CPU
runs differ slightly (the same C1 configuration gave 0.962 accuracy on the laptop and 0.966 on Colab),
so each comparison below uses runs from one machine only.

| Source file | Contents |
|---|---|
| `artifacts/results/compare_val_snr10to20.csv` | Table 1 |
| `artifacts/results/compare_val_all_snr.csv` | Tables 2 and 3 |
| `artifacts/results/compare_val_colab.{csv,md}` | Tables 4 and 5 (Colab GPU runs) |
| `artifacts/results/tuning_log.csv`, `docs/EXPERIMENTS.md` §3 | Table 5 (the automatic tuning log) |
| `artifacts/runs_colab/<run>/` | Colab per-run config, meta, per-epoch log, validation metrics and predictions (no checkpoints) |
| `artifacts/figures/val_all_snr_colab/` | Colab confusion matrices, curves and SNR plots |
| `artifacts/figures/errors/<run>_val/` | Error galleries for C1 and C1b (`index.md`, `errors.csv`, `error_counts.csv`) |
| `artifacts/results/masked_bursts_<run>_val_*.json` | Hidden-burst test |
| `artifacts/results/<run>_test_overall.csv`, `<run>_test_per_snr.csv` | Test results (C1 and C1b only) |
| `artifacts/runs_colab/<run>/metrics_test.json`, `predictions_test.csv`, `test_evaluations.log` | Test metrics, per-image test predictions and the one-line test log (C1 and C1b only) |
| `artifacts/figures/test_all_snr_colab/` | Test confusion matrices and per-SNR test plots |
| `artifacts/results/intensity_by_class_and_snr_train.csv` | Brightness by class and SNR |
| `artifacts/figures/val_snr10to20/`, `artifacts/figures/val_all_snr/` | Curves, confusion matrices, SNR plots |

Per-epoch logs and predictions are in `runs/` (git-ignored; reproducible with the commands in the
README).

## Runs

| Run | Model | Trained on | Details |
|---|---|---|---|
| A0 | Majority class; brightness (1 number); energy (39 numbers) + logistic regression | 1,616 training images at SNR 10–20 dB | No tuning |
| A1 | Scratch CNN, 388,834 parameters, random initialization | same 1,616 images (531 background, 1,085 drone) | AdamW, learning rate 0.001, cosine schedule, batch 32, no augmentation, seed 42. Stopped early after 18 epochs; best epoch 13. 43 minutes on CPU |

| B1 | ResNet18 with ImageNet weights (`ResNet18_Weights.IMAGENET1K_V1`), 11,177,538 parameters | same 1,616 images | Stage 1: backbone frozen, 3 epochs, learning rate 0.001 (1,026 trainable parameters). Stage 2: all layers, learning rate 0.0001, stopped early after 6 epochs. Best epoch 5 overall (the second fine-tuning epoch). 24 minutes on CPU |

A1 took about 143 seconds per epoch (about 11 images/s), slower than the 25–33 images/s benchmarked
beforehand; the laptop was on battery power, which may explain it. B1 took about 35 seconds per
head-only epoch and about 4 minutes per fine-tuning epoch.

**Choosing the fine-tuning length (B1).** Validation macro-F1 by epoch: 0.969, 0.975, 0.989 with the
backbone frozen, then 1.000 after the first fine-tuning epoch and 1.000 / 0.997 / 1.000 / 0.997 / 1.000
after that. One or two fine-tuning epochs are enough on this data; more only adds noise. The saved
checkpoint is epoch 5 (lowest validation loss among the perfect epochs).

**Correction.** B1's `meta.json` originally recorded its weights as "random" because of a labelling
bug: the label was read after the model had been rebuilt from its checkpoint. The run did use ImageNet
weights (its config says `pretrained: true`, and the frozen-backbone stage reached 0.969 with only the
1,026-parameter head training, which random features would not do). The bug is fixed, a regression
test was added, and the file was corrected with a note.

## Table 1 — Validation, SNR 10–20 dB (the condition the models were trained on)

395 images (138 background, 257 drone) from 98 groups.

| Run | Accuracy | Balanced accuracy | Macro-F1 (95% interval) | Drone recall | Drone precision | False-positive rate |
|---|---|---|---|---|---|---|
| A0 majority | 0.651 | 0.500 | 0.394 (0.352–0.430) | 1.000 | 0.651 | 1.000 |
| A0 brightness | 0.825 | 0.767 | 0.787 (0.700–0.866) | 0.961 | 0.807 | 0.428 |
| **A0 energy** | **1.000** | 1.000 | 1.000 (1.000–1.000) | 1.000 | 1.000 | 0.000 |
| A1 scratch CNN | 0.997 | 0.998 | 0.997 (0.992–1.000) | 0.996 | 1.000 | 0.000 |
| B1 pretrained ResNet18 | 1.000 | 1.000 | 1.000 (1.000–1.000) | 1.000 | 1.000 | 0.000 |

Intervals are group bootstraps (resampling the 98 groups). Confusion matrices, rows = true,
columns = predicted, order [background, drone]: A1 `[[138, 0], [1, 256]]`, B1 `[[138, 0], [0, 257]]`.

**Reading.** At high SNR the task is solved by 39 simple brightness numbers and a linear classifier.
Both networks match that; neither can beat it. The scratch CNN makes one error and ResNet18 none,
a difference of a single image that means nothing. A near-perfect score here says nothing about
whether a model recognises drone bursts, and this condition cannot rank the two networks.

## Table 2 — Validation, all 26 SNR levels (models still trained on SNR 10–20 dB only)

1,671 images (528 background, 1,143 drone) from 98 groups. This tests the models far outside the
noise levels they were trained on.

| Run | Accuracy | Balanced accuracy | Macro-F1 (95% interval) | Drone recall | Drone precision | False-positive rate |
|---|---|---|---|---|---|---|
| A0 majority | 0.684 | 0.500 | 0.406 (0.371–0.436) | 1.000 | 0.684 | 1.000 |
| A0 brightness | 0.480 | 0.555 | 0.480 (0.426–0.523) | 0.352 | 0.759 | 0.242 |
| A0 energy | 0.671 | 0.759 | 0.670 (0.609–0.717) | 0.519 | 1.000 | 0.000 |
| A1 scratch CNN | 0.713 | 0.773 | 0.708 (0.649–0.749) | 0.610 | 0.953 | 0.064 |
| B1 pretrained ResNet18 | 0.675 | 0.739 | 0.672 (0.614–0.712) | 0.565 | 0.934 | 0.087 |

Confusion matrices: A1 `[[494, 34], [446, 697]]` (misses 446 of 1,143 drone images);
B1 `[[482, 46], [497, 646]]` (misses 497).

**Reading.** Trained on clean images only, neither network copes with noise, and the pretrained
ResNet18 is no better than the scratch CNN here; its numbers are slightly lower, but the intervals
overlap, so we do not claim a difference. Both are close to the energy baseline and barely above
always guessing "drone".

## Accuracy by SNR level (validation, 52–84 images per level)

Figure: `artifacts/figures/val_all_snr/snr_accuracy_val.png`.

| SNR (dB) | Images | A1 drone recall | A1 false-positive rate | Energy baseline drone recall |
|---|---|---|---|---|
| −30 to −16 | 499 | 0.00–0.02 | 0.00–0.07 | 0.00 |
| −14 | 56 | 0.17 | 0.15 | 0.00 |
| −12 | 59 | 0.19 | 0.09 | 0.00 |
| −10 | 55 | 0.41 | 0.17 | 0.05 |
| −8 | 70 | 0.77 | 0.14 | 0.13 |
| −6 | 63 | 0.96 | 0.24 | 0.44 |
| −4 | 73 | 1.00 | 0.10 | 0.72 |
| −2 | 73 | 1.00 | 0.33 | 0.87 |
| 0 | 75 | 1.00 | 0.09 | 1.00 |
| 2 | 55 | 1.00 | 0.21 | 1.00 |
| 4 to 20 | 593 | 0.97–1.00 | 0.00 | 0.98–1.00 |

The energy baseline's false-positive rate is 0 at every level.

The same levels for B1 (pretrained ResNet18), with A1 repeated for comparison:

| SNR (dB) | Images | A1 drone recall | B1 drone recall | A1 false-positive rate | B1 false-positive rate |
|---|---|---|---|---|---|
| −30 to −12 | 614 | 0.00–0.19 | 0.00 | 0.00–0.15 | 0.00–0.18 |
| −10 | 55 | 0.41 | 0.16 | 0.17 | 0.33 |
| −8 | 70 | 0.77 | 0.50 | 0.14 | 0.36 |
| −6 | 63 | 0.96 | 0.72 | 0.24 | 0.29 |
| −4 | 73 | 1.00 | 0.94 | 0.10 | 0.25 |
| −2 | 73 | 1.00 | 0.96 | 0.33 | 0.33 |
| 0 | 75 | 1.00 | 1.00 | 0.09 | 0.05 |
| 2 | 55 | 1.00 | 1.00 | 0.21 | 0.13 |
| 4 to 20 | 593 | 0.97–1.00 | 1.00 | 0.00 | 0.00–0.05 |

Between −10 and −4 dB the scratch CNN finds more drone images than ResNet18 at every level, with
fewer or equal false alarms. Each level has 55–73 images, so this is a consistent pattern across five
neighbouring levels rather than a proven difference.

**Reading.**
- From 0 dB upward both the CNN and the energy baseline find essentially every drone image.
- Between about −10 and −2 dB the CNN finds clearly more drone images than the energy baseline
  (for example 0.77 against 0.13 at −8 dB). This is the only range where the CNN shows an advantage.
  It pays for it with false alarms on background images (0.09–0.33) that the baseline does not make.
- At −16 dB and below both call nearly everything "background". Their accuracy there (about 0.25–0.33)
  is simply the share of background images, and is worse than always guessing "drone".
- Each SNR level has only 52–84 images from different recordings, so individual points are noisy.
  The dips at −2 dB and +2 dB may be noise.

## By transmitter family (validation, all SNR levels)

Share classified correctly. B1: labnoise 0.913, Turnigy 0.685, Taranis 0.607, FutabaT14 0.545,
Graupner 0.539, FutabaT7 0.527, DJI 0.510. A1:

| Tag | Images | Groups | Correct |
|---|---|---|---|
| labnoise (background) | 528 | 30 | 0.936 |
| target4 Turnigy | 111 | 7 | 0.757 |
| target5 Taranis | 247 | 13 | 0.664 |
| target2 FutabaT7 | 93 | 6 | 0.602 |
| target3 Graupner | 102 | 6 | 0.588 |
| target1 FutabaT14 | 435 | 26 | 0.568 |
| target0 DJI | 155 | 10 | 0.555 |

These pool all SNR levels, so they mostly reflect the low-SNR failures. Some families have only 6–7
validation groups; differences between families should not be read into yet.

## Hidden-burst test (A1 and B1)

Every annotated burst in each validation drone image was replaced by pixels drawn from the rest of the
same image (about 1.4% of pixels changed), and the model was asked again.

| Model | Condition | Drone images | Recall, original | Recall, bursts hidden |
|---|---|---|---|---|
| A1 scratch CNN | SNR 10–20 dB | 257 | 0.996 | 0.988 |
| A1 scratch CNN | All SNR levels | 1,143 | 0.610 | 0.505 |
| B1 ResNet18 | SNR 10–20 dB | 257 | 1.000 | 0.992 |
| B1 ResNet18 | All SNR levels | 1,143 | 0.565 | 0.530 |

A1 by SNR level:

| SNR (dB) | Drone images | Recall, original | Recall, bursts hidden |
|---|---|---|---|
| −10 | 37 | 0.41 | 0.03 |
| −8 | 48 | 0.77 | 0.06 |
| −6 | 46 | 0.96 | 0.30 |
| −4 | 53 | 1.00 | 0.72 |
| −2 | 52 | 1.00 | 0.87 |
| 0 | 53 | 1.00 | 0.93 |
| 2 to 20 | 430 | 0.97–1.00 | 0.97–1.00 |

B1 by SNR level: recall with bursts hidden is 0.05 at −10 dB (0.16 unmasked), 0.31 at −8 dB (0.50),
0.54 at −6 dB (0.72), 0.81 at −4 dB (0.94), and 0.90–1.00 from −2 dB upward.

**Reading.** At SNR 10–20 dB, hiding the drone bursts barely changes the answer for either network:
the scratch CNN still says "drone" for 98.8% of drone images and ResNet18 for 99.2%. At high SNR
neither is relying on the bursts; they use something else about the image. Between −10 and −4 dB,
hiding the bursts removes most of the scratch CNN's detections, so in that range the bursts are what
it responds to. ResNet18 loses less when the bursts are hidden (0.565 to 0.530 overall, against 0.610
to 0.505), which suggests it leans on the bursts less than the scratch CNN does.

Caveats: the boxes are automatic and may not cover all of a burst's energy; the replaced pixels are
not a perfect imitation of the background; and the model was never trained on images below 10 dB.

## Table 3 — Trained on all SNR levels, validated on all SNR levels (run C1)

Run C1 is the scratch CNN from A1 with identical architecture and settings, trained on all 7,195
training images (2,273 background, 4,922 drone) at whatever SNR level each has. 10 epochs (the
maximum allowed), best at epoch 10, so it may not have finished improving. Validation macro-F1 by
epoch: 0.712, 0.820, 0.870, 0.638, 0.868, 0.944, 0.935, 0.953, 0.952, 0.957. The run took 2.9 hours of
clock time, part of which the laptop spent asleep; awake epochs took about 8 minutes.

The baselines were refitted on the same all-SNR training images so the comparison is like for like
(`runs/a0_trained_all_snr/`). 1,671 validation images, 98 groups.

| Run | Trained on | Accuracy | Balanced accuracy | Macro-F1 (95% interval) | Drone recall | Drone precision | False-positive rate |
|---|---|---|---|---|---|---|---|
| A0 majority | all SNR | 0.684 | 0.500 | 0.406 (0.371–0.436) | 1.000 | 0.684 | 1.000 |
| A0 brightness | all SNR | 0.684 | 0.501 | 0.408 (0.372–0.440) | 0.999 | 0.684 | 0.998 |
| A0 energy | all SNR | 0.911 | 0.900 | 0.898 (0.874–0.918) | 0.929 | 0.940 | 0.129 |
| A1 scratch CNN | SNR 10–20 only | 0.713 | 0.773 | 0.708 (0.649–0.749) | 0.610 | 0.953 | 0.064 |
| B1 pretrained ResNet18 | SNR 10–20 only | 0.675 | 0.739 | 0.672 (0.614–0.712) | 0.565 | 0.934 | 0.087 |
| **C1 scratch CNN** | **all SNR** | **0.962** | 0.962 | 0.957 (0.943–0.967) | 0.962 | 0.982 | 0.038 |

C1 confusion matrix `[[508, 20], [43, 1100]]`: 20 false alarms on 528 background images and 43 missed
drone images out of 1,143. Accuracy interval 0.952–0.971. On the clean validation images alone
(SNR 10–20 dB, 395 images) C1 scores 0.995 accuracy, `[[138, 0], [2, 255]]`, so training on noisy
images cost nothing measurable on clean ones.

By SNR level (C1 against the energy baseline trained on all SNR):

| SNR (dB) | Images | C1 accuracy | C1 drone recall | C1 false-positive rate | Energy accuracy | Energy false-positive rate |
|---|---|---|---|---|---|---|
| −30 | 74 | 0.65 | 0.56 | 0.17 | 0.49 | 0.17 |
| −28 | 53 | 0.79 | 0.78 | 0.19 | 0.59 | 0.25 |
| −26 | 63 | 0.95 | 0.96 | 0.06 | 0.78 | 0.12 |
| −24 | 60 | 0.90 | 0.91 | 0.11 | 0.90 | 0.11 |
| −22 | 59 | 0.93 | 0.98 | 0.20 | 0.85 | 0.20 |
| −20 | 69 | 0.97 | 1.00 | 0.09 | 0.90 | 0.30 |
| −18 to −2 | 570 | 0.97–1.00 | 0.97–1.00 | 0.00–0.07 | 0.87–0.97 | 0.10–0.40 |
| 0 to 20 | 723 | 0.98–1.00 | 0.97–1.00 | 0.00 | 0.93–1.00 | 0.00–0.23 |

By transmitter family (C1, share correct): background 0.962, DJI 0.942, FutabaT14 0.949, FutabaT7 0.946,
Graupner 0.990, Turnigy 0.991, Taranis 0.980.

Hidden-burst test for C1 (all SNR levels, 1,143 drone images): drone recall falls from **0.962 to
0.444** when the annotated bursts are painted over. By level it falls to 0.19–0.41 between −26 and
−2 dB and to 0.48–0.80 from 0 dB upward.

**Reading.**
- Training on all SNR levels fixes most of the failure seen in Table 2: accuracy rises from 0.713 to
  0.962 with the same network. The only thing that changed is the training data.
- C1 is better than the like-for-like energy baseline (macro-F1 0.957 against 0.898; the intervals do
  not overlap). The gain is largest in the −22 to −2 dB range, mostly through fewer false alarms.
- **The brightness-type baseline is still strong: 0.911 accuracy from 39 global numbers.** Most of what
  separates the classes is available without recognising any shape, even at low SNR. The CNN adds
  about five accuracy points on top of that.
- C1 depends on the drone bursts far more than the clean-trained models did. Hiding them removes more
  than half of its detections, where A1 and B1 barely noticed at high SNR. This is the first evidence
  in the project that a model is responding to the drone signal itself.
- The hidden-burst result has an untested alternative explanation: the painted-over patches might
  themselves look unusual to the model. A control that paints over patches of the same size *away*
  from the bursts has not been run yet.
- At −30 and −28 dB the CNN still finds 56–78% of drone images. We have not established whether the
  bursts are visible at those levels or whether another cue is being used.
- Each SNR level has 52–84 images, so single-level numbers are rough.

## Table 4 — Colab: both models trained on all SNR levels (C1 and C1b)

Run on one Colab GPU on 2026-12-03, commit `de6ba4b`, validation split only, 1,671 images, 98 groups.
Source: `artifacts/results/compare_val_colab.csv`; confusion matrices from
`artifacts/runs_colab/<run>/metrics_val.json`; figures in `artifacts/figures/val_all_snr_colab/`.

| Run | Accuracy | Balanced accuracy | Macro-F1 (95% interval) | Drone recall | Drone precision | False-positive rate |
|---|---|---|---|---|---|---|
| A0 majority | 0.684 | 0.500 | 0.406 (0.371–0.436) | 1.000 | 0.684 | 1.000 |
| A0 brightness | 0.684 | 0.501 | 0.408 (0.372–0.440) | 0.999 | 0.684 | 0.998 |
| A0 energy | 0.911 | 0.900 | 0.898 (0.874–0.918) | 0.929 | 0.940 | 0.129 |
| C1 scratch CNN | 0.966 | 0.966 | 0.961 (0.946–0.971) | 0.966 | 0.984 | 0.034 |
| **C1b pretrained ResNet18** | **0.982** | 0.983 | **0.979 (0.971–0.987)** | 0.981 | 0.993 | 0.015 |

Confusion matrices (rows = true, columns = predicted, order [background, drone]): C1
`[[510, 18], [39, 1104]]`, C1b `[[520, 8], [22, 1121]]`. C1b has 30 errors against 57 for C1.

| | C1 scratch CNN | C1b pretrained ResNet18 |
|---|---|---|
| Parameters | 388,834 | 11,177,538 |
| Training | 10 epochs, learning rate 0.001, cosine schedule, early stopping with patience 3 | 2 head-only epochs (learning rate 0.001), then up to 6 fine-tuning epochs at learning rate 0.0001, no schedule, patience 3; 8 epochs run |
| Best epoch (kept checkpoint) | 10 of 10 | 7 of 8 |
| Wall time on the GPU | 172 s | 166 s |

**Reading.**
- On the condition that matters (all noise levels, same machine, same split), the pretrained ResNet18
  is better than the scratch CNN on every headline measure: fewer false alarms (8 against 18) and
  fewer missed drones (22 against 39). Macro-F1 is 0.979 against 0.961. This is the comparison the
  assignment asks for, and the answer on these validation data is that pretraining helps once the
  training data covers the noise.
- The two 95% intervals for macro-F1 (0.971–0.987 and 0.946–0.971) overlap only barely (0.9707
  against 0.9711) and do not clearly separate. With one seed per model we describe the edge as consistent, not established. Of the 1,671
  images, C1b is right on 39 that C1 gets wrong and wrong on 12 that C1 gets right; both are wrong on 18.
  These images come from only 98 groups, so they are not independent evidence.
- C1 here (0.966 accuracy, 0.961 macro-F1) and the laptop C1 in Table 3 (0.962, 0.957) are the same
  configuration and seed on different hardware. Differences of about 0.004 are therefore within what a
  change of machine alone produces.
- Earlier (Table 2) the pretrained network was no better than the scratch CNN when both were trained
  on clean images only. The difference between then and now is the training data, not the network:
  the training data decides whether the pretrained model's advantage can show.
- The brightness-type baseline (A0 energy, 0.911 accuracy) is still the reference to beat; both
  networks do so, C1b by about 7 accuracy points.
- Cost: C1b has 29 times as many parameters. Both trained in under 3 minutes on the GPU.

**What this does not show.** It does not show that ResNet18 recognises drone signals better in any
real-world sense (the recording-environment confound is unchanged, see CONFOUNDS_AND_LIMITATIONS.md),
and the hidden-burst test has not been run on C1b, so we do not know whether it relies on the bursts.
It is validation data, one seed each. (The models were chosen afterwards, on 2026-12-08; for their
test results see "Test results".)

## Table 5 — Colab: the tuning runs (scratch CNN, all SNR levels, 6 epochs each)

T0 is the baseline (C1's settings on a fixed 6-epoch budget with no early stopping); every other row
changes the one setting named. Source: `artifacts/results/compare_val_colab.csv` and
`artifacts/results/tuning_log.csv` (also `docs/EXPERIMENTS.md` §3). "Δ macro-F1" is the row's macro-F1
minus T0's, from the unrounded values. Accuracy by SNR pools ≤ −20 dB / −18 to −2 dB / ≥ 0 dB.

| Run | Config | What changes vs. T0 | Accuracy | Macro-F1 (95% interval) | Δ macro-F1 | Drone recall | False-positive rate | Accuracy by SNR band | Epochs run (best) |
|---|---|---|---|---|---|---|---|---|---|
| T0 | `t0_baseline` | nothing (baseline) | 0.949 | 0.940 (0.922–0.953) | 0 | 0.976 | 0.110 | 0.831 / 0.968 / 0.996 | 6 (5) |
| T1 | `t1_aug_crop` | random crop, up to 8 px each axis | 0.941 | 0.932 (0.913–0.945) | −0.009 | 0.955 | 0.089 | 0.786 / 0.981 / 0.990 | 6 (5) |
| T2 | `t2_aug_mask_x` | up to 2 masked column bands (≤ 24 px) | 0.924 | 0.907 (0.884–0.928) | −0.033 | 0.990 | 0.218 | 0.794 / 0.926 / 0.990 | 6 (6) |
| T3 | `t3_aug_mask_y` | up to 2 masked row bands (≤ 24 px) | 0.939 | 0.927 (0.909–0.942) | −0.014 | 0.986 | 0.163 | 0.815 / 0.949 / 0.996 | 6 (6) |
| T4 | `t4_aug_combined` | crop + both maskings | 0.914 | 0.893 (0.874–0.914) | −0.047 | 0.989 | 0.248 | 0.735 / 0.928 / 0.996 | 6 (5) |
| T5 | `t5_lr_low` | learning rate 0.0003 | 0.919 | 0.899 (0.878–0.919) | −0.041 | 0.993 | 0.242 | 0.780 / 0.923 / 0.988 | 6 (5) |
| T6 | `t6_lr_high` | learning rate 0.003 | 0.911 | 0.888 (0.857–0.917) | −0.052 | 0.996 | 0.273 | 0.762 / 0.905 / 0.993 | 6 (6) |
| T7 | `t7_weight_decay_high` | weight decay 0.01 | 0.946 | 0.937 (0.921–0.949) | −0.003 | 0.974 | 0.114 | 0.825 / 0.963 / 0.996 | 6 (6) |
| T8 | `t8_batch_64` | batch size 64 | 0.917 | 0.904 (0.884–0.919) | −0.036 | 0.936 | 0.125 | 0.733 / 0.961 / 0.978 | 6 (5) |

**Reading.**
- **No change improved on the baseline.** The best row after T0 is T7 (weight decay 0.01) at 0.937
  against 0.940, a difference far inside the intervals. T1 (crop) is 0.932, also not distinguishable.
  The other six rows are 0.888–0.927. On this data, with this short budget, the defaults were already a
  good place to be.
- **Masking and learning-rate changes moved the model toward "drone".** In T2–T6 drone recall rises
  (0.986–0.996 against 0.976) while the false-positive rate climbs from 0.110 to 0.163–0.273. The same network is calling more images "drone", not seeing more. Because accuracy
  and macro-F1 both fall, this is a worse trade at the default threshold.
- **Where the changes hurt most.** At ≤ −20 dB T4 (0.735) and T8 (0.733) are about 10 points below T0
  (0.831); in the −18 to −2 dB band the rows range 0.905–0.981 and T1 is the only one above T0 (0.981
  against 0.968). At ≥ 0 dB every row is 0.978–0.996.
- **The budget matters more than the settings.** C1, the same network with 10 epochs and early
  stopping allowed, scores 0.961 macro-F1 against 0.940 for T0 at 6 epochs. Four tuning runs (T2, T3,
  T6, T7) kept their best epoch at the last epoch, so a longer budget might reorder the rows.
- Each row is one seed, the intervals are 0.03–0.06 wide, and all rows share the same 1,671 validation
  images from 98 groups; differences of one or two points between rows should not be read as real.

**What this does not show.** It does not show that augmentation or these hyperparameters are
useless: only that these specific single changes, at a 6-epoch screening budget and one seed, did not
help the scratch CNN on validation data. The tuning was done on validation data, so the validation
score of whichever setting we pick is a little optimistic; the test split is what remains for an
unbiased number. No tuning was done for C1b.

## Error galleries (validation, Colab runs C1 and C1b)

Made with `python -m drone_rf.cli error-gallery` on the Colab predictions
(`artifacts/runs_colab/<run>/predictions_val.csv`). Each gallery folder holds `index.md` (the counts
by SNR and the pictures), `error_counts.csv`, `errors.csv` (every misclassified image with its source
sample, group, SNR and score) and one PNG per SNR level with errors: up to 8 images per error kind,
most confident mistakes first. Open `artifacts/figures/errors/<run>_val/index.md` to look at them.
**False alarm** = a background image called drone; **missed drone** = a drone image called background.

| | C1 scratch CNN | C1b pretrained ResNet18 |
|---|---|---|
| Errors (of 1,671) | 57 | 30 |
| False alarms (of 528 background) | 18 | 8 |
| Missed drones (of 1,143 drone) | 39 | 22 |
| Errors at −30 and −28 dB (127 images) | 30 (5 false alarms, 25 missed) | 21 (4 false alarms, 17 missed) |
| Errors at 0 dB and above (723 images) | 6 (all missed drones) | 1 (a missed drone, +6 dB) |
| SNR levels with at least one error | 18 of 26 | 9 of 26 |
| Source groups containing at least one error | 38 of 98 | 23 of 98 |

Errors by SNR band (false alarms / missed drones; the last column is the energy baseline from the
same Colab run for reference; from the `predictions_val.csv` files):

| SNR (dB) | Images (background / drone) | C1 | C1b | A0 energy |
|---|---|---|---|---|
| −30 and −28 | 127 (40 / 87) | 5 / 25 | 4 / 17 | 8 / 52 |
| −26 to −20 | 251 (73 / 178) | 7 / 6 | 1 / 2 | 14 / 22 |
| −18 to −2 | 570 (175 / 395) | 6 / 2 | 3 / 2 | 40 / 0 |
| 0 to 20 | 723 (240 / 483) | 0 / 6 | 0 / 1 | 6 / 7 |

**Where each model fails.**
- **Mostly at the lowest noise levels, by missing drones.** Both networks make more than half of their
  errors at −30 and −28 dB (C1: 30 of 57; C1b: 21 of 30), and most of those are missed drones: C1
  misses 25 of 87 drone images there (29%), C1b 17 (20%). At −30 dB C1 is wrong on 22 of 74 images
  (error rate 0.30) and C1b on 17 of 74 (0.23). This is where the bursts are weakest, so a miss is the
  expected failure. The energy baseline misses 52 of the same 87.
- **C1 has more errors in the middle range.** From −26 to −20 dB C1 makes 13 errors and C1b 3. C1's
  worst single level above −28 dB is −24 dB (7 errors from 60 images: 3 false alarms, 4 misses). C1b
  has no errors at all from −20 to −14 dB.
- **False alarms are spread over many noise levels for C1, and concentrated for C1b.** C1's 18 false
  alarms occur at 12 different SNR levels from −30 to −6 dB (1–3 per level) and come from 14 groups.
  C1b's 8 occur at only four levels (two each at −30, −28; one at −24; three at −10 dB) and come from
  5 groups. Neither network makes a false alarm at 0 dB or above; the energy baseline makes 6 there.
- **Clean images: nearly perfect.** Above 0 dB C1 misses 6 drone images (at +6, +8, +12, +16, +18 dB;
  2, 1, 1, 1, 1) and C1b misses one (+6 dB). These are single images; we have not looked at what they
  have in common.
- **By transmitter family (share correct, all noise levels).** Background (`labnoise`): C1 0.966,
  C1b 0.985. Drone families, C1 / C1b: DJI 0.942 / 0.994, FutabaT14 0.952 / 0.982, FutabaT7
  0.978 / 0.957, Graupner 0.990 / 0.990, Turnigy 0.991 / 0.982, Taranis 0.980 / 0.976. C1b is lower
  than C1 only for FutabaT7 (4 errors of 93 images against 2), Turnigy (2 against 1) and Taranis (6
  against 5); these are single-image differences from 6 to 13 groups per family, so do not read
  anything into them. The differences that stand out are where C1 does worse than C1b: DJI (9 errors from 155
  images against 1) and FutabaT14 (21 from 435 against 8); even these come from only 10 and 26 validation groups.
- **How confident the mistakes are.** C1's errors are mostly near the decision line: median distance of
  the score from 0.5 is 0.05 and only 4 of its 57 errors are beyond 0.9 or below 0.1. C1b's errors
  are more decisive: median distance 0.43 and 17 of its 30 errors are beyond 0.9 or below 0.1. Its
  false alarms average a drone score of 0.80 and its misses 0.13 (C1: 0.56 and 0.39). So ResNet18 is
  wrong less often but, when wrong, it is more often sure of itself. Shifting the decision threshold
  would probably help C1 more than C1b; we have not tested that.

**What the galleries do not show.** They show where and how often each model is wrong, not why. We do
not know whether the missed bursts are invisible at −30 dB or simply different from the training
bursts, and the pictures have not been compared with the automatic boxes. The counts per SNR level are
small (52–84 images per level, 0–3 errors per level for most), so single levels are noisy. The
galleries come from validation predictions only; nothing here uses the test split.

## Test results (C1 and C1b, evaluated once on 2026-12-10)

**Evidence: VERIFIED** from the files copied from the Colab Drive output: `artifacts/results/<run>_test_overall.csv`,
`<run>_test_per_snr.csv`, `artifacts/runs_colab/<run>/metrics_test.json` and `predictions_test.csv`.

**How it was run.** Section 6 of `notebooks/train_on_colab.ipynb`, on Colab, after the choice was
recorded in EXPERIMENTS.md §2b (2026-12-08). It loaded the kept checkpoint of each run, unchanged, and
ran `evaluate --split test --all-snr`. Each run's `test_evaluations.log` has exactly one line
(C1 `2026-12-10T18:03:31`, C1b `2026-12-10T18:04:02`, both commit `cfb96d1`, n=1541), so the test
split was used **once per model**. Nothing was retrained, tuned or re-chosen after it. Device: `cuda`,
torch `2.14.1+cu130` (from `meta.json`); the GPU model was not recorded. Frozen split
`ddfcbce03785a3af`; 1,541 test images (475 background, 1,066 drone) from 98 groups (30 background, 68
drone), all 26 SNR levels.

### Overall, image level (95% intervals by group bootstrap)

| Run | Accuracy | Balanced accuracy | Macro-F1 | Drone recall | Drone precision | False-positive rate |
|---|---|---|---|---|---|---|
| C1 scratch CNN | 0.962 (0.951–0.972) | 0.962 | 0.956 (0.939–0.968) | 0.963 (0.951–0.974) | 0.982 | 0.040 (0.021–0.063) |
| **C1b pretrained ResNet18** | **0.990 (0.984–0.995)** | **0.989** | **0.989 (0.980–0.994)** | **0.992 (0.987–0.997)** | **0.993** | **0.015 (0.002–0.032)** |

The intervals resample the 98 groups, not the images, because the 26 noise copies of one recording are
not independent. Balanced accuracy and drone precision have no interval in the output.

**Confusion matrices** (rows = true, columns = predicted, order [background, drone]): C1
`[[456, 19], [39, 1027]]`, C1b `[[468, 7], [8, 1058]]`. C1 makes 58 errors (19 false alarms, 39 missed
drones); C1b makes 15 (7 false alarms, 8 missed drones). Of the 1,541 images, C1b is right on 47 that
C1 gets wrong and wrong on 4 that C1 gets right; both are wrong on 11. Figures:
`artifacts/figures/test_all_snr_colab/<run>_confusion_test.png`.

**Per group** (mean drone probability over a group's images, thresholded at 0.5): both models classify
all **98 of 98** groups correctly (68 drone, 30 background). This counts each recording once instead
of 26 times, but with only 98 groups it cannot separate the two models.

### Per SNR level (test, 50–70 images per level)

| SNR (dB) | n | C1 accuracy | C1b accuracy | C1 errors (missed drones / false alarms) | C1b errors (missed / false) |
|---|---|---|---|---|---|
| −30 | 53 | 0.604 | **0.887** | 21 (17 / 4) | 6 (5 / 1) |
| −28 | 51 | 0.784 | **0.941** | 11 (9 / 2) | 3 (2 / 1) |
| −26 | 55 | 0.855 | **0.964** | 8 (5 / 3) | 2 (0 / 2) |
| −24 | 60 | 0.950 | 1.000 | 3 (3 / 0) | 0 |
| −22 | 57 | 0.930 | 1.000 | 4 (1 / 3) | 0 |
| −20 | 51 | 0.961 | 0.961 | 2 (1 / 1) | 2 (0 / 2) |
| −18 to −2 (9 levels) | 538 | 0.955–1.000 | 0.980–1.000 | 7 | 2 |
| 0 to 20 (11 levels) | 676 | 0.984–1.000 | 1.000 | 2 | 0 |

Full table: `artifacts/results/<run>_test_per_snr.csv`. Plots: `artifacts/figures/test_all_snr_colab/snr_accuracy_test.png`
(also `snr_recall_drone_test.png`, `snr_false_positive_rate_test.png`).

**The low-SNR gap.** At −30 to −26 dB (159 images) C1 gets 119 right (0.748) and C1b 148 (0.931);
C1 finds 72 of the 103 drone images there (recall 0.699) and C1b 96 (0.932). These three levels hold
40 of C1's 58 errors and 11 of C1b's 15. From −24 dB upwards C1 makes 18 errors and C1b 4. On
validation the same pattern held (−30 dB: C1 0.703, C1b 0.770; −28 dB: 0.849 and 0.925), and the
test gap at −30 dB is larger. Each level has only 51–55 images from the same 98 groups, so the
per-level numbers move by several points with a handful of images.

**Per transmitter family** (image correct rate, from `metrics_test.json`): C1 is weakest on `target0`
(0.866, 119 images, 10 groups); C1b is at 0.983 or above on every family.

### Test against validation

| Run | Split | Accuracy | Macro-F1 (95% interval) | Drone recall | False-positive rate | Errors |
|---|---|---|---|---|---|---|
| C1 | validation (1,671) | 0.966 | 0.961 (0.946–0.971) | 0.966 | 0.034 | 57 |
| C1 | **test (1,541)** | 0.962 | 0.956 (0.939–0.968) | 0.963 | 0.040 | 58 |
| C1b | validation (1,671) | 0.982 | 0.979 (0.971–0.987) | 0.981 | 0.015 | 30 |
| C1b | **test (1,541)** | 0.990 | 0.989 (0.980–0.994) | 0.992 | 0.015 | 15 |

**Reading.**
- Both models score on the test split about what they scored on validation: C1 0.004–0.006 lower,
  C1b 0.008–0.011 higher. Each test number lies inside the other split's interval or close to it, so
  there is no sign that choosing on validation flattered either model.
- C1b beats C1 on every headline measure on the test split too. On test the two macro-F1 intervals do
  not overlap (C1 up to 0.968, C1b from 0.980), whereas on validation they just touched. It is still one
  seed per model and 98 groups, so we call it a clear edge on these data, not a general law.
- The models are ranked the same way on both splits, and almost all of the difference is at the
  lowest noise levels.

**What this does not show.** The test split comes from the same recordings, the same environments and
the same automatic labels as training and validation, so the recording-environment confound
(CONFOUNDS_AND_LIMITATIONS.md) applies unchanged: this is not evidence of drone detection in a real
radio environment. It does not say why ResNet18 is better (pretraining or architecture; no randomly
initialised ResNet18 was run), and the hidden-burst test has still not been run on C1b. The 100%
group-level score does not mean the task is solved; it means every recording's average over 26 noise
copies lands on the right side of 0.5.

## Brightness by class and SNR (training images)

Mean pixel value on a 0–255 scale (`intensity_by_class_and_snr_train.csv`):

| SNR (dB) | Background | Drone | Gap |
|---|---|---|---|
| +20 | 160.9 | 128.5 | 32.4 |
| +10 | 156.1 | 139.2 | 16.9 |
| 0 | 163.4 | 153.2 | 10.2 |
| −10 | 179.3 | 169.9 | 9.4 |
| −20 | 191.0 | 189.2 | 1.8 |
| −30 | 201.2 | 204.9 | −3.7 |

Background images are brighter than drone images at high SNR, and the gap closes as noise is added.
This is the "something else" available to a classifier at high SNR, and it disappears exactly where
the models stop working.

## What these results do and do not show

- They show that on these recordings, at SNR of 0 dB and above, drone and background images are
  separable by simple global image statistics. That is consistent with the recording-environment
  confound (CONFOUNDS_AND_LIMITATIONS.md) and is **not** evidence of drone-signal recognition.
- They show that networks trained only on clean images fail on noisy ones, pretrained or not, and
  that training the scratch CNN on all SNR levels largely fixes it (0.713 to 0.962 validation
  accuracy on the laptop).
- They show that, trained on all SNR levels on the same machine, the pretrained ResNet18 (C1b) beats
  the scratch CNN on validation data (macro-F1 0.979 against 0.961; 30 errors against 57), with
  intervals that just touch and one seed each (Table 4). On clean images there is no room for
  pretraining to help (Table 1); on noisy images trained on clean data it did not help (Table 2); with
  noisy training data it does.
- They show that none of the eight single tuning changes (crop, two maskings, their combination, two
  learning rates, weight decay, batch size) beat the T0 baseline at a 6-epoch budget (Table 5).
- They show that both networks' remaining errors are mostly missed drones at −30 and −28 dB (Error
  galleries). They do not show why.
- They suggest the informative comparison between models is at the lowest noise levels (−30 to −20
  dB), where the two networks differ most.
- Apart from "Test results", they are validation results on a sample with few images per SNR level.
- The one test evaluation (2026-12-10) confirms the validation picture for C1 and C1b: test accuracy
  0.962 and 0.990, macro-F1 0.956 and 0.989, with C1b's lead concentrated at −30 to −26 dB.
- Nothing here applies to drone signals recorded in a real radio environment.

## Not yet run

The hidden-burst test for C1b, the control for the hidden-burst test, a longer
C1 run (it was still improving at its last epoch), a full-length (10-epoch) rerun of the best tuning
change (run C2; no change beat the baseline, so it is optional), a randomly initialised ResNet18 (to
separate architecture from pretraining), repeated seeds for the C1 against C1b comparison, and any
input-size ablation. None of these may use the test split. The ResNet18, tuning and error-gallery
runs on real images and the single test-set evaluation of C1 and C1b (2026-12-10) are done and
reported above.

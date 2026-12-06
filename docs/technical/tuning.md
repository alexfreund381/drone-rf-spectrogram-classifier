# Tuning sets, the experiments log and the Colab notebook

**Code:** `src/drone_rf/tuning.py`, command `tune` in `src/drone_rf/cli_train.py`, configs in
`configs/tuning/`, notebook `notebooks/train_on_colab.ipynb`
**Tests:** `tests/test_tuning.py`, `tests/test_augment.py` (tuning configs), `tests/test_notebook.py`
**Owner:** whole team (joint ownership)

## Purpose

The assignment asks us to tune the model and the data preparation and to log what we tried and how
it changed loss and accuracy. This page describes the one command that does that: it trains a named
set of configs one after another and writes one row per run into [../EXPERIMENTS.md](../EXPERIMENTS.md),
so the log is produced by the same code that trained the models and cannot drift from the runs.

## Inputs and outputs

| | Format | Example |
|---|---|---|
| Input | Sets file | `configs/tuning/sets.yaml` (set name → baseline config + list of configs) |
| Input | Training configs | `configs/tuning/t1_aug_crop.yaml` (`base: t0_baseline.yaml` + one change) |
| Output | One run folder per config | `runs/t1_aug_crop/` (the normal `train` output) |
| Output | One Markdown row per run | appended to `docs/EXPERIMENTS.md` below the marker line |
| Output | The same row in CSV, plus extra columns | `artifacts/results/tuning_log.csv` |
| Output (optional) | Copies of finished run folders and the logs | `--copy-to <folder>` (Google Drive on Colab) |

## How it works

1. `load_sets` reads `sets.yaml`; config paths in it are relative to that file.
2. For each config in the set, in order: load it (following `base:`), and compute
   `config_diff(baseline, config)`: both configs are flattened to `section.key` pairs and every key
   whose value differs is listed, e.g. `train.lr: 0.001 → 0.003`. The run name is ignored.
3. With `--skip-existing`, a run whose folder (or its `--copy-to` copy) already has `meta.json` is
   skipped, with a message. Its row was written when it finished, so no row is added.
4. The run is trained with the normal `train_run` (training and validation splits only).
5. `summarize_run` reads the run's own files: `meta.json` (best epoch, wall time, device, split hash,
   commit), `epochs.jsonl` (number of epochs, validation loss of the best epoch) and
   `metrics_val.json` (accuracy, macro-F1, drone recall, false-positive rate, per-SNR counts). Files
   that were not rewritten during this run are ignored, so a crashed rerun never shows an older run's
   numbers.
6. `snr_band_accuracy` pools the per-SNR counts into three bands (≤ −20, −18 to −2, ≥ 0 dB):
   correct images in the band divided by images in the band.
7. `append_row` writes the row to the Markdown table (creating the marker and header if the file has
   none, escaping `|` inside cells) and to the CSV.
8. Failures: an exception inside training → row with status `crashed` and the error message, then
   the next config. Ctrl-C → row with status `interrupted`, then the set stops (exit code 130). The
   command's exit code is 1 if any run crashed.

## How to run it

From the repository root. List first, train second:

```
python -m drone_rf.cli tune --set augment --set hparams --set models --dry-run
```

Real output (2026-12-01, trimmed):

```
== set 'augment': Spectrogram augmentations (crop, masking along each image axis, all combined)
[augment 1/5] t0_baseline  (t0_baseline.yaml)  change: none (this is the baseline)
[augment 2/5] t1_aug_crop  (t1_aug_crop.yaml)  change: augment.crop_x: — → 8; augment.crop_y: — → 8
[augment 3/5] t2_aug_mask_x  (t2_aug_mask_x.yaml)  change: augment.mask_x: — → 24; augment.n_masks: — → 2
[augment 4/5] t3_aug_mask_y  (t3_aug_mask_y.yaml)  change: augment.mask_y: — → 24; augment.n_masks: — → 2
[augment 5/5] t4_aug_combined  (t4_aug_combined.yaml)  change: augment.crop_x: — → 8; augment.crop_y: — → 8; augment.mask_x: — → 24; augment.mask_y: — → 24; augment.n_masks: — → 2
== set 'hparams': Learning rate (x1/3, x3), weight decay (x100) and batch size (x2) of the scratch CNN
[hparams 1/5] t0_baseline  (t0_baseline.yaml)  change: none (this is the baseline)
[hparams 2/5] t5_lr_low  (t5_lr_low.yaml)  change: train.lr: 0.001 → 0.0003
[hparams 3/5] t6_lr_high  (t6_lr_high.yaml)  change: train.lr: 0.001 → 0.003
[hparams 4/5] t7_weight_decay_high  (t7_weight_decay_high.yaml)  change: train.weight_decay: 0.0001 → 0.01
[hparams 5/5] t8_batch_64  (t8_batch_64.yaml)  change: train.batch_size: 32 → 64
== set 'models': Both required models trained on all SNR levels on the SAME machine (C1 and C1b)
[models 1/2] c1_scratch_cnn_all_snr  (noise_robustness.yaml)  change: none (this is the baseline)
[models 2/2] c1b_resnet18_all_snr  (noise_robustness_resnet18.yaml)  change: model.dropout: 0.3 → —; model.name: scratch_cnn → resnet18; ...
```

Then, on the laptop (plugged in, sleep disabled):

```
python -m drone_rf.cli tune --set augment
python -m drone_rf.cli tune --set hparams --skip-existing
python -m drone_rf.cli tune --set models --skip-existing
```

Expected laptop times (ESTIMATE from measured epoch times in RESULTS.md, not checked on the laptop):
about 50 minutes per tuning run, about 4 hours for `augment`, about 3.5 hours for the rest of
`hparams`, about 2 hours for C1b. If a run is interrupted, start the same command again with
`--skip-existing`.

**On Colab:** open `notebooks/train_on_colab.ipynb`, choose a GPU runtime and *Run all*. The notebook
rebuilds the data on Colab's local disk (Route 1 and 2 of DOWNLOAD_AND_STORAGE.md), stops if the split
fingerprint is not `ddfcbce03785a3af`, runs the baselines, the `models`, `augment` and `hparams` sets
with `--skip-existing --copy-to <Drive>/runs`, a comparison table, and the error galleries. Its
markdown cells explain each step. It was run on a Colab GPU on 2026-12-03 (commit `de6ba4b`): all 11 runs
finished and the two galleries were drawn. Measured (`artifacts/results/tuning_log.csv`): 1.6–1.8
minutes per 6-epoch tuning run, 2.9 minutes for C1 and 2.8 for C1b. The results are in
[../RESULTS.md](../RESULTS.md) Tables 4–5 and the rows are in [../EXPERIMENTS.md](../EXPERIMENTS.md) §3.
The per-run files (no checkpoints) were copied into `artifacts/runs_colab/<run>/`.
The notebook itself is still committed with outputs cleared and checked statically.

## Design decisions

| Decision | Alternatives considered | Why we chose this |
|---|---|---|
| Tune on all SNR levels | Tune on clean images (A1's data) | On clean images every model, even the brightness baseline, scores about 1.0; no change could show |
| 6 epochs, no early stopping, for every tuning run | C1's 10 epochs with patience 3 | Fits a set into an evening on the CPU; equal budgets make rows comparable. Cost: a screening result, so the winner is rerun at full length (C2) |
| One change per config, written as `base:` + override | A grid over all combinations | 9 runs instead of dozens; every row answers one question |
| Learning rate ×⅓ and ×3, weight decay ×100 (= AdamW's default 0.01), batch 64 | Wider grids, random search | The smallest set that still covers each of the three hyperparameters the assignment names |
| Log rows written by code, after each run | Fill the table by hand at the end | No retyped numbers; a set that dies halfway still has its finished rows |
| Log crashed and interrupted runs | Skip them | The assignment asks what we tried; a crash is also a result, and silent gaps would hide it |
| Continue after a crash, stop after Ctrl-C | Stop on any error | One bad config should not waste an overnight run; Ctrl-C means the person wants to stop |
| Markdown table + CSV | Only one of them | The Markdown is readable on GitHub; the CSV can be plotted and has the extra columns |
| `--copy-to` after each run | Train directly on Google Drive | Drive is slow for the many small writes of training; copying the finished folder keeps all but the current run safe |
| Notebook calls the CLI through a `cli()` helper | `!python -m drone_rf.cli ...` lines | A `!` line does not stop *Run all* when it fails; the helper raises. The static test also finds every call |

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| Unknown set name | Lists the available sets, exit code 2 |
| A config fails while training (bad option, out of memory, missing images) | Row `crashed` with the error; set continues; exit code 1 at the end |
| Ctrl-C or a dropped session that still gets to clean up | Row `interrupted`; set stops |
| A dropped Colab session that does not clean up | No row for that run; rerun with `--skip-existing` and it is trained again |
| Old files from an earlier run in the same folder | Ignored unless rewritten during this run |
| Rebuilt split differs from the frozen one (Colab) | Notebook stops before training |

## Tests

- A real three-run set on the fixture logs three rows with the correct config diff, numbers equal to
  the run's own `metrics_val.json`, and no test-split file in any run folder.
- A crash is logged (with a `|` in the message that does not break the table) and the set continues;
  no accuracy is shown for the crashed run, even when an older finished run exists in its folder.
- An interrupt is logged and stops the set.
- `--skip-existing` trains nothing and adds no rows; `--copy-to` copies run folders and logs.
- `--dry-run` trains and logs nothing; an unknown set returns 2.
- The repository's `sets.yaml` names only existing files; the committed EXPERIMENTS.md accepts rows.
- Config diff and SNR-band pooling against hand-computed examples.
- The notebook is valid, outputs cleared, and every `cli(...)` command and option exists.

## Known limitations

- One seed per run. Differences of a few validation images can be noise; repeat a promising run with
  another seed before relying on it.
- Six epochs may favour settings that learn fast (a higher learning rate) over settings that end up
  better.
- Colab's session limits are UNKNOWN beyond the one session of 2026-12-03, which ran all 11 runs, plus
  the baselines and the galleries, without interruption.
- The row's commit column (`de6ba4b`) is the commit the notebook checked out, which is the repository
  state after PR #1. The Colab rows and the earlier laptop runs were made on different machines, so
  they are not compared with each other except where RESULTS.md says so.
- The result of the real tuning sets (RESULTS.md Table 5): none of the eight single changes beat the T0
  baseline. That is a result about a 6-epoch screening budget and one seed, not a finding that
  augmentation never helps.

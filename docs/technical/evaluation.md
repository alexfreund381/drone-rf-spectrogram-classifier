# Evaluation, comparison and figures

**Code:** `src/drone_rf/{evaluate,experiments,visualization,infer,error_gallery}.py`
**Tests:** `tests/test_evaluation.py`, `tests/test_train_smoke.py`, `tests/test_error_gallery.py`
**Owner:** whole team (joint ownership)

## Purpose

Turn model predictions into numbers and pictures we can defend: correct formulas, a fixed class order,
separate counts for images and independent groups, results per SNR level, and uncertainty estimates
that respect the fact that SNR copies are not independent.

## Inputs and outputs

| | Format | Example |
|---|---|---|
| Input | Checkpoint | `runs/a1_scratch_cnn/best.pt` |
| Output | `metrics_<name>.json`, `predictions_<name>.csv` in the run directory | |
| Output | Comparison table | `artifacts/results/compare_val.csv` and `.md` |
| Output | Figures | `artifacts/figures/*.png` |
| Output | Error gallery | `artifacts/figures/errors/<run>_<name>/` (`index.md`, `errors.csv`, `error_counts.csv`, `errors_by_snr.png`, `snr_<level>db.png`, `summary.json`) |

## How it works

**Class order is fixed:** index 0 = `background_rf` (negative), index 1 = `drone_rf` (positive).
The confusion matrix has rows = true class and columns = predicted class, in that order:
`[[TN, FP], [FN, TP]]`.

| Metric | Formula | Plain meaning |
|---|---|---|
| accuracy | (TP + TN) / N | share of all images classified correctly |
| recall (drone) | TP / (TP + FN) | of the drone images, how many were found |
| precision (drone) | TP / (TP + FP) | of the "drone" calls, how many were right |
| false-positive rate | FP / (FP + TN) | of the background images, how many raised a false alarm |
| F1 (per class) | harmonic mean of precision and recall | |
| macro-F1 | mean of the two classes' F1 | treats both classes equally |
| balanced accuracy | mean of the two classes' recall | |

A ratio with a zero denominator is reported as NaN, not 0.

**Per image and per group.** `per_image` counts every PNG. `per_group` averages the drone probability
over all images of a split group and thresholds at 0.5, so each group of related recordings counts
once.

**Per SNR.** `per_snr` gives all metrics for each SNR level, with `n` and the class supports for that
level.

**Per tag.** `per_tag` gives the share classified correctly for each transmitter family and for the
background.

**Confidence intervals.** `bootstrap_by_group` resamples *groups* with replacement 1,000 times and
recomputes the metric. Resampling images would treat SNR copies and neighbouring segments as
independent and give intervals that are too narrow.

**Error gallery (`error_gallery.py`, command `error-gallery`).** Reads a run's
`predictions_<name>.csv` (default `predictions_val.csv`, written by training; for a clean-trained run
use `evaluate --all-snr --name val_all_snr` first and pass `--name val_all_snr`). It does not run the
model, so the gallery shows exactly the predictions behind the reported metrics.
1. `misclassified` keeps exactly the rows where predicted ≠ true class and labels each as
   `false_alarm` (true background_rf, predicted drone_rf = FP) or `missed_drone` (true drone_rf,
   predicted background_rf = FN), with `confidence` = |p(drone) − 0.5|.
2. `error_counts` counts, per SNR level, the images of each class, false alarms, missed drones and the
   error rate, plus an `all` row that equals the run's confusion matrix (FP and FN).
3. `write_error_gallery` writes the two CSVs, a stacked bar chart of errors per SNR level (with the
   number of images at each level), and for every SNR level with errors one figure: false alarms on
   top, missed drones below, most confident mistakes first, at most `--max-per-kind` (default 8)
   images each. Counts always include every error. `index.md` links it all and opens on GitHub.
A predictions file with any non-validation row is refused (`ValueError`), so the gallery cannot be
used to look at test images.

**Test-set discipline.** `evaluate --split test` appends a line to `test_evaluations.log` in the run
directory, and refuses to run if the splits file hash differs from the checkpoint's.

## How to run it

```
python -m drone_rf.cli evaluate --checkpoint runs/a1_scratch_cnn/best.pt --split val --all-snr --name val_all_snr
python -m drone_rf.cli compare --runs runs --split val --out artifacts/results/compare_val.csv
python -m drone_rf.cli figures --runs runs --split val --image-dir data/selected --out artifacts/figures
python -m drone_rf.cli infer --checkpoint runs/a1_scratch_cnn/best.pt --image <spectrogram.png>
python -m drone_rf.cli error-gallery --run runs/c1_scratch_cnn_all_snr
python -m drone_rf.cli error-gallery --run runs/a1_scratch_cnn --name val_all_snr
```

`error-gallery` has only been run on synthetic fixtures so far. On a fixture run it printed (trimmed):

```
{
  "title": "smoke_synthetic",
  "n_images": 33,
  "errors": 18,
  "false_alarm": 0,
  "missed_drone": 18,
  "snr_figures": 3,
  ...
}
```

(SYNTHETIC: proves the command runs, says nothing about the models.)

## Design decisions

| Decision | Alternatives considered | Why we chose this |
|---|---|---|
| Report images and groups separately | One pooled number | 26 SNR copies of a sample are not 26 observations |
| Bootstrap over groups | Bootstrap over images; none | Images within a group are correlated |
| Threshold fixed at 0.5 | Tune the threshold | A tuned threshold would have to be chosen on validation data; we keep it simple and the same for all models |
| NaN for undefined ratios | Report 0 | 0 would look like a real, terrible score |
| Own metric code with hand-checked tests | Only scikit-learn | We must be able to explain every formula; tests check them against a hand-computed example |
| `infer` reports "uncalibrated scores" | Call them probabilities | Softmax outputs are not calibrated probabilities |
| Error gallery reads saved predictions | Re-run the model | The gallery then shows exactly the predictions behind the reported numbers, and needs no GPU |
| Group errors by SNR level, then by error kind | One mixed gallery of the worst errors (the older `figures` gallery) | Our results change most with SNR; separating false alarms from missed drones answers "what kind of mistake, at which noise level" |
| Draw at most 8 per kind and level; count all | Draw every error | A clean-trained model makes hundreds of errors at low SNR; the counts stay complete |
| Refuse non-validation predictions | Trust the user | Looking at test errors before the final evaluation would leak the test set into decisions |

## Tests

- TP/FP/FN/TN and every formula checked against a 10-image example worked by hand.
- Confusion matrix order; NaN for undefined ratios.
- Per-SNR denominators; group aggregation counts each group once.
- Bootstrap: zero-width interval when all images are one group; reproducible with a seed.
- Error gallery: picks exactly the misclassified rows and labels the error kind correctly; per-SNR
  counts add up to the totals and match FP/FN; one figure per SNR level with errors and none for
  levels without; test-split predictions refused; the CLI works on a trained fixture run.

## Known limitations

- Group-level results depend on which SNR levels are present for each group.
- With few groups per tag in a split, per-tag numbers are noisy.
- No calibration analysis yet.
- The error gallery shows images resized for display; a burst that is thin at 640×640 may be hard to
  see. Its titles show the source sample ID, so the original file can be opened.

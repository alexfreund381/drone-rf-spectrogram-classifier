# Evaluation, comparison and figures

**Code:** `src/drone_rf/{evaluate,experiments,visualization,infer,error_gallery,final_eval}.py`
**Tests:** `tests/test_evaluation.py`, `tests/test_train_smoke.py`, `tests/test_error_gallery.py`, `tests/test_final_eval.py`, `tests/test_notebook.py`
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

**The final test evaluation on Colab (`final_eval.py` and section 6 of `notebooks/train_on_colab.ipynb`).**
`evaluate` alone does not stop anyone from running the test split twice or before the models are chosen,
so the notebook's test section adds the missing guards. It does not compute any metric itself; the
numbers come from the same `evaluate_checkpoint` / `full_report` code as the validation tables.
1. `CHOSEN_RUNS` is one explicit list at the top (default C1 and C1b). A switch,
   `CONFIRM_TEST_SPLIT_IS_USED_ONCE`, is `False` in the committed notebook, so "Run all" stops there.
2. `require_final_choice` reads the block between the `final-model-choice` markers of
   `docs/EXPERIMENTS.md` §2b. It raises unless `Status:` is `RECORDED` and `Chosen runs:` equals
   `CHOSEN_RUNS` (as a set). Before 2026-12-08 the committed file said `PENDING`, so a clone could not
   evaluate; it has said `RECORDED` (C1 and C1b) since then. The
   file is the one in the Colab clone, so the recorded choice must be merged to `BRANCH` first.
3. The notebook rechecks the frozen split fingerprint (`ddfcbce03785a3af`) and that each run's
   `best.pt` is on Drive; `evaluate_checkpoint` additionally refuses if the split file differs from the one
   the checkpoint was trained with.
4. For each run: if `test_evaluations.log` and `metrics_test.json` already exist (an earlier session), it is
   skipped; if only one of them exists (a crash in between), `require_not_yet_evaluated` stops the
   notebook for a human decision; otherwise it runs
   `evaluate --checkpoint <Drive run>/best.pt --split test --all-snr --n-boot 1000`. `--all-snr` is
   needed because the per-SNR results over all 26 levels are the point of the evaluation.
5. `summarize_test` reads `metrics_test.json` and returns an overall table (image level and group level;
   `n`, class supports, TP/FP/FN/TN, the metrics, and 95% group-bootstrap intervals for accuracy,
   macro-F1, drone recall and false-positive rate) and a per-SNR table (`n`, supports, TP/FP/FN/TN and the
   metrics for each level). Per-SNR rows have **no** intervals: each level has few groups and the
   validation tables do not give them either. The CSVs are saved in `DRIVE_DIR/results/test/`; the JSON,
   the predictions and the log stay in the Drive run folder.

**The run of 2026-12-10 and where its output lives.** Section 6 was run once on Colab for C1 and C1b
(device `cuda`, torch `2.14.1+cu130`; the GPU model was not recorded). Each run's `test_evaluations.log`
has exactly one line (commit `cfb96d1`, `n=1541`), which is the evidence that the test split was used
once per model. The output was copied from Drive into the repository: `metrics_test.json`,
`predictions_test.csv` and `test_evaluations.log` into `artifacts/runs_colab/<run>/` (next to the
validation files of the same run; `best.pt` is not committed), and the two `summarize_test` CSVs as
`artifacts/results/<run>_test_overall.csv` and `<run>_test_per_snr.csv`. The test figures in
`artifacts/figures/test_all_snr_colab/` were drawn from those committed files, without the model or the
images, by the existing figures command:
`python -m drone_rf.cli figures --runs artifacts/runs_colab --split test --out artifacts/figures/test_all_snr_colab`
(it only picks up runs that have a `metrics_test.json`; the training-curve PNGs it also writes were
deleted because the validation folder already has them). Results: `docs/RESULTS.md` "Test results".

What this does not do: it cannot stop someone from editing the notebook, the markdown block or the log
file, or from re-running by hand with the CLI. It is a guard against accidents, and the real protection
is the team agreement that nothing is re-tuned after the test numbers appear. The test code path was only
run on SYNTHETIC fixtures (`tests/test_final_eval.py`); there are no real test numbers yet.

## How to run it

```
python -m drone_rf.cli evaluate --checkpoint runs/a1_scratch_cnn/best.pt --split val --all-snr --name val_all_snr
python -m drone_rf.cli compare --runs runs --split val --out artifacts/results/compare_val.csv
python -m drone_rf.cli figures --runs runs --split val --image-dir data/selected --out artifacts/figures
python -m drone_rf.cli infer --checkpoint runs/a1_scratch_cnn/best.pt --image <spectrogram.png>
python -m drone_rf.cli error-gallery --run runs/c1_scratch_cnn_all_snr
python -m drone_rf.cli error-gallery --run runs/a1_scratch_cnn --name val_all_snr
```

`error-gallery` ran on the real Colab validation predictions of C1 and C1b on 2026-12-03 (outputs in
`artifacts/figures/errors/<run>_val/`). For C1b it printed (trimmed; the `out_dir` line is a Colab
Drive path and is omitted):

```
{
  "title": "c1b_resnet18_all_snr",
  "n_images": 1671,
  "errors": 30,
  "false_alarm": 8,
  "missed_drone": 22,
  "snr_figures": 9,
  "images_missing_on_disk": 0
}
```

For C1 the same fields are 57 errors, 18 false alarms, 39 missed drones and 18 SNR figures
(`summary.json` in each folder). Each folder also has `error_counts.csv` (one row per SNR level) and
`errors.csv` (each error with source sample, group, SNR, error kind and score), which is where the
observations in RESULTS.md come from. On a fixture run it printed (trimmed):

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

(The fixture output above is SYNTHETIC: it proves the command runs, says nothing about the models. The
C1 and C1b output is real validation data.) The confusion matrices, curves and SNR plots for the Colab
runs were made by `figures` from the copied `metrics_val.json` and `predictions_val.csv` files and are in
`artifacts/figures/val_all_snr_colab/`; the overlaid SNR lines hide A0 brightness behind A0 majority
(identical accuracy at most levels).

## Results notebook

`notebooks/results_walkthrough.ipynb` is the reader-facing summary of every result. It trains nothing
and touches no images: it reads the committed files in `artifacts/` (audit tables, the per-sample
split table, `runs_colab/<run>/` logs, metrics and predictions, the tuning log, figures) and the
model-choice block in `docs/EXPERIMENTS.md`.

What it checks while it runs, so a reader does not have to trust the tables:

- the frozen split is group-safe (`assert_group_safe` on `artifacts/splits_by_sample.csv`);
- each chosen run's `test_evaluations.log` has exactly one line;
- test metrics recomputed from `predictions_test.csv` with `binary_metrics` equal the saved
  `metrics_test.json` (true/false positives and macro-F1).

Run it with Jupyter (Run All) from the repository after `pip install -e ".[dev]"`. It takes about
10 seconds on the laptop CPU. `tests/test_results_notebook.py` executes a temporary copy on every test
run and checks that the committed copy has outputs and no errors. If a result file changes, re-run the
notebook and commit it with its new outputs.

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

- The results notebook runs end-to-end from committed files (`tests/test_results_notebook.py`).

- TP/FP/FN/TN and every formula checked against a 10-image example worked by hand.
- Confusion matrix order; NaN for undefined ratios.
- Per-SNR denominators; group aggregation counts each group once.
- Bootstrap: zero-width interval when all images are one group; reproducible with a seed.
- Error gallery: picks exactly the misclassified rows and labels the error kind correctly; per-SNR
  counts add up to the totals and match FP/FN; one figure per SNR level with errors and none for
  levels without; test-split predictions refused; the CLI works on a trained fixture run.
- Final test evaluation (`test_final_eval.py`, `test_notebook.py`, SYNTHETIC data): the committed
  EXPERIMENTS.md is PENDING and is refused; only `RECORDED` with exactly the notebook's runs passes; a
  fixture run is evaluated on its test split with `--all-snr`, its per-SNR `n` add up to the image total and
  to the class supports, and a second evaluation is refused; the notebook names the test split only in
  its marked last section, behind the switch and the guard.

## Known limitations

- Group-level results depend on which SNR levels are present for each group.
- With few groups per tag in a split, per-tag numbers are noisy.
- No calibration analysis yet. The galleries show that C1b's errors carry more extreme scores than
  C1's (RESULTS.md); we have not checked whether either model's scores mean what they say.
- Gallery observations are counts and scores only. Nobody has yet compared the drawn images with the
  automatic boxes to explain *why* a drone was missed.
- The error gallery shows images resized for display; a burst that is thin at 640×640 may be hard to
  see. Its titles show the source sample ID, so the original file can be opened.

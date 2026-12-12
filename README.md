# Drone RF Spectrogram Classifier

Intro to AI team project: classify grayscale radio-frequency spectrograms as **drone RF present** or
**Wi-Fi/Bluetooth background only**, using (A) a CNN trained from scratch and (B) an
ImageNet-pretrained ResNet18, and compare them across signal-to-noise ratios.

> **Status (2026-12-12): complete.** Both models are trained, were chosen on validation data, and were
> evaluated once on the held-out test split (2026-12-10). The final models are published as the GitHub
> Release `models-v1`, and the live demo and the slide deck are ready for the in-class presentation on
> 2026-12-15. The professor approved the dataset and task.

| Model (trained on all 26 noise levels) | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 (95% interval) | Test errors (of 1,541) |
|---|---|---|---|---|---|
| Always say "drone" (baseline) | 0.684 | 0.406 | — | — | — |
| Brightness, 39 numbers + logistic regression (baseline) | 0.911 | 0.898 | — | — | — |
| **Scratch CNN** (our own, random initialisation) | 0.966 | 0.961 | **0.962** | 0.956 (0.939–0.968) | 58 |
| **Pretrained ResNet18** (ImageNet, fine-tuned) | 0.982 | 0.979 | **0.990** | 0.989 (0.980–0.994) | 15 |

Baselines were not run on the test split; only the two chosen models were. Full tables:
[docs/RESULTS.md](docs/RESULTS.md).

This project is about passive RF emissions, not radar. It makes no claim about detecting drones in
the real world.

## How it works

**1. Data.** The dataset has 333,164 spectrograms, but they are only 12,814 recordings: each recording
is provided at 26 levels of added noise, from −30 to +20 dB signal-to-noise ratio (SNR). A spectrogram
is a picture of radio power over time and frequency: brighter pixels mean a stronger signal. Instead
of downloading the 101 GB archive, `index-labels` reads just the label files at the end of it (285 MB)
over HTTP range requests, and `fetch-regions` downloads 12 slices of it (3.2 GB, 10,407 images). The
archive's order is shuffled, so the sample's mix of drone systems matches the full dataset.

**2. Labels.** An image is `drone_rf` if its file name names one of the six drone systems *and* the
dataset's automatic annotation found at least one burst; it is `background_rf` if it is a Wi-Fi/Bluetooth
recording with no burst. Anything else is set aside with a recorded reason (310 drone recordings had no
annotated burst). The network only ever sees pixels; file names, tags and noise levels are used for
analysis only.

**3. Validation strategy.** A random split would put the clean copy of a recording in training and its
noisy copy in the test set. So the split is by group: all 26 noise copies of a recording, and blocks of
20 neighbouring recordings (which turned out to be related), always go to the same split. Groups are
split about 70 / 15 / 15 per drone system with a fixed seed: 646 groups, 450 train, 98 validation,
98 test, giving 7,195 training, 1,671 validation and 1,541 test images. The split was frozen from the
labels before any image was downloaded (fingerprint `ddfcbce03785a3af`), an automated test fails if a
group appears in two splits, and evaluation refuses to run if the split file has changed.
Every choice (epochs, augmentation, hyperparameters, which models to keep) used the validation split;
the test split was used once per final model, after the choice was written down.

**4. Input.** Each 640×640 PNG is resized to 224×224 grayscale. The scratch CNN normalises with the
training images' mean and spread; the ResNet18 copies the grayscale image into three channels and uses
ImageNet's normalisation, which its pretrained weights expect. Normalisation is stored inside each
model, so a saved checkpoint cannot be used with the wrong statistics.

**5. Models.**

| | Scratch CNN (`ScratchCNN`) | Pretrained ResNet18 (`ResNet18Classifier`) |
|---|---|---|
| Design | ours: 4 stages of 3×3 convolution → batch norm → ReLU → 2×2 max pooling (224 → 14 pixels, 32 → 256 channels), average pooling, dropout 0.3, 2 outputs | torchvision ResNet18 with skip connections; last layer replaced by a 2-output layer |
| Parameters | 388,834 | 11,177,538 |
| Starting weights | random | ImageNet (`IMAGENET1K_V1`) |
| Training | all layers, AdamW, learning rate 0.001 with a cosine schedule, 10 epochs | first only the new layer (1,026 parameters, 2 epochs), then all layers at learning rate 0.0001 with early stopping |

Both use cross-entropy loss and batch size 32, train on all 26 noise levels, and keep the epoch with
the best validation macro-F1. Training on clean images only was tried first and failed on noisy images
(0.713 accuracy for the same CNN), which is why the final models train on every noise level.

**6. Tuning.** Nine runs of the scratch CNN (T0–T8), each changing exactly one thing against the same
baseline: four data augmentations (random crop, masking a band along either image axis, all combined;
no flips, because a flipped spectrogram is not a real recording) and four training settings (learning
rate down and up, weight decay, batch size). `tune` logs every run automatically to
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). None beat the baseline (macro-F1 0.940; closest: weight
decay, 0.937), so the baseline settings were kept.

**7. Evaluation and error analysis.** Every model is compared with three baselines that learn no image
features: always "drone", logistic regression on the mean brightness, and on 39 brightness statistics.
Metrics are accuracy, balanced accuracy, precision, recall, F1 per class and macro-F1, a confusion
matrix, results per noise level, per drone system, and per recording group, with 95% intervals that
resample recording groups rather than images. `error-gallery` shows every misclassified validation
image by noise level, and `confound-check` paints over the annotated bursts to see whether a model
relies on them.

**What we found.**
- On clean images, a brightness rule alone is perfect: the drone and background recordings were made in
  different rooms (anechoic chamber against university building), and background images are brighter.
  Clean images therefore cannot rank the models.
- What the models were trained on mattered most: training on all noise levels raised the scratch CNN
  from 0.713 to 0.962 validation accuracy (same laptop, same settings; 0.966 on Colab).
- With noisy training data, the pretrained ResNet18 makes about a quarter of the scratch CNN's test
  errors; almost all of the gap is at −30 to −26 dB. Whether that comes from pretraining or from the
  bigger architecture is not yet known.
- Limits and next steps: [docs/CONFOUNDS_AND_LIMITATIONS.md](docs/CONFOUNDS_AND_LIMITATIONS.md) and the
  "What we would do next" slide.

**Code map** (`src/drone_rf/`; every command is `python -m drone_rf.cli <command>`):

| Stage | Modules |
|---|---|
| Data and labels | `sources`, `archive`, `annotations`, `manifest`, `synthetic` (fake test data) |
| Split and input | `splits`, `preprocessing`, `dataset` |
| Models and training | `models`, `train`, `tuning`, `experiments` |
| Evaluation | `evaluate`, `baselines`, `confounds`, `error_gallery`, `final_eval`, `visualization` |
| Using the models | `infer`, `demo`, `release` (download the published models) |
| Presentation | `deck`, `presentation_figures` |
| Command line | `cli`, `cli_train` |

## Start here

| Read | For |
|---|---|
| [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) | Status, assignment steps, architecture, testing strategy, experiments, next steps |
| [docs/RESULTS.md](docs/RESULTS.md) | All validation and test results and what they do and do not show |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Every run tried, what changed, and the automatic tuning log |
| [notebooks/results_walkthrough.ipynb](notebooks/results_walkthrough.ipynb) | **Start here for results.** Every result from the committed files: data, split, baselines, both models, tuning, the one test evaluation, errors. Runs end-to-end in under a minute on a laptop (no GPU, no download) |
| [docs/presentation/LIVE_DEMO.md](docs/presentation/LIVE_DEMO.md) | Download the final models and run or rehearse the live demo |
| [notebooks/train_on_colab.ipynb](notebooks/train_on_colab.ipynb) | Run the training, tuning sets and error galleries on a Colab GPU |
| [docs/DATASET_AUDIT.md](docs/DATASET_AUDIT.md) | Measured class counts and label-quality findings |
| [docs/SPLIT_PROTOCOL.md](docs/SPLIT_PROTOCOL.md) | The frozen split and how leakage is prevented |
| [docs/DOWNLOAD_AND_STORAGE.md](docs/DOWNLOAD_AND_STORAGE.md) | How to get the data |
| [docs/CONFOUNDS_AND_LIMITATIONS.md](docs/CONFOUNDS_AND_LIMITATIONS.md) | What the results can and cannot show |
| [docs/technical/](docs/technical/) | How each part of the code works |
| [docs/qa/CONCEPTS_QA.md](docs/qa/CONCEPTS_QA.md) | Plain-language questions and answers |
| [docs/presentation/PRESENTATION_NOTES.md](docs/presentation/PRESENTATION_NOTES.md) | Slide-by-slide presentation source |
| [docs/DOCUMENTATION_GUIDE.md](docs/DOCUMENTATION_GUIDE.md) | How we write documentation |

## Dataset

*Drone RF Emissions in Spectrograms* — Kraft, Glüge, Schüpbach, Nyfeler (2026), Zenodo,
https://doi.org/10.5281/zenodo.21428081, CC BY 4.0. One 101.1 GB TAR archive. The data is **not**
stored in this repository.

Measured from the label files (details in the audit):

| | Source samples | Images (26 noise levels each) |
|---|---|---|
| `drone_rf` | 8,562 | 222,612 |
| `background_rf` | 3,942 | 102,492 |
| quarantined (drone-tagged, no annotated signal) | 310 | 8,060 |

Images are 640×640 8-bit grayscale PNGs (checked on the 10,407-image sample).

## Install

Python 3.11 or newer (the in-class demo machine uses `python3.12`). From the repository root:

```
python -m venv .venv
.venv\Scripts\activate            # Windows;  on macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Use the default PyTorch index instead if you have an NVIDIA GPU.

Check the install (uses generated fake images only, no download):

```
ruff check .
pytest -q
```

## Get the trained models (one step)

The two final models are not in git (checkpoints never are). They are assets of the GitHub Release
[`models-v1`](https://github.com/alexfreund381/drone-rf-spectrogram-classifier/releases/tag/models-v1).
After installing, from the repository root:

```
python -m drone_rf.cli download-models     # 47 MB; checkpoints -> runs/models-v1/, 3 demo images -> data/demo/
python -m drone_rf.cli demo                # the final ResNet18 classifies the 3 demo spectrograms
```

`download-models` checks the SHA-256 of every file and refuses a file that does not match. The files are
`runs/models-v1/c1b_resnet18_all_snr.pt` (C1b, pretrained ResNet18) and
`runs/models-v1/c1_scratch_cnn_all_snr.pt` (C1, scratch CNN), the exact checkpoints evaluated on the
test split. Any command that takes `--checkpoint` accepts them, for example
`python -m drone_rf.cli infer --checkpoint runs/models-v1/c1b_resnet18_all_snr.pt --image <spectrogram.png>`.
No dataset download is needed for this. Live-demo setup and rehearsal for the presentation:
[docs/presentation/LIVE_DEMO.md](docs/presentation/LIVE_DEMO.md).

## Get the data

```
python -m drone_rf.cli index-labels --out data/manifest/manifest.csv --boxes-out data/manifest/label_text.csv --summary-dir artifacts/audit
python -m drone_rf.cli split --manifest data/manifest/manifest.csv --out data/manifest/splits.csv --seed 42 --block-size 20
python -m drone_rf.cli fetch-regions --output data/selected --regions 12 --region-mb 256 --image-region-end 100792909312 --splits data/manifest/splits.csv
```

The first command downloads 285 MB (labels only), the third 3.2 GB (10,407 images, about an hour at
3 MB/s). The `split` command must print hash `ddfcbce03785a3af`.

## Train and evaluate

```
python -m drone_rf.cli baselines --config configs/binary_cnn.yaml --split val
python -m drone_rf.cli train --config configs/binary_cnn.yaml
python -m drone_rf.cli train --config configs/resnet18.yaml
python -m drone_rf.cli evaluate --checkpoint runs/a1_scratch_cnn/best.pt --split val --all-snr --name val_all_snr
python -m drone_rf.cli confound-check --checkpoint runs/a1_scratch_cnn/best.pt --split val
python -m drone_rf.cli compare --runs runs --split val
python -m drone_rf.cli figures --runs runs --split val --image-dir data/selected
```

All of these have been run on the real images (see RESULTS.md); `infer` and `demo` were run on the released checkpoints on 2026-12-12. Training runs on CPU.
Measured on the development laptop: about 2.5 minutes per epoch for the scratch CNN on the 1,616
clean training images (A1), and about 8 minutes per epoch on all 7,195 training images (C1). On a
Colab GPU, C1 took 2.9 minutes in total (`artifacts/results/tuning_log.csv`).

## Tune and analyse errors

```
python -m drone_rf.cli tune --set augment --dry-run          # list the runs and what each changes
python -m drone_rf.cli tune --set augment                    # T0-T4: 1.7 min each on Colab; about 4 hours on the laptop CPU (ESTIMATE)
python -m drone_rf.cli tune --set hparams --skip-existing    # T5-T8: about 3.5 hours on the laptop CPU (ESTIMATE)
python -m drone_rf.cli tune --set models --skip-existing     # C1 and C1b: 2.9 and 2.8 min on Colab; C1b about 2 hours on the laptop (ESTIMATE)
python -m drone_rf.cli error-gallery --run runs/c1_scratch_cnn_all_snr
```

`tune` trains each config of a set in turn and appends one row per run (finished, crashed or
interrupted) to [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and `artifacts/results/tuning_log.csv`.
`error-gallery` writes the misclassified validation images, grouped by SNR level, with counts, to
`artifacts/figures/errors/<run>_val/index.md`. Both use the validation split only. Run them from
the repository root. Both were run on the real validation images on Colab on 2026-12-03. The Colab
runs' metrics, tuning log and galleries are committed in `artifacts/` (no checkpoints): the comparison
table `artifacts/results/compare_val_colab.md`, the per-run files `artifacts/runs_colab/<run>/`, and the
galleries `artifacts/figures/errors/<run>_val/index.md`.

**No suitable laptop or no time?** Open
[notebooks/train_on_colab.ipynb](notebooks/train_on_colab.ipynb) in Google Colab with a GPU runtime
and choose *Run all* (it stops on purpose at the last section, see below). It rebuilds the data on Colab's disk, checks the split fingerprint, runs C1,
C1b and both tuning sets, keeps each finished run on your Google Drive, and draws the error
galleries. Compare Colab runs with Colab runs: GPU and CPU numbers differ slightly (the same C1
settings scored 0.962 accuracy on the laptop and 0.966 on Colab).

**The final test-set evaluation (do this once; the choice was recorded 2026-12-08).** The notebook's last
section (6, "TEST SPLIT") evaluates the chosen runs once on the held-out test split. Before you run it:
(1) the team picks the final models from validation results only and one person records the choice in
`docs/EXPERIMENTS.md` §2b (`Status: RECORDED`, run names) in a pull request that is merged to `main`;
(2) in Colab run sections 1–3 (mounts Drive, rebuilds the data, checks the split fingerprint; nothing is
retrained because the checkpoints are on Drive); (3) in section 6 change
`CONFIRM_TEST_SPLIT_IS_USED_ONCE` to `True` and run it. It prints overall and per-SNR tables with
denominators and saves everything next to the runs on Drive. Never re-tune afterwards.

## Build the slide deck

```
pip install -e ".[deck]"          # python-pptx; already included in .[dev]
python -m drone_rf.cli deck       # writes docs/presentation/drone_rf_deck.pptx
```

The deck is built from `docs/presentation/PRESENTATION_NOTES.md` and `artifacts/figures/`; see
[docs/technical/presentation_deck.md](docs/technical/presentation_deck.md).

All commands: `python -m drone_rf.cli --help`.

## Rules for contributors

- Never commit data, archives or checkpoints (`data/`, `runs/` are git-ignored).
- Never change the frozen split or use the test set to choose anything.
- Never write a number in a document that does not come from a file in `artifacts/` or `runs/`.
- Results from synthetic fixtures are software tests, not findings.
- Update the technical page, the Q&A and the presentation notes with every code change.

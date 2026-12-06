# Input pipeline, models and training

**Code:** `src/drone_rf/{preprocessing,dataset,models,train,baselines}.py`, configs in `configs/`
**Tests:** `tests/test_dataset.py`, `tests/test_models.py`, `tests/test_train_smoke.py`
**Owner:** whole team (joint ownership)

## Purpose

Load spectrograms as tensors, define the two required networks and the reference baselines, and train
them reproducibly while keeping the test set out of every decision.

## Inputs and outputs

| | Format | Example |
|---|---|---|
| Input | YAML config | `configs/binary_cnn.yaml` |
| Input | Splits file + image folder | `data/manifest/splits.csv`, `data/selected/` |
| Output | Run directory | `runs/a1_scratch_cnn/` with `config.yaml`, `meta.json`, `epochs.jsonl`, `best.pt`, `metrics_val.json`, `predictions_val.csv` |

## How it works

**Image to tensor.** PNG → 8-bit grayscale → resized to 224×224 (bilinear with antialiasing) →
float32 `[1, 224, 224]` in [0, 1]. Resized images are held in RAM so each PNG is decoded once.

**Normalization lives inside the model.** The scratch CNN subtracts the training set's pixel mean and
divides by its standard deviation (computed from training images only and stored in the checkpoint).
The ResNet18 wrapper copies the single channel three times and applies ImageNet's mean and standard
deviation, which is what its pretrained weights expect.

**Model A, `ScratchCNN`** (output of `python -m drone_rf.cli model-summary`):

```
input            (1, 1, 224, 224)
stage1           (1, 32, 112, 112)     Conv3x3 -> BatchNorm -> ReLU -> MaxPool2
stage2           (1, 64, 56, 56)
stage3           (1, 128, 28, 28)
stage4           (1, 256, 14, 14)
global_avg_pool  (1, 256)
logits           (1, 2)
parameters: 388,834 (all trainable, random initialization)
```

**Model B, `ResNet18Classifier`:** torchvision ResNet18, final layer replaced by a 2-output layer.
11,177,538 parameters; with the backbone frozen only 1,026 (the new head) are trainable.

**Training (`train.train_run`).**
1. Set seeds; load the splits file; assert it is group-safe; record its hash.
2. Build train and validation datasets from the rows whose images are on disk, filtered by the SNR
   levels in the config.
3. Optional stage 1 (`head_epochs > 0`, ResNet only): backbone frozen, BatchNorm statistics fixed,
   train the head.
4. Main stage: all parameters trainable. AdamW, cross-entropy loss, optional cosine schedule.
5. After every epoch: validation loss and metrics, one JSON line in `epochs.jsonl`.
6. Keep the checkpoint with the best validation macro-F1 (ties: lower validation loss). Stop a stage
   after `patience` epochs without improvement.
7. Reload the best checkpoint, write validation metrics and predictions, write `meta.json`.

**Baselines (`baselines.run_baselines`, run A0).** `majority` predicts the most common training
class. `brightness` is logistic regression on the mean pixel value. `energy` is logistic regression
on 39 numbers: seven global intensity statistics plus 16-bin mean profiles along each image axis. All
are fitted on the training split only.

**Augmentations (`preprocessing.AugmentConfig`, `preprocessing.augment`), off by default.** Applied
to training images only, after resizing, with the dataset's own seeded random generator. Options:

| Option | What it does | Used in |
|---|---|---|
| `crop_x`, `crop_y` | Random crop with padding: moves the content by up to this many pixels along image x / y; the uncovered strip is filled with the image's mean, nothing wraps around (= torchvision `RandomCrop(size, padding=p)`) | T1, T4 |
| `mask_x`, `mask_y`, `n_masks` | Blanks `n_masks` full-length bands of columns (x) or rows (y), each up to this many pixels wide, with the image's mean (time/frequency masking, as in SpecAugment). Bands are clipped to the image | T2, T3, T4 |
| `shift` | Circular shift on both axes (content wraps to the other edge) | A2 only (older) |
| `gain` | Brightness offset | A2 only (older) |
| `pixel_noise` | Pixel-domain Gaussian noise (not the dataset's RF noise) | none |

Because the README does not say which image axis is time, options are named after the image axis
("x" = columns, "y" = rows) and the tuning set tries both. Flips, rotations and colour jitter are
not implemented, and an unknown option name raises `TypeError`, so they cannot be switched on by a
typo. Negative sizes raise `ValueError`. The label is never changed.

**One place builds the datasets.** `train.build_datasets(cfg, train_df, val_df)` gives the
augmentation to the training dataset and none to the validation dataset; `evaluate_checkpoint` and
the baselines also build plain datasets. So validation images are identical in every epoch and every
run.

**Config inheritance (`base:`).** A config may start with `base: <other.yaml>` (path relative to the
config file). The base is loaded first and the file's own settings overlay it, one level deep (a
`train:` section replaces only the keys it names). All tuning configs use it, so each file shows only
what it changes. A loop (A bases on B bases on A) raises `ValueError`. The run's `config.yaml` stores
the full merged config, without the `base:` line.

## How to run it

```
python -m drone_rf.cli baselines --config configs/binary_cnn.yaml --split val
python -m drone_rf.cli train --config configs/binary_cnn.yaml
python -m drone_rf.cli train --config configs/resnet18.yaml
python -m drone_rf.cli train --config configs/noise_robustness.yaml
```

| Config | Run | What it is |
|---|---|---|
| `binary_cnn.yaml` | A1 | Scratch CNN, SNR 10–20 dB, no augmentation |
| `binary_cnn_aug.yaml` | A2 | A1 plus one augmentation bundle |
| `resnet18.yaml` | B1 | Pretrained ResNet18, same data as A1 |
| `noise_robustness.yaml` | C1 | Scratch CNN trained on all SNR levels |
| `noise_robustness_resnet18.yaml` | C1b | Pretrained ResNet18 trained on all SNR levels (run on Colab 2026-12-03: 0.982 validation accuracy, 8 epochs, best epoch 7; RESULTS.md Table 4) |
| `smoke.yaml` | — | SYNTHETIC fixture run |
| `tuning/t0_baseline.yaml` … `t8_batch_64.yaml` | T0–T8 | Tuning sets; see [tuning.md](tuning.md) and EXPERIMENTS.md |

## Design decisions

| Decision | Alternatives considered | Why we chose this |
|---|---|---|
| 224×224 input | 640×640 native; 256; 320 | Training is CPU-only here; 224 is ResNet18's standard size. Risk: bursts only a few pixels wide at 640 get fainter. Larger input is a planned ablation |
| Four conv stages, 389k parameters | Deeper or wider network | Small enough to train on CPU in minutes, large enough to have a 14×14 map before pooling |
| Global average pooling | Flatten + large dense layer | Far fewer parameters; a burst can be anywhere in the image |
| Two logits + cross-entropy | One logit + BCE | Same thing for two classes; matches the ResNet head and torchvision conventions |
| Grayscale replicated to 3 channels for ResNet | Replace the first conv with a 1-channel one | Keeps every pretrained weight intact |
| Head-only stage, then full fine-tune at lower rate | Fine-tune everything from the start | The new head starts random; training it first avoids large gradients wrecking pretrained features |
| Select by validation macro-F1 | Accuracy; loss | Classes are imbalanced (about 2.2 : 1); macro-F1 weights both classes equally |
| No class weighting by default | Weighted loss | Imbalance is moderate; available as `class_weights: true` if recall on background suffers |
| Normalization stored in the model | Separate transform object | A checkpoint cannot be used with the wrong statistics |
| `require_files: true` | Fail if any image is missing | Lets the same frozen split work with a partial image download |
| Augmentations hand-written in `preprocessing.py` | torchvision `transforms.v2` (`RandomCrop`, `RandomErasing`) | Our crop is torchvision's `RandomCrop` with padding; `RandomErasing` erases rectangles, not full-length bands. Writing both by hand keeps them on our seeded generator, lets the tests check the exact offsets, and is short enough to explain line by line |
| Crop with padding, not circular shift, for tuning | `shift` (torch.roll) | Wrap-around glues the end of a recording to its start, which no real recording does |
| No gain (brightness) augmentation in the tuning sets | Include it | Brightness is the confound cue the baselines exploit; changing it would mix augmentation with the confound analysis |
| `base:` inheritance for configs | Full copy of every config | Each tuning file then shows exactly the one setting it changes |

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| No images found for a split | Clear error naming `image_dir` and `splits_csv` |
| Splits file edited after training | `evaluate` compares hashes and refuses |
| Pretrained weights cannot be downloaded | torchvision raises; the run is blocked. A random ResNet18 is logged as `none (random init)`, never as pretrained |
| Quarantined row passed to the dataset | `ValueError` |
| Run log misreports initial weights | Fixed 2026-11-12: `meta.json` once said "random" for a pretrained run because the label was read after reloading the checkpoint. The label is now captured before training and stored in the checkpoint as `initial_weights` |

## Tests

- Tensor shape, dtype, range and finiteness; deterministic validation images.
- Augmentations (`tests/test_augment.py`): shape, dtype and range kept for every option, even absurd
  sizes; masks are whole bands no wider than configured; the crop moves content without wrap-around;
  the input tensor and the label are unchanged; flips/colour jitter cannot be configured; the
  validation dataset built for training has no augmentation and equals the plain images; every
  tuning config loads and changes exactly one section; a `base:` loop is reported.
- Labels follow the manifest column, not the file name.
- Normalization statistics are unchanged when validation/test rows are removed.
- Both models output `[batch, 2]`; gradients reach the first layer; freezing leaves exactly the head trainable and stops gradients to the backbone.
- A tiny CNN memorises 16 fixture images (pipeline sanity).
- Loss falls on the learnable fixture set; checkpoint reload gives identical predictions.
- Training writes no test-set file; a random ResNet18 is not logged as pretrained, and a pretrained one is not logged as random (regression test).
- `pytest -m integration` downloads the real ImageNet weights and checks they differ from random.

## Known limitations

- CPU-only on the development machine; large sweeps are impractical there. The Colab GPU runs of
  2026-12-03 (C1, C1b, T0–T8) each took 1.6–2.9 minutes (`artifacts/results/tuning_log.csv`), against
  hours on the laptop CPU. Compare Colab runs with Colab runs: the same C1 configuration scored 0.962
  accuracy on the laptop and 0.966 on Colab.
- Images are preloaded into RAM: about 50 KB per image at 224×224.
- The comparison "scratch CNN vs pretrained ResNet18" changes architecture and initialization
  together (and, in C1 against C1b, the training schedule: 10 epochs with a cosine schedule against 2
  head epochs plus fine-tuning at a lower rate). A ResNet18 with random weights (`pretrained: false`)
  would separate architecture from pretraining. The measured C1b advantage (RESULTS.md Table 4) is one
  seed each and its interval barely overlaps C1's.

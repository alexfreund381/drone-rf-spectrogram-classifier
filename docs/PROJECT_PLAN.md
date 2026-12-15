# Project Plan — Drone RF Spectrogram Classification

**Working title:** Drone Radio-Frequency Signal Classification from Spectrograms Using Convolutional Neural Networks
**Course:** Intro to AI main project (computer vision / CNN option, team of 3–4)
**Due:** 2026-12-15, presented in class (or as a recorded video) the same day
**Last updated:** 2026-12-12

This is the single document every team member should read first. It covers what we are building, the
dataset, the software architecture, the testing strategy, the experiments, and what is left to do.
Companion documents:

| Document | Purpose |
|---|---|
| [DOCUMENTATION_GUIDE.md](DOCUMENTATION_GUIDE.md) | How we write technical docs, conceptual Q&A, and presentation notes |
| [qa/CONCEPTS_QA.md](qa/CONCEPTS_QA.md) | Plain-language questions and answers (study guide / defense prep) |
| [presentation/PRESENTATION_NOTES.md](presentation/PRESENTATION_NOTES.md) | Slide-by-slide source material for the presentation |
| [DATASET_AUDIT.md](DATASET_AUDIT.md) | Measured counts and label-quality findings |
| [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md) | The frozen train/validation/test split and leak checks |
| [DOWNLOAD_AND_STORAGE.md](DOWNLOAD_AND_STORAGE.md) | How to get the data and what has been downloaded |
| [RESULTS.md](RESULTS.md) | Measured results so far (validation only) |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Every run tried, what changed, and the automatic tuning log |
| [CONFOUNDS_AND_LIMITATIONS.md](CONFOUNDS_AND_LIMITATIONS.md) | What the results can and cannot show |
| [technical/](technical/) | One page per pipeline stage |
| [../notebooks/train_on_colab.ipynb](../notebooks/train_on_colab.ipynb) | Colab notebook: C1, C1b, tuning sets and error galleries on a GPU |

### How to read the evidence labels

Every factual statement about the dataset or our results carries one of these labels. Do not remove
them, and do not upgrade a label without doing the check.

| Label | Meaning |
|---|---|
| **VERIFIED** | We checked it ourselves; the doc says how and when |
| **CLAIMED** | Stated by the dataset authors; we have not checked it yet |
| **ESTIMATE** | Our own rough calculation from partial evidence; will be replaced by a measured value |
| **UNKNOWN** | Nobody on the team knows yet; must be measured from real data |
| **PENDING** | Waiting on a person (professor, teammate) |
| **SYNTHETIC** | Produced from fake generated data; proves the code runs, says nothing about real performance |

---

## 1. The project in one page

**Research question.** How accurately can a CNN trained from scratch distinguish known drone-controller
RF emissions from Wi-Fi/Bluetooth background in this spectrogram dataset, and how does an
ImageNet-pretrained ResNet18 compare, especially as the signal-to-noise ratio (SNR) drops?

**Machine-learning task.** Binary image classification.

| | Class | Definition |
|---|---|---|
| 1 | `drone_rf` | Spectrogram from a drone-system recording (`target0`–`target5`) whose annotation file has at least one valid box |
| 0 | `background_rf` | Spectrogram from a `labnoise` (Wi-Fi/Bluetooth) recording whose annotation file is empty |

- **Input:** one 640×640 grayscale spectrogram PNG, resized to 224×224 (other sizes are an ablation).
- **Output:** probability that the image contains drone RF.
- **Two required models:** (A) a CNN we design and train from random initialization; (B) a ResNet18
  pretrained on ImageNet and fine-tuned.

**What this project is not.** It is not radar. It is not detecting a physical drone in the sky, not
direction finding, not geolocation, and not object detection (we do not train YOLO). We measure
performance on *these recordings* only and make no claim about real-world deployment.

**Optional extensions, only after the binary task works:** six-way transmitter classification
(DJI, FutabaT14, FutabaT7, Graupner, Turnigy, Taranis); cropped-box vs. whole-image comparison; a
seven-class variant. These never replace the binary deliverable.

---

## 2. Current status (2026-12-07)

State of `main` after PR #1 (commit `de6ba4b`) plus the Colab results of 2026-12-03 (this update).

| Item | Status |
|---|---|
| Deadline | **2026-12-15**; the presentation is the same day (VERIFIED from the assignment text, 2026-12-01) |
| Ownership | **Joint**: no per-person workstreams. Everyone presents a part and must be able to explain every part |
| GitHub repository | Public: https://github.com/alexfreund381/drone-rf-spectrogram-classifier |
| Professor approval of dataset and task | **Approved** (reported by the team on 2026-11-10) |
| Code: data pipeline, splits, both models, training, evaluation, baselines, confound checks, CLI | **Implemented** |
| Code: spectrogram augmentations, tuning-set runner (`tune`), error gallery (`error-gallery`), Colab notebook | **Implemented 2026-12-01; run on the real validation images on a Colab GPU on 2026-12-03** (VERIFIED: `artifacts/results/tuning_log.csv`) |
| Tests | Passing on synthetic fixtures (`pytest -q`); 1 integration test passed on 2026-12-01 (real ImageNet ResNet18 weights downloaded and verified). No code changed in the Colab-results update |
| Label audit of the whole dataset | **VERIFIED**: 333,164 label files, 12,814 source samples, 12,504 usable ([DATASET_AUDIT.md](DATASET_AUDIT.md)) |
| Train/val/test split | **Frozen**, hash `ddfcbce03785a3af` ([SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md)) |
| Images on disk | Pilot sample: 10,407 images (3.2 GB of the 101 GB archive), 7,107 distinct source samples, on the development laptop |
| Full 101 GB archive | Not downloaded |
| Baselines (A0), scratch CNN (A1), pretrained ResNet18 (B1), all on clean images | **Run; validation results in [RESULTS.md](RESULTS.md)** |
| Scratch CNN trained on all SNR levels (C1) | **Run twice; 0.962 validation accuracy on the laptop CPU, 0.966 (macro-F1 0.961) on Colab** |
| ResNet18 trained on all SNR levels (C1b) | **Run on Colab 2026-12-03: 0.982 validation accuracy, macro-F1 0.979 (95% interval 0.971–0.987)**, 30 errors against 57 for the Colab C1 ([RESULTS.md](RESULTS.md) Table 4) |
| Augmentation and hyperparameter tuning (T0–T8, replaces the single A2 run) | **Run on Colab 2026-12-03; all 9 finished.** None of the eight changes beat the T0 baseline (macro-F1 0.940; best change T7 0.937). Log in [EXPERIMENTS.md](EXPERIMENTS.md) §3, analysis in RESULTS.md Table 5 |
| Error gallery | **Made for C1 and C1b** (validation predictions, Colab); `artifacts/figures/errors/`; observations in RESULTS.md. Most errors are missed drones at −30 and −28 dB |
| Control for the hidden-burst test | **Not run** |
| Model choice | **RECORDED 2026-12-08.** The team chose both required models, C1 and C1b as trained on all SNR levels on Colab, from the validation results; the choice is in [EXPERIMENTS.md](EXPERIMENTS.md) §2b |
| Test-set evaluation cell | **Implemented 2026-12-07, run once on Colab 2026-12-10.** Section 6 of the Colab notebook plus `final_eval.py`; it refuses to run unless EXPERIMENTS.md §2b says `Status: RECORDED` with exactly the runs it will evaluate (recorded 2026-12-08 once the choice PR is merged to `main`). Proven only with synthetic fixtures and static notebook tests (SYNTHETIC) |
| Test split | **Used once per chosen model, 2026-12-10** (Colab, device `cuda`, torch 2.14.1+cu130, GPU model not recorded; commit `cfb96d1`; one line in each run's `test_evaluations.log`). VERIFIED, 1,541 images, 98 groups: C1b accuracy 0.990, macro-F1 0.989 (0.980–0.994), 15 errors; C1 accuracy 0.962, macro-F1 0.956 (0.939–0.968), 58 errors; both 98/98 groups. C1b's lead is mostly at −30 to −26 dB. [RESULTS.md](RESULTS.md) "Test results"; files in `artifacts/results/` and `artifacts/runs_colab/` |
| Main findings so far | At SNR ≥ 0 dB a 39-number brightness baseline separates the classes perfectly; neither network beats it there, and both ignore the drone bursts at high SNR. Trained on clean images only, the pretrained ResNet18 is no better on noisy images than the scratch CNN. Trained on all SNR levels, the scratch CNN reaches 0.962 validation accuracy (0.966 on Colab), beats the like-for-like brightness baseline (0.911), and depends on the drone bursts. Trained the same way on Colab, the pretrained ResNet18 is better still (macro-F1 0.979 against 0.961, one seed each, intervals barely overlap). No single tuning change helped the scratch CNN at a 6-epoch budget. The one test evaluation confirms the ranking (test macro-F1 0.989 against 0.956). See RESULTS.md |
| Results notebook | **Added 2026-12-12**: `notebooks/results_walkthrough.ipynb` reads only committed result files, trains nothing, and runs end-to-end in about 10 s on the laptop CPU. Committed with its outputs; `tests/test_results_notebook.py` executes it on every test run. It displays the saved test results and never evaluates the test split again |
| Slide deck | **Built 2026-12-12**: `docs/presentation/drone_rf_deck.pptx`, 21 slides (a "what we would do next" slide and the motivation line were added 2026-12-12, a full tuning-runs table 2026-12-14) in the "Lecture Light" look the team picked, made by `python -m drone_rf.cli deck` from PRESENTATION_NOTES.md and `artifacts/figures/`. `tests/test_deck.py` checks slide count, layouts, speaker notes, and that every number on a slide is in the notes file. Example spectrograms (slides 1–4) and spoken text for every slide added 2026-12-12; slide 18 shows the real demo command (`python -m drone_rf.cli demo`). Still open: speaker names ([technical/presentation_deck.md](technical/presentation_deck.md)) |
| Trained models published | **Done 2026-12-12**: GitHub Release [`models-v1`](https://github.com/alexfreund381/drone-rf-spectrogram-classifier/releases/tag/models-v1) holds the C1b and C1 checkpoints (unchanged Colab `best.pt` files) and three test-split demo images; `python -m drone_rf.cli download-models` fetches them and checks SHA-256 (VERIFIED, [technical/release_and_demo.md](technical/release_and_demo.md)) |
| Live demo | **Ready to rehearse 2026-12-12**: `python -m drone_rf.cli demo` classifies the three demo images with C1b (3 of 3 correct; scores equal the saved test predictions). Also run on a teammate's Windows laptop (CPU) on 2026-12-12: 3 of 3 correct, about 20–40 ms per image ([presentation/LIVE_DEMO.md](presentation/LIVE_DEMO.md)). Presentation view `demo --show --step` added 2026-12-15: draws each spectrogram in the terminal (the original PNG inline in Ghostty/kitty/iTerm2/WezTerm, a half-block preview elsewhere; `--open` opens the original in the image viewer) and reveals the answer on Enter; default output unchanged. 2026-12-15 fix: Rex detected as a kitty-graphics terminal, `--graphics {auto,kitty,iterm,blocks}` override, each `--step` screen fits the window height (no scrolling) |
| CI workflow | `.github/workflows/ci.yml`; passing on GitHub for the recent commits (checked 2026-12-12) |
| Presentation length, grading rubric beyond the assignment steps | UNKNOWN — not in the assignment text we have |

---

## 3. Assignment requirements and where each will be satisfied

Source: the assignment text on Canvas (copied by the team on 2026-12-01). The project steps it lists
are our requirement list. No separate grading rubric has been given to us; do not invent one.

**Dataset criteria** (all met when the dataset was approved): not a heavily used benchmark; at least
100 images per class, about 5,000 in total being ideal (more is fine, sample it down); some challenge
but enough signal to classify; solves a problem someone cares about.

| # | Assignment step | How we satisfy it | Evidence location | Status |
|---|---|---|---|---|
| 0 | Dataset approved and described (≥100 per class, ~5,000 preferred) | 8,562 drone and 3,942 background source samples; working sample of 10,407 images; professor approved | `docs/DATASET_AUDIT.md`, §4.9 | Done (VERIFIED) |
| 1 | Split data into train/dev/test | Group-safe frozen split, all SNR copies of a sample in one split ("dev" = our validation split) | `docs/SPLIT_PROTOCOL.md` | Done |
| 2 | Build the first model from scratch | `ScratchCNN`, runs A1 and C1 | `docs/RESULTS.md` | Done (validation results) |
| 3 | Build a model from a pre-trained model; estimate a good number of fine-tuning epochs | ImageNet ResNet18, head-only stage then fine-tuning, early stopping on validation; B1 (clean images) and C1b (all SNR levels) | `docs/RESULTS.md` ("Choosing the fine-tuning length", Table 4) | Done (validation results) |
| 4a | Tune data transforms/augmentation, log how loss/accuracy changed | `augment` tuning set (crop, time/frequency masking, combined), one logged row per run | `configs/tuning/`, `docs/EXPERIMENTS.md`, RESULTS.md Table 5 | Done on Colab (T0–T4): no change beat the baseline |
| 4b | Tune training/optimisation hyperparameters, log the effect | `hparams` tuning set (learning rate, weight decay, batch size) | same | Done on Colab (T5–T8): no change beat the baseline |
| 4c | Analyse where the model makes errors | Per-SNR and per-family results, hidden-burst test (done for A1, B1, C1); error gallery by SNR and error kind (C1, C1b) | `docs/RESULTS.md`, `artifacts/figures/errors/` | Done for C1 and C1b; hidden-burst test for C1b and the control **not run** |
| 5 | Prototype submitted in a form agreed with the instructor | This repository (CLI + configs + docs), the Colab training notebook, the results notebook that runs end-to-end anywhere, and the two trained models on the GitHub Release `models-v1` | repo, `notebooks/`, release `models-v1` | Form not yet agreed with the instructor (PENDING) |
| 6 | Presented in class or as a video, each member presenting a part | Presentation notes; joint ownership so anyone can take any part | `docs/presentation/`, `docs/qa/`, `docs/presentation/drone_rf_deck.pptx` | Deck built 2026-12-12 from the notes, with validation and test results; demo tested on a teammate's laptop 2026-12-12; speaker split still open |

AI assistance is permitted (Level 5), but every team member must be able to explain the code and the
choices. That is why the Q&A and presentation documents exist.

---

## 4. Dataset

### 4.1 Source

| | |
|---|---|
| Title | *Drone RF Emissions in Spectrograms* |
| Zenodo record | https://zenodo.org/records/21428081 |
| DOI | https://doi.org/10.5281/zenodo.21428081 |
| Archive (direct download) | https://zenodo.org/records/21428081/files/LocalisingDroneRFEmissionsInSpectrograms.tar?download=1 |
| Dataset README | https://zenodo.org/records/21428081/files/README.md?download=1 |
| Authors' code | https://github.com/juliankraft/LocalisingDroneRFEmissionsInSpectrograms |
| Paper | Glüge, Kraft, Schüpbach, Nyfeler — *Localising Drone RF Emissions in Spectrograms: Automatic Annotation and Noise-Robust Object Detection*, NCTA 2026. No paper DOI confirmed; cite the dataset DOI. |
| Dataset creators (Zenodo) | Julian Kraft; Stefan Glüge (Zurich University of Applied Sciences); Christof Schüpbach; Matthias Nyfeler |
| License | CC BY 4.0 (attribution required) |
| Published | 2026-07-18; single version on Zenodo |

### 4.2 Facts we verified on 2026-11-10

Method: Zenodo REST API (`/api/records/21428081`), the downloaded README, and two HTTP range
requests that fetched only the **first 2 MB** and **last 1 MB** of the archive. Nothing else was
downloaded.

| Fact | Value | How verified |
|---|---|---|
| Archive size | 101,077,473,280 bytes (101.1 GB / 94.1 GiB) | Zenodo API, and `Content-Range` header |
| Archive MD5 (published) | `0e9e7f813de8d3816e6293bf37c3a8c6` | Zenodo API. We have **not** hashed the file ourselves. |
| Other files in record | `README.md` (4,266 B), `LICENSE` (18,656 B) | Zenodo API |
| Server supports byte ranges | Yes (`206 Partial Content`, `accept-ranges: bytes`) | Range request |
| Archive format | Uncompressed POSIX `ustar` TAR | Parsed headers in first 2 MB |
| Top-level folder | `LocalisingDroneRFEmissionsInSpectrograms/` with `images/` then `labels/` | Head and tail headers |
| Image filename pattern | `IQdata_sample<N>_<tag>_snr<S>db.png`, e.g. `IQdata_sample3693_target1_snr-2db.png` | 7 image headers |
| Label filename pattern | Same stem, `.txt`, under `labels/` | 1,241 label headers in the tail |
| Member order | Shuffled (not sorted by sample, class, or SNR) | Head and tail |
| Images come first, labels are at the end | The last 1 MiB contains only label files | Tail probe |
| PNG size on disk | 291–316 KB each in the 7 we saw | Head headers |
| Label row format | `class_id x_center y_center width height`, 6 decimals, e.g. `1 0.233398 0.098633 0.019531 0.142578` | Tail contents |
| `labnoise` files also have SNR variants | e.g. `IQdata_sample10880_labnoise_snr-30db.png` | Head header |
| **Some drone-tagged label files are empty** | In the tail sample: 35 of 831 `target*` labels were empty (23 `target0`, 8 `target3`, 3 `target1`, 1 `target5`). All 410 `labnoise` labels were empty. | Tail contents |
| Authors' task | YOLOv8s object detection, 5-fold CV | Authors' repo |

The empty drone-tagged labels matter: a filename tag alone is not a reliable label. This is exactly
why §4.6 quarantines `target*` images with zero boxes instead of calling them positive or negative.

### 4.3 Claims from the authors we have not checked

| Claim (CLAIMED) | Source |
|---|---|
| Images are 640×640, 8-bit grayscale PNG log-power spectrograms | README |
| Drone systems recorded in an anechoic chamber; background recorded in a public university building | README, Zenodo |
| Boxes were generated automatically by energy-based segmentation, with no manual labelling | README |
| 26 AWGN versions from −30 dB to +20 dB in 2 dB steps; noise was added to the IQ signal before the spectrogram was computed | README |
| Every image has a label file with the same stem | README |
| Tag → system: `target0` DJI, `target1` FutabaT14, `target2` FutabaT7, `target3` Graupner, `target4` Turnigy, `target5` Taranis, `labnoise` Wi-Fi/Bluetooth | README |
| YOLOv8s reaches mAP50 ≈ 0.95 on clean data | README. Not comparable to our accuracy/F1. |

### 4.4 Measured counts and remaining unknowns

The estimates originally in this section have been replaced by measurements. Full tables are in
[DATASET_AUDIT.md](DATASET_AUDIT.md).

| Item | Value | Label |
|---|---|---|
| Label files | 333,164 | VERIFIED |
| Source samples | 12,814, each at exactly 26 SNR levels | VERIFIED |
| Usable source samples | 8,562 `drone_rf`, 3,942 `background_rf` | VERIFIED |
| Quarantined | 310 drone-tagged samples with no boxes (215 of them DJI) | VERIFIED |
| Sample IDs unique across tags | Yes; contiguous 0–12,813, one block per tag | VERIFIED |
| Labels identical across a sample's SNR versions | Yes, for every sample | VERIFIED |
| Separate noise-free ("pristine") files | None in the label set | VERIFIED |
| Image format | 640×640, 8-bit grayscale PNG | VERIFIED on the 10,407-image pilot sample; CLAIMED for the rest |
| Neighbouring sample IDs independent? | Evidence says no (box counts of neighbours are correlated) | VERIFIED correlation; interpretation is ours |
| Number of independent recording sessions | No session identifier exists | UNKNOWN |
| Image axis orientation, sample rate, bandwidth | Not in the README; do not label plot axes until the paper confirms | UNKNOWN |
| What "SNR" means for a `labnoise` image | | UNKNOWN |
| Full-archive MD5 | Not checked; archive not downloaded | — |

### 4.5 How we get the data (ingestion strategy)

The archive is one 101 GB uncompressed TAR and cannot be downloaded per class. Three routes are
implemented; details and exact commands are in [DOWNLOAD_AND_STORAGE.md](DOWNLOAD_AND_STORAGE.md).

| Route | Download | Gives | State |
|---|---|---|---|
| 1. Label index from the archive tail (`index-labels`) | 285 MB | Manifest, audit, split for all 333,164 images | **Done** |
| 2. Partial image sample by byte range (`fetch-regions`) | 3.2 GB so far | 10,407 images spread over all tags and SNR levels | **Done (pilot)**; can be extended with another `--phase` |
| 3. Full archive, MD5 check, selective extraction (`md5`, `audit`, `extract`) | 101 GB, roughly 9–10 hours at the ~3 MB/s we measured | Any chosen subset; archive checksum | Not done; tested on a fixture archive only |

The split was frozen from label metadata before any image was downloaded, so the choice of images
could not be influenced by how they look.

**Safety rules for extraction.** Never `tar.extractall`. Reject absolute paths, `..`, symlinks,
hardlinks, device files, and duplicate member names; cap member size; write only inside the output
directory.

**Never commit dataset images or the archive to git.** `data/` is git-ignored.

**Fallback.** A related Kaggle dataset
(https://www.kaggle.com/datasets/sgluege/noisy-drone-rf-signal-classification-v2) exists. It is a
different representation and task and would need its own audit and its own professor approval. We do
not switch to it silently.

### 4.6 Labeling rules

| Filename tag | Label file | Binary label |
|---|---|---|
| `target0`–`target5` | ≥1 valid box, all with the class ID matching the tag | `1` drone_rf |
| `labnoise` | empty | `0` background_rf |
| `target*` | empty | **quarantine** `target_zero_boxes` |
| `labnoise` | has boxes | **quarantine** `background_has_boxes` |
| `target*` | box class differs from tag, or mixed classes | **quarantine** `class_mismatch` |
| any | missing label, missing image, unparseable row, coordinates outside [0,1], non-positive width/height | **quarantine** with reason |

Quarantined images are counted and reported, never silently dropped and never used as negatives.

Settled by the audit: label files are identical across all 26 SNR versions of every sample, so
per-image and per-sample labeling give the same result. A drone image keeps the label `drone_rf`
even at SNR levels where the burst is buried in noise.

The labels are automatic annotations, not hand-verified ground truth. We will visually audit a small
stratified sample and say so in the report.

### 4.7 Manifest schema

One row per image, stored as CSV (Parquet if size requires).

| Column | Type | Notes |
|---|---|---|
| `image_member` / `label_member` | str | path in TAR or on disk |
| `filename_stem` | str | |
| `class_tag` | str | `target0`…`target5`, `labnoise` |
| `radio_system` | str | DJI, FutabaT14, … , WiFi/Bluetooth background |
| `source_sample_id` | int | `<N>` from the filename |
| `original_recording_id` | str, nullable | null unless provenance is recovered |
| `snr_db` | int, nullable | null if a pristine variant exists |
| `n_valid_boxes` | int | |
| `box_class_ids` | str | e.g. `1;1;1` |
| `binary_label` | `1` / `0` / `quarantine` | |
| `quarantine_reason` | str, nullable | |
| `split_group_id` | str | key that keeps related images together |
| `split` | `train` / `val` / `test` | assigned once per group |
| `sha256` | str, nullable | of extracted image |
| `image_width`, `image_height` | int, nullable | measured after extraction |

### 4.8 Split protocol

**The core rule:** all 26 SNR versions of one source sample go to the same split. They are the same
recording with different noise added. Putting one in train and another in test would let the model
"recognize" test images it has effectively already seen.

- Split unit: `split_group_id` = class tag + block of 20 consecutive sample IDs. The dataset has no
  recording identifier, and the audit found neighbouring IDs to be related, so neighbours stay
  together. The frozen split and its sizes are in [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md).
- Ratio about 70 / 15 / 15 by groups, stratified by class tag. Fixed seed. The split file gets a
  content hash that every run records.
- The test set is used once, at the end. It never influences model choice, hyperparameters,
  normalization statistics, or the decision threshold.
- The authors' folds group by sample ID across noise levels, which is correct at sample level, but
  they do not address recording-level grouping. We build our own split.

### 4.9 Sampling plan

We do not need 333,164 images. The current working set is the pilot sample of 10,407 images
(`artifacts/audit/pilot_sample_*.csv`):

| Split | Class | Images | Source samples | Groups |
|---|---|---|---|---|
| train | background_rf | 2,273 | 1,551 | 138 |
| train | drone_rf | 4,922 | 3,380 | 311 |
| val | background_rf | 528 | 355 | 30 |
| val | drone_rf | 1,143 | 779 | 68 |
| test | background_rf | 475 | 323 | 30 |
| test | drone_rf | 1,066 | 719 | 68 |

- It covers 7,107 distinct source samples, on average 1.5 images each, at arbitrary SNR levels.
- Its tag mix matches the full dataset to within 0.2 percentage points per tag, and each SNR level has
  366–448 images.
- Baseline runs (A1, A2, B1) train on its SNR 10–20 dB images (1,616 training images). Robustness
  runs (C1) train on all of its SNR levels (7,195 training images).
- Per-SNR evaluation has only 50–84 images per SNR level in validation and in test, so single-SNR
  points will be noisy. Extending the sample (another `fetch-regions --phase`) or downloading the
  full archive would tighten them.

Every table reports "independent source samples" and "images" separately. We never present 26 noise
copies as 26 observations.

### 4.10 The confound everyone must be able to explain

Drone signals were recorded in an anechoic chamber. Background was recorded in a university building.
So "drone vs. background" is tangled with "chamber vs. building". A model could score very high by
learning the recording environment (noise floor, gain, artifacts) rather than drone signal structure.
We cannot remove this; we can measure how bad it is:

1. Simple baselines (mean brightness, row/column energy profile + logistic regression). If these
   match the CNN, the task is trivially separable.
2. Class-wise image statistics (histograms, mean images, border/edge artifacts).
3. Performance vs. SNR. At very low SNR the added noise swamps both classes, so remaining accuracy
   hints at what cue the model uses.
4. Where feasible, masking the annotated boxes in drone images: if the model still says "drone",
   it is not looking at the bursts.

Results go in `docs/CONFOUNDS_AND_LIMITATIONS.md`.

---

## 5. Architecture

### 5.1 Pipeline

```mermaid
flowchart TD
    Z[Zenodo TAR, 101 GB] -->|range request: labels only| IDX[Label index]
    Z -->|full download + MD5| TAR[Local TAR]
    IDX --> MAN[Manifest: one row per image, labels + quarantine]
    MAN --> SPL[Frozen group-safe split + hash]
    SPL --> SEL[Subset selection]
    TAR --> EXT[Safe selective extraction]
    SEL --> EXT
    EXT --> DS[Dataset / DataLoader: grayscale, resize, normalize]
    DS --> TR[Training loop]
    M1[Scratch CNN] --> TR
    M2[Pretrained ResNet18] --> TR
    TR --> CK[Checkpoints + per-epoch logs]
    CK --> EV[Evaluation: metrics, per-SNR, per-group, errors]
    BL[Baselines: majority, energy] --> EV
    EV --> FIG[Figures + results tables]
    FIG --> DOC[Report, Q&A, presentation]
    SYN[Synthetic fixture generator] -.tests only.-> MAN
    SYN -.tests only.-> DS
```

### 5.2 Modules (`src/drone_rf/`)

| Module | Responsibility | Key inputs → outputs |
|---|---|---|
| `sources.py` | Official URLs, checksum, tag→system table, access date | constants → `source-info` output |
| `annotations.py` | Parse and validate YOLO label text | text → list of boxes or a quarantine reason |
| `manifest.py` | Parse filenames, pair images with labels, apply labeling rules | names + label contents → manifest table |
| `archive.py` | TAR header walking (local file and HTTP range), inventory, safe selective extraction, MD5 | TAR → index / extracted files |
| `splits.py` | Group keys, stratified deterministic split, leak assertions, split hash, subset selection | manifest → `splits.csv` |
| `synthetic.py` | Generate fake spectrogram PNGs + labels with realistic names | seed → fixture directory |
| `preprocessing.py` | Grayscale → float tensor, resize, normalization, augmentations | PIL image → tensor |
| `dataset.py` | Lazy `torch.utils.data.Dataset` reading from the split file | split CSV → `(tensor, label, metadata)` |
| `models.py` | `ScratchCNN`, `build_resnet18(pretrained=…)`, parameter counting | config → `nn.Module` |
| `tuning.py` | Run a named set of configs in sequence; one logged row per run (finished / crashed / interrupted) | `configs/tuning/sets.yaml` → `docs/EXPERIMENTS.md` rows |
| `error_gallery.py` | Misclassified validation images grouped by SNR level and error kind, with counts | `predictions_val.csv` → `artifacts/figures/errors/` |
| `final_eval.py` | Guards and tables for the one test evaluation: the choice must be recorded in EXPERIMENTS.md, a run is never evaluated twice, overall and per-SNR tables with denominators | `docs/EXPERIMENTS.md`, `metrics_test.json` → tables |
| `baselines.py` | Majority class; energy/brightness features + logistic regression | images → predictions |
| `train.py` | Train/validate loop, early stopping, checkpoints with metadata | config → run directory |
| `evaluate.py` | Metrics, confusion matrix, per-SNR and per-family slices, group aggregation, group bootstrap | checkpoint + split → metrics JSON |
| `experiments.py` | Config loading, run registry, comparison table | `runs/` → table |
| `visualization.py` | Galleries, training curves, SNR plots, error examples | logs → PNG figures |
| `confounds.py` | Brightness-by-class table; hidden-burst test | checkpoint + boxes → JSON/CSV |
| `infer.py` | Predict one prepared spectrogram | image + checkpoint → class scores |
| `release.py` | Download the final checkpoints and demo images from the GitHub Release, SHA-256 checked | release `models-v1` → `runs/models-v1/`, `data/demo/` |
| `demo.py` | Classroom demo: readable per-image output for a few spectrograms | checkpoint + PNGs → terminal |
| `demo_view.py` | Opt-in presentation view of the demo (`--show`): spectrogram drawn in the terminal, coloured verdict | checkpoint + PNGs → terminal |
| `deck.py` | Build the PowerPoint deck: theme, master, named layouts, one function per slide, speaker notes from the notes file | `PRESENTATION_NOTES.md` + `artifacts/figures/` → `docs/presentation/drone_rf_deck.pptx` |
| `cli.py` | One entry point for everything | subcommands below |

`synthetic.py`, `baselines.py`, `confounds.py`, `tuning.py`, `error_gallery.py`, `final_eval.py`, `deck.py`, `release.py`, `demo.py` and `demo_view.py` are additions to the
originally suggested tree, and `cli_train.py` holds the training-related subcommands so `cli.py` stays
readable.

Design rules:
- The network only ever sees pixels. Filename, tag, SNR, and box count travel as metadata for
  analysis and are never model inputs.
- No class-specific preprocessing.
- Each stage writes a file the next stage reads (manifest → split → extracted set → run directory),
  so any stage can be rerun and inspected on its own.

### 5.3 Command-line interface (implemented)

```
python -m drone_rf.cli source-info
python -m drone_rf.cli make-synthetic-fixture --output data/fixtures [--edge-cases] [--tar fixture.tar]
python -m drone_rf.cli index-labels --out data/manifest/manifest.csv --boxes-out data/manifest/label_text.csv --summary-dir artifacts/audit
python -m drone_rf.cli audit (--archive <file.tar> | --dataset-dir <dir>) --out <manifest.csv> --summary-dir <dir>
python -m drone_rf.cli split --manifest data/manifest/manifest.csv --out data/manifest/splits.csv --seed 42 --block-size 20
python -m drone_rf.cli fetch-regions --output data/selected --regions 12 --region-mb 256 --image-region-end 100792909312 --splits data/manifest/splits.csv
python -m drone_rf.cli extract --archive <file.tar> --splits <splits.csv> --output data/selected
python -m drone_rf.cli md5 --archive <file.tar>
python -m drone_rf.cli model-summary
python -m drone_rf.cli baselines --config configs/binary_cnn.yaml --split val
python -m drone_rf.cli train --config configs/binary_cnn.yaml
python -m drone_rf.cli train --config configs/resnet18.yaml
python -m drone_rf.cli evaluate --checkpoint runs/<run>/best.pt --split val [--all-snr] [--name <suffix>]
python -m drone_rf.cli confound-check --checkpoint runs/<run>/best.pt --split val [--all-snr]
python -m drone_rf.cli compare --runs runs --split val --out artifacts/results/compare_val.csv
python -m drone_rf.cli figures --runs runs --split val --image-dir data/selected
python -m drone_rf.cli infer --checkpoint runs/<run>/best.pt --image <spectrogram.png>
python -m drone_rf.cli download-models [--out runs/models-v1] [--images-out data/demo] [--no-demo-images]
python -m drone_rf.cli demo [--checkpoint runs/models-v1/c1b_resnet18_all_snr.pt] [--images data/demo] [--show [--step] [--open] [--graphics {auto,kitty,iterm,blocks}] [--blocks]]
python -m drone_rf.cli tune --set augment [--set hparams] [--skip-existing] [--dry-run] [--copy-to <dir>]
python -m drone_rf.cli error-gallery --run runs/<run> [--name val] [--out artifacts/figures/errors]
python -m drone_rf.cli deck [--out docs/presentation/drone_rf_deck.pptx] [--root .]
```

Every command has `--help`. Run on real data so far: `source-info`, `index-labels`, `split`,
`fetch-regions`, `model-summary`, `baselines`, `train`, `evaluate`, `confound-check`, `compare`,
`figures` (see RESULTS.md), and, on a Colab GPU on 2026-12-03, `tune` (all of the `models`, `augment`
and `hparams` sets) and `error-gallery` (C1 and C1b); `figures` was also run on the copied Colab
metrics for the confusion matrices and SNR plots. `download-models`, `demo` and `infer` were run on the
released checkpoints on 2026-12-12. The archive commands (`audit`, `extract`, `md5`) have only been
run on synthetic fixtures by the tests. `deck` reads only committed
files (the notes file and `artifacts/figures/`); it was run on 2026-12-12 to build the committed deck.

### 5.4 Models

**Model A — ScratchCNN (random initialization).**
Input `[1, 224, 224]`. Four stages of `Conv3×3 → BatchNorm → ReLU → MaxPool2`, channel widths
32 → 64 → 128 → 256, then global average pooling, dropout, and a linear layer to 2 logits. Feature
map sizes 112 → 56 → 28 → 14. 388,834 parameters (output of `model-summary`).

**Model B — ResNet18 (ImageNet weights).**
`torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)`. The grayscale image is copied into
three channels and normalized with ImageNet statistics. The final layer is replaced with a 2-class
head (11,177,538 parameters; 1,026 trainable while the backbone is frozen). Stage 1: backbone
frozen, train the head. Stage 2: unfreeze and fine-tune at a lower learning
rate. Epoch count is chosen by early stopping on validation macro-F1. If the weights cannot be
downloaded, this model is reported as blocked; a randomly initialized ResNet18 is never called
"pretrained".

**Shared training setup.** AdamW, cross-entropy loss, fixed seeds, best checkpoint chosen by
validation macro-F1. Both models use the same split file and the same evaluation code.

### 5.5 What every run records

Config, seed, git commit, split-file hash, hardware, batch size, learning rate, scheduler, weight
decay, epochs, optimizer steps, per-epoch train/val loss, accuracy and macro-F1, wall time, transform
description, checkpoint path. Stored as JSONL inside `runs/<run_id>/`.

### 5.6 Environment

| | This machine (VERIFIED 2026-11-10) |
|---|---|
| OS | Windows 11 |
| Python | 3.13.5 |
| CPU / RAM | Intel Core Ultra 9 185H / 31.5 GB |
| GPU | Intel Arc integrated graphics only — **no CUDA GPU** |
| Free disk | 331 GB on C: |

Measured on this machine at 224×224, batch size 32 (2026-11-10, while a download was running):

| | Training speed | Evaluation speed |
|---|---|---|
| Scratch CNN | about 25–33 images/s | about 83 images/s |
| ResNet18 (all layers training) | about 15–21 images/s | about 58 images/s |
| PNG decode + resize | about 445 images/s | |

What that means for the planned runs: one epoch over the 1,616 high-SNR training images takes about
one minute for the scratch CNN and about a minute and a half for ResNet18. One epoch over all 7,195
training images takes about four minutes (scratch CNN) or six minutes (ResNet18). Epoch budgets in
`configs/` were set with these numbers. **Actual speed in the first real run (A1, 2026-11-11) was
slower: about 143 seconds per epoch, roughly 11 images/s, 43 minutes for 18 epochs.** Plan on about
2.5 minutes per epoch for the scratch CNN on the high-SNR subset, and several times that for ResNet18
or all-SNR training. Run times are recorded in each run's `meta.json`.

The code runs unchanged on CUDA. If a teammate has an NVIDIA GPU, or we use Google Colab, larger
sweeps go there. Dependencies and minimum versions are in `pyproject.toml`; this machine uses
PyTorch 2.15.0 (CPU build).

### 5.7 Repository layout

```
README.md  CLAUDE.md  pyproject.toml  .gitignore
.github/workflows/ci.yml
configs/        smoke.yaml  binary_cnn.yaml  binary_cnn_aug.yaml  resnet18.yaml
                noise_robustness.yaml  noise_robustness_resnet18.yaml
                tuning/         sets.yaml and t0_baseline.yaml ... t8_batch_64.yaml
src/drone_rf/   (modules in §5.2)
tests/          (see §6)
notebooks/      train_on_colab.ipynb (outputs cleared; checked statically by tests/test_notebook.py)
docs/           PROJECT_PLAN.md  DOCUMENTATION_GUIDE.md
                technical/      one page per module or pipeline stage
                qa/             conceptual questions and answers
                presentation/   slide-by-slide notes and the deck built from them (drone_rf_deck.pptx)
                DATASET_AUDIT.md  SPLIT_PROTOCOL.md  DOWNLOAD_AND_STORAGE.md
                CONFOUNDS_AND_LIMITATIONS.md  RESULTS.md  EXPERIMENTS.md
artifacts/      small generated tables and figures (committed); results/ (comparison tables, tuning_log.csv),
                figures/ (val_*, errors/<run>_val/ galleries), runs_colab/<run>/ (config, meta, epochs,
                validation metrics and predictions of the Colab runs; no checkpoints)
data/ runs/ checkpoints/   (git-ignored)
```

There is no written report (`REPORT.md`): the assignment asks for a prototype and a presentation.
If the instructor asks for a written report, it will be assembled from RESULTS.md, EXPERIMENTS.md and
the presentation notes.

---

## 6. Testing strategy

### 6.1 Principles

1. **Tests never need the real dataset or the internet.** They run on tiny generated fake
   spectrograms. CI never downloads 101 GB or pretrained weights.
2. **Synthetic results prove the code runs, nothing more.** Any number from fixtures is labelled
   SYNTHETIC and never appears in results tables.
3. **The most important tests protect scientific validity**, not just crashes: no leakage across
   splits, correct labels, correct metric arithmetic, test set untouched.
4. **Every bug found on real data becomes a fixture case.** For example, the empty `target*` label
   files we already observed are a required test case.

### 6.2 Layers

| Layer | What | When it runs |
|---|---|---|
| Unit | Pure functions: filename parsing, label parsing, metric formulas | every commit, CI |
| Component | One module against a generated fixture: manifest building, TAR walking, dataset loading | every commit, CI |
| Smoke | Whole pipeline on a fixture: fixture → manifest → split → train 1–2 epochs on CPU → evaluate | every commit, CI |
| Integration (opt-in) | Needs network or real data: range request against Zenodo, real ResNet18 weights download, overfit 16–32 real images | manually, `pytest -m integration` |
| Real-data acceptance | Checks on the actual manifest and split (§6.5) | once per data change, results written to the audit docs |

### 6.3 Synthetic fixtures

A generator creates small grayscale PNGs with a noise floor, plus bright rectangles for "drone"
samples, with label files whose boxes match the rectangles. File names follow the real pattern. The
fixture deliberately includes the awkward cases:

- negative SNR (`snr-30db`), zero, positive;
- a `target*` image with an empty label file;
- a `labnoise` label containing a box;
- a box whose class ID does not match the tag; mixed class IDs in one file;
- coordinates outside [0,1], zero width, wrong column count, non-numeric text;
- an image with no label and a label with no image;
- an unexpected filename that does not match the pattern;
- a fixture TAR containing a `../` path, an absolute path, a symlink, and a duplicate member name.

### 6.4 Test matrix

| File | Must prove |
|---|---|
| `test_manifest.py` | Filename parsing for all tags and signed SNR; unknown names are reported, not crashed on; image/label pairing; every labeling rule in §4.6 including each quarantine reason |
| `test_annotation.py` | Valid rows parse to exact numbers; empty file = zero boxes; each kind of malformed row gives a specific reason |
| `test_archive.py` | Header walk matches Python `tarfile` on a fixture TAR; inventory without extraction; selective extraction writes only requested members; unsafe members rejected; duplicate members detected; range-reader works against a local fake range source |
| `test_splits.py` | **No group appears in two splits**; no sample's SNR variants straddle splits; same seed → identical file and hash; different seed → different split; every split has both classes; quarantined rows get no split |
| `test_dataset.py` | Tensor shape `[1,H,W]`, dtype float32, finite; normalization statistics computed from train rows only; validation/test transforms are deterministic; labels come from the manifest, not the path |
| `test_models.py` | Both models output `[batch, 2]`; gradients reach the first layer; frozen ResNet backbone really has `requires_grad=False`; scratch CNN has no pretrained weights; ResNet builds offline with `pretrained=False` |
| `test_train_smoke.py` | Loss is finite; loss falls on a learnable toy set; a tiny fixed batch can be overfit; checkpoint save → load gives identical predictions; run log contains all fields in §5.5 |
| `test_evaluation.py` | Hand-computed TP/FP/FN/TN example matches accuracy, precision, recall, F1, balanced accuracy, false-positive rate; class order of the confusion matrix is fixed; per-SNR denominators are correct; group aggregation counts each source sample once; bootstrap resamples groups, not images |
| `test_train_smoke.py` (baselines, CLI) | Majority baseline predicts the training majority; energy features; every subcommand has working `--help`; end-to-end fixture pipeline exits 0 |
| `test_augment.py` | Each augmentation keeps shape, range and label; masks are whole bands within bounds; the crop does not wrap around; flips/colour jitter cannot be configured; validation images are never augmented; every tuning config loads and changes one thing |
| `test_tuning.py` | One logged row per run with the right config diff and numbers from the run's own files; a crash is logged and the set continues; an interrupt is logged and stops the set; `--skip-existing` and `--copy-to`; the committed EXPERIMENTS.md accepts rows |
| `test_error_gallery.py` | Picks exactly the misclassified rows; counts per SNR add up to the confusion matrix; files and index written; test-split predictions refused |
| `test_notebook.py` | The Colab notebook is valid JSON with cleared outputs; every CLI command and option it calls exists; it checks the frozen split hash; the test split is named only in the marked section 6, which has a safety switch, an explicit run list, the recorded-choice guard, and one `evaluate --split test` call |
| `test_final_eval.py` | The committed EXPERIMENTS.md is PENDING so the guard refuses; the guard needs `RECORDED` and exactly the notebook's run list; a fixture run is evaluated once on its test split with `--all-snr`, its per-SNR denominators add up, a second evaluation is refused (SYNTHETIC data) |

### 6.5 Real-data acceptance checks (run when the data arrives)

| Check | Pass condition |
|---|---|
| Archive integrity | MD5 equals Zenodo's value (full download only) |
| Pairing | Count of images without labels and labels without images reported; expected 0 |
| SNR coverage | Each sample has the same set of SNR levels, or exceptions are listed |
| Sample ID uniqueness | No sample ID appears under two tags, or the group key includes the tag |
| Quarantine | Counts per reason reported; a random sample visually inspected |
| Image format | Width, height, mode measured on the extracted subset |
| Split leakage | Zero shared `split_group_id` between any two splits |
| Near-duplicate scan | Image hashes compared across splits for the high-SNR subset; matches investigated |
| Feasibility gate | ≥100 independent source samples per class in total, and both classes present in every split |
| Pipeline sanity | Scratch CNN overfits 16–32 fixed real images |
| Label sanity | With training labels shuffled, validation accuracy falls to about chance |

### 6.6 Tooling and CI

- `pytest -q` and `ruff check .` must pass before merging.
- GitHub Actions workflow: install CPU-only dependencies, generate fixtures, run ruff and pytest.
- Slow or networked tests are marked `integration` and excluded by default.
- One convenience command runs both on Windows: `.\make.ps1 verify`. Elsewhere run `ruff check .` and
  `pytest -q`.

---

## 7. Experiments and evaluation

### 7.1 Experiment matrix

| Run | Model | Training data | What changes | Config | Status |
|---|---|---|---|---|---|
| A0 | Majority, brightness and energy baselines | SNR 10–20 dB | reference point | `binary_cnn.yaml` via `baselines` | **done** (validation) |
| A1 | Scratch CNN | SNR 10–20 dB | no augmentation | `binary_cnn.yaml` | **done** (validation) |
| A2 | Scratch CNN | same as A1 | one augmentation bundle | `binary_cnn_aug.yaml` | superseded by T1–T4 (clean images leave no room to see an effect) |
| B1 | Pretrained ResNet18 | same as A1 | head training, then fine-tuning | `resnet18.yaml` | **done** (validation) |
| C1 | Scratch CNN | all SNR levels | noise robustness | `noise_robustness.yaml` | **done** (validation) |
| C1b | Pretrained ResNet18 | all SNR levels | noise robustness | `noise_robustness_resnet18.yaml` | **done** (validation, Colab 2026-12-03) |
| T0 | Scratch CNN | all SNR levels | C1's settings, fixed 6-epoch budget, no early stopping | `tuning/t0_baseline.yaml` | **done** (Colab) |
| T1–T4 | Scratch CNN | all SNR levels | augmentation: crop; masking along x; masking along y; all three | `tuning/t1…t4_*.yaml` (set `augment`) | **done** (Colab); none beat T0 |
| T5–T8 | Scratch CNN | all SNR levels | learning rate ×⅓ and ×3; weight decay ×100; batch size 64 | `tuning/t5…t8_*.yaml` (set `hparams`) | **done** (Colab); none beat T0 |
| C2 | Scratch CNN | all SNR levels | the best T1–T8 change, rerun at C1's full 10-epoch budget | to be written if wanted | not run; no change beat T0, so it is optional (T7 would be the candidate) |

Priority for what remains: the single test
evaluation (the final models are chosen); the hidden-burst test for C1b and its control are optional extras. The A0/A1 results show that high-SNR scores are
saturated by a trivial baseline, so tuning and model comparison use all SNR levels. Every row is
logged in [EXPERIMENTS.md](EXPERIMENTS.md); the expected run times are there.

All runs share one split file and one test set. Only one factor changes between compared runs.

**Augmentation policy.** Only transforms with a physical meaning for a spectrogram, on training
images only: small random crop with padding (a burst slightly earlier/later or on a neighbouring
channel), time masking and frequency masking (SpecAugment). Because the README does not say which
image axis is time, masks are tried along each image axis separately. Not used: 90° rotations and
axis flips (a flipped frequency axis swaps low and high frequencies; a flipped time axis plays the
recording backwards), colour jitter (the images are one-channel power maps), and brightness (gain)
changes in the tuning sets, because brightness is exactly the confound cue (§4.10) and changing it
would muddle the confound analysis. Pixel-domain Gaussian noise is **not** the same as RF noise added
to the IQ signal; if we try it we label it "pixel noise". The `AugmentConfig` class rejects any option
it does not know, so a flip cannot be switched on by a typo.

### 7.2 Evaluation protocol

After model selection on validation data, each chosen checkpoint is evaluated once on the test split.

- Accuracy, balanced accuracy, macro-F1; precision, recall, F1 per class; class supports.
- Confusion matrix with explicit order `[background_rf, drone_rf]`.
- Drone recall = TP / (TP + FN). Background false-positive rate = FP / (FP + TN).
- Per-SNR curve on the fixed test sources, with the denominator shown at each SNR.
- Per transmitter family recall inside the drone class, where counts allow.
- Results per image **and** aggregated per source sample.
- Confidence intervals by bootstrap over source groups, not over images.
- Error gallery (`error-gallery`): every misclassified validation image, grouped by SNR level and by
  error kind (false alarm = background called drone; missed drone = drone called background), with
  counts, source IDs and scores. Validation only; it refuses test-split predictions.
- Baseline comparison and the confound analyses from §4.10.

No claims of statistical significance from correlated SNR copies. No comparison to the paper's mAP.

---

## 8. Phases and acceptance criteria

| Phase | Work | State on 2026-12-06 |
|---|---|---|
| 0 Setup | Repo, plan, docs guide, environment facts, source probe | **Done** |
| 1 Data metadata | Parsers, synthetic fixtures, TAR/range tools, label index, manifest, audit | **Done**; `DATASET_AUDIT.md` has exact counts |
| 2 Splits and preprocessing | Group-safe split, image sample, transforms | **Done**: split frozen, 10,407 images on disk, spectrogram augmentations implemented. Preview gallery not made yet |
| 3 Scratch CNN | Model, dataset, training loop, metrics, A0 and A1 | **Done**: A0 and A1 run, validation results in RESULTS.md |
| 4 ResNet18 | Pretrained weights verified, two-stage fine-tune, B1 | **Done**: B1 run, validation results in RESULTS.md |
| 5 Robustness, tuning and analysis | C1, C1b, tuning sets, error gallery, confound analysis, test-set evaluation | **Mostly done**: C1, C1b, T0–T8 and the error galleries for C1 and C1b run (validation; Colab 2026-12-03); confound checks and SNR plots done for A1, B1, C1. **Not done:** the hidden-burst test for C1b, the hidden-burst control, the single test-set evaluation (model choice recorded 2026-12-08) |
| 6 Presentation and release (due 2026-12-15) | Q&A complete, slides built from notes, demo, submission in the agreed form | Q&A updated with the Colab results (not yet reviewed by a second person); presentation notes filled with validation and test results; **deck built from the notes on 2026-12-12** (`docs/presentation/drone_rf_deck.pptx`); models published and demo command ready 2026-12-12 (rehearsal PENDING); speaker split and some example-image figures still open |

The professor has approved the dataset and task (reported by the team on 2026-11-10).

---

## 9. Team and working agreements

Ownership is **joint**: there are no per-person workstreams. The assignment asks each group member
to present a part, so each person will present one section, but everyone must be able to explain
every part of the project, including code they did not write. The Q&A file is the shared study guide
for that. Who presents which section is decided when the slides are built.

**Working agreements**
- `main` always passes tests. Work on short branches; merge by pull request with one reviewer.
- A pull request is not done until its documentation is updated (see DOCUMENTATION_GUIDE.md §6).
- Never commit data, archives, checkpoints, or secrets.
- Never change the frozen split or touch the test set to improve a score.
- Any number in a document must be traceable to a file in `artifacts/` or `runs/`.
- Runs that are compared with each other are made on the same machine (CPU and GPU numbers differ
  slightly).

---

## 10. Risks and open decisions

| Risk / decision | Impact | Plan |
|---|---|---|
| Chamber-vs-building confound makes the task trivially easy | Results look impressive but mean little | Baselines and confound analysis; report honestly; SNR study and transmitter-family extension add substance |
| Recording-level provenance not recoverable | Possible leakage between neighbouring samples | Contiguous-block split; near-duplicate scan; state limitation |
| Empty labels on drone-tagged images | Label noise | 310 samples quarantined (16.8% of DJI samples); DJI is therefore somewhat under-represented |
| Thin bursts fade when resizing 640 → 224 | Lower accuracy than the data allows | Planned input-size ablation |
| Few images per SNR level in val/test (50–84) | Noisy per-SNR curves | Extend the image sample; report denominators and group-bootstrap intervals |
| No CUDA GPU on this machine | Slow training | 224×224 input, subset, Colab or a teammate's GPU |
| 101 GB download | About 9–10 hours at the measured speed | Label index and partial image sample are done; full download only if the team decides it is needed |
| Axis orientation and RF parameters not in README | Wrong plot labels or wrong explanations | Read the paper before stating them |
| Nine days to the deadline (2026-12-15) | Model choice recorded 2026-12-08; test evaluation done 2026-12-10; slides still to do | The Colab runs finished (all 11 within 30 minutes, 14:18–14:47 UTC in the tuning log); what remains is cheap: choose models, one test evaluation, build slides |
| Presentation length unknown | Slide count and who presents what | Ask the instructor; keep the notes modular |

---

## 11. Immediate next steps

1. Done: baselines, scratch CNN and pretrained ResNet18 on clean images; scratch CNN on all SNR levels
   (laptop); and on Colab on 2026-12-03 C1, C1b, the tuning sets T0–T8, the A0 baselines and the error
   galleries for C1 and C1b (RESULTS.md Tables 4–5 and "Error galleries"; EXPERIMENTS.md).
2. **Choose the final models (done 2026-12-08, team decision)**, using validation results only (RESULTS.md
   Table 4: C1b macro-F1 0.979, C1 0.961; none of the tuning changes beat the baseline). Since the
   assignment compares the two required models, the team chose both (C1 and C1b as trained on Colab).
   The decision is written in the marked block of [EXPERIMENTS.md](EXPERIMENTS.md) §2b (`Status:
   RECORDED`); it must be merged to `main` before the Colab session clones it.
3. **Evaluate the chosen models once on the test split** (**done 2026-12-10**; results in RESULTS.md
   "Test results" and slides 13–15 and 17; the steps below are kept as the record of how): open
   `notebooks/train_on_colab.ipynb`, run sections 1–3 (data and split check; no retraining, the
   checkpoints are on Drive), then section 6. It stops unless step 2 is recorded and
   `CONFIRM_TEST_SPLIT_IS_USED_ONCE` is set to `True`; it runs `evaluate --split test --all-snr` for each
   chosen run, and prints overall and per-SNR tables with denominators and group-bootstrap intervals.
   Bring `metrics_test.json`, `predictions_test.csv`, `test_evaluations.log` and the two CSVs per run back
   in a pull request; the results go into RESULTS.md and the presentation's slide 13/17 placeholders.
   Never re-tune afterwards.
4. Optional, if time allows and only on validation data: a full-length (10 epoch) rerun of T7 as C2,
   the hidden-burst test for C1b and its control (paint over same-sized patches away from the
   bursts), a second seed for C1 and C1b to check whether the C1b edge holds, and a look at the
   missed drones at −30 and −28 dB in the galleries.
5. Rehearse the live demo on the presenting laptop ([presentation/LIVE_DEMO.md](presentation/LIVE_DEMO.md)); have every Q&A entry
   reviewed by someone who did not write it.
6. Team decisions still open: the submission form to agree with the instructor (repository, notebook
   or both), the presentation length and who presents which section, whether to extend the image
   sample or try a larger input size.

---

## 12. References

- Kraft, J., Glüge, S., Schüpbach, C., Nyfeler, M. (2026). *Drone RF Emissions in Spectrograms* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21428081 (CC BY 4.0). Accessed 2026-11-10.
- Glüge, S., Kraft, J., Schüpbach, C., Nyfeler, M. (2026). *Localising Drone RF Emissions in Spectrograms: Automatic Annotation and Noise-Robust Object Detection.* NCTA 2026. (Bibliographic details to be confirmed from the published paper.)
- Authors' code: https://github.com/juliankraft/LocalisingDroneRFEmissionsInSpectrograms

# Model release, download and live demo

**Code:** `src/drone_rf/release.py` (`download-models`), `src/drone_rf/demo.py` (`demo`), both registered in
`src/drone_rf/cli_train.py`; `predict_loaded` in `src/drone_rf/infer.py`   **Tests:** `tests/test_release_and_demo.py`
**Owner:** whole team (joint ownership)

## Purpose

The trained models are part of the submission, but checkpoints must never be committed to git
(CLAUDE.md, `.gitignore`). So the two final checkpoints are published once as assets of the GitHub
Release [`models-v1`](https://github.com/alexfreund381/drone-rf-spectrogram-classifier/releases/tag/models-v1),
and one command puts them where the code expects them. A second command runs the classroom demo on
three prepared spectrograms. The step-by-step guide for the person giving the demo is
[../presentation/LIVE_DEMO.md](../presentation/LIVE_DEMO.md).

## Inputs and outputs

| | Format | Example |
|---|---|---|
| Input (`download-models`) | Release assets over HTTPS | `https://github.com/alexfreund381/drone-rf-spectrogram-classifier/releases/download/models-v1/c1b_resnet18_all_snr.pt` |
| Output (`download-models`) | Checkpoints in `runs/models-v1/`, demo PNGs in `data/demo/` (both git-ignored) | `runs/models-v1/c1b_resnet18_all_snr.pt` |
| Input (`demo`) | One checkpoint and PNG files or folders | default: `runs/models-v1/c1b_resnet18_all_snr.pt`, `data/demo/` |
| Output (`demo`) | Three lines per image plus a summary, printed to the terminal | see LIVE_DEMO.md |

## The release (made 2026-12-12)

| Asset | What | SHA-256 |
|---|---|---|
| `c1b_resnet18_all_snr.pt` | C1b, pretrained ResNet18, 45 MB | `e606aa7d…5ee54db6` |
| `c1_scratch_cnn_all_snr.pt` | C1, scratch CNN, 1.6 MB | `5d70cd77…99012fc9` |
| `IQdata_sample4058_target1_snr12db.png` | test image, drone, +12 dB | `cc461fd1…1130428d` |
| `IQdata_sample9382_labnoise_snr8db.png` | test image, background, +8 dB | `97b38e8a…488da769` |
| `IQdata_sample3217_target1_snr-30db.png` | test image, drone, −30 dB | `d69ef3d6…dabcf589` |

The full fingerprints are in `ASSETS` in `release.py` and in the release notes. The checkpoints are
the unchanged `best.pt` files of the Colab runs of 2026-12-03 (training commit `de6ba4b`, split
`ddfcbce03785a3af`), the same files the one test evaluation used. Before upload, each was loaded with
`load_checkpoint` and the three demo images were classified on a CPU; the scores matched the saved
Colab test predictions in `artifacts/runs_colab/<run>/predictions_test.csv` (VERIFIED 2026-12-12).

## How it works

**`download-models`.** For each asset in `ASSETS`:
1. If the file is already there and its SHA-256 matches, print `present` and skip it.
2. Otherwise download it to `<name>.part`, compute the SHA-256, and only if it matches rename it to
   the real name (`downloaded`). If it does not match, delete the `.part` file, print `refused: …`, and
   exit with code 1. A half-downloaded or swapped file therefore never sits under the real name.

`--no-demo-images` fetches only the checkpoints; `--out`, `--images-out`, `--repo` and `--tag` change
the defaults.

**`demo`.** Loads the checkpoint once (`load_checkpoint`, which never downloads weights), then for each
image calls `predict_loaded`, the same code path as `infer`: resize to the checkpoint's input size,
softmax, threshold 0.5 on the drone score. For each image it prints the file name, the true class and
SNR read from the file name, the model's answer with `correct`/`WRONG`, the time, and the drone score
as a number and an ASCII bar. A folder is expanded to its PNGs, with the three release images first in
the planned order (easy drone, background, hard case). The output is plain ASCII so it prints on any
Windows console.

## How to run it

```
python -m drone_rf.cli download-models
python -m drone_rf.cli demo
python -m drone_rf.cli demo --checkpoint runs/models-v1/c1_scratch_cnn_all_snr.pt
python -m drone_rf.cli demo --images <png file or folder>
```

Run on the development server on 2026-12-12 in a fresh folder: five `downloaded … sha256 ok` lines,
then `present` on a second run; `demo` printed three `correct` results in 11 s in total (output in
LIVE_DEMO.md).

## Design decisions

| Decision | Alternatives considered | Why we chose this |
|---|---|---|
| GitHub Release assets | Commit the `.pt` files; Git LFS; Google Drive link | Committing breaks the repository rule and bloats every clone; LFS needs setup for every grader and has bandwidth quotas; a Drive link can be changed or unshared silently. A release is public, fixed to a tag, and linked from the repository |
| Fixed SHA-256 for every asset in the code | Trust the download | Proves the grader runs exactly the files that were evaluated; catches cut-off downloads |
| Files go to `runs/models-v1/` and `data/demo/` | Inside `notebooks/` or the repository root | Both folders are already git-ignored, so the checkpoints cannot be committed by accident |
| Demo images on the release | Commit them; let each person fetch their own | Dataset images are never committed; fetching by byte range needs to know which images are test images. Three fixed images make every rehearsal identical |
| Test-split images for the demo | Training or validation images | A training image would show the model something it learned from; showing a test image is not tuning, and its prediction was already saved by the one evaluation |
| True class shown from the file name | Hide it | The audience needs the answer to judge the model; the file name is never given to the network |

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| No internet, or GitHub unreachable | `download-models` stops with the network error; nothing is left under a real file name |
| Checksum mismatch | `refused: …`, exit code 1, `.part` file deleted |
| Checkpoint or image missing when running `demo` | Prints what is missing and `run first: python -m drone_rf.cli download-models`; exit code 2 |
| A PNG whose name is not a dataset name | Classified as usual; the line says `true class unknown` instead of `correct`/`WRONG` |

## Tests

- A download is written, then skipped when present; a second call does not download again.
- A wrong checksum is refused and leaves neither the file nor a `.part` file behind.
- A corrupted existing file is replaced.
- Models go to the models folder, images to the demo folder; `--no-demo-images` skips images.
- The asset table has two models, 64-character fingerprints, and dataset-style demo image names.
- The output format: true class and SNR from the file name, `correct` / `WRONG` / unknown, the bar,
  plain ASCII; the summary counts only images with dataset names.
- Folder expansion puts the release images first in the planned order.
- `demo` runs end-to-end on a SYNTHETIC untrained checkpoint and the synthetic fixture images, and
  returns 2 with a hint when the checkpoint is missing.

All tests use fake downloads and generated images: no network and no real checkpoint.

## Known limitations

- Timings were measured on the development server, not on a team laptop (UNKNOWN until rehearsal).
- If the repository is renamed or the release deleted, the URLs break; `--repo` and `--tag` override
  them.
- Three images illustrate the model; they are not evidence of accuracy.
- Scores are uncalibrated softmax outputs (see [evaluation.md](evaluation.md)).

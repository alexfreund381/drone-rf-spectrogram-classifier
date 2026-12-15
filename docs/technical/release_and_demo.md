# Model release, download and live demo

**Code:** `src/drone_rf/release.py` (`download-models`), `src/drone_rf/demo.py` (`demo`), `src/drone_rf/demo_view.py` (`demo --show`), all registered in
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
| Output (`demo --show`) | One screen per image: the spectrogram drawn in the terminal, the file-name truth, then the coloured verdict and score bar | see LIVE_DEMO.md |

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

**`demo --show` (presentation view, added 2026-12-15).** Opt-in; without the flag the output above is
unchanged byte for byte (`demo.py` was not touched). `demo_view.py` clears the screen and prints, per
image: a title line, the spectrogram, the file name and the truth from the file name, then the model's
answer (green `correct`, red `WRONG`) and a coloured drone-score bar, with blank lines between sections.
`--step` waits for Enter before each image, before each answer and before the summary, so the presenter
can talk over the picture before the reveal. With `--step` each image and the summary start on a cleared
screen; without it everything is printed in one run and the terminal scrolls.

**Fit to the window height (2026-12-15).** One image screen is `TEXT_LINES` = 16 lines of text (blank and
title lines, the two caption lines, file name and truth, the "ask the model" prompt, the four answer
lines, blank lines and the next prompt) plus the picture, plus one line with `--open`. The picture may be
at most `shutil.get_terminal_size().lines - TEXT_LINES` rows tall, so with `--step` a screen never scrolls
and the presenter stays at the top. The clear escape is printed in front of the first line instead of
on its own line, so it adds no blank line. A test counts the rows of every screen for half blocks,
kitty and iTerm2 at 24, 30 and 50 rows. The size is read once, when the view starts.

The picture uses the Unicode upper half block `▀`: its foreground colour is one pixel and its background
colour the pixel below, so one character cell shows two pixel rows and a square image stays square
(a cell is about twice as tall as wide). Colours are the 24 greys of the 256-colour palette (codes
232–255), not 24-bit colour, because macOS Terminal.app does not support 24-bit colour; Windows
Terminal supports both. The image is shrunk with Pillow to at most 80 cells wide (terminal width minus
margins, from `shutil.get_terminal_size`); if it would be taller than the terminal allows it is drawn
narrower, down to 40 cells, and only then squashed. The small copy's contrast is stretched
(`ImageOps.autocontrast`, 1% cut-off) because the dataset images are mid-grey with faint bright
bursts; this copy is for the audience only and the model still gets the original pixels through
`predict_loaded`. When standard output is not a terminal, or the `NO_COLOR` environment variable is
set, there are no escape codes: the image is drawn with ASCII shade characters and the bar is the plain
`[###...]` bar.

Under the picture a caption gives its real size and what the model receives ("Terminal preview: about
50 x 50 pixels, contrast stretched. The model sees the 640 x 640 original, resized to 224 x 224
grayscale."; the numbers are read from the file, the window and the checkpoint's `data.size`).

**Inline images (added 2026-12-15).** In terminals that can draw real images the view sends the original
PNG file unchanged instead of the `▀` preview, sized to the same cell box (`fit_cells`).
`graphics_protocol` picks the escape from the environment (names compared without regard to case):
the kitty graphics protocol (PNG, `f=100`, base64 in 4096-byte chunks) when `TERM_PROGRAM` is `ghostty`
or `rex`, or `TERM` contains `kitty`, `ghostty` or `rex`; the iTerm2 inline-image escape
(`ESC ] 1337 ; File=…`) when `TERM_PROGRAM` is `iTerm.app` or `WezTerm`; none inside tmux or screen,
which do not pass the escapes on. Rex was added on 2026-12-15: on the presenter's Mac it reports
`TERM_PROGRAM=rex` with `TERM=xterm-256color`, so it got the half-block picture before. `--graphics
{auto,kitty,iterm,blocks}` overrides the guess (`auto` is the default; `--blocks` is the same as
`--graphics blocks`), so no environment variable has to be set by hand. When an inline image is used
the half-block picture is never printed. An inline picture keeps the PNG's shape: it gets narrower to fit
the height, and is not squashed like the half-block preview can be. After a kitty image the terminal leaves the
cursor on the picture's last row, so the caption follows on the next line with no blank line; on Rex the
server screen showed exactly the requested rows reserved. Before clearing the screen in kitty mode
the view deletes the previous image (`a=d`). The caption then reads "The original 640 x 640 PNG,
unchanged. The model sees it resized to 224 x 224 grayscale." `--blocks` forces the `▀` preview.
Tested by checking the bytes sent (tests decode the base64 back to the PNG) and, for Rex, by reading the
server's text screen during a real `--step` run; nobody has yet looked at the picture in a real Ghostty,
Rex or iTerm2 window from this code.

**`--open`** also opens each original PNG in the system image viewer when its screen comes up (`open`
on macOS, `os.startfile` on Windows, `xdg-open` on Linux). If no viewer can be started, the view prints
one line saying so and carries on.

## How to run it

```
python -m drone_rf.cli download-models
python -m drone_rf.cli demo
python -m drone_rf.cli demo --checkpoint runs/models-v1/c1_scratch_cnn_all_snr.pt
python -m drone_rf.cli demo --images <png file or folder>
python -m drone_rf.cli demo --show --step     # presentation view, Enter to advance
python -m drone_rf.cli demo --show --step --open     # also open each original PNG in the image viewer
python -m drone_rf.cli demo --show --step --graphics kitty   # force the kitty image (Ghostty, kitty, Rex)
python -m drone_rf.cli demo --show --graphics blocks   # never inline images (same as --blocks)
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
| Presentation view is opt-in (`--show`) | Replace the default output | The plain output is what LIVE_DEMO.md and the rehearsals recorded; keeping it identical means nothing already tested changes on the day |
| Half blocks in 256-colour grey | 24-bit colour; an image viewer window; a new library (e.g. `rich`) | Terminal.app shows 256 colours but not 24-bit; a separate window means switching apps in front of the class; Pillow is already a dependency, so no new install |
| Inline original PNG where the terminal supports it, with `--blocks` as an escape hatch | Half blocks everywhere | The audience asked to see the real image; in Ghostty/iTerm2 the original is the honest picture. Terminal.app has no image protocol, so half blocks stay the fallback |
| `--graphics` flag in addition to detection | Ask the presenter to set `TERM_PROGRAM` | Detection is a guess from environment variables (Rex was missed at first); a flag is easier to type on the day and shows up in `--help` |
| Size each screen to the window height | Fixed picture size; let the terminal scroll | A scroll moves the view away from the title and picture while the presenter talks |
| Contrast stretched in the terminal copy only | Show the raw greys | The raw images are mid-grey and the drone bursts barely show at 50 cells wide; the model input is unchanged, so no result depends on this |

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

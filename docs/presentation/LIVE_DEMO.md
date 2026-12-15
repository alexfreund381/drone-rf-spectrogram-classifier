# Live demo: setup and rehearsal (slide 18)

For whoever runs the demo on 2026-12-15. Follow it once on your own laptop **before** the day; the
rehearsal is what makes the live run safe. Everything here uses commands that ran on the development
server on 2026-12-12 (output pasted below). It was also run on a teammate's Windows laptop (CPU only) on 2026-12-12: `download-models` passed all five
fingerprint checks and `demo` gave 3 of 3 correct, about 20–40 ms per image after a 1.7 s model load.

## What the demo shows, in one sentence

The final pretrained ResNet18 (C1b) reads three spectrogram images it has never trained on (all three
are from the test split) and says, for each, whether drone RF is present, with a score, in about a
second or less per image on a CPU.

**What it does not show:** detection of a real drone in the room, other drone types, or anything
about location. The images are prepared spectrogram PNGs from the dataset, not live radio input.
Three images are an illustration, not evidence; the evidence is the test table on slides 13–15.

## One-time setup (about 10 minutes, needs internet)

From a terminal, in the folder where you want the project:

```
git clone https://github.com/alexfreund381/drone-rf-spectrogram-classifier
cd drone-rf-spectrogram-classifier
python -m venv .venv
.venv\Scripts\activate            # Windows;  on macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m drone_rf.cli download-models
```

`download-models` fetches five files from the GitHub Release
[`models-v1`](https://github.com/alexfreund381/drone-rf-spectrogram-classifier/releases/tag/models-v1)
and checks each one's SHA-256 fingerprint:

```
downloaded runs/models-v1/c1b_resnet18_all_snr.pt  sha256 ok
downloaded runs/models-v1/c1_scratch_cnn_all_snr.pt  sha256 ok
downloaded data/demo/IQdata_sample4058_target1_snr12db.png  sha256 ok
downloaded data/demo/IQdata_sample9382_labnoise_snr8db.png  sha256 ok
downloaded data/demo/IQdata_sample3217_target1_snr-30db.png  sha256 ok
```

About 47 MB in total (the ResNet18 file is 45 MB). Running it again prints `present` and downloads
nothing. `runs/` and `data/` are git-ignored, so nothing here can be committed by accident.

## The demo command

```
python -m drone_rf.cli demo
```

Output on the development server (2026-12-12, CPU only):

```
== pretrained ResNet18: classifying 3 spectrogram(s)

IQdata_sample4058_target1_snr12db.png   (file name says: DRONE RF, SNR +12 dB)
  model says: DRONE RF   correct   (974 ms)
  drone score 1.000 [##############################]

IQdata_sample9382_labnoise_snr8db.png   (file name says: BACKGROUND (Wi-Fi/Bluetooth), SNR +8 dB)
  model says: BACKGROUND (Wi-Fi/Bluetooth)   correct   (1494 ms)
  drone score 0.000 [..............................]

IQdata_sample3217_target1_snr-30db.png   (file name says: DRONE RF, SNR -30 dB)
  model says: DRONE RF   correct   (1179 ms)
  drone score 1.000 [##############################]

3 image(s); 3 of 3 match the class in the file name.
Model: pretrained ResNet18 from c1b_resnet18_all_snr.pt (loaded in 2.0 s; trained at commit de6ba4b, split ddfcbce03785a3af).
The model sees only the pixels; the file name is shown for comparison. Scores are uncalibrated.
```

The whole command took 11 s there, most of it starting Python and PyTorch. The same three images took
51–117 ms each when run inside the results notebook on the same server (section 13), so most of the
per-image time above is a cold start. Your laptop's time is UNKNOWN until you rehearse; write it down.

### Presentation view (recommended for the talk)

```
python -m drone_rf.cli demo --show --step
```

The same model, images and answers, shown one screen per image: the spectrogram is drawn in the
terminal in grey, then the file name and its true class, then (after Enter) the model's answer in
green (`correct`) or red (`WRONG`) and a yellow drone-score bar. With `--step` the program waits for
Enter before each image, before each answer and before the summary, so you can talk over the picture
first. **Use `--step` for the talk** (`demo --show --step`): only with it does each image get its own
screen. Without `--step` the program prints all images straight through, one under the other, and the
terminal scrolls down to the last one. Press Ctrl+C to stop at any time.

Each image screen is sized to the window height: the picture shrinks so the title, picture, caption,
file name, verdict and score bar all fit, and every image starts at the top of a cleared screen. The
summary gets its own screen too. Size the window *before* you start; the view reads the size when it
starts.

**Which picture you get depends on the terminal.** The model never sees any of these pictures: it reads
the 640 × 640 PNG and resizes it to 224 × 224 grayscale. Under each picture the view says which one is
shown:

| Terminal | Picture | Caption under it |
|---|---|---|
| Ghostty, kitty, Rex (kitty graphics protocol); iTerm2, WezTerm (iTerm2 inline images) | The original PNG, drawn at full quality inside the terminal | "The original 640 x 640 PNG, unchanged. The model sees it resized to 224 x 224 grayscale." |
| macOS Terminal.app, Windows Terminal, anything inside tmux | A small grey preview made of `▀` characters, contrast stretched | "Terminal preview: about 50 x 50 pixels, contrast stretched. The model sees the 640 x 640 original, resized to 224 x 224 grayscale." (the preview size depends on the window) |

Extra options:
- `--open` also opens each original PNG in the system image viewer (Preview on macOS) when its screen
  comes up, so you can put the real spectrogram next to the terminal. Each image opens a new
  window or tab. Close them after the demo.
- `--graphics {auto,kitty,iterm,blocks}` chooses the picture yourself, so you never need to set
  environment variables. `auto` (the default) guesses from the terminal. `kitty` sends the kitty
  image escape (Ghostty, kitty, Rex), `iterm` sends the iTerm2 one (iTerm2, WezTerm), and `blocks`
  draws the `▀` preview, which works in every terminal. Use `--graphics blocks` if the inline image
  does not show or is drawn in the wrong place.
- `--blocks` is the older spelling of `--graphics blocks` and still works.
- `--image-width N` sets the picture width in character cells (at least 12). On a big screen with the terminal zoomed in, run `python -m drone_rf.cli demo --show --step --image-width 30`. Without it the picture takes at most about half the window height.

**Rex.** Rex reports itself as `TERM_PROGRAM=rex` (check with `echo $TERM_PROGRAM $TERM`, which
prints `rex xterm-256color`). Older versions of the view did not know that name and fell back to
the `▀` preview; it is now detected as a kitty-graphics terminal, like Ghostty. If it still picks
the preview, run `python -m drone_rf.cli demo --show --step --graphics kitty`. On 2026-12-15 Rex on
the development server kept the right number of empty rows for the image and put the caption right
below it, and a 24-row window showed each whole image screen without scrolling. Only the text
screen could be checked there; how the picture looks on the Mac is UNKNOWN until you rehearse. One
earlier run (with `TERM_PROGRAM=ghostty` set by hand, no `--step`) showed a blocky picture first
and then the sharp one. The code never prints the `▀` preview when an inline image is used, so the
blocky picture was most likely an earlier run still on screen, or the terminal showing a low-quality
copy while the image loads. With `--step` every image screen starts cleared; if the blocky copy
still shows up briefly, that comes from the terminal, not the program.

**Rehearse in the exact terminal you will present from** (Rex, Ghostty, iTerm2 or Terminal.app). The
inline-image path was only tested here by checking the escape codes it prints and the screen rows
Rex reserves, not by looking at a real Ghostty, Rex or iTerm2 window. If the picture is missing or
garbled, rerun with `--graphics blocks`.

Tested on the development server on 2026-12-15 (CPU) on the three release images: 3 of 3 correct,
same scores as the plain output above. Not yet tried in macOS Terminal.app, Ghostty or iTerm2; rehearse it once in yours.

Rehearsal notes for the view:
- Make the terminal window at least about 80 columns wide and 40 rows tall *after* zooming the font;
  the picture fits itself to the window size read when the demo starts. If the window is small the
  picture gets smaller, not cut off.
- Terminal.app: Settings → Profiles → choose a **dark** profile (e.g. "Pro") for this view; the grey
  picture and the coloured verdict read better on a dark background. Use dark text on light for slides
  and the plain demo if you prefer.
- The picture's contrast is stretched for the audience; the model gets the original image. The −30 dB
  image looks like pure noise on purpose: say "you cannot see the drone here; let's ask the model".
- If colours look wrong or you see codes like `[38;5;...`, run the plain `demo` instead (or set
  `NO_COLOR=1`, which keeps the view's layout without colour).

**Optional second act (the hard case):** run the scratch CNN on the same images.

```
python -m drone_rf.cli demo --checkpoint runs/models-v1/c1_scratch_cnn_all_snr.pt
```

It scores the −30 dB drone at **0.542**, barely over the 0.5 line, where ResNet18 gives 1.000. That is
slide 15's message (ResNet18's lead is at the noisiest levels) on one image. Do not claim more from one
image than that.

## What to say while it runs

1. "These three images come from the test split; neither model trained on them."
2. Open `data/demo/IQdata_sample3217_target1_snr-30db.png` in an image viewer first: "This one is a
   drone at −30 dB. You cannot see it. Let's see what the model says."
3. After the output: "The file name gives the true answer for you; the network only got the pixels.
   The score is not a calibrated probability."

## The three demo images

Chosen on 2026-12-12 from the test-split images in a 50 MB byte range of the archive (fetched with
`fetch-regions`; 29 of its 166 images were test images). One easy drone, one easy background, and one
drone at −30 dB, the noise level where both models make most of their mistakes. Their scores here are
the same as in the saved Colab test predictions (`artifacts/runs_colab/<run>/predictions_test.csv`)
to at least four decimal places, so the laptop gives the same answers as the evaluation did
(VERIFIED 2026-12-12).

| Image | True class (from the file name) | C1b drone score | C1 drone score |
|---|---|---|---|
| `IQdata_sample4058_target1_snr12db.png` | drone, +12 dB | 1.000 | 1.000 |
| `IQdata_sample9382_labnoise_snr8db.png` | background, +8 dB | 0.000 | 0.000 |
| `IQdata_sample3217_target1_snr-30db.png` | drone, −30 dB | 1.000 | 0.542 |

They are dataset images (CC BY 4.0, Kraft et al. 2026, https://doi.org/10.5281/zenodo.21428081), so
they are attached to the release, never committed to git.

**Want other images?** Any dataset PNG works: `python -m drone_rf.cli demo --images <file or folder>`.
To get more without the 101 GB archive, fetch one small byte range. This exact command fetches the
50 MB range the three demo images came from (166 images):

```
python -m drone_rf.cli fetch-regions --output data/more_demo --regions 1 --phase 0.0416666667 --region-mb 48 --image-region-end 100792909312
```

Those images can come from any split. Only use test-split images for the demo (check the name in
`artifacts/runs_colab/c1b_resnet18_all_snr/predictions_test.csv`): a training image would show the
model something it has already seen.

## Rehearsal checklist (do it the day before, on the laptop you will present from)

- [ ] Setup done, `download-models` printed `sha256 ok` five times.
- [ ] `python -m drone_rf.cli demo` printed three `correct` lines; time it.
- [ ] `python -m drone_rf.cli demo --show --step` in the exact terminal, window and font size you will
  present with: the picture fits, the verdict is green, Enter advances, the screen does not scroll.
  If the picture misbehaves, add `--graphics blocks`; if Rex shows the `▀` preview, add
  `--graphics kitty`.
- [ ] Turn Wi-Fi **off** and run the demo again. It should work offline: `demo` downloads nothing,
  and the ResNet18 is rebuilt from the checkpoint file, not from the internet (`load_checkpoint`).
- [ ] Terminal font large enough to read from the back (zoom to about 20 pt), dark text on light
  background, the terminal already in the project folder with `.venv` active.
- [ ] Run the demo once just before the talk so Python's files are cached and the first run is fast.
- [ ] Backup open in a browser tab or Jupyter: `notebooks/results_walkthrough.ipynb`. If anything fails
  live, say so, switch to the notebook, and move on.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `not found: runs/models-v1/...` | Run `python -m drone_rf.cli download-models` (needs internet), from the repository root |
| `refused: ... SHA-256 ... does not match` | The download was cut off or changed. Run `download-models` again; if it repeats, tell the team |
| `ModuleNotFoundError: drone_rf` | The `.venv` is not active, or `pip install -e .` was not run |
| It is very slow | First run after a restart loads PyTorch from disk; run it once before the talk |
| Anything else | Switch to the backup notebook; do not debug in front of the class |

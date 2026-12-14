# Presentation deck builder

**Code:** `src/drone_rf/deck.py` (command `deck` in `src/drone_rf/cli.py`)   **Tests:** `tests/test_deck.py`
**Owner:** whole team (joint ownership)

## Purpose

Build the slide deck for the 2026-12-15 presentation, `docs/presentation/drone_rf_deck.pptx`, as a
native PowerPoint file. The slides open and edit normally in PowerPoint (real theme, slide master,
named layouts, native tables, a native chart, shapes and speaker notes). The deck is built from the
repository, so it cannot drift away from what the repository says: slide titles and speaker notes come
from `docs/presentation/PRESENTATION_NOTES.md`, and figures come from `artifacts/figures/`.

## Inputs and outputs

| | Format | Example |
|---|---|---|
| Input | Presentation notes (Markdown, one `## Slide <n>: <title>` block per slide) | `docs/presentation/PRESENTATION_NOTES.md` |
| Input | Figures made by `figures` and `error-gallery` | `artifacts/figures/val_all_snr_colab/snr_accuracy_val.png` |
| Output | 16:9 PowerPoint deck, 21 slides, about 0.5 MB | `docs/presentation/drone_rf_deck.pptx` |

## How it works

1. **Read the notes file.** `parse_notes` splits it into slide blocks keyed by slide number (`1` … `18`,
   including `12a`, `12b` and `17a`). Inside a block, each paragraph that starts with a bold label becomes a field
   (`remember`, `say`, `question`, `evidence`, `on_slide`, `visual`, `backup`), and `*Handoff:*` becomes
   the handoff sentence.
2. **Make the theme and master** ("Lecture Light", the look the team picked on 2026-12-12). The colour
   scheme (ink `#1B1F24`, blue `#1F5FAD`, vermillion `#D55E00`, orange `#E69F00`, green `#009E73`) and
   the font scheme (Calibri for headings and text) are written into the theme. The slide master holds
   the headline style (Calibri bold 30 pt), the body sizes and the short blue rule under the headline.
3. **Named layouts.** The master keeps nine layouts: Title Slide, Title and Content, Two Columns, Two
   Figures, Title Only, Table, Figure, Diagram and Closing. Each slide uses the layout that matches its
   content (`EXPECTED_LAYOUTS` in the code).
4. **Build each slide** with one function per slide (`s01_title` … `s18_demo`):
   - Tables (slides 3, 5, 12a, 13, and the four confusion matrices on slide 14) are native PowerPoint
     tables, not pictures. Rows with TEST numbers are tinted.
   - Diagrams (slides 2, 4, 6, 8, 9, 10, 11) are drawn with native shapes. The slide 9 grids are a real
     toy computation (an 8×8 pattern, a vertical-line filter, ReLU, 2×2 max pooling), not dataset images.
   - Slide 7's bar chart is a native PowerPoint chart made from the numbers in the notes file.
   - Figures (slides 12, 15, 16) are inserted at their native aspect ratio and scaled to fit, never
     cropped or stretched.
   - Every validation number sits next to a blue VALIDATION pill. Every test number has a vermillion
     "TEST · evaluated once 2026-12-10" pill or tint.
   - No footer bar and no slide numbers (team decision, 2026-12-12). Each slide's section name and evidence
     tag (for example "VALIDATION ONLY · docs/RESULTS.md Table 1") are in its speaker notes instead.
5. **Speaker notes** for each slide: the notes file's **Say** text verbatim, then "Remember:", "Likely
   question:", "Evidence:" and "Handoff:", then "Deck note:" lines from the builder (figure files, and
   anything the speaker should check). Slides without Say text get a marked line saying so, plus the
   notes file's "On the slide" bullets; no spoken text is invented.
6. **Headlines.** Titles come from the notes file. Three notes-file titles name a topic instead of
   stating the point (slides 14, 15 and 16). There the headline is the notes file's "one thing to remember"
   sentence, shortened for slide 16; the speaker notes give the notes-file title.

## Figures made for the deck

Most figures come from the training and evaluation commands. Six are made only for the deck, by
`python -m drone_rf.cli presentation-figures` (`src/drone_rf/presentation_figures.py`, tested in
`tests/test_presentation_figures.py`), into `artifacts/figures/presentation/`:

| File | Slide | Made from |
|---|---|---|
| `example_drone.png`, `example_background.png` | 1, 2 | Two clear +20 dB images from the image sample (samples 1335 and 10006) |
| `examples_by_tag.png` | 3 | One high-SNR image per source tag (stems fixed in the code) |
| `snr_strip.png` | 4 | Taranis sample 6894 at +20, +6, 0, −16 and −30 dB |
| `brightness_by_snr.png` | 8 | `artifacts/results/intensity_by_class_and_snr_train.csv` |
| `hidden_burst_by_snr.png` | 8 | `artifacts/results/masked_bursts_a1_scratch_cnn_val_all_snr.json` |

The four example figures need the image sample in `data/selected/`; without it the command skips them
and keeps the committed copies. They contain downscaled dataset images (400 px or smaller), credited on
the slides (Kraft et al. 2026, CC BY 4.0), like the error-gallery figures. The examples were chosen as
clear high-SNR images, not by how the models scored them.

## How to run it

From the repository root, with the `deck` extra installed (`pip install -e ".[deck]"`; `.[dev]` also
includes it):

```
python -m drone_rf.cli deck
deck written to docs/presentation/drone_rf_deck.pptx
```

`--out <file>` writes somewhere else; `--root <dir>` reads the notes file and figures from another
checkout. Rebuild the deck after any change to `PRESENTATION_NOTES.md` or the figures, and commit the
new `.pptx` with that change.

To check the layout without PowerPoint, convert to PDF with LibreOffice
(`soffice --headless --convert-to pdf docs/presentation/drone_rf_deck.pptx`) and look at every page.
LibreOffice substitutes Carlito for Calibri (same letter widths), so line breaks match PowerPoint
closely but not exactly.

## Design decisions

| Decision | Alternatives considered | Why we chose this |
|---|---|---|
| Build the deck with code (python-pptx) | Make it by hand in PowerPoint or Google Slides | The deck is rebuilt from the notes file, so slide titles, notes and numbers cannot drift from the repository; a test checks that every number on a slide also appears in the notes file |
| Native PowerPoint output with theme, master and named layouts | Slides as images, or a PDF | Teammates can edit text, move shapes, add their names and reorder slides in PowerPoint |
| "Lecture Light": white background, one blue accent, Calibri | Dark "Signal Dark", cream "Field Notes" (samples in the look research) | The matplotlib figures are white and need no frame on white; a lit classroom favours dark text on light; Calibri ships with Office on Windows and macOS, so nothing changes font on another laptop. Chosen by the team on 2026-12-12 |
| Only Office-safe fonts (Calibri, Consolas) | Aptos (Microsoft 365 default), Segoe UI | Aptos is a cloud font that older Office versions may lack; Segoe UI is Windows-only |
| Native tables for result tables and confusion matrices | The matplotlib confusion-matrix PNGs | Larger, sharper text on a projector, and the numbers are checked against the notes file; the PNGs stay the source the notes file names |
| Dashed "Figure to add" frames where the notes file says TO CREATE (slides 3 and 4) | Leave the space out, or invent a stand-in | The missing figures need the extracted image subset, which is not in git; a marked frame shows the team where they go and never passes off a stand-in as a result |
| Slide 1 and 2 example images cut from the error gallery | Wait for the `visualization.py` pair | They are the only real spectrograms in git. Both were misclassified by the scratch CNN, which the speaker notes say |
| python-pptx as an optional extra (`deck`) | A core dependency | Training and evaluation do not need it |

## Failure modes and how they are handled

- A slide in the builder has no block in the notes file: `build_deck` raises `KeyError` naming the slide.
- A figure is missing from `artifacts/figures/`: `FileNotFoundError` with the path.
- python-pptx is not installed: the `deck` command exits with the install command.
- Someone edits the deck in PowerPoint and then rebuilds: the rebuild overwrites the edits. Put
  wording changes in `PRESENTATION_NOTES.md` (or the slide function) instead, or stop rebuilding once
  the team starts editing by hand.

## Tests

`tests/test_deck.py` builds the deck from the committed notes file and figures into a temporary
folder, then checks:

- there are 21 slides, in the same order as the notes file's slide blocks;
- the master has the nine named layouts and each slide uses the expected one;
- the slide is 16:9 and the theme uses Calibri;
- every slide has speaker notes; where the notes file has Say text, the notes start with it verbatim;
- every slide title is the notes-file title, except the three documented headline changes;
- every number written on a slide (text, tables, chart values) also appears in `PRESENTATION_NOTES.md`;
- slides 13–15 carry both VALIDATION and TEST marks;
- no shape extends past the slide edge;
- `parse_notes` reads fields, multi-line paragraphs and the handoff, and rejects a file with no slides.

## Known limitations

- The number test checks that each number appears *somewhere* in the notes file, not that it is
  attached to the right claim. It catches typos and invented numbers, not a number moved to the wrong
  row.
- Text inside the figures (axis labels, legends) is as small as matplotlib made it; on slides 12 and 16
  it is small on a projector. The legends use run names (`c1b_resnet18_all_snr`); slide 15 maps them to
  model names under the figures. Larger figure fonts and display names would be a change to
  `visualization.py` and `error_gallery.py`.
- Speaker names are not in the deck (TBD in the notes file), and the title slide says "Team: [names]".
- Slide 18 shows the demo command (`python -m drone_rf.cli demo`), not its output: the output is shown
  live in the terminal. Setup is in [../presentation/LIVE_DEMO.md](../presentation/LIVE_DEMO.md); the
  backup is `notebooks/results_walkthrough.ipynb`.
- The render check uses LibreOffice; PowerPoint may break a line differently in a few places.

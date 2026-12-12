"""Figures for the presentation deck that are not produced by the training or evaluation commands.

Two groups:

* **Example spectrograms** (need the image sample in ``data/selected``): one typical drone and one
  background image for the title slide, one example per source tag, and one recording at five noise
  levels. The images are downscaled copies of dataset images (CC BY 4.0, Kraft et al. 2026, attributed
  on the slides). The stems are fixed below so the figures are reproducible; they were picked as clear
  high-SNR examples, not by model performance.
* **Confound charts** (need only committed result files): mean brightness by class and SNR, and drone
  recall with the annotated bursts hidden, by SNR.

``python -m drone_rf.cli presentation-figures`` writes them to ``artifacts/figures/presentation/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from .dataset import resolve_image_path  # noqa: E402
from .sources import RADIO_SYSTEMS  # noqa: E402

# Colours of the deck's theme (src/drone_rf/deck.py), so the charts match the slides.
INK, MUTED, BLUE, GREY, ORANGE, VERMILLION = "#1B1F24", "#6B7280", "#1F5FAD", "#6B7280", "#E69F00", "#D55E00"

# High-SNR examples from the image sample, one per source tag (validation and training images).
EXAMPLE_STEMS = {
    "target0": "IQdata_sample1017_target0_snr18db",
    "target1": "IQdata_sample1335_target1_snr20db",
    "target2": "IQdata_sample4757_target2_snr20db",
    "target3": "IQdata_sample5611_target3_snr20db",
    "target4": "IQdata_sample8022_target4_snr18db",
    "target5": "IQdata_sample6363_target5_snr18db",
    "labnoise": "IQdata_sample10006_labnoise_snr20db",
}
TITLE_DRONE_TAG, TITLE_BACKGROUND_TAG = "target1", "labnoise"
# One Taranis recording that is in the sample at five well-spread noise levels.
SNR_STRIP_SAMPLE, SNR_STRIP_TAG, SNR_STRIP_LEVELS = 6894, "target5", (20, 6, 0, -16, -30)

THUMB_PIXELS = 400  # downscaled from 640x640: enough for a slide, small for the repository


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Calibri", "DejaVu Sans"], "font.size": 13, "axes.edgecolor": "#C9CDD3",
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E7EB", "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


def _gray(image_dir: Path, stem: str, pixels: int = THUMB_PIXELS) -> Image.Image:
    with Image.open(resolve_image_path(image_dir, stem)) as im:
        return im.convert("L").resize((pixels, pixels), Image.LANCZOS)


def _signed_db(snr: int) -> str:
    return f"{'+' if snr > 0 else '−' if snr < 0 else ''}{abs(snr)} dB"


def example_figures(image_dir: str | Path, out_dir: str | Path, stems: dict[str, str] | None = None,
                    strip: tuple[int, str, tuple[int, ...]] | None = None) -> list[Path]:
    """Write the example-spectrogram figures. Returns the files written."""
    image_dir, out = Path(image_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stems = stems or EXAMPLE_STEMS
    sample, tag, levels = strip or (SNR_STRIP_SAMPLE, SNR_STRIP_TAG, SNR_STRIP_LEVELS)
    _style()
    written = []

    for name, tag_key in (("example_drone.png", TITLE_DRONE_TAG), ("example_background.png", TITLE_BACKGROUND_TAG)):
        _gray(image_dir, stems[tag_key]).save(out / name, optimize=True)
        written.append(out / name)

    # one example per tag, 2 columns x 4 rows, drone systems first, background last
    tags = [t for t in stems if t != "labnoise"] + ["labnoise"]
    fig, axes = plt.subplots(4, 2, figsize=(4.2, 7.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, tag_key in zip(axes.ravel(), tags, strict=False):
        ax.imshow(_gray(image_dir, stems[tag_key], 260), cmap="gray", vmin=0, vmax=255)
        is_background = tag_key == "labnoise"
        ax.set_title(RADIO_SYSTEMS[tag_key].replace(" background", ""), fontsize=12, fontweight="bold",
                     color=GREY if is_background else BLUE, pad=4)
    fig.subplots_adjust(hspace=0.28, wspace=0.08)
    fig.savefig(out / "examples_by_tag.png")
    plt.close(fig)
    written.append(out / "examples_by_tag.png")

    # one recording at several noise levels, left (clean) to right (noisy)
    fig, axes = plt.subplots(1, len(levels), figsize=(1.6 * len(levels), 1.95))
    for ax, snr in zip(axes, levels, strict=True):
        ax.imshow(_gray(image_dir, f"IQdata_sample{sample}_{tag}_snr{snr}db", 260), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(_signed_db(snr), fontsize=12, color=INK)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(out / "snr_strip.png")
    plt.close(fig)
    written.append(out / "snr_strip.png")
    return written


def confound_figures(results_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """Write the brightness-by-SNR and hidden-burst charts from committed result files."""
    results, out = Path(results_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _style()

    brightness = pd.read_csv(results / "intensity_by_class_and_snr_train.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for label, name, color in ((0, "background_rf", GREY), (1, "drone_rf", BLUE)):
        rows = brightness[brightness.binary_label == label].sort_values("snr_db")
        ax.plot(rows.snr_db, rows.mean_of_image_means, color=color, linewidth=2.4, label=name)
    ax.set_xticks(range(-30, 21, 10))
    ax.set_xlabel("SNR (dB): lower = more noise")
    ax.set_ylabel("mean pixel value (0–255)")
    ax.legend(loc="upper right")
    fig.savefig(out / "brightness_by_snr.png")
    plt.close(fig)

    hidden = json.loads((results / "masked_bursts_a1_scratch_cnn_val_all_snr.json").read_text(encoding="utf-8"))
    per_snr = pd.DataFrame(hidden["per_snr"]).sort_values("snr_db")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(per_snr.snr_db, per_snr.recall_original, color=BLUE, linewidth=2.4, label="original images")
    ax.plot(per_snr.snr_db, per_snr.recall_bursts_hidden, color=VERMILLION, linewidth=2.4, linestyle="--",
            label="drone bursts painted over")
    ax.set_xticks(range(-30, 21, 10))
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("SNR (dB): lower = more noise")
    ax.set_ylabel("drone recall")
    ax.legend(loc="upper left")
    fig.savefig(out / "hidden_burst_by_snr.png")
    plt.close(fig)
    return [out / "brightness_by_snr.png", out / "hidden_burst_by_snr.png"]

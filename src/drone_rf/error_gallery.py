"""Error gallery: which validation images a trained model gets wrong, grouped by SNR level.

This is the "analyse where the model makes errors" step of the assignment. It does not run the
model. It reads the predictions file a run already wrote (``predictions_val.csv`` from training, or
``predictions_<name>.csv`` from ``evaluate --name <name>``) and turns the wrong answers into:

- ``error_counts.csv``: for every SNR level, how many images of each class there were and how many
  were false alarms (background called drone) and missed drones (drone called background);
- ``errors.csv``: one line per misclassified image, with its source sample, tag, SNR and score;
- ``errors_by_snr.png``: a bar chart of the two error kinds per SNR level (one presentation figure);
- ``snr_<level>db.png``: for each SNR level with errors, the misclassified spectrograms, false
  alarms in the top row and missed drones in the bottom row, most confident mistakes first;
- ``index.md``: a page that ties it together (opens nicely on GitHub).

Validation split only. A predictions file that contains any test-split row is refused, so the
gallery can never become a way of looking at test images before the final evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .dataset import resolve_image_path  # noqa: E402
from .preprocessing import load_gray_uint8  # noqa: E402
from .sources import CLASS_NAMES  # noqa: E402

# Names for the two kinds of mistake. With drone_rf as the "positive" class these are the
# false positives and false negatives of the confusion matrix.
FALSE_ALARM = "false_alarm"  # true background_rf, predicted drone_rf (false positive)
MISSED_DRONE = "missed_drone"  # true drone_rf, predicted background_rf (false negative)
KIND_TITLES = {
    FALSE_ALARM: "false alarms (background_rf called drone_rf)",
    MISSED_DRONE: "missed drones (drone_rf called background_rf)",
}


def load_predictions(run_dir: str | Path, name: str = "val") -> pd.DataFrame:
    """Read ``<run_dir>/predictions_<name>.csv`` and check it holds validation rows only.

    Raises ``FileNotFoundError`` if the file is missing and ``ValueError`` if any row is not from
    the validation split.
    """
    path = Path(run_dir) / f"predictions_{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Train the run first, or write it with "
            f"`python -m drone_rf.cli evaluate --checkpoint {Path(run_dir) / 'best.pt'} --split val --name {name}`"
        )
    pred = pd.read_csv(path)
    splits = set(pred["split"].astype(str))
    if splits != {"val"}:
        raise ValueError(f"{path} contains split(s) {sorted(splits)}; the error gallery uses the validation split only")
    return pred


def misclassified(pred: pd.DataFrame) -> pd.DataFrame:
    """Exactly the rows where the predicted class differs from the true class, with readable labels.

    Adds ``true_class``, ``pred_class`` (class names) and ``error_kind`` (``false_alarm`` or
    ``missed_drone``), and ``confidence`` = how far the score is from the 0.5 decision threshold
    (0 = the model was unsure, 0.5 = it was completely sure and still wrong).
    """
    wrong = pred[pred.y_true != pred.y_pred].copy()
    wrong["true_class"] = [CLASS_NAMES[int(v)] for v in wrong.y_true]
    wrong["pred_class"] = [CLASS_NAMES[int(v)] for v in wrong.y_pred]
    wrong["error_kind"] = np.where(wrong.y_true == 0, FALSE_ALARM, MISSED_DRONE)
    wrong["confidence"] = (wrong.p_drone - 0.5).abs()
    return wrong.sort_values(["snr_db", "error_kind", "confidence"], ascending=[True, True, False]).reset_index(drop=True)


def error_counts(pred: pd.DataFrame) -> pd.DataFrame:
    """Per SNR level: images of each class, false alarms, missed drones, and the error rate.

    The last row (``snr_db = "all"``) is the total, so it can be checked against the run's
    confusion matrix (false alarms = FP, missed drones = FN).
    """
    def count(part: pd.DataFrame) -> dict:
        n_bg, n_dr = int((part.y_true == 0).sum()), int((part.y_true == 1).sum())
        fa = int(((part.y_true == 0) & (part.y_pred == 1)).sum())
        md = int(((part.y_true == 1) & (part.y_pred == 0)).sum())
        return {
            "n_images": len(part),
            "n_background_rf": n_bg,
            "n_drone_rf": n_dr,
            FALSE_ALARM: fa,
            MISSED_DRONE: md,
            "errors": fa + md,
            "error_rate": (fa + md) / len(part) if len(part) else float("nan"),
        }

    rows = [{"snr_db": int(snr), **count(part)} for snr, part in pred.groupby("snr_db")]
    rows.append({"snr_db": "all", **count(pred)})
    return pd.DataFrame(rows)


def _plot_counts(counts: pd.DataFrame, out: Path, title: str, note: str) -> Path:
    """Stacked bars: false alarms and missed drones at each SNR level, with the image count on top."""
    per = counts[counts.snr_db != "all"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = per.snr_db.astype(int).to_numpy()
    ax.bar(x, per[FALSE_ALARM], width=1.6, label=KIND_TITLES[FALSE_ALARM])
    ax.bar(x, per[MISSED_DRONE], width=1.6, bottom=per[FALSE_ALARM], label=KIND_TITLES[MISSED_DRONE])
    for xi, err, n in zip(x, per.errors, per.n_images, strict=True):
        ax.text(xi, err, f"n={n}", ha="center", va="bottom", fontsize=6, color="gray")
    ax.set_xlabel("SNR of the AWGN variant (dB)")
    ax.set_ylabel("misclassified validation images")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    if note:
        fig.text(0.995, -0.01, note, ha="right", va="top", fontsize=7, color="gray")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_snr_level(
    wrong: pd.DataFrame, counts_row: dict, image_dir: str | Path, out: Path, max_per_kind: int, size: int, note: str
) -> tuple[Path, int]:
    """One figure for one SNR level: row 1 = false alarms, row 2 = missed drones.

    Returns the figure path and how many images were missing on disk (drawn as an empty cell).
    """
    cols = max(1, min(max_per_kind, int(wrong.error_kind.value_counts().max())))
    fig, axes = plt.subplots(2, cols, figsize=(2.1 * cols, 5.0), squeeze=False)
    missing = 0
    for r, kind in enumerate((FALSE_ALARM, MISSED_DRONE)):
        part = wrong[wrong.error_kind == kind].head(max_per_kind)
        total = int(counts_row[kind])
        for c in range(cols):
            ax = axes[r][c]
            ax.set_xticks([]), ax.set_yticks([])
            if c >= len(part):
                ax.axis("off")
                continue
            row = part.iloc[c]
            path = resolve_image_path(image_dir, row.filename_stem)
            if path.exists():
                ax.imshow(load_gray_uint8(path, size), cmap="gray", vmin=0, vmax=255)
            else:
                missing += 1
                ax.text(0.5, 0.5, "image not\non disk", ha="center", va="center", fontsize=7)
            ax.set_title(f"s{row.source_sample_id} {row.class_tag}\np(drone)={row.p_drone:.2f}", fontsize=7)
        if len(part) == 0:
            # say so explicitly; an empty row could otherwise be mistaken for a drawing failure
            axes[r][0].text(0, 0.5, f"no {kind.replace('_', ' ')}s at this SNR level", fontsize=8,
                            va="center", transform=axes[r][0].transAxes)
        else:
            axes[r][0].set_ylabel(f"{kind.replace('_', ' ')}\n{len(part)} shown of {total}", fontsize=8)
    snr = int(counts_row["snr_db"])
    fig.suptitle(
        f"SNR {snr} dB: {int(counts_row[FALSE_ALARM])} false alarms of {int(counts_row['n_background_rf'])} background, "
        f"{int(counts_row[MISSED_DRONE])} missed of {int(counts_row['n_drone_rf'])} drone images",
        fontsize=9,
    )
    if note:
        fig.text(0.995, 0.0, note, ha="right", va="top", fontsize=6, color="gray")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out, missing


def snr_figure_name(snr: int) -> str:
    """``-8`` -> ``snr_-08db.png``; ``4`` -> ``snr_+04db.png`` (sorts in SNR order in a file browser)."""
    return f"snr_{snr:+03d}db.png"


def write_error_gallery(
    pred: pd.DataFrame,
    image_dir: str | Path,
    out_dir: str | Path,
    title: str,
    max_per_kind: int = 8,
    thumb_size: int = 160,
    note: str = "",
) -> dict:
    """Write the whole gallery for one predictions table into ``out_dir``. Returns a small summary.

    ``max_per_kind`` limits how many images are DRAWN per SNR level and error kind; the counts
    always include every error. ``thumb_size`` is the pixel size images are shrunk to for drawing.
    """
    if (pred["split"].astype(str) != "val").any():
        raise ValueError("the error gallery uses the validation split only")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wrong = misclassified(pred)
    counts = error_counts(pred)
    cols = ["filename_stem", "class_tag", "source_sample_id", "snr_db", "split_group_id",
            "true_class", "pred_class", "error_kind", "p_drone"]
    wrong[cols].to_csv(out / "errors.csv", index=False)
    counts.to_csv(out / "error_counts.csv", index=False)
    _plot_counts(counts, out / "errors_by_snr.png", f"{title}: misclassified validation images per SNR level", note)

    figures, missing = [], 0
    by_snr = {int(r["snr_db"]): r for r in counts[counts.snr_db != "all"].to_dict("records")}
    for snr, part in wrong.groupby("snr_db"):
        path, miss = _plot_snr_level(
            part, by_snr[int(snr)], image_dir, out / snr_figure_name(int(snr)), max_per_kind, thumb_size, note
        )
        figures.append((int(snr), path.name))
        missing += miss

    total = counts[counts.snr_db == "all"].iloc[0]
    lines = [
        f"# Error gallery: {title}",
        "",
        f"Validation split only. Generated by `python -m drone_rf.cli error-gallery`. {note}".rstrip(),
        "",
        f"{int(total.errors)} of {int(total.n_images)} validation images misclassified: "
        f"{int(total[FALSE_ALARM])} false alarms (of {int(total.n_background_rf)} background_rf images) and "
        f"{int(total[MISSED_DRONE])} missed drones (of {int(total.n_drone_rf)} drone_rf images).",
        "",
        "![errors by SNR](errors_by_snr.png)",
        "",
        "| SNR (dB) | Images | background_rf | drone_rf | False alarms | Missed drones | Error rate | Figure |",
        "|---|---|---|---|---|---|---|---|",
    ]
    fig_by_snr = dict(figures)
    for r in counts.itertuples(index=False):
        link = f"[{fig_by_snr[r.snr_db]}]({fig_by_snr[r.snr_db]})" if r.snr_db in fig_by_snr else "—"
        lines.append(
            f"| {r.snr_db} | {r.n_images} | {r.n_background_rf} | {r.n_drone_rf} | {r.false_alarm} | "
            f"{r.missed_drone} | {r.error_rate:.3f} | {link} |"
        )
    lines += [
        "",
        f"Each SNR figure shows at most {max_per_kind} images per error kind, most confident mistakes first "
        "(score furthest from 0.5). The full list is in `errors.csv`.",
    ]
    if missing:
        lines.append(f"{missing} misclassified images were not on disk and are drawn as empty cells.")
    lines += ["", *(f"## SNR {snr} dB\n\n![SNR {snr} dB]({name})\n" for snr, name in figures)]
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "title": title,
        "n_images": int(total.n_images),
        "errors": int(total.errors),
        FALSE_ALARM: int(total[FALSE_ALARM]),
        MISSED_DRONE: int(total[MISSED_DRONE]),
        "snr_figures": len(figures),
        "images_missing_on_disk": missing,
        "out_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

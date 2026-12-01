"""Run a named set of training configs one after another and log every run as a table row.

This is the "tune the model and data preparation, and log what you tried" step of the assignment.
A *tuning set* (defined in ``configs/tuning/sets.yaml``) is a list of configs plus one baseline
config. For every config in the set the runner:

1. trains it with the normal ``train_run`` (training + validation splits only; never the test split);
2. reads back what the run wrote (``meta.json``, ``epochs.jsonl``, ``metrics_val.json``);
3. appends ONE row to the experiments table in ``docs/EXPERIMENTS.md`` and to a CSV copy in
   ``artifacts/results/tuning_log.csv``, including how its config differs from the baseline;
4. optionally copies the finished run folder somewhere safe (``--copy-to``, e.g. Google Drive on
   Colab), so a dropped session loses at most the run that was in progress.

A run that crashes is logged with status ``crashed`` and the error message, then the set carries
on with the next config. A run stopped with Ctrl-C (or a dropped session that still gets to clean
up) is logged as ``interrupted`` and the set stops. Nothing is skipped silently: ``--skip-existing``
only skips runs that already have a finished ``meta.json``, and says so on screen.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from .train import git_commit, load_config, merge_config, read_config_file, train_run

# Columns of the Markdown table. The CSV has these plus a few extra (see ``CSV_EXTRA``).
TABLE_COLUMNS = [
    "Date (UTC)",
    "Set",
    "Run",
    "Status",
    "Change vs. set baseline",
    "Epochs run (best)",
    "Val loss at best epoch",
    "Val accuracy",
    "Val macro-F1",
    "Val accuracy by SNR: ≤−20 / −18…−2 / ≥0 dB",
    "Wall time (min)",
    "Device",
    "Commit",
]
CSV_EXTRA = ["recall_drone", "false_positive_rate", "n_val_images", "split_hash", "error"]

# The marker line that ends the hand-written part of docs/EXPERIMENTS.md. Rows are appended after
# the table header that follows it.
LOG_MARKER = "<!-- tuning-log: rows below are appended by `python -m drone_rf.cli tune`; do not edit by hand -->"

# SNR bands used for the one-cell per-SNR summary. They follow the regions RESULTS.md discusses:
# very noisy (bursts mostly invisible), the middle range where models differ, and clean.
SNR_BANDS = (("low", -99, -20), ("mid", -18, -2), ("high", 0, 99))


@dataclass
class TuningSet:
    """One named set from ``sets.yaml``: the baseline config and the configs to run, as paths."""

    name: str
    description: str
    baseline: Path
    runs: list[Path]


def load_sets(path: str | Path) -> dict[str, TuningSet]:
    """Read ``sets.yaml``. Config paths inside it are relative to that file."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sets = {}
    for name, entry in raw.items():
        sets[name] = TuningSet(
            name=name,
            description=entry.get("description", ""),
            baseline=path.parent / entry["baseline"],
            runs=[path.parent / r for r in entry["runs"]],
        )
    return sets


def flatten(cfg: dict, prefix: str = "") -> dict[str, object]:
    """``{"train": {"lr": 0.001}}`` -> ``{"train.lr": 0.001}`` so two configs can be compared key by key."""
    out: dict[str, object] = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):  # an empty section ({}) contributes no keys
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def config_diff(baseline: dict, cfg: dict, ignore: tuple[str, ...] = ("run_name",)) -> str:
    """Human-readable list of settings where ``cfg`` differs from ``baseline``.

    Both are full configs (DEFAULTS already applied), so a key that is missing on one side really
    means "not set". The run name is ignored because it always differs.
    Example result: ``train.lr: 0.001 → 0.003``. Identical configs give ``"none (this is the baseline)"``.
    """
    a, b = flatten(baseline), flatten(cfg)
    changes = []
    for key in sorted(set(a) | set(b)):
        if key in ignore:
            continue
        if a.get(key, "—") != b.get(key, "—"):
            changes.append(f"{key}: {a.get(key, '—')} → {b.get(key, '—')}")
    return "; ".join(changes) if changes else "none (this is the baseline)"


def snr_band_accuracy(per_snr: list[dict]) -> dict[str, float | None]:
    """Accuracy pooled over the SNR levels of each band in ``SNR_BANDS``.

    Pooled means (correct images in the band) / (images in the band), not the mean of the per-level
    accuracies, so a level with more images counts more. A band with no images gives ``None``.
    """
    out: dict[str, float | None] = {}
    for name, lo, hi in SNR_BANDS:
        rows = [r for r in per_snr if lo <= r["snr_db"] <= hi]
        n = sum(r["n"] for r in rows)
        correct = sum(r["tp"] + r["tn"] for r in rows)
        out[name] = correct / n if n else None
    return out


RUN_FILES = ("epochs.jsonl", "meta.json", "metrics_val.json")


def file_stamps(run_dir: str | Path) -> dict[str, int]:
    """Modification times (ns) of the run files that already exist, taken BEFORE a run starts."""
    return {n: (Path(run_dir) / n).stat().st_mtime_ns for n in RUN_FILES if (Path(run_dir) / n).exists()}


def summarize_run(run_dir: str | Path, before: dict[str, int] | None = None) -> dict:
    """Key numbers of one run, read only from the files the run wrote (never recomputed or guessed).

    Works for a run that did not finish: whatever files exist are used, the rest stay empty.
    ``before`` is ``file_stamps`` taken before the run started; a file that has not been rewritten
    since then is ignored. So a crashed rerun is never reported with the numbers of an older run
    that happened to use the same folder.
    """
    run_dir = Path(run_dir)
    before = before or {}

    def fresh(p: Path) -> bool:
        return p.exists() and before.get(p.name) != p.stat().st_mtime_ns

    out: dict = {}
    epochs_path = run_dir / "epochs.jsonl"
    epochs = []
    if fresh(epochs_path):
        epochs = [json.loads(line) for line in epochs_path.read_text(encoding="utf-8").splitlines() if line]
    out["epochs_run"] = len(epochs)
    meta_path = run_dir / "meta.json"
    if fresh(meta_path):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out.update(
            best_epoch=meta.get("best_epoch"),
            wall_seconds=meta.get("wall_seconds"),
            device=meta.get("device", ""),
            split_hash=meta.get("split_hash", ""),
            commit=str(meta.get("git_commit", ""))[:7],
        )
        # the validation loss of the epoch whose checkpoint was kept
        best = [e for e in epochs if e["epoch"] == meta.get("best_epoch")]
        out["val_loss_best"] = best[0]["val_loss"] if best else None
    metrics_path = run_dir / "metrics_val.json"
    if fresh(metrics_path):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        m = metrics["per_image"]
        out.update(
            accuracy=m["accuracy"],
            macro_f1=m["macro_f1"],
            recall_drone=m["recall_drone"],
            false_positive_rate=m["false_positive_rate"],
            n_val_images=metrics["n_images"],
            snr_bands=snr_band_accuracy(metrics.get("per_snr", [])),
        )
    return out


def _fmt(value, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def make_row(set_name: str, run_name: str, status: str, change: str, summary: dict, error: str = "") -> dict:
    """One log row as a dict keyed by ``TABLE_COLUMNS`` + ``CSV_EXTRA``."""
    bands = summary.get("snr_bands") or {}
    wall = summary.get("wall_seconds")
    best = summary.get("best_epoch")
    return {
        "Date (UTC)": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
        "Set": set_name,
        "Run": run_name,
        "Status": status,
        "Change vs. set baseline": change,
        "Epochs run (best)": f"{summary.get('epochs_run', 0)} ({best})" if best else str(summary.get("epochs_run", 0)),
        "Val loss at best epoch": _fmt(summary.get("val_loss_best")),
        "Val accuracy": _fmt(summary.get("accuracy")),
        "Val macro-F1": _fmt(summary.get("macro_f1")),
        "Val accuracy by SNR: ≤−20 / −18…−2 / ≥0 dB": " / ".join(_fmt(bands.get(b)) for b, _, _ in SNR_BANDS)
        if bands
        else "—",
        "Wall time (min)": _fmt(wall / 60, 1) if isinstance(wall, (int, float)) else "—",
        "Device": summary.get("device") or "—",
        "Commit": summary.get("commit") or git_commit()[:7],
        "recall_drone": summary.get("recall_drone", ""),
        "false_positive_rate": summary.get("false_positive_rate", ""),
        "n_val_images": summary.get("n_val_images", ""),
        "split_hash": summary.get("split_hash", ""),
        "error": error,
    }


def _md_cell(text: str) -> str:
    # a "|" inside a cell would split it into two columns; newlines would end the table row
    return str(text).replace("|", "\\|").replace("\n", " ")


def append_row(md_path: str | Path, csv_path: str | Path | None, row: dict) -> None:
    """Append ``row`` to the Markdown table (creating the file if needed) and to the CSV."""
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    text = md_path.read_text(encoding="utf-8") if md_path.exists() else "# Experiments log\n"
    if LOG_MARKER not in text:
        header = "| " + " | ".join(TABLE_COLUMNS) + " |\n|" + "---|" * len(TABLE_COLUMNS) + "\n"
        text = text.rstrip("\n") + "\n\n" + LOG_MARKER + "\n\n" + header
    if not text.endswith("\n"):
        text += "\n"
    text += "| " + " | ".join(_md_cell(row[c]) for c in TABLE_COLUMNS) + " |\n"
    md_path.write_text(text, encoding="utf-8")
    if csv_path:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS + CSV_EXTRA)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def _copy_out(run_dir: Path, copy_to: Path | None, files: list[Path]) -> None:
    """Copy a run folder (and the log files) to ``copy_to``, replacing an older copy."""
    if copy_to is None:
        return
    copy_to.mkdir(parents=True, exist_ok=True)
    if run_dir.exists():
        shutil.copytree(run_dir, copy_to / run_dir.name, dirs_exist_ok=True)
    for f in files:
        if f.exists():
            shutil.copy2(f, copy_to / f.name)


def run_set(
    tuning_set: TuningSet,
    log_md: str | Path,
    log_csv: str | Path | None = None,
    skip_existing: bool = False,
    output_dir: str | None = None,
    copy_to: str | Path | None = None,
    dry_run: bool = False,
    train_fn: Callable[[dict], Path] = train_run,
    echo: Callable[[str], None] = print,
) -> list[dict]:
    """Run every config of ``tuning_set`` in order and log one row per run. Returns the rows.

    ``output_dir`` overrides each config's ``output_dir`` (where run folders go).
    ``train_fn`` exists so tests can replace training with something fast or something that fails.
    Raises ``KeyboardInterrupt`` again after logging an interrupted run, so the caller stops.
    """
    baseline = merge_config(read_config_file(tuning_set.baseline))
    copy_dir = Path(copy_to) if copy_to else None
    log_files = [Path(log_md)] + ([Path(log_csv)] if log_csv else [])
    rows = []
    for i, cfg_path in enumerate(tuning_set.runs, 1):
        cfg = load_config(cfg_path)
        if output_dir:
            cfg["output_dir"] = output_dir
        change = config_diff(baseline, cfg)
        run_dir = Path(cfg["output_dir"]) / cfg["run_name"]
        echo(f"[{tuning_set.name} {i}/{len(tuning_set.runs)}] {cfg['run_name']}  ({cfg_path.name})  change: {change}")
        if dry_run:
            continue
        done_copy = copy_dir / cfg["run_name"] / "meta.json" if copy_dir else None
        if skip_existing and ((run_dir / "meta.json").exists() or (done_copy and done_copy.exists())):
            echo(f"  skipped: {cfg['run_name']} already finished (meta.json exists); its row is already logged")
            continue
        before = file_stamps(run_dir)  # so stale files from an older run are ignored
        try:
            train_fn(cfg)
        except KeyboardInterrupt:
            row = make_row(
                tuning_set.name, cfg["run_name"], "interrupted", change, summarize_run(run_dir, before), "KeyboardInterrupt"
            )
            append_row(log_md, log_csv, row)
            _copy_out(run_dir, copy_dir, log_files)
            echo(f"  INTERRUPTED: logged as 'interrupted'; the rest of set '{tuning_set.name}' was not run")
            raise
        except Exception as exc:  # noqa: BLE001 - any crash must be logged, then the set continues
            error = f"{type(exc).__name__}: {exc}"
            row = make_row(tuning_set.name, cfg["run_name"], "crashed", change, summarize_run(run_dir, before), error)
            append_row(log_md, log_csv, row)
            _copy_out(run_dir, copy_dir, log_files)
            echo(f"  CRASHED: {error}\n{traceback.format_exc(limit=3)}")
            rows.append(row)
            continue
        row = make_row(tuning_set.name, cfg["run_name"], "finished", change, summarize_run(run_dir, before))
        append_row(log_md, log_csv, row)
        _copy_out(run_dir, copy_dir, log_files)
        echo(f"  finished: val accuracy {row['Val accuracy']}, macro-F1 {row['Val macro-F1']}, {row['Wall time (min)']} min")
        rows.append(row)
    return rows

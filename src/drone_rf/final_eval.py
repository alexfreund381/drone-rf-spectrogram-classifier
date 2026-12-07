"""Guards and tables for the single final evaluation on the test split.

The test split may be used once, after the team has chosen its final models from validation results
only. This module holds the pieces of the Colab notebook's test-set section that can be checked
without a GPU or the real data:

* ``require_final_choice`` refuses to go on unless ``docs/EXPERIMENTS.md`` records the team's choice
  and the runs the notebook is about to evaluate are exactly the recorded ones;
* ``already_evaluated`` / ``require_not_yet_evaluated`` make a second evaluation of a run impossible
  (a dropped Colab session can be resumed: finished runs are skipped, never repeated);
* ``summarize_test`` turns the ``metrics_test.json`` that ``evaluate --split test`` wrote into an overall
  table and a per-SNR table that show their denominators.

The evaluation itself is the existing ``evaluate_checkpoint`` (CLI: ``evaluate --split test``); nothing
here computes a metric.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

START = "<!-- final-model-choice:start"
END = "<!-- final-model-choice:end -->"
RECORDED = "RECORDED"
TEST_FILES = ("test_evaluations.log", "metrics_test.json", "predictions_test.csv")


def read_final_choice(experiments_md: str | Path) -> dict:
    """Read the ``Status:`` and ``Chosen runs:`` lines between the choice markers of EXPERIMENTS.md."""
    text = Path(experiments_md).read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise RuntimeError(f"{experiments_md} has no final-model-choice block; restore it from the repository")
    block = text.split(START, 1)[1].split(END, 1)[0]
    fields = {}
    for key in ("Status", "Chosen runs"):
        m = re.search(rf"^{key}:[ \t]*(.*)$", block, flags=re.MULTILINE)
        fields[key] = m.group(1).strip() if m else ""
    runs = [r.strip() for r in fields["Chosen runs"].split(",") if r.strip()]
    return {"status": fields["Status"], "runs": runs}


def require_final_choice(experiments_md: str | Path, chosen_runs: list[str]) -> None:
    """Raise unless the team recorded its choice and it is exactly ``chosen_runs``."""
    choice = read_final_choice(experiments_md)
    if choice["status"] != RECORDED:
        raise RuntimeError(
            f"STOP: the final model choice is not recorded (Status is '{choice['status']}'). Fill in the "
            "'Final model choice' section of docs/EXPERIMENTS.md, set Status to RECORDED, get it onto the "
            "branch this notebook cloned, and only then evaluate on the test split."
        )
    if sorted(choice["runs"]) != sorted(chosen_runs):
        raise RuntimeError(
            f"STOP: EXPERIMENTS.md records {choice['runs']} but this notebook would evaluate {chosen_runs}. "
            "They must match exactly: the test split is evaluated for the recorded choice and nothing else."
        )


def already_evaluated(run_dir: str | Path) -> bool:
    """True if this run has a complete test evaluation (log line and metrics file) from an earlier session."""
    return all((Path(run_dir) / name).exists() for name in ("test_evaluations.log", "metrics_test.json"))


def require_not_yet_evaluated(run_dir: str | Path) -> None:
    """Raise if a test evaluation of this run already exists (the test split is used once)."""
    found = [name for name in TEST_FILES if (Path(run_dir) / name).exists()]
    if found:
        raise RuntimeError(
            f"STOP: {run_dir} already has {found}. The test split is evaluated once per chosen run; do not "
            "run it again and do not re-tune. Read the saved files instead."
        )


def summarize_test(metrics_test: str | Path | dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(overall, per_snr) tables from a ``metrics_test.json``; every row carries its denominators.

    ``overall`` has one row for the image level and one for the group level, plus the 95% group-bootstrap
    intervals of the image-level metrics. ``per_snr`` has one row per SNR level with ``n`` and class supports.
    """
    rep = metrics_test if isinstance(metrics_test, dict) else json.loads(Path(metrics_test).read_text("utf-8"))
    if rep.get("split") != "test":
        raise ValueError(f"not a test-split report (split={rep.get('split')!r})")
    keys = ["n", "support_drone", "support_background", "tp", "fp", "fn", "tn",
            "accuracy", "balanced_accuracy", "macro_f1", "recall_drone", "precision_drone", "false_positive_rate"]
    rows = []
    for level, units in (("image", rep["per_image"]), ("group", rep["per_group"])):
        row = {"level": level, **{k: units.get(k) for k in keys}}
        if level == "image":
            for metric in ("accuracy", "macro_f1", "recall_drone", "false_positive_rate"):
                lo, hi = rep.get(f"ci95_{metric}_group_bootstrap", (float("nan"), float("nan")))
                row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = lo, hi
        rows.append(row)
    overall = pd.DataFrame(rows)
    overall.insert(1, "n_groups", [rep["n_groups"], rep["n_groups"]])
    per_snr = pd.DataFrame(rep["per_snr"])[["snr_db", *keys]]
    return overall, per_snr.sort_values("snr_db").reset_index(drop=True)

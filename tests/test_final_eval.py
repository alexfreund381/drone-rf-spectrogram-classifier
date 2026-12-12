"""Tests of the test-set section's guards and tables, on SYNTHETIC fixtures. They prove the code path
runs and refuses what it should; the numbers they produce say nothing about the real models."""

import pytest

from drone_rf.final_eval import (
    already_evaluated,
    read_final_choice,
    require_final_choice,
    require_not_yet_evaluated,
    summarize_test,
)
from drone_rf.train import evaluate_checkpoint, train_run

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
RUNS = ["c1_scratch_cnn_all_snr", "c1b_resnet18_all_snr"]


def _md(tmp_path, status, runs):
    p = tmp_path / "EXPERIMENTS.md"
    p.write_text(
        "text before\n<!-- final-model-choice:start (note) -->\n"
        f"Status: {status}\nChosen runs: {runs}\nReason: because\n<!-- final-model-choice:end -->\nafter\n",
        encoding="utf-8",
    )
    return p


def _notebook_chosen_runs():
    import json
    import re

    nb = json.loads((REPO / "notebooks" / "train_on_colab.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    match = re.search(r"^CHOSEN_RUNS\s*=\s*(\[.*?\])", code, flags=re.MULTILINE | re.DOTALL)
    assert match, "CHOSEN_RUNS not found in the notebook"
    return json.loads(match.group(1))


def test_committed_choice_is_recorded_and_equals_the_notebook_list_so_the_cell_will_run():
    path = REPO / "docs" / "EXPERIMENTS.md"
    choice = read_final_choice(path)
    assert choice["status"] == "RECORDED"
    assert choice["runs"] == _notebook_chosen_runs()
    require_final_choice(path, _notebook_chosen_runs())  # must not raise


def test_choice_must_be_recorded_and_match_the_notebook_list(tmp_path):
    require_final_choice(_md(tmp_path, "RECORDED", "c1b_resnet18_all_snr,  c1_scratch_cnn_all_snr"), RUNS)
    with pytest.raises(RuntimeError, match="not recorded"):
        require_final_choice(_md(tmp_path, "PENDING", ", ".join(RUNS)), RUNS)
    with pytest.raises(RuntimeError, match="must match exactly"):
        require_final_choice(_md(tmp_path, "RECORDED", RUNS[0]), RUNS)
    with pytest.raises(RuntimeError, match="must match exactly"):
        require_final_choice(_md(tmp_path, "RECORDED", ", ".join(RUNS)), [*RUNS, "t7_weight_decay_high"])


def test_missing_block_is_an_error(tmp_path):
    p = tmp_path / "EXPERIMENTS.md"
    p.write_text("no block here", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no final-model-choice block"):
        read_final_choice(p)


def test_synthetic_run_is_evaluated_once_with_tables_and_denominators(tmp_path, splits, fixture_dir):
    splits.to_csv(tmp_path / "splits.csv", index=False)
    cfg = {
        "run_name": "smoke_final", "seed": 0, "output_dir": str(tmp_path / "runs"),
        "data": {"splits_csv": str(tmp_path / "splits.csv"), "image_dir": str(fixture_dir), "size": 32,
                 "eval_snr": None},
        "model": {"name": "scratch_cnn", "widths": [8, 16], "dropout": 0.0},
        "train": {"batch_size": 16, "epochs": 1, "lr": 0.01, "patience": 0, "num_threads": 2},
    }
    run = train_run(cfg)
    require_not_yet_evaluated(run)  # nothing yet: allowed
    assert not already_evaluated(run)
    report = evaluate_checkpoint(run / "best.pt", "test", n_boot=20, all_snr=True)  # what the cell's CLI call does
    overall, per_snr = summarize_test(run / "metrics_test.json")
    assert list(overall.level) == ["image", "group"]
    assert overall.loc[0, "n"] == report["n_images"] and overall.loc[0, "n_groups"] == report["n_groups"]
    assert overall.loc[0, "accuracy_ci95_low"] <= overall.loc[0, "accuracy"] <= overall.loc[0, "accuracy_ci95_high"] + 1e-9
    # per-SNR denominators add up to the image total and each equals its two class supports
    assert per_snr.n.sum() == report["n_images"]
    assert (per_snr.n == per_snr.support_drone + per_snr.support_background).all()
    assert list(per_snr.snr_db) == sorted(per_snr.snr_db)
    assert already_evaluated(run)  # the notebook skips this run on a resumed session
    with pytest.raises(RuntimeError, match="evaluated once"):
        require_not_yet_evaluated(run)  # a second evaluation is refused
    assert len((run / "test_evaluations.log").read_text(encoding="utf-8").splitlines()) == 1


def test_summarize_refuses_a_validation_report(tmp_path):
    (tmp_path / "m.json").write_text('{"split": "val"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a test-split report"):
        summarize_test(tmp_path / "m.json")

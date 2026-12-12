"""The tuning-set runner: one logged row per run, failures recorded, never the test split. SYNTHETIC."""

import csv
import json
from pathlib import Path

import pytest
import yaml

from drone_rf.cli import main
from drone_rf.train import merge_config, train_run
from drone_rf.tuning import LOG_MARKER, TABLE_COLUMNS, config_diff, load_sets, run_set, snr_band_accuracy


@pytest.fixture()
def tuning_dir(tmp_path, splits, fixture_dir):
    """A tiny tuning set (baseline + one augmentation + one learning-rate change) on the fixture."""
    splits.to_csv(tmp_path / "splits.csv", index=False)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    base = {
        "run_name": "t0",
        "seed": 0,
        "output_dir": str(tmp_path / "runs"),
        "data": {"splits_csv": str(tmp_path / "splits.csv"), "image_dir": str(fixture_dir), "size": 32},
        "model": {"name": "scratch_cnn", "widths": [8, 16], "dropout": 0.0},
        "train": {"batch_size": 16, "epochs": 2, "lr": 0.01, "patience": 0, "num_threads": 2},
    }
    (cfg_dir / "t0.yaml").write_text(yaml.safe_dump(base))
    (cfg_dir / "t1.yaml").write_text("base: t0.yaml\nrun_name: t1\naugment: {mask_x: 6, n_masks: 2}\n")
    (cfg_dir / "t2.yaml").write_text("base: t0.yaml\nrun_name: t2\ntrain: {lr: 0.003}\n")
    sets = {"mini": {"description": "test set", "baseline": "t0.yaml", "runs": ["t0.yaml", "t1.yaml", "t2.yaml"]}}
    (cfg_dir / "sets.yaml").write_text(yaml.safe_dump(sets))
    (tmp_path / "EXPERIMENTS.md").write_text("# Experiments\n\nHand-written intro.\n")
    return tmp_path


def _md_rows(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8")
    table = text.split(LOG_MARKER, 1)[1].strip().splitlines()[2:]  # skip header + separator
    return [[c.strip() for c in line.strip("|").split(" | ")] for line in table]


def test_real_training_logs_one_row_per_run(tuning_dir):
    md, csv_path = tuning_dir / "EXPERIMENTS.md", tuning_dir / "log.csv"
    rows = run_set(load_sets(tuning_dir / "configs" / "sets.yaml")["mini"], md, csv_path, echo=lambda s: None)
    assert [r["Run"] for r in rows] == ["t0", "t1", "t2"] and all(r["Status"] == "finished" for r in rows)
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# Experiments\n\nHand-written intro.")  # hand-written part kept
    md_rows = _md_rows(md)
    assert len(md_rows) == 3 and all(len(r) == len(TABLE_COLUMNS) for r in md_rows)
    assert md_rows[0][4] == "none (this is the baseline)"
    assert "augment.mask_x: — → 6" in md_rows[1][4] and "train.lr" not in md_rows[1][4]
    assert md_rows[2][4] == "train.lr: 0.01 → 0.003"
    with open(csv_path, encoding="utf-8") as f:
        logged = list(csv.DictReader(f))
    assert len(logged) == 3
    # every number in the row comes from the run's own files
    metrics = json.loads((tuning_dir / "runs" / "t1" / "metrics_val.json").read_text(encoding="utf-8"))
    assert float(logged[1]["Val accuracy"]) == pytest.approx(metrics["per_image"]["accuracy"], abs=5e-4)
    assert logged[1]["Epochs run (best)"].startswith("2 (")
    for run in ("t0", "t1", "t2"):
        assert not (tuning_dir / "runs" / run / "metrics_test.json").exists()  # validation only


def test_crash_is_logged_and_the_set_continues(tuning_dir):
    md = tuning_dir / "EXPERIMENTS.md"
    calls = []

    def flaky_train(cfg):
        calls.append(cfg["run_name"])
        if cfg["run_name"] == "t1":
            raise RuntimeError("out of memory | pretend")
        return train_run(cfg)

    rows = run_set(load_sets(tuning_dir / "configs" / "sets.yaml")["mini"], md, None, train_fn=flaky_train,
                   echo=lambda s: None)
    assert calls == ["t0", "t1", "t2"]  # the crash did not stop the set
    assert [r["Status"] for r in rows] == ["finished", "crashed", "finished"]
    assert rows[1]["error"] == "RuntimeError: out of memory | pretend"
    md_rows = _md_rows(md)
    assert len(md_rows) == 3 and md_rows[1][3] == "crashed"  # the escaped "|" did not split the row
    assert md_rows[1][7] == "—"  # no accuracy invented for a crashed run


def test_crash_is_not_reported_with_an_older_runs_numbers(tuning_dir):
    sets = load_sets(tuning_dir / "configs" / "sets.yaml")["mini"]
    sets.runs = sets.runs[:1]
    md = tuning_dir / "EXPERIMENTS.md"
    run_set(sets, md, None, echo=lambda s: None)  # a finished t0 now exists on disk

    def crash(cfg):
        raise ValueError("bad config")

    rows = run_set(sets, md, None, train_fn=crash, echo=lambda s: None)
    assert rows[0]["Status"] == "crashed" and rows[0]["Val accuracy"] == "—"


def test_interrupt_is_logged_then_stops_the_set(tuning_dir):
    md = tuning_dir / "EXPERIMENTS.md"
    calls = []

    def interrupted(cfg):
        calls.append(cfg["run_name"])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_set(load_sets(tuning_dir / "configs" / "sets.yaml")["mini"], md, None, train_fn=interrupted,
                echo=lambda s: None)
    assert calls == ["t0"]
    assert [r[3] for r in _md_rows(md)] == ["interrupted"]


def test_skip_existing_and_copy_to(tuning_dir):
    md, drive = tuning_dir / "EXPERIMENTS.md", tuning_dir / "drive"
    sets = load_sets(tuning_dir / "configs" / "sets.yaml")["mini"]
    run_set(sets, md, tuning_dir / "log.csv", copy_to=drive, echo=lambda s: None)
    assert (drive / "t2" / "best.pt").exists() and (drive / "EXPERIMENTS.md").exists() and (drive / "log.csv").exists()
    messages = []
    rows = run_set(sets, md, None, skip_existing=True, train_fn=lambda c: pytest.fail("must not train"),
                   echo=messages.append)
    assert rows == [] and sum("skipped" in m for m in messages) == 3
    assert len(_md_rows(md)) == 3  # skipping adds no duplicate rows


def test_cli_tune_dry_run_and_unknown_set(tuning_dir, capsys):
    args = ["tune", "--sets-file", str(tuning_dir / "configs" / "sets.yaml"), "--log", str(tuning_dir / "x.md")]
    assert main([*args, "--set", "mini", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "t2" in out and "train.lr: 0.01 → 0.003" in out
    assert not (tuning_dir / "x.md").exists() and not (tuning_dir / "runs").exists()  # nothing trained or logged
    assert main([*args, "--set", "nope"]) == 2


def test_repository_sets_file_is_valid():
    root = Path(__file__).resolve().parents[1]
    sets = load_sets(root / "configs" / "tuning" / "sets.yaml")
    assert {"augment", "hparams", "models"} <= set(sets)
    for s in sets.values():
        assert s.baseline.exists() and all(p.exists() for p in s.runs)


def test_config_diff_and_snr_bands():
    a = merge_config({"train": {"lr": 0.001}})
    b = merge_config({"run_name": "other", "train": {"lr": 0.003}, "augment": {"crop_x": 8}})
    assert config_diff(a, a) == "none (this is the baseline)"
    assert config_diff(a, b) == "augment.crop_x: — → 8; train.lr: 0.001 → 0.003"
    per_snr = [
        {"snr_db": -30, "n": 10, "tp": 3, "tn": 2},
        {"snr_db": -20, "n": 30, "tp": 20, "tn": 5},
        {"snr_db": -8, "n": 4, "tp": 2, "tn": 2},
    ]
    bands = snr_band_accuracy(per_snr)
    assert bands["low"] == pytest.approx(30 / 40)  # pooled over images, not averaged over levels
    assert bands["mid"] == 1.0 and bands["high"] is None


def test_repository_experiments_log_accepts_rows(tmp_path):
    """The committed docs/EXPERIMENTS.md has the marker and the exact header the runner writes."""
    from drone_rf.tuning import append_row, make_row

    original = Path(__file__).resolve().parents[1] / "docs" / "EXPERIMENTS.md"
    text = original.read_text(encoding="utf-8")
    header = "| " + " | ".join(TABLE_COLUMNS) + " |"
    assert text.count(LOG_MARKER) == 1 and header in text.split(LOG_MARKER, 1)[1]
    copy = tmp_path / "EXPERIMENTS.md"
    copy.write_text(text, encoding="utf-8")
    rows_before = len(_md_rows(copy))  # the committed log may already hold real rows
    append_row(copy, None, make_row("augment", "t0_baseline", "crashed", "none", {}, "boom"))
    new = copy.read_text(encoding="utf-8")
    assert new.startswith(text) and new.count(header) == 1
    assert len(_md_rows(copy)) == rows_before + 1

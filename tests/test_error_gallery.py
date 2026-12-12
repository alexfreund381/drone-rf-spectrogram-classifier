"""Error gallery: exactly the misclassified validation images, grouped by SNR. SYNTHETIC data."""

import json

import pandas as pd
import pytest

from drone_rf.cli import main
from drone_rf.dataset import filter_rows
from drone_rf.error_gallery import (
    FALSE_ALARM,
    MISSED_DRONE,
    error_counts,
    load_predictions,
    misclassified,
    snr_figure_name,
    write_error_gallery,
)
from drone_rf.train import train_run


@pytest.fixture()
def pred(splits):
    """Validation rows with hand-chosen predictions: we know exactly which ones are wrong."""
    df = filter_rows(splits, "val")
    df = df.assign(y_true=df.binary_label.astype(int))
    # flip the prediction for every third image, so the expected errors are known in advance
    flip = pd.Series(range(len(df))) % 3 == 0
    df["y_pred"] = (df.y_true ^ flip.astype(int)).astype(int)
    df["p_drone"] = df.y_pred.map({0: 0.2, 1: 0.8}).astype(float)
    return df


def test_misclassified_picks_exactly_the_wrong_rows(pred):
    wrong = misclassified(pred)
    expected = set(pred.filename_stem[pred.y_true != pred.y_pred])
    assert set(wrong.filename_stem) == expected and len(wrong) == len(expected)
    fa = wrong[wrong.error_kind == FALSE_ALARM]
    md = wrong[wrong.error_kind == MISSED_DRONE]
    assert (fa.true_class == "background_rf").all() and (fa.pred_class == "drone_rf").all()
    assert (md.true_class == "drone_rf").all() and (md.pred_class == "background_rf").all()


def test_no_errors_gives_empty_gallery_list(pred):
    perfect = pred.assign(y_pred=pred.y_true)
    assert misclassified(perfect).empty
    assert error_counts(perfect).errors.sum() == 0


def test_counts_per_snr_add_up_and_match_confusion_matrix(pred):
    counts = error_counts(pred)
    per, total = counts[counts.snr_db != "all"], counts[counts.snr_db == "all"].iloc[0]
    assert set(per.snr_db) == set(pred.snr_db)
    assert per.n_images.sum() == total.n_images == len(pred)
    fp = int(((pred.y_true == 0) & (pred.y_pred == 1)).sum())
    fn = int(((pred.y_true == 1) & (pred.y_pred == 0)).sum())
    assert total[FALSE_ALARM] == fp and total[MISSED_DRONE] == fn
    assert per[FALSE_ALARM].sum() == fp and per[MISSED_DRONE].sum() == fn
    for snr, part in pred.groupby("snr_db"):
        row = per[per.snr_db == snr].iloc[0]
        assert row.n_background_rf == (part.y_true == 0).sum()
        assert row.errors == (part.y_true != part.y_pred).sum()


def test_gallery_files_and_index(pred, fixture_dir, tmp_path):
    summary = write_error_gallery(pred, fixture_dir, tmp_path / "g", "fixture", max_per_kind=2, thumb_size=32,
                                  note="SYNTHETIC")
    out = tmp_path / "g"
    errors = pd.read_csv(out / "errors.csv")
    assert set(errors.filename_stem) == set(pred.filename_stem[pred.y_true != pred.y_pred])
    assert summary["errors"] == len(errors) and summary["images_missing_on_disk"] == 0
    for snr in errors.snr_db.unique():
        assert (out / snr_figure_name(int(snr))).exists()
    for snr in set(pred.snr_db) - set(errors.snr_db):
        assert not (out / snr_figure_name(int(snr))).exists()  # no figure for a level without errors
    index = (out / "index.md").read_text(encoding="utf-8")
    assert "errors_by_snr.png" in index and "SYNTHETIC" in index
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (out / "errors_by_snr.png").exists() and summary["errors"] == len(errors)


def test_test_split_is_refused(pred, tmp_path, fixture_dir):
    bad = pred.copy()
    bad.loc[bad.index[0], "split"] = "test"
    with pytest.raises(ValueError, match="validation split only"):
        write_error_gallery(bad, fixture_dir, tmp_path / "g", "x")
    bad.to_csv(tmp_path / "predictions_test.csv", index=False)
    with pytest.raises(ValueError, match="validation split only"):
        load_predictions(tmp_path, "test")
    with pytest.raises(FileNotFoundError, match="evaluate"):
        load_predictions(tmp_path, "missing")


def test_cli_error_gallery_on_a_trained_run(splits, fixture_dir, tmp_path, capsys):
    splits.to_csv(tmp_path / "splits.csv", index=False)
    run = train_run({
        "run_name": "gallery_smoke",
        "seed": 0,
        "output_dir": str(tmp_path / "runs"),
        "data": {"splits_csv": str(tmp_path / "splits.csv"), "image_dir": str(fixture_dir), "size": 32},
        "model": {"name": "scratch_cnn", "widths": [8], "dropout": 0.0},
        "train": {"batch_size": 16, "epochs": 1, "patience": 0, "num_threads": 2},
    })
    out = tmp_path / "figs"
    assert main(["error-gallery", "--run", str(run), "--out", str(out), "--note", "SYNTHETIC"]) == 0
    summary = json.loads((out / "gallery_smoke_val" / "summary.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(run / "predictions_val.csv")
    assert summary["errors"] == int((pred.y_true != pred.y_pred).sum())
    assert not (run / "predictions_test.csv").exists()
    capsys.readouterr()

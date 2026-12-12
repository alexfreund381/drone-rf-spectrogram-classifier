"""The presentation figures: confound charts from committed result files, example figures from images."""

from pathlib import Path

from PIL import Image

from drone_rf.cli import main
from drone_rf.presentation_figures import THUMB_PIXELS, confound_figures, example_figures

ROOT = Path(__file__).resolve().parents[1]


def test_confound_figures_from_committed_results(tmp_path):
    written = confound_figures(ROOT / "artifacts" / "results", tmp_path)
    assert [p.name for p in written] == ["brightness_by_snr.png", "hidden_burst_by_snr.png"]
    for path in written:
        with Image.open(path) as im:
            assert im.size[0] > 500 and im.size[1] > 300


def test_example_figures_on_synthetic_images(fixture_dir, tmp_path):
    # the fixture has samples 0..3 of target0, 4..7 of target1, ... and labnoise from 24, each at -30, 0, 20 dB
    stems = {tag: f"IQdata_sample{4 * i}_{tag}_snr20db" for i, tag in enumerate(
        ["target0", "target1", "target2", "target3", "target4", "target5"])}
    stems["labnoise"] = "IQdata_sample24_labnoise_snr20db"
    written = example_figures(fixture_dir, tmp_path, stems=stems, strip=(5, "target1", (20, 0, -30)))
    assert {p.name for p in written} == {"example_drone.png", "example_background.png", "examples_by_tag.png",
                                         "snr_strip.png"}
    with Image.open(tmp_path / "example_drone.png") as im:
        assert im.size == (THUMB_PIXELS, THUMB_PIXELS) and im.mode == "L"


def test_cli_skips_examples_without_images(tmp_path, capsys):
    out = tmp_path / "figs"
    assert main(["presentation-figures", "--image-dir", str(tmp_path / "missing"), "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["brightness_by_snr.png", "hidden_burst_by_snr.png"]
    assert "skipped" in capsys.readouterr().out

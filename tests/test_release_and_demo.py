"""download-models checksum logic and demo output formatting. No network and no real checkpoint:
downloads are replaced by a fake fetch function, and the demo runs on a SYNTHETIC untrained model."""

import hashlib
from pathlib import Path

import pytest

from drone_rf import release
from drone_rf.cli import main
from drone_rf.demo import bar, collect_images, format_result, format_summary, run_demo, truth_from_name
from drone_rf.release import ASSETS, Asset, ChecksumError, asset_url, download_release, fetch_asset, sha256_file

PAYLOAD = b"pretend checkpoint bytes"
GOOD = Asset("model.pt", hashlib.sha256(PAYLOAD).hexdigest(), "model", "fake")


def fake_fetch(payload: bytes, calls: list | None = None):
    def fetch(url: str, target: Path) -> None:
        if calls is not None:
            calls.append(url)
        target.write_bytes(payload)

    return fetch


def test_fetch_asset_downloads_then_skips_a_present_file(tmp_path):
    calls: list[str] = []
    assert fetch_asset(GOOD, tmp_path, "https://x/model.pt", fake_fetch(PAYLOAD, calls)) == "downloaded"
    assert (tmp_path / "model.pt").read_bytes() == PAYLOAD
    assert fetch_asset(GOOD, tmp_path, "https://x/model.pt", fake_fetch(PAYLOAD, calls)) == "present"
    assert calls == ["https://x/model.pt"]  # the second call did not download again
    assert not list(tmp_path.glob("*.part"))


def test_wrong_checksum_is_refused_and_leaves_nothing_behind(tmp_path):
    with pytest.raises(ChecksumError, match="does not match"):
        fetch_asset(GOOD, tmp_path, "https://x/model.pt", fake_fetch(b"tampered"))
    assert not (tmp_path / "model.pt").exists()
    assert not list(tmp_path.glob("*.part"))


def test_corrupted_existing_file_is_replaced(tmp_path):
    (tmp_path / "model.pt").write_bytes(b"half a download")
    assert fetch_asset(GOOD, tmp_path, "u", fake_fetch(PAYLOAD)) == "downloaded"
    assert sha256_file(tmp_path / "model.pt") == GOOD.sha256


def test_download_release_routes_models_and_images_and_can_skip_images(tmp_path, monkeypatch):
    model = Asset("m.pt", hashlib.sha256(b"m").hexdigest(), "model", "")
    image = Asset("IQdata_sample1_target0_snr0db.png", hashlib.sha256(b"i").hexdigest(), "demo_image", "")
    monkeypatch.setattr(release, "ASSETS", (model, image))
    by_url = {asset_url(model, "o/r", "t"): b"m", asset_url(image, "o/r", "t"): b"i"}

    def fetch(url, target):
        target.write_bytes(by_url[url])

    paths = download_release(tmp_path / "runs", tmp_path / "demo", True, "o/r", "t", fetch, log=lambda s: None)
    assert paths == {"m.pt": tmp_path / "runs" / "m.pt", image.name: tmp_path / "demo" / image.name}
    only = download_release(tmp_path / "r2", tmp_path / "d2", False, "o/r", "t", fetch, log=lambda s: None)
    assert list(only) == ["m.pt"] and not (tmp_path / "d2").exists()


def test_release_table_is_well_formed():
    assert asset_url(ASSETS[0]) == (
        "https://github.com/alexfreund381/drone-rf-spectrogram-classifier/releases/download/models-v1/"
        "c1b_resnet18_all_snr.pt"
    )
    assert [a.kind for a in ASSETS].count("model") == 2
    for a in ASSETS:
        assert len(a.sha256) == 64 and int(a.sha256, 16) >= 0
        if a.kind == "demo_image":
            assert truth_from_name(a.name)[0] is not None  # the demo can show the file-name label


def test_truth_and_bar():
    assert truth_from_name("IQdata_sample3217_target1_snr-30db.png") == ("drone_rf", -30)
    assert truth_from_name("data/demo/IQdata_sample9382_labnoise_snr8db.png") == ("background_rf", 8)
    assert truth_from_name("my_photo.png") == (None, None)
    assert bar(0.0, 10) == "[..........]" and bar(1.0, 10) == "[##########]" and bar(0.54, 10) == "[#####.....]"
    assert bar(1.7, 4) == "[####]"  # clamped


def _result(image: str, p_drone: float) -> dict:
    return {
        "image": image,
        "scores_uncalibrated": {"background_rf": 1 - p_drone, "drone_rf": p_drone},
        "prediction": "drone_rf" if p_drone >= 0.5 else "background_rf",
    }


def test_format_result_marks_right_wrong_and_unknown():
    text = format_result(_result("data/demo/IQdata_sample3217_target1_snr-30db.png", 0.542), 0.0123)
    lines = text.splitlines()
    assert lines[0] == "IQdata_sample3217_target1_snr-30db.png   (file name says: DRONE RF, SNR -30 dB)"
    assert lines[1] == "  model says: DRONE RF   correct   (12 ms)"
    assert lines[2].startswith("  drone score 0.542 [################")
    wrong = format_result(_result("IQdata_sample9382_labnoise_snr8db.png", 0.9), 0.5)
    assert "SNR +8 dB" in wrong and "WRONG" in wrong
    unknown = format_result(_result("photo.png", 0.1), 0.5)
    assert "true class unknown" in unknown and "correct" not in unknown and "WRONG" not in unknown
    assert all(ord(ch) < 128 for ch in text + wrong + unknown)  # safe on any Windows console


def test_format_summary_counts_only_known_names():
    results = [_result("IQdata_sample1_target0_snr0db.png", 0.9), _result("IQdata_sample2_labnoise_snr0db.png", 0.8),
               _result("x.png", 0.1)]
    text = format_summary(results, "resnet18", "runs/x/ck.pt", 1.234, {"git_commit": "abcdef123", "split_hash": "h"})
    assert text.startswith("3 image(s); 1 of 2 match the class in the file name.")
    assert "pretrained ResNet18 from ck.pt (loaded in 1.2 s; trained at commit abcdef1, split h)" in text


def test_collect_images_puts_demo_images_in_planned_order(tmp_path):
    names = [a.name for a in ASSETS if a.kind == "demo_image"]
    for n in [*reversed(names), "a_extra.png"]:
        (tmp_path / n).write_bytes(b"")
    single = tmp_path / "elsewhere" / "solo.png"
    assert [p.name for p in collect_images([tmp_path])] == [*names, "a_extra.png"]
    assert collect_images([single]) == [single]


def test_demo_runs_on_a_synthetic_checkpoint(tmp_path, fixture_dir):
    """SYNTHETIC: an untrained scratch CNN saved like a real checkpoint; proves the command runs, nothing else."""
    import torch

    from drone_rf.models import build_model

    model = build_model({"name": "scratch_cnn"})
    ckpt = tmp_path / "fake.pt"
    torch.save({"config": {"model": {"name": "scratch_cnn"}, "data": {"size": 48}},
                "model_state": model.state_dict(), "git_commit": "synthetic", "split_hash": "none"}, ckpt)
    images = sorted((fixture_dir / "images").glob("*.png"))[:2]
    lines: list[str] = []
    results = run_demo(ckpt, images, echo=lines.append)
    assert len(results) == 2 and "2 image(s)" in lines[-1]
    assert main(["demo", "--checkpoint", str(ckpt), "--images", str(images[0])]) == 0
    assert main(["demo", "--checkpoint", str(tmp_path / "missing.pt")]) == 2

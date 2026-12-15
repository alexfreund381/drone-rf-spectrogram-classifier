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


def _synthetic_checkpoint(tmp_path):
    """SYNTHETIC: an untrained scratch CNN saved like a real checkpoint; proves the code runs, nothing else."""
    import torch

    from drone_rf.models import build_model

    ckpt = tmp_path / "fake.pt"
    torch.save({"config": {"model": {"name": "scratch_cnn"}, "data": {"size": 48}},
                "model_state": build_model({"name": "scratch_cnn"}).state_dict(), "git_commit": "synthetic",
                "split_hash": "none"}, ckpt)
    return ckpt


def test_render_image_has_the_requested_rows_and_columns(tmp_path):
    from PIL import Image

    from drone_rf.demo_view import UPPER_HALF, render_image

    img = tmp_path / "wide.png"
    Image.linear_gradient("L").resize((200, 100)).save(img)  # 2:1 picture
    rows = render_image(img, 60, color=True)
    assert len(rows) == 15  # 60 columns * (100 / 200) / 2 pixel rows per cell
    assert all(r.count(UPPER_HALF) == 60 and r.endswith("\x1b[0m") for r in rows)
    assert "\x1b[38;5;232m" in rows[0] and "\x1b[48;5;255m" in rows[-1]  # dark top, bright bottom, grayscale ramp
    short = render_image(img, 60, max_rows=8, color=True)
    assert len(short) == 8 and short[0].count(UPPER_HALF) == 32  # narrower to fit the rows; never cut
    square = tmp_path / "square.png"
    Image.linear_gradient("L").resize((64, 64)).save(square)
    assert [r.count(UPPER_HALF) for r in render_image(square, 80, max_rows=24)] == [48] * 24  # shape kept
    plain = render_image(img, 40, color=False)
    assert len(plain) == 10 and all(len(r) == 40 and r.isascii() for r in plain)
    assert set(plain[0]) == {" "} and set(plain[-1]) == {"@"}


def test_default_demo_output_has_no_escape_codes(tmp_path, fixture_dir, capsys):
    ckpt = _synthetic_checkpoint(tmp_path)
    image = sorted((fixture_dir / "images").glob("*.png"))[0]
    assert main(["demo", "--checkpoint", str(ckpt), "--images", str(image)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("== scratch CNN: classifying 1 spectrogram(s)\n\n")
    assert "\x1b" not in out and out.isascii()


def test_demo_view_steps_and_falls_back_to_plain_text(tmp_path, fixture_dir, capsys, monkeypatch):
    """SYNTHETIC checkpoint: checks the screen layout and the Enter pauses, not any result."""
    from drone_rf.demo_view import run_demo_view

    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")  # a terminal without inline images
    monkeypatch.setenv("TERM", "xterm-256color")

    ckpt = _synthetic_checkpoint(tmp_path)
    images = sorted((fixture_dir / "images").glob("*.png"))[:2]
    out, waits = [], []
    results = run_demo_view(ckpt, images, step=True, echo=out.append, wait=waits.append, color=True, columns=70, lines=40)
    text = "\n".join(out)
    assert len(results) == 2 and len(waits) == 5  # before each image, before each answer, before the summary
    assert text.startswith("\x1b[2J\x1b[H") and "▀" in text and "Image 2 of 2" in text and "Summary" in text
    plain: list[str] = []
    run_demo_view(ckpt, images, echo=plain.append, wait=waits.append, color=False, columns=70, lines=40)
    assert len(waits) == 5  # no pauses without step
    assert "Terminal preview: about 40 x 40 pixels" in "\n".join(plain)  # half of 40 lines is 20 rows; square fixture
    assert "the 48 x 48 original, resized to 48 x 48 grayscale" in "\n".join(plain)
    opened: list[Path] = []
    run_demo_view(ckpt, images, open_images=True, opener=lambda p: opened.append(p), echo=plain.append, color=False)
    assert opened == images
    failed: list[str] = []
    run_demo_view(ckpt, images[:1], open_images=True, opener=lambda p: "could not open it", echo=failed.append, color=False)
    assert any("could not open it" in line for line in failed)  # a missing viewer does not stop the demo
    assert "\x1b" not in "\n".join(plain) and "Drone score:" in "\n".join(plain)
    assert main(["demo", "--show", "--checkpoint", str(ckpt), "--images", str(images[0])]) == 0
    assert "\x1b" not in capsys.readouterr().out  # pytest's captured stdout is not a terminal


def test_inline_image_escapes_carry_the_original_png(tmp_path):
    import base64
    import re

    from PIL import Image

    from drone_rf.demo_view import fit_cells, graphics_protocol, inline_image

    assert graphics_protocol({"TERM_PROGRAM": "ghostty", "TERM": "xterm-ghostty"}) == "kitty"
    assert graphics_protocol({"TERM": "xterm-kitty"}) == "kitty"
    assert graphics_protocol({"TERM_PROGRAM": "iTerm.app"}) == "iterm"
    assert graphics_protocol({"TERM_PROGRAM": "WezTerm"}) == "iterm"
    assert graphics_protocol({"TERM_PROGRAM": "Apple_Terminal", "TERM": "xterm-256color"}) is None
    assert graphics_protocol({"TERM_PROGRAM": "ghostty", "TMUX": "/tmp/x"}) is None  # tmux swallows the escape
    assert fit_cells(1.0, 80, 24) == (48, 24) and fit_cells(1.0, 60, None) == (60, 30)

    png = tmp_path / "noise.png"
    Image.effect_noise((200, 200), 64).save(png)  # incompressible, so the kitty data needs several chunks
    data = png.read_bytes()
    kitty = inline_image(png, 48, 24, "kitty")
    parts = re.findall(r"\x1b_G([^;]*);([^\x1b]*)\x1b\\", kitty)
    assert len(parts) > 1 and parts[0][0] == "f=100,a=T,q=2,c=48,r=24,m=1" and parts[-1][0] == "m=0"
    assert all(len(chunk) <= 4096 for _, chunk in parts)
    assert base64.b64decode("".join(chunk for _, chunk in parts)) == data
    iterm = inline_image(png, 48, 24, "iterm")
    assert iterm.startswith(f"\x1b]1337;File=inline=1;size={len(data)};width=48;height=24;") and iterm.endswith("\x07")
    assert base64.b64decode(iterm.split(":", 1)[1][:-1]) == data


def test_demo_view_uses_inline_images_only_when_allowed(tmp_path, fixture_dir, monkeypatch):
    """SYNTHETIC checkpoint: checks which picture path is taken, not any result."""
    from drone_rf.demo_view import run_demo_view

    ckpt = _synthetic_checkpoint(tmp_path)
    images = sorted((fixture_dir / "images").glob("*.png"))[:1]
    monkeypatch.setenv("TERM_PROGRAM", "ghostty")
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("STY", raising=False)
    out: list[str] = []
    run_demo_view(ckpt, images, echo=out.append, color=True, columns=70, lines=40)
    text = "\n".join(out)
    assert "\x1b_Gf=100" in text and "\u2580" not in text and "The original 48 x 48 PNG, unchanged." in text
    out.clear()
    run_demo_view(ckpt, images, blocks=True, echo=out.append, color=True, columns=70, lines=40)
    assert "\x1b_G" not in "\n".join(out[1:]) and "\u2580" in "\n".join(out)  # --blocks forces half blocks
    out.clear()
    run_demo_view(ckpt, images, echo=out.append, color=False, columns=70, lines=40)
    assert "\x1b" not in "\n".join(out)  # no colour means no image escapes either


def test_graphics_detection_covers_rex_and_the_override_flag():
    from drone_rf.demo_view import graphics_protocol

    assert graphics_protocol({"TERM_PROGRAM": "rex", "TERM": "xterm-256color"}) == "kitty"  # Rex on the presenter's Mac
    assert graphics_protocol({"TERM_PROGRAM": "Rex", "TERM": "xterm-256color"}) == "kitty"  # case does not matter
    assert graphics_protocol({"TERM": "xterm-rex"}) == "kitty"
    assert graphics_protocol({"TERM_PROGRAM": "GHOSTTY"}) == "kitty"
    env = {"TERM_PROGRAM": "Apple_Terminal", "TERM": "xterm-256color"}
    assert graphics_protocol(env, "auto") is None
    assert graphics_protocol(env, "kitty") == "kitty" and graphics_protocol(env, "iterm") == "iterm"
    assert graphics_protocol({"TERM_PROGRAM": "rex"}, "blocks") is None
    with pytest.raises(ValueError):
        graphics_protocol(env, "sixel")


def _screens(events: list[tuple[str, str]]) -> list[int]:
    """Terminal rows each screen of the view uses (a screen starts at a clear), counting an inline image as the
    rows it asks for and each Enter prompt as one row; the last prompt is the row the cursor waits on."""
    import re

    from drone_rf.demo_view import CLEAR

    screens: list[int] = []
    for kind, text in events:
        if kind == "echo" and CLEAR in text:
            screens.append(0)
            text = text.split(CLEAR, 1)[1]
        if kind == "wait":
            screens[-1] += 1
            continue
        image = re.search(r"\x1b_G[^;]*r=(\d+)", text) or re.search(r"\x1b\]1337;File=[^:]*height=(\d+)", text)
        text = re.sub(r"\x1b_G[^\x1b]*\x1b\\\\|\x1b\]1337;[^\x07]*\x07", "", text)
        screens[-1] += text.count("\n") + 1 + (int(image.group(1)) - 1 if image else 0)
    return screens


@pytest.mark.parametrize("graphics", ["blocks", "kitty", "iterm"])
@pytest.mark.parametrize("lines", [24, 30, 50])
def test_each_image_screen_fits_the_window_height(tmp_path, fixture_dir, graphics, lines):
    """SYNTHETIC checkpoint: checks the layout only. With --step every screen fits, so the terminal never scrolls."""
    from drone_rf.demo_view import CLEAR, run_demo_view

    ckpt = _synthetic_checkpoint(tmp_path)
    images = sorted((fixture_dir / "images").glob("*.png"))[:2]
    events: list[tuple[str, str]] = []
    run_demo_view(ckpt, images, step=True, graphics=graphics, color=True, columns=100, lines=lines,
                  echo=lambda t: events.append(("echo", t)), wait=lambda t: events.append(("wait", t)))
    text = "\n".join(t for _, t in events)
    assert text.count(CLEAR) == 4  # start, image 1, image 2, summary
    assert ("\u2580" in text) == (graphics == "blocks")  # an inline image never comes with the half-block picture
    screens = _screens(events)
    assert len(screens) == 4 and all(rows <= lines for rows in screens), screens
    assert screens[1] <= lines // 2 + 16  # by default the picture takes at most about half the window


def test_cli_graphics_flag_reaches_the_view(tmp_path, fixture_dir, monkeypatch):
    from drone_rf import demo_view

    ckpt = _synthetic_checkpoint(tmp_path)
    image = sorted((fixture_dir / "images").glob("*.png"))[0]
    seen: list[tuple] = []
    monkeypatch.setattr(demo_view, "run_demo_view", lambda *a, **k: seen.append((k["graphics"], k["blocks"])))
    assert main(["demo", "--graphics", "kitty", "--checkpoint", str(ckpt), "--images", str(image)]) == 0
    assert main(["demo", "--show", "--blocks", "--checkpoint", str(ckpt), "--images", str(image)]) == 0
    assert seen == [("kitty", False), ("auto", True)]
    with pytest.raises(SystemExit):
        main(["demo", "--graphics", "sixel"])


def test_demo_view_image_width_and_half_height_default(tmp_path, fixture_dir, monkeypatch):
    """SYNTHETIC checkpoint: checks picture sizing only (--image-width and the half-window default)."""
    import re

    from drone_rf.cli import build_parser
    from drone_rf.demo_view import image_width, run_demo_view

    assert image_width(120) == 80 and image_width(120, 30) == 30
    assert image_width(120, 3) == 12 and image_width(40, 200) == 36  # floor of 12, never wider than the window
    ckpt = _synthetic_checkpoint(tmp_path)
    images = sorted((fixture_dir / "images").glob("*.png"))[:1]  # square PNGs
    monkeypatch.setenv("TERM_PROGRAM", "ghostty")
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("STY", raising=False)

    def kitty_box(**kw):
        out: list[str] = []
        run_demo_view(ckpt, images, echo=out.append, color=True, columns=120, lines=60, **kw)
        return re.search(r"c=(\d+),r=(\d+)", "\n".join(out)).groups()

    assert kitty_box() == ("60", "30")  # default: at most half of the 60-line window
    assert kitty_box(picture_width=30) == ("30", "15")
    out: list[str] = []
    run_demo_view(ckpt, images, blocks=True, picture_width=20, echo=out.append, color=True, columns=120, lines=60)
    assert max(line.count("▀") for line in "\n".join(out).splitlines()) == 20
    args = build_parser().parse_args(["demo", "--show", "--step", "--image-width", "30"])
    assert args.image_width == 30

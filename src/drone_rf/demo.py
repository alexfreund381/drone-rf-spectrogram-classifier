"""Live classroom demo: classify a few prepared spectrogram PNGs and print one readable block per image.

The network sees the pixels only. The true class and SNR printed next to each prediction come from
the file name (``IQdata_sample<N>_<tag>_snr<S>db.png``) and are shown to the audience for comparison;
they are never given to the model. Scores are uncalibrated softmax outputs, not probabilities you can
trust at face value.
"""

from __future__ import annotations

import time
from pathlib import Path

from .manifest import parse_stem
from .sources import BACKGROUND_TAG, CLASS_NAMES

BAR_WIDTH = 30
SHOWN_NAME = {"drone_rf": "DRONE RF", "background_rf": "BACKGROUND (Wi-Fi/Bluetooth)"}
MODEL_NAME = {"resnet18": "pretrained ResNet18", "scratch_cnn": "scratch CNN"}


def _demo_order(path: Path) -> tuple[int, str]:
    """The release's demo images first, in the planned order (easy drone, background, hard case)."""
    from .release import ASSETS

    names = [a.name for a in ASSETS if a.kind == "demo_image"]
    return (names.index(path.name) if path.name in names else len(names), path.name)


def collect_images(paths: list[str | Path]) -> list[Path]:
    """Expand directories to their ``*.png`` files (demo images in planned order, then by name); keep files as given."""
    images: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            images.extend(sorted(p.glob("*.png"), key=_demo_order))
        else:
            images.append(p)
    return images


def truth_from_name(image: str | Path) -> tuple[str | None, int | None]:
    """(true class name, SNR in dB) from the dataset file name, or (None, None) for other names."""
    parsed = parse_stem(Path(image).stem)
    if parsed is None:
        return None, None
    return CLASS_NAMES[0 if parsed.class_tag == BACKGROUND_TAG else 1], parsed.snr_db


def bar(p: float, width: int = BAR_WIDTH) -> str:
    """ASCII bar (works in every Windows console code page)."""
    filled = round(max(0.0, min(1.0, p)) * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


def format_result(result: dict, seconds: float) -> str:
    """Three short lines for one image: name and file-name truth, prediction, drone-score bar."""
    name = Path(result["image"]).name
    truth, snr = truth_from_name(name)
    p_drone = float(result["scores_uncalibrated"]["drone_rf"])
    pred = result["prediction"]
    if truth is None:
        head = f"{name}   (true class unknown: not a dataset file name)"
        verdict = ""
    else:
        head = f"{name}   (file name says: {SHOWN_NAME[truth]}, SNR {snr:+d} dB)"
        verdict = "   correct" if pred == truth else "   WRONG"
    return (
        f"{head}\n"
        f"  model says: {SHOWN_NAME[pred]}{verdict}   ({seconds * 1000:.0f} ms)\n"
        f"  drone score {p_drone:.3f} {bar(p_drone)}"
    )


def format_summary(results: list[dict], model_name: str, checkpoint: str, load_seconds: float, ckpt: dict) -> str:
    known = [r for r in results if truth_from_name(r["image"])[0] is not None]
    right = sum(r["prediction"] == truth_from_name(r["image"])[0] for r in known)
    return (
        f"{len(results)} image(s); {right} of {len(known)} match the class in the file name.\n"
        f"Model: {MODEL_NAME.get(model_name, model_name)} from {Path(checkpoint).name} (loaded in {load_seconds:.1f} s; "
        f"trained at commit {str(ckpt.get('git_commit', 'unknown'))[:7]}, split {ckpt.get('split_hash', 'unknown')}).\n"
        "The model sees only the pixels; the file name is shown for comparison. Scores are uncalibrated."
    )


def run_demo(checkpoint: str | Path, images: list[Path], echo=print) -> list[dict]:
    from .infer import predict_loaded
    from .train import load_checkpoint

    t0 = time.perf_counter()
    model, ckpt = load_checkpoint(checkpoint)
    load_seconds = time.perf_counter() - t0
    model_name = ckpt["config"]["model"]["name"]
    echo(f"== {MODEL_NAME.get(model_name, model_name)}: classifying {len(images)} spectrogram(s)\n")
    results = []
    for image in images:
        t = time.perf_counter()
        result = predict_loaded(model, ckpt, checkpoint, image)
        echo(format_result(result, time.perf_counter() - t) + "\n")
        results.append(result)
    echo(format_summary(results, model_name, str(checkpoint), load_seconds, ckpt))
    return results

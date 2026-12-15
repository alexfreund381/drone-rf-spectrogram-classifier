"""Presentation view for the live demo (``demo --show``): one screen per image with the spectrogram drawn in the terminal.

The plain ``demo`` output (``demo.py``) is unchanged; this view is opt-in. Each image is drawn with Unicode upper
half blocks (``▀``): the top pixel is the character's foreground colour and the bottom pixel its background
colour, so one character cell shows two pixel rows. Colours come from the 256-colour grayscale ramp (codes
232-255), which macOS Terminal.app and Windows Terminal both support; 24-bit colour is avoided on purpose.

When standard output is not a terminal, or ``NO_COLOR`` is set, the view prints plain text with no escape codes
and draws the image with ASCII shade characters instead. What the model sees is unchanged: it still gets only
the pixels, at its own input size; the terminal picture is a smaller copy for the audience.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageOps

from .demo import MODEL_NAME, SHOWN_NAME, bar, truth_from_name

UPPER_HALF = "▀"  # ▀
FULL, LIGHT = "█", "░"  # █ ░
ASCII_RAMP = " .:-=+*#%@"  # dark to bright
RESET, BOLD, DIM = "\x1b[0m", "\x1b[1m", "\x1b[2m"
GREEN, RED, YELLOW, GREY = "\x1b[38;5;34m", "\x1b[38;5;160m", "\x1b[38;5;214m", "\x1b[38;5;244m"
CLEAR = "\x1b[2J\x1b[H"
MARGIN = "  "
MAX_IMAGE_WIDTH = 80
MIN_IMAGE_WIDTH = 40
VIEW_BAR_WIDTH = 40


def use_color(stream=None) -> bool:
    """Colour only on a real terminal and only when NO_COLOR is not set (https://no-color.org)."""
    stream = stream or sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def image_width(columns: int | None = None) -> int:
    """Picture width in character cells: the terminal width minus margins, between 20 and 80."""
    columns = columns or shutil.get_terminal_size((100, 40)).columns
    return max(20, min(MAX_IMAGE_WIDTH, columns - 2 * len(MARGIN)))


def _gray(v: int) -> int:
    """0..255 brightness to a code on the 24-step grayscale ramp (232 = darkest, 255 = brightest)."""
    return 232 + round(v / 255 * 23)


def render_image(path: str | Path, width: int, max_rows: int | None = None, color: bool = True) -> list[str]:
    """The image as lines of character cells, at most ``width`` wide and ``max_rows`` tall (no margin added).

    Each cell covers one pixel column and two pixel rows, which keeps the picture's shape because a terminal
    cell is about twice as tall as it is wide. If the picture is too tall for ``max_rows`` it is drawn
    narrower, down to ``MIN_IMAGE_WIDTH`` cells; only below that is it squashed vertically (never cut).
    For the audience only, the small copy's contrast is stretched (``ImageOps.autocontrast``): the dataset's
    spectrograms are mid-grey with faint bright bursts. The model never sees this copy.
    """
    with Image.open(path) as im:
        gray = im.convert("L")
    aspect = gray.height / gray.width
    rows = max(1, round(width * aspect / 2))
    if max_rows and rows > max_rows:
        width = max(min(width, MIN_IMAGE_WIDTH), round(max_rows * 2 / aspect))
        rows = max(1, min(max_rows, round(width * aspect / 2)))
    small = ImageOps.autocontrast(gray.resize((width, rows * 2), Image.Resampling.LANCZOS), cutoff=1)
    px = small.load()
    lines = []
    for r in range(rows):
        if color:
            cells, last = [], None
            for c in range(width):
                pair = (_gray(px[c, 2 * r]), _gray(px[c, 2 * r + 1]))
                if pair != last:  # only send a colour code when the colour changes
                    cells.append(f"\x1b[38;5;{pair[0]}m\x1b[48;5;{pair[1]}m")
                    last = pair
                cells.append(UPPER_HALF)
            lines.append("".join(cells) + RESET)
        else:
            mean = [(px[c, 2 * r] + px[c, 2 * r + 1]) / 2 for c in range(width)]
            lines.append("".join(ASCII_RAMP[min(len(ASCII_RAMP) - 1, int(v / 256 * len(ASCII_RAMP)))] for v in mean))
    return lines


class _Style:
    def __init__(self, color: bool):
        self.color = color

    def __call__(self, text: str, *codes: str) -> str:
        return "".join(codes) + text + RESET if self.color and codes else text


def score_bar(p: float, color: bool, width: int = VIEW_BAR_WIDTH) -> str:
    """Coloured block bar on a terminal; the ASCII bar of the plain demo otherwise."""
    if not color:
        return bar(p, width)
    filled = round(max(0.0, min(1.0, p)) * width)
    return YELLOW + FULL * filled + GREY + LIGHT * (width - filled) + RESET


def format_reveal(result: dict, seconds: float, color: bool) -> list[str]:
    """The model's answer, verdict (green correct / red wrong) and drone-score bar."""
    s = _Style(color)
    truth, _ = truth_from_name(result["image"])
    pred = result["prediction"]
    p_drone = float(result["scores_uncalibrated"]["drone_rf"])
    if truth is None:
        verdict = s("(true class unknown)", DIM)
    elif pred == truth:
        verdict = s("correct", BOLD, GREEN)
    else:
        verdict = s("WRONG", BOLD, RED)
    return [
        f"{MARGIN}Model says:   {s(SHOWN_NAME[pred], BOLD)}   {verdict}   {s(f'({seconds * 1000:.0f} ms)', DIM)}",
        "",
        f"{MARGIN}Drone score:  {p_drone:.3f}  {score_bar(p_drone, color)}",
        f"{MARGIN}{s('(0 = background, 1 = drone; the line is 0.5; scores are uncalibrated)', DIM)}",
    ]


def run_demo_view(
    checkpoint: str | Path,
    images: list[Path],
    step: bool = False,
    echo: Callable[[str], None] = print,
    wait: Callable[[str], object] = input,
    color: bool | None = None,
    columns: int | None = None,
    lines: int | None = None,
) -> list[dict]:
    """Classify ``images`` one screen at a time. With ``step``, wait for Enter before each picture and each answer."""
    from .infer import predict_loaded
    from .train import load_checkpoint

    color = use_color() if color is None else color
    s = _Style(color)
    size = shutil.get_terminal_size((100, 40))
    width = image_width(columns or size.columns)
    max_rows = max(8, (lines or size.lines) - 16)  # leave room for the text around the picture

    def clear() -> None:
        if color:
            echo(CLEAR)

    def pause(what: str) -> None:
        if step:
            wait(f"{MARGIN}{s(f'[Enter] {what}', DIM)} ")

    clear()
    echo(f"\n{MARGIN}{s('Drone RF or background?', BOLD)}   live demo\n")
    echo(f"{MARGIN}Loading the model ...")
    t0 = time.perf_counter()
    model, ckpt = load_checkpoint(checkpoint)
    load_seconds = time.perf_counter() - t0
    model_name = ckpt["config"]["model"]["name"]
    shown_model = MODEL_NAME.get(model_name, model_name)
    echo(f"{MARGIN}{shown_model} ready ({load_seconds:.1f} s). {len(images)} spectrogram(s) to classify.\n")
    results = []
    for i, image in enumerate(images, 1):
        pause("show the next spectrogram")
        if step:
            clear()
        name = Path(image).name
        truth, snr = truth_from_name(name)
        echo(f"\n{MARGIN}{s(f'Image {i} of {len(images)}', BOLD)}   {s(shown_model, DIM)}\n")
        echo("\n".join(MARGIN + row for row in render_image(image, width, max_rows, color)))
        echo(f"\n{MARGIN}{name}")
        echo(f"{MARGIN}File name says: {SHOWN_NAME[truth]}, SNR {snr:+d} dB" if truth
             else f"{MARGIN}File name says: nothing (not a dataset file name)")
        echo("")
        pause("ask the model")
        t = time.perf_counter()
        result = predict_loaded(model, ckpt, checkpoint, image)
        echo("\n".join(format_reveal(result, time.perf_counter() - t, color)) + "\n")
        results.append(result)

    pause("summary")
    if step:
        clear()
    known = [r for r in results if truth_from_name(r["image"])[0] is not None]
    right = sum(r["prediction"] == truth_from_name(r["image"])[0] for r in known)
    tally = s(f"{right} of {len(known)}", BOLD, GREEN if right == len(known) else RED)
    echo(f"\n{MARGIN}{s('Summary', BOLD)}\n")
    echo(f"{MARGIN}{len(results)} image(s); {tally} match the class in the file name.\n")
    echo(f"{MARGIN}Model: {shown_model} from {Path(checkpoint).name}")
    commit = str(ckpt.get("git_commit", "unknown"))[:7]
    echo(f"{MARGIN}Trained at commit {commit}, split {ckpt.get('split_hash', 'unknown')}.\n")
    echo(f"{MARGIN}The model sees only the pixels; the file name is shown for comparison.")
    echo(f"{MARGIN}Scores are uncalibrated.\n")
    return results

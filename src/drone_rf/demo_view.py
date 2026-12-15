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

import base64
import os
import re
import shutil
import subprocess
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
MIN_IMAGE_WIDTH = 12  # floor for --image-width and for fitting a short window
VIEW_BAR_WIDTH = 40
GRAPHICS_CHOICES = ("auto", "kitty", "iterm", "blocks")
# Lines one image screen needs besides the picture: blank + title + blank, 2 caption lines, blank, file name,
# file-name truth, blank, the "ask the model" prompt, the 4-line answer, blank, and the next prompt's line.
TEXT_LINES = 16


def use_color(stream=None) -> bool:
    """Colour only on a real terminal and only when NO_COLOR is not set (https://no-color.org)."""
    stream = stream or sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def image_width(columns: int | None = None, requested: int | None = None) -> int:
    """Picture width in character cells: the terminal width minus margins, between 20 and 80.

    ``requested`` (``demo --image-width``) replaces the 80-cell maximum and may go down to ``MIN_IMAGE_WIDTH``.
    """
    columns = columns or shutil.get_terminal_size((100, 40)).columns
    room = columns - 2 * len(MARGIN)
    if requested:
        return max(MIN_IMAGE_WIDTH, min(requested, room))
    return max(20, min(MAX_IMAGE_WIDTH, room))


def graphics_protocol(env: dict | None = None, choice: str = "auto") -> str | None:
    """Which full-quality inline image escape to send: "kitty", "iterm", or None (use half blocks).

    ``choice`` is the ``--graphics`` flag: "kitty" or "iterm" forces that escape, "blocks" forces half blocks,
    and "auto" reads the environment. Ghostty, kitty and Rex speak the kitty graphics protocol; iTerm2 and
    WezTerm speak the iTerm2 one. Terminal.app, Windows Terminal and anything inside tmux/screen get the
    half-block picture, which works everywhere.
    """
    if choice not in GRAPHICS_CHOICES:
        raise ValueError(f"graphics must be one of {', '.join(GRAPHICS_CHOICES)}, not {choice!r}")
    if choice != "auto":
        return None if choice == "blocks" else choice
    env = os.environ if env is None else env
    if env.get("TMUX") or env.get("STY"):
        return None
    program, term = env.get("TERM_PROGRAM", "").lower(), env.get("TERM", "").lower()
    if program in ("iterm.app", "wezterm"):
        return "iterm"
    if program in ("ghostty", "rex") or any(name in term for name in ("kitty", "ghostty", "rex")):
        return "kitty"
    return None


def fit_cells(aspect: float, width: int, max_rows: int | None, min_width: int = MIN_IMAGE_WIDTH) -> tuple[int, int]:
    """(columns, rows) of character cells for a picture of height/width ``aspect``; a cell is about 1 wide, 2 tall.

    If the picture is too tall for ``max_rows`` it is drawn narrower, down to ``min_width`` cells; only
    below that is it squashed vertically (never cut).
    """
    rows = max(1, round(width * aspect / 2))
    if max_rows and rows > max_rows:
        width = max(min(width, min_width), round(max_rows * 2 / aspect))
        rows = max(1, min(max_rows, round(width * aspect / 2)))
    return width, rows


def inline_image(path: str | Path, columns: int, rows: int, protocol: str) -> str:
    """The original PNG file, unchanged, as one terminal escape that draws it in a ``columns`` x ``rows`` cell box."""
    data = Path(path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    if protocol == "iterm":
        return (f"\x1b]1337;File=inline=1;size={len(data)};width={columns};height={rows};"
                f"preserveAspectRatio=1:{b64}\x07")
    # kitty graphics protocol: PNG (f=100), transmit and show (a=T), no replies (q=2), sent in 4096-byte chunks
    chunks = [b64[i:i + 4096] for i in range(0, len(b64), 4096)] or [""]
    out = []
    for i, chunk in enumerate(chunks):
        more = int(i < len(chunks) - 1)
        keys = f"f=100,a=T,q=2,c={columns},r={rows},m={more}" if i == 0 else f"m={more}"
        out.append(f"\x1b_G{keys};{chunk}\x1b\\")
    return "".join(out)


KITTY_DELETE_ALL = "\x1b_Ga=d,q=2\x1b\\"


def _gray(v: int) -> int:
    """0..255 brightness to a code on the 24-step grayscale ramp (232 = darkest, 255 = brightest)."""
    return 232 + round(v / 255 * 23)


def render_image(path: str | Path, width: int, max_rows: int | None = None, color: bool = True) -> list[str]:
    """The image as lines of character cells, at most ``width`` wide and ``max_rows`` tall (no margin added).

    Each cell covers one pixel column and two pixel rows, which keeps the picture's shape because a terminal
    cell is about twice as tall as it is wide. The size follows ``fit_cells``.
    For the audience only, the small copy's contrast is stretched (``ImageOps.autocontrast``): the dataset's
    spectrograms are mid-grey with faint bright bursts. The model never sees this copy.
    """
    with Image.open(path) as im:
        gray = im.convert("L")
    width, rows = fit_cells(gray.height / gray.width, width, max_rows)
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


def visible_width(line: str) -> int:
    """Character cells a rendered line takes on screen (escape codes take none)."""
    return len(re.sub(r"\x1b\[[0-9;]*m", "", line))


def preview_caption(path: str | Path, preview: list[str], model_size: int) -> list[str]:
    """Honest two-line label for the terminal picture: its real size, and what the model actually receives."""
    with Image.open(path) as im:
        w, h = im.size
    cols = visible_width(preview[0]) if preview else 0
    return [f"Terminal preview: about {cols} x {2 * len(preview)} pixels, contrast stretched.",
            f"The model sees the {w} x {h} original, resized to {model_size} x {model_size} grayscale."]


def open_original(path: str | Path) -> str | None:
    """Open the original PNG in the system image viewer; returns an error message instead of raising."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:  # a missing viewer must not stop the demo
        return f"could not open the original image ({e})"
    return None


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
    open_images: bool = False,
    blocks: bool = False,
    graphics: str = "auto",
    opener: Callable[[Path], str | None] = open_original,
    echo: Callable[[str], None] = print,
    wait: Callable[[str], object] = input,
    color: bool | None = None,
    columns: int | None = None,
    lines: int | None = None,
    picture_width: int | None = None,
) -> list[dict]:
    """Classify ``images`` one screen at a time. With ``step``, wait for Enter before each picture and each answer.

    With ``open_images``, each original PNG is also opened in the system image viewer when its screen comes up.
    In Ghostty, kitty, Rex, iTerm2 or WezTerm the original PNG is drawn inline at full quality
    (``graphics_protocol``); ``graphics`` overrides the choice and ``blocks`` is the same as ``graphics="blocks"``.
    With an inline image the half-block picture is never printed. Each image screen is sized to fit the window
    height (``TEXT_LINES`` plus the picture), so with ``step`` nothing scrolls. By default the picture also takes
    at most about half the window height, so a zoomed-in terminal keeps readable text; ``picture_width``
    (``--image-width``) sets the width in cells yourself.
    """
    from .infer import predict_loaded
    from .train import load_checkpoint

    color = use_color() if color is None else color
    s = _Style(color)
    size = shutil.get_terminal_size((100, 40))
    width = image_width(columns or size.columns, picture_width)
    # leave room for the text around the picture, so one image screen fits the window without scrolling
    window = lines or size.lines
    max_rows = max(4, window - TEXT_LINES - int(open_images))
    if not picture_width:  # default: the picture takes at most about half the window height
        max_rows = min(max_rows, max(4, window // 2))
    protocol = None if not color else graphics_protocol(choice="blocks" if blocks else graphics)

    def clear() -> str:
        """Escape that removes inline images and clears the screen; printed in front of the next line, so the
        clear itself adds no blank line."""
        return (KITTY_DELETE_ALL if protocol == "kitty" else "") + CLEAR if color else ""

    def pause(what: str) -> None:
        if step:
            wait(f"{MARGIN}{s(f'[Enter] {what}', DIM)} ")

    echo(f"{clear()}\n{MARGIN}{s('Drone RF or background?', BOLD)}   live demo\n")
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
        name = Path(image).name
        truth, snr = truth_from_name(name)
        top = clear() if step else ""
        echo(f"{top}\n{MARGIN}{s(f'Image {i} of {len(images)}', BOLD)}   {s(shown_model, DIM)}\n")
        model_size = int(ckpt["config"]["data"]["size"])
        if protocol:
            with Image.open(image) as im:
                w, h = im.size
            cols, rows = fit_cells(h / w, width, max_rows, min_width=1)  # keep the shape: never squash the PNG
            # the terminal leaves the cursor on the picture's last row, so the newline puts the caption right below
            echo(MARGIN + inline_image(image, cols, rows, protocol))
            caption = [f"The original {w} x {h} PNG, unchanged.",
                       f"The model sees it resized to {model_size} x {model_size} grayscale."]
        else:
            preview = render_image(image, width, max_rows, color)
            echo("\n".join(MARGIN + row for row in preview))
            caption = preview_caption(image, preview, model_size)
        for line in caption:
            echo(f"{MARGIN}{s(line, DIM)}")
        if open_images and (problem := opener(Path(image))):
            echo(f"{MARGIN}{s(problem, DIM)}")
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
    known = [r for r in results if truth_from_name(r["image"])[0] is not None]
    right = sum(r["prediction"] == truth_from_name(r["image"])[0] for r in known)
    tally = s(f"{right} of {len(known)}", BOLD, GREEN if right == len(known) else RED)
    echo(f"{clear() if step else ''}\n{MARGIN}{s('Summary', BOLD)}\n")
    echo(f"{MARGIN}{len(results)} image(s); {tally} match the class in the file name.\n")
    echo(f"{MARGIN}Model: {shown_model} from {Path(checkpoint).name}")
    commit = str(ckpt.get("git_commit", "unknown"))[:7]
    echo(f"{MARGIN}Trained at commit {commit}, split {ckpt.get('split_hash', 'unknown')}.\n")
    echo(f"{MARGIN}The model sees only the pixels; the file name is shown for comparison.")
    echo(f"{MARGIN}Scores are uncalibrated.\n")
    return results

"""Download the two final checkpoints (and three demo spectrograms) from the team's GitHub Release.

Checkpoints are never committed to git (CLAUDE.md, ``.gitignore``). They are published once as
assets of the GitHub Release ``models-v1`` and fetched with ``python -m drone_rf.cli download-models``.
Every file is checked against the SHA-256 written below, so a broken or swapped download is refused
instead of being used silently.

The three demo images are dataset images from the test split (CC BY 4.0, Kraft et al. 2026,
https://doi.org/10.5281/zenodo.21428081). They live only on the release, never in git.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REPO = "alexfreund381/drone-rf-spectrogram-classifier"
TAG = "models-v1"
MODELS_DIR = "runs/models-v1"  # git-ignored (runs/)
DEMO_DIR = "data/demo"  # git-ignored (data/)
DEFAULT_CHECKPOINT = f"{MODELS_DIR}/c1b_resnet18_all_snr.pt"


@dataclass(frozen=True)
class Asset:
    name: str
    sha256: str
    kind: str  # "model" or "demo_image"
    description: str


ASSETS: tuple[Asset, ...] = (
    Asset("c1b_resnet18_all_snr.pt", "e606aa7df7d2839c09d520f57ced167fafe1731c4cbfa0e0068ce68d5ee54db6", "model",
          "C1b: ImageNet-pretrained ResNet18 fine-tuned on all SNR levels (final pretrained model)"),
    Asset("c1_scratch_cnn_all_snr.pt", "5d70cd7797fd9a7e288451928159f625191fdf22b1e1f9bf53008bf499012fc9", "model",
          "C1: scratch CNN trained on all SNR levels (final from-scratch model)"),
    Asset("IQdata_sample4058_target1_snr12db.png", "cc461fd1def813f2e571f75062478f729bb1056a3f3bbce3f66d0cc11130428d",
          "demo_image", "test split, drone (target1) at +12 dB: the easy drone"),
    Asset("IQdata_sample9382_labnoise_snr8db.png", "97b38e8a13db918ace3a82144601a781d92dd578d9ec1b0f1ecaa2e1488da769",
          "demo_image", "test split, background (labnoise) at +8 dB: the easy background"),
    Asset("IQdata_sample3217_target1_snr-30db.png", "d69ef3d68c00a8b0866521135d0b5e971d2fa03af5e90128731166b5dabcf589",
          "demo_image", "test split, drone (target1) at -30 dB: the hard case"),
)


class ChecksumError(RuntimeError):
    """A downloaded file does not have the SHA-256 recorded in ASSETS."""


def asset_url(asset: Asset, repo: str = REPO, tag: str = TAG) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{asset.name}"


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _urlopen_to(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out)


def fetch_asset(asset: Asset, out_dir: str | Path, url: str, fetch: Callable[[str, Path], None] = _urlopen_to) -> str:
    """Make ``out_dir/asset.name`` exist with the right SHA-256. Returns "present" or "downloaded".

    The download goes to a ``.part`` file and is renamed only after the checksum matches, so a
    half-finished or wrong file never sits under the real name. ``fetch`` is replaceable for tests.
    """
    out_dir = Path(out_dir)
    target = out_dir / asset.name
    if target.exists() and sha256_file(target) == asset.sha256:
        return "present"
    out_dir.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        fetch(url, part)
        got = sha256_file(part)
        if got != asset.sha256:
            raise ChecksumError(f"{asset.name}: SHA-256 {got} does not match the expected {asset.sha256}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return "downloaded"


def download_release(
    models_dir: str | Path = MODELS_DIR,
    demo_dir: str | Path = DEMO_DIR,
    include_demo_images: bool = True,
    repo: str = REPO,
    tag: str = TAG,
    fetch: Callable[[str, Path], None] = _urlopen_to,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    """Fetch every release asset into place and check it. Returns asset name -> local path."""
    paths: dict[str, Path] = {}
    for asset in ASSETS:
        if asset.kind == "demo_image" and not include_demo_images:
            continue
        out_dir = Path(models_dir if asset.kind == "model" else demo_dir)
        status = fetch_asset(asset, out_dir, asset_url(asset, repo, tag), fetch)
        paths[asset.name] = out_dir / asset.name
        log(f"{status:10s} {out_dir / asset.name}  sha256 ok")
    return paths

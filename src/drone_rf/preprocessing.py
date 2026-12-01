"""Image loading, resizing, train-only normalization statistics and augmentations.

Images leave this module as float32 tensors ``[1, H, W]`` scaled to [0, 1]. Standardization
(mean/std) happens inside the model so a checkpoint carries its own normalization.

Augmentations are deliberately limited to operations with an RF interpretation. We call the
image axes "x" and "y" because the dataset README does not say which one is time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_gray_uint8(path: str | Path, size: int | None = None) -> np.ndarray:
    """Load an image as 8-bit grayscale ``[H, W]``; optionally resize to ``size x size``.

    Bilinear resampling with PIL's built-in antialiasing (``reducing_gap``) so thin bursts are
    averaged into neighbouring pixels rather than skipped.
    """
    with Image.open(path) as im:
        im = im.convert("L")
        if size is not None and im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR, reducing_gap=2.0)
        return np.asarray(im, dtype=np.uint8)


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    """uint8 ``[H, W]`` -> float32 ``[1, H, W]`` in [0, 1]."""
    return torch.from_numpy(np.array(arr, dtype=np.uint8)).float().div_(255.0).unsqueeze(0)


def compute_mean_std(arrays: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of pixel values in [0, 1]. Call with TRAINING images only."""
    x = arrays.astype(np.float64) / 255.0
    return float(x.mean()), float(max(x.std(), 1e-6))


@dataclass
class AugmentConfig:
    """Training-only augmentations. All default to off, so an empty ``augment:`` section in a
    config means "no augmentation".

    Only operations with a physical meaning for a spectrogram are offered. One image axis is time
    and the other is frequency, but the dataset README does not say which is which, so every option
    is named after the IMAGE axis ("x" = columns, left/right; "y" = rows, up/down) and the tuning set
    tries both axes. Deliberately NOT offered (and therefore impossible to switch on by accident,
    because an unknown key in the config raises a TypeError here):

    - flips and rotations: flipping the frequency axis swaps low and high frequencies, and flipping
      the time axis plays the recording backwards; neither produces a spectrogram a real transmitter
      could have made;
    - colour jitter: the images are one-channel log-power maps, so "colour" does not exist, and the
      pixel value IS the measured power.
    """

    gain: float = 0.0  # +/- brightness offset as a fraction of full scale (receiver gain change)
    mask_x: int = 0  # max width in pixels of a blanked vertical band (a band of image columns)
    mask_y: int = 0  # max height in pixels of a blanked horizontal band (a band of image rows)
    n_masks: int = 1  # how many bands per axis when mask_x / mask_y are on (SpecAugment uses 1-2)
    shift: int = 0  # max CIRCULAR shift in pixels along each axis (content wraps to the other edge)
    crop_x: int = 0  # max random-crop offset in pixels along image x; the uncovered edge is padded
    crop_y: int = 0  # max random-crop offset in pixels along image y; the uncovered edge is padded
    pixel_noise: float = 0.0  # std of PIXEL-domain Gaussian noise (not RF AWGN)

    def __post_init__(self) -> None:
        # Negative sizes are always a typo; failing here is better than a silent no-op.
        for name in ("gain", "mask_x", "mask_y", "shift", "crop_x", "crop_y", "pixel_noise"):
            if getattr(self, name) < 0:
                raise ValueError(f"augment.{name} must be >= 0, got {getattr(self, name)}")
        if self.n_masks < 1:
            raise ValueError(f"augment.n_masks must be >= 1, got {self.n_masks}")

    @property
    def enabled(self) -> bool:
        return any((self.gain, self.mask_x, self.mask_y, self.shift, self.crop_x, self.crop_y, self.pixel_noise))


def random_crop_with_padding(x: torch.Tensor, dy: int, dx: int, fill: float) -> torch.Tensor:
    """Move the image content by ``dy`` rows and ``dx`` columns WITHOUT wrap-around.

    This is the same operation as torchvision's ``RandomCrop(size, padding=p, fill=fill)``: pad the
    image by ``p`` pixels on every side, then cut a window of the original size at a random
    position. Written out by hand so the offsets come from our seeded generator and the tests can
    check them. Positive ``dx`` moves content to the right; the strip uncovered on the left gets
    ``fill``. Unlike ``torch.roll`` (the ``shift`` option), nothing from the right edge reappears on
    the left, so the end of the recording is never glued to its start.
    """
    _, h, w = x.shape
    out = torch.full_like(x, fill)
    # source and destination windows that overlap after the move
    src_y, dst_y = slice(max(0, -dy), h - max(0, dy)), slice(max(0, dy), h - max(0, -dy))
    src_x, dst_x = slice(max(0, -dx), w - max(0, dx)), slice(max(0, dx), w - max(0, -dx))
    out[:, dst_y, dst_x] = x[:, src_y, src_x]
    return out


def augment(x: torch.Tensor, cfg: AugmentConfig, rng: torch.Generator) -> torch.Tensor:
    """Apply the configured augmentations to one ``[1, H, W]`` tensor in [0, 1].

    Only the TRAINING dataset calls this (see ``SpectrogramDataset``); validation and test images
    are never augmented, so every model is judged on the same unmodified pictures. The label is
    never touched: every option here keeps the image a plausible spectrogram of the same class.
    """
    if not cfg.enabled:
        return x
    x = x.clone()
    _, h, w = x.shape

    def randint(high: int) -> int:
        """Uniform integer in [0, high], drawn from the dataset's own seeded generator."""
        return int(torch.randint(0, high + 1, (1,), generator=rng).item())

    # The fill value for crops and masks is the image's own mean brightness, so a padded strip or a
    # masked band looks like "average background" rather than a black stripe the network could
    # learn to spot.
    if cfg.shift:
        x = torch.roll(x, (randint(2 * cfg.shift) - cfg.shift, randint(2 * cfg.shift) - cfg.shift), (1, 2))
    if cfg.crop_x or cfg.crop_y:
        # offsets in [-crop, +crop]; min() keeps a silly config from moving everything out of view
        dy = randint(2 * min(cfg.crop_y, h - 1)) - min(cfg.crop_y, h - 1)
        dx = randint(2 * min(cfg.crop_x, w - 1)) - min(cfg.crop_x, w - 1)
        x = random_crop_with_padding(x, dy, dx, float(x.mean()))
    if cfg.gain:
        x = x + (torch.rand(1, generator=rng).item() * 2 - 1) * cfg.gain
    if cfg.pixel_noise:
        x = x + torch.randn(x.shape, generator=rng) * cfg.pixel_noise
    fill = float(x.mean())  # after gain/noise, so the band matches the image as the network sees it
    # Time / frequency masking (the idea of SpecAugment, Park et al. 2019): blank a few full-length
    # bands so the network cannot rely on any single narrow strip of the image. Each band is at
    # most mask_x (or mask_y) pixels wide and is clipped to the image, so it always stays in bounds.
    for _ in range(cfg.n_masks if cfg.mask_x else 0):
        width = min(randint(cfg.mask_x), w)
        start = randint(w - width)
        x[:, :, start : start + width] = fill
    for _ in range(cfg.n_masks if cfg.mask_y else 0):
        height = min(randint(cfg.mask_y), h)
        start = randint(h - height)
        x[:, start : start + height, :] = fill
    return x.clamp_(0.0, 1.0)

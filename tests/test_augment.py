"""Spectrogram augmentations and the rule that only training images are augmented. SYNTHETIC data."""

import pytest
import torch

from drone_rf.dataset import SpectrogramDataset, filter_rows
from drone_rf.preprocessing import AugmentConfig, augment, random_crop_with_padding
from drone_rf.train import build_datasets, load_config, merge_config


def _image(h=32, w=40, seed=0):
    return torch.rand((1, h, w), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize(
    "cfg",
    [
        AugmentConfig(crop_x=8, crop_y=8),
        AugmentConfig(mask_x=12, n_masks=2),
        AugmentConfig(mask_y=12, n_masks=2),
        AugmentConfig(crop_x=8, crop_y=8, mask_x=12, mask_y=12, n_masks=2),
        AugmentConfig(mask_x=500, mask_y=500, crop_x=500, crop_y=500),  # absurd sizes must stay in bounds
    ],
)
def test_shape_range_and_dtype_preserved(cfg):
    rng = torch.Generator().manual_seed(1)
    for seed in range(20):
        x = _image(seed=seed)
        y = augment(x, cfg, rng)
        assert y.shape == x.shape and y.dtype == x.dtype
        assert torch.isfinite(y).all() and 0.0 <= y.min() and y.max() <= 1.0


def test_input_tensor_is_not_modified():
    x = _image()
    before = x.clone()
    augment(x, AugmentConfig(crop_x=4, mask_x=8, mask_y=8), torch.Generator().manual_seed(0))
    assert torch.equal(x, before)


def test_mask_x_blanks_whole_columns_within_bounds():
    x = _image(h=32, w=40)
    rng = torch.Generator().manual_seed(3)
    for _ in range(30):
        y = augment(x, AugmentConfig(mask_x=6, n_masks=1), rng)
        changed_cols = (y != x).any(dim=1).squeeze(0).nonzero().flatten()
        if len(changed_cols) == 0:
            continue  # a width of 0 was drawn
        assert changed_cols.max() - changed_cols.min() + 1 <= 6  # one band, at most mask_x wide
        band = y[:, :, changed_cols.min() : changed_cols.max() + 1]
        assert torch.allclose(band, band.flatten()[0].expand_as(band))  # the full height is one fill value
        assert torch.equal(y[:, :, : changed_cols.min()], x[:, :, : changed_cols.min()])  # rest untouched


def test_mask_y_blanks_whole_rows_within_bounds():
    x = _image(h=32, w=40)
    rng = torch.Generator().manual_seed(4)
    for _ in range(30):
        y = augment(x, AugmentConfig(mask_y=5, n_masks=1), rng)
        changed_rows = (y != x).any(dim=2).squeeze(0).nonzero().flatten()
        if len(changed_rows):
            assert changed_rows.max() - changed_rows.min() + 1 <= 5


def test_crop_moves_content_without_wraparound():
    x = torch.arange(1 * 4 * 5, dtype=torch.float32).reshape(1, 4, 5)
    y = random_crop_with_padding(x, dy=1, dx=2, fill=-1.0)
    assert torch.equal(y[:, 1:, 2:], x[:, :3, :3])  # content moved down 1, right 2
    assert (y[:, 0, :] == -1).all() and (y[:, :, :2] == -1).all()  # uncovered strips are padding
    assert not torch.isin(x[:, :, 3:], y).any()  # what left the image does not come back on the other side
    assert torch.equal(random_crop_with_padding(x, 0, 0, 0.0), x)


def test_unknown_or_negative_options_are_rejected():
    with pytest.raises(TypeError):
        AugmentConfig(hflip=True)  # flips are deliberately not available
    with pytest.raises(TypeError):
        AugmentConfig(color_jitter=0.2)
    with pytest.raises(ValueError):
        AugmentConfig(mask_x=-1)
    with pytest.raises(ValueError):
        AugmentConfig(mask_x=4, n_masks=0)


def test_label_and_index_unchanged_by_augmentation(splits, fixture_dir):
    df = filter_rows(splits, "train")
    plain = SpectrogramDataset(df, fixture_dir, size=32)
    aug = SpectrogramDataset(df, fixture_dir, size=32, augment_cfg=AugmentConfig(crop_x=4, mask_x=6, mask_y=6))
    for i in range(len(df)):
        assert plain[i][1] == aug[i][1] and plain[i][2] == aug[i][2] == i


def test_validation_dataset_is_never_augmented(splits, fixture_dir):
    cfg = merge_config(
        {"data": {"image_dir": str(fixture_dir), "size": 32}, "augment": {"crop_x": 4, "mask_x": 6, "mask_y": 6}}
    )
    train_ds, val_ds = build_datasets(cfg, filter_rows(splits, "train"), filter_rows(splits, "val"))
    assert train_ds.augment_cfg is not None and train_ds.augment_cfg.enabled
    assert val_ds.augment_cfg is None
    reference = SpectrogramDataset(filter_rows(splits, "val"), fixture_dir, size=32)
    for i in range(len(val_ds)):
        assert torch.equal(val_ds[i][0], reference[i][0])  # identical to the plain image, every time
        assert torch.equal(val_ds[i][0], val_ds[i][0])


def test_tuning_configs_load_and_change_one_thing():
    """Every tuning config inherits from T0 and is valid; augmentation configs build an AugmentConfig."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs" / "tuning"
    base = load_config(root / "t0_baseline.yaml")
    assert base["train"]["epochs"] == 6 and base["train"]["patience"] == 0 and base["augment"] == {}
    assert base["data"]["train_snr"] is None  # all SNR levels, like C1
    for path in sorted(root.glob("t[1-9]_*.yaml")):
        cfg = load_config(path)
        assert cfg["run_name"] == path.stem
        AugmentConfig(**cfg["augment"])  # raises on a typo or a forbidden option
        changed = {k for k in ("train", "augment") if cfg[k] != base[k]}
        assert len(changed) == 1, path.name


def test_config_base_loop_is_reported(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ValueError, match="loop"):
        load_config(tmp_path / "a.yaml")

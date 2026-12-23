"""Training patches must have the size that validation/inference uses."""
import re

import pytest

from conftest import SRC

PATCH_SIZES = [(64, 64, 16), (128, 128, 64), (96, 96, 32)]


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_data_loader_train_patch_matches_patch_size(synthetic_ct, patch_size):
    from data.big_data_loader import get_transforms

    train, _ = get_transforms(patch_size)
    samples = train(dict(synthetic_ct))
    for s in samples:
        assert tuple(s["image"].shape[1:]) == patch_size
        assert tuple(s["label"].shape[1:]) == patch_size


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_big_data_loader_train_patch_matches_patch_size(synthetic_ct, patch_size):
    from big_data_loader import get_transforms

    train, _ = get_transforms(patch_size, use_cardiac_mask=False)
    samples = train(dict(synthetic_ct))
    for s in samples:
        assert tuple(s["image"].shape[1:]) == patch_size


def test_patch_larger_than_body_is_padded_not_an_error(synthetic_ct):
    """After CropForegroundd the body is 140x140x60; a deeper patch must still work."""
    from data.big_data_loader import get_transforms

    train, _ = get_transforms((128, 128, 96))
    samples = train(dict(synthetic_ct))
    assert tuple(samples[0]["image"].shape[1:]) == (128, 128, 96)


def test_positive_patches_contain_calcium(synthetic_ct):
    """pos=1, neg=1 must still yield calcium in some patches at the larger size."""
    from data.big_data_loader import get_transforms

    train, _ = get_transforms((128, 128, 64))
    samples = train(dict(synthetic_ct))
    assert any(s["label"].sum() > 0 for s in samples)


@pytest.mark.parametrize("loader", ["data.big_data_loader", "big_data_loader"])
def test_train_patch_is_real_data_not_padding(tmp_path, loader):
    """When the volume is larger than patch_size, a training patch must be all
    image content. Before the fix a 96x96x32 crop was zero-padded up to
    128x128x64, so ~72% of every patch was padding."""
    import importlib

    import nibabel as nib
    import numpy as np

    image = np.full((200, 200, 100), 40, dtype=np.float32)   # body fills the volume
    image[95:105, 95:105, 45:55] = 400
    label = (image == 400).astype(np.uint8)
    files = {}
    for key, arr in (("image", image), ("label", label)):
        p = tmp_path / f"{key}.nii.gz"
        nib.save(nib.Nifti1Image(arr, np.eye(4)), p)
        files[key] = str(p)

    mod = importlib.import_module(loader)
    kwargs = {} if loader == "data.big_data_loader" else {"use_cardiac_mask": False}
    train, _ = mod.get_transforms((128, 128, 64), **kwargs)
    for s in train(files):
        # Body is 40 HU (0.127 after scaling); constant padding is exactly 0.
        # Gaussian noise could hit 0 exactly only by chance, hence the margin.
        assert (s["image"] != 0).float().mean() > 0.999


@pytest.mark.parametrize("script", ["train.py", "training_lite.py"])
def test_configured_patch_sizes_fit_the_unet(script):
    """The full UNet downsamples by 16. Other sizes come back with a different
    shape (depth 3 becomes 4), so the loss and validation crash."""
    text = (SRC / script).read_text(encoding="utf-8")
    sizes = re.findall(r"PATCH_SIZE\s*=\s*\((\d+), (\d+), (\d+)\)", text)
    assert len(sizes) == 2   # DEBUG and cluster
    for size in sizes:
        assert all(int(n) % 16 == 0 for n in size), size

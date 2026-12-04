"""A scan without a cardiac mask must be used unmasked, not masked by itself."""
import pandas as pd
import pytest
import torch


def _row(paths, cardiac_mask_path=None):
    return {"image_path": paths["image"], "mask_path": paths["label"],
            "cardiac_mask_path": cardiac_mask_path}


def test_missing_mask_does_not_point_at_the_ct(synthetic_ct):
    from big_data_loader import build_file_dicts

    d = build_file_dicts(pd.DataFrame([_row(synthetic_ct)]), use_cardiac_mask=True)[0]
    assert d.get("cardiac_mask") != d["image"]


@pytest.mark.parametrize("split", ["val", "train"])
def test_missing_mask_leaves_image_unchanged(synthetic_ct, split):
    from big_data_loader import MaskedCacheDataset, build_file_dicts, get_transforms

    patch = (96, 96, 32)
    d = build_file_dicts(pd.DataFrame([_row(synthetic_ct)]), use_cardiac_mask=True)[0]
    masked_ds = MaskedCacheDataset(use_cardiac_mask=True, data=[d],
                                   transform=get_transforms(patch, True)[split == "val"],
                                   cache_rate=1.0, progress=False)
    plain_ds = MaskedCacheDataset(use_cardiac_mask=False, data=[dict(synthetic_ct)],
                                  transform=get_transforms(patch, False)[split == "val"],
                                  cache_rate=1.0, progress=False)

    if split == "val":
        got, ref = masked_ds[0], plain_ds[0]
        assert "cardiac_mask" not in got
        assert torch.equal(got["image"], ref["image"])
    else:
        # Random crops differ between the two datasets, so compare content:
        # every 96x96x32 patch of this volume overlaps the fat ring, so fat
        # (-80 HU -> 0.018) must survive in every sample.
        fat = 20 / 1100
        for s in masked_ds[0]:
            assert "cardiac_mask" not in s
            assert ((s["image"] - fat).abs() < 1e-4).any()


def test_real_mask_is_still_applied(synthetic_ct, tmp_path):
    """Scans that do have a mask are still masked (heart only)."""
    import nibabel as nib
    import numpy as np
    from big_data_loader import MaskedCacheDataset, build_file_dicts, get_transforms

    mask = np.zeros((160, 160, 60), np.uint8)
    mask[50:110, 50:110, 10:50] = 1
    mp = tmp_path / "cardiac.nii.gz"
    nib.save(nib.Nifti1Image(mask, np.eye(4)), mp)

    d = build_file_dicts(pd.DataFrame([_row(synthetic_ct, str(mp))]), True)[0]
    ds = MaskedCacheDataset(use_cardiac_mask=True, data=[d],
                            transform=get_transforms((96, 96, 32), True)[1],
                            cache_rate=1.0, progress=False)
    img = ds[0]["image"]
    fat = 20 / 1100
    assert not ((img - fat).abs() < 1e-4).any()   # fat outside the heart removed
    assert (img > 0.1).any()                       # heart kept


def test_mixed_mask_presence_collates(synthetic_ct, tmp_path):
    """One scan with a mask and one without must batch together."""
    import nibabel as nib
    import numpy as np
    from monai.data import DataLoader
    from big_data_loader import MaskedCacheDataset, build_file_dicts, get_transforms

    mask = np.ones((160, 160, 60), np.uint8)
    mp = tmp_path / "cardiac.nii.gz"
    nib.save(nib.Nifti1Image(mask, np.eye(4)), mp)
    df = pd.DataFrame([_row(synthetic_ct, str(mp)), _row(synthetic_ct)])
    ds = MaskedCacheDataset(use_cardiac_mask=True, data=build_file_dicts(df, True),
                            transform=get_transforms((96, 96, 32), True)[0],
                            cache_rate=1.0, progress=False)
    batch = next(iter(DataLoader(ds, batch_size=2, num_workers=0)))
    assert batch["image"].shape[0] == 8   # 2 scans x num_samples=4
    assert "cardiac_mask" not in batch

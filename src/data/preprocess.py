"""CT preprocessing for the EAT pipeline: read DICOM or NIfTI, resample, crop to the cardiac ROI.

Reproduces how the COCA training/inference inputs were made (COCA_scripts/COCA_resampler.py, exp-007): linear resampling
to 0.7 x 0.7 x 3 mm with the original origin and direction, then a heart bounding box with a (29, 29, 7)-voxel margin.
"""
from pathlib import Path

import nibabel as nib
import SimpleITK as sitk

from src.data.loaders import get_cardiac_roi_bbox

TARGET_SPACING = (0.7, 0.7, 3.0)
ROI_DILATION_VOX = (29, 29, 7)   # about 20 mm at TARGET_SPACING; same as training (exp-007)


def read_ct(path: Path) -> sitk.Image:
    """A NIfTI file, or a folder holding one DICOM series."""
    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        files = reader.GetGDCMSeriesFileNames(str(path))
        if not files:
            raise ValueError(f"no DICOM series in {path}")
        reader.SetFileNames(files)
        return reader.Execute()
    return sitk.ReadImage(str(path))


def resample(img: sitk.Image, spacing=TARGET_SPACING) -> sitk.Image:
    size = [int(round(img.GetSize()[i] * img.GetSpacing()[i] / spacing[i])) for i in range(3)]
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(spacing)
    f.SetSize(size)
    f.SetOutputDirection(img.GetDirection())
    f.SetOutputOrigin(img.GetOrigin())
    f.SetTransform(sitk.Transform())
    f.SetDefaultPixelValue(-1024)   # air; only reached outside the original field of view
    f.SetInterpolator(sitk.sitkLinear)
    return f.Execute(img)


def crop_to_heart(ct_path: Path, heart_path: Path, out_path: Path) -> bool:
    """Crop the resampled CT around the heart mask; False when the heart mask is empty."""
    ct, heart = nib.load(ct_path), nib.load(heart_path)
    mask = heart.get_fdata() > 0
    if not mask.any():
        return False
    roi = get_cardiac_roi_bbox(mask, dilation_vox=ROI_DILATION_VOX, array_shape=mask.shape)
    nib.save(ct.slicer[roi], out_path)
    return True

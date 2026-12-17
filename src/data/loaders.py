"""
Core data loading utilities for EAT segmentation.

Nibabel loads NIfTI arrays in (i, j, k) voxel order where:
  - axes 0 and 1 are in-plane (0.7mm spacing for COCA resampled)
  - axis 2 is through-plane/axial (3.0mm spacing for COCA resampled)

This (i, j, k) = (x, y, z) order is used consistently throughout this module.
Spacing is returned as (ax0_mm, ax1_mm, ax2_mm) = (x_mm, y_mm, z_mm).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import SimpleITK as sitk


def load_coca_patient(
    scan_id: str,
    resampled_dir: Path,
    heart_masks_dir: Optional[Path] = None,
) -> dict:
    """Load a COCA patient: CT image and optionally its heart mask.

    Returns a dict with keys:
        ct:           np.ndarray (Z, Y, X), HU values
        spacing:      tuple (z_mm, y_mm, x_mm)
        affine:       4×4 nibabel affine
        scan_id:      str
        heart_mask:   np.ndarray (Z, Y, X) binary, or None if not available
    """
    img_path = resampled_dir / scan_id / f"{scan_id}_img.nii.gz"
    img = nib.load(img_path)
    ct = img.get_fdata(dtype=np.float32)
    zooms = img.header.get_zooms()
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))  # (x_mm, y_mm, z_mm) matching array axes

    heart_mask = None
    if heart_masks_dir is not None:
        mask_path = heart_masks_dir / scan_id / "heart.nii.gz"
        if mask_path.exists():
            heart_img = nib.load(mask_path)
            heart_mask = (heart_img.get_fdata() > 0.5).astype(np.uint8)

    return {
        "ct": ct,
        "spacing": spacing,
        "affine": img.affine,
        "scan_id": scan_id,
        "heart_mask": heart_mask,
    }


def get_cardiac_roi_bbox(
    heart_mask: np.ndarray,
    dilation_vox: tuple[int, int, int] = (29, 29, 7),
    array_shape: Optional[tuple[int, int, int]] = None,
) -> tuple[slice, slice, slice]:
    """Return (ax0_slice, ax1_slice, ax2_slice) bounding box around heart + dilation.

    dilation_vox: (ax0, ax1, ax2) voxels to add as margin.
    Array axes follow nibabel convention: (i, j, k) = (x_in-plane, y_in-plane, z_through-plane).
    Default (29, 29, 7) ≈ 20mm margin at 0.7mm in-plane and 3mm through-plane spacing.
    """
    coords = np.argwhere(heart_mask > 0)
    if len(coords) == 0:
        if array_shape is not None:
            return tuple(slice(0, s) for s in array_shape)
        raise ValueError("Heart mask is empty")

    lo = coords.min(axis=0)
    hi = coords.max(axis=0)

    if array_shape is None:
        array_shape = heart_mask.shape

    slices = []
    for ax, (l, h, d, sz) in enumerate(zip(lo, hi, dilation_vox, array_shape)):
        slices.append(slice(max(0, int(l) - d), min(sz, int(h) + d + 1)))

    return tuple(slices)


def crop_to_roi(
    ct: np.ndarray,
    roi: tuple[slice, slice, slice],
    heart_mask: Optional[np.ndarray] = None,
) -> dict:
    """Crop CT (and optionally heart_mask) to the given ROI slices."""
    out = {"ct_crop": ct[roi], "roi": roi}
    if heart_mask is not None:
        out["heart_mask_crop"] = heart_mask[roi]
    return out


def window_hu(
    ct: np.ndarray,
    lo: float = -200.0,
    hi: float = -30.0,
    out_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Window CT HU values to [lo, hi] and rescale to out_range.

    Pixels outside [lo, hi] are clipped to 0 or 1 in the output (black/white).
    Default [-200, -30] matches ADR-001 fat HU range.
    """
    ct_float = ct.astype(np.float32)
    scaled = (ct_float - lo) / (hi - lo)
    clipped = np.clip(scaled, 0.0, 1.0)
    out_lo, out_hi = out_range
    return (clipped * (out_hi - out_lo) + out_lo).astype(np.float32)


def fat_mask_from_hu(ct: np.ndarray, lo: float = -200.0, hi: float = -30.0) -> np.ndarray:
    """Binary mask of fat voxels: True where HU in [lo, hi].

    Applies ADR-001 fat HU range: [-200, -30].
    """
    return ((ct >= lo) & (ct <= hi)).astype(np.uint8)

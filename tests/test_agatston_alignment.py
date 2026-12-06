"""Regression tests: the Agatston scorers must pair each predicted voxel with its own HU.

A "perfect model" is built on the scorer's own transformed grid (every voxel >= 130 HU
is predicted as calcium), so the model score must equal the Agatston score of the
same phantom computed directly in its native (z, y, x) array. Synthetic data only.

Run from the repository root:  python -m pytest tests/test_agatston_alignment.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage
import SimpleITK as sitk

TESTING_DIR = Path(__file__).resolve().parents[1] / "src" / "testing"


def load_scorer(name):
    spec = importlib.util.spec_from_file_location(name, TESTING_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A1 = load_scorer("agatston_scoring_a1")
A3 = load_scorer("agatston_scoring_a3")

LPS = (1, 0, 0, 0, 1, 0, 0, 0, 1)    # identity direction, as read from an axial DICOM series
RAS = (-1, 0, 0, 0, -1, 0, 0, 0, 1)
SPACING = (0.4, 0.37, 3.0)            # unequal in-plane spacing on purpose
SIZE_XYZ = (120, 100, 40)

# (x0, x1, y0, y1, z0, z1, HU): off-centre, different density factors, one on the border
LESIONS = [
    (20, 26, 15, 19, 8, 10, 250),     # factor 2, two slices
    (80, 85, 50, 56, 20, 21, 450),    # factor 4
    (0, 4, 90, 100, 39, 40, 160),     # factor 1, touches x=0, y=max and the last slice
]


def write_phantom(tmp_path, direction, lesions):
    nx, ny, nz = SIZE_XYZ
    hu = np.full((nz, ny, nx), -50, np.int16)
    for x0, x1, y0, y1, z0, z1, value in lesions:
        hu[z0:z1, y0:y1, x0:x1] = value
    image = sitk.GetImageFromArray(hu)
    image.SetSpacing(SPACING)
    image.SetDirection(direction)
    image.SetOrigin((-10.0, 20.0, -150.0))
    path = tmp_path / "phantom_img.nii.gz"
    sitk.WriteImage(image, str(path))
    return path, hu


def reference_agatston(hu_zyx):
    """Agatston score of the phantom in its native array: 2D components per axial slice."""
    total = 0.0
    for z in range(hu_zyx.shape[0]):
        components, n = scipy.ndimage.label(hu_zyx[z] >= 130)
        for i in range(1, n + 1):
            lesion = components == i
            total += lesion.sum() * SPACING[0] * SPACING[1] * A3.get_agatston_factor(hu_zyx[z][lesion].max())
    return total


def perfect_prediction(module, img_path):
    """Run the scorer's own transforms and predict calcium exactly where HU >= 130.

    The prediction is read from the model input ("image"), as a real network's would be,
    so a crop or pad applied to the model input but not to the HU copy is caught.
    """
    batch = module.get_transforms()({"image": str(img_path), "hu": str(img_path)})
    calcium_level = (130 - module.HU_MIN) / (module.HU_MAX - module.HU_MIN)
    pred = (batch["image"][0].numpy() >= calcium_level).astype(np.float32)   # (X, Y, Z)
    return pred, batch


@pytest.mark.parametrize("direction", [LPS, RAS], ids=["LPS", "RAS"])
def test_perfect_binary_prediction_reproduces_reference(tmp_path, direction):
    img_path, hu = write_phantom(tmp_path, direction, LESIONS)
    pred, batch = perfect_prediction(A1, img_path)
    pred_zyx, hu_zyx, spacing = A1.to_axial_slices(pred, batch)
    assert A1.compute_model_agatston_a1(pred_zyx, hu_zyx, spacing) == pytest.approx(reference_agatston(hu))


@pytest.mark.parametrize("direction", [LPS, RAS], ids=["LPS", "RAS"])
def test_perfect_coverage_prediction_reproduces_reference(tmp_path, direction):
    img_path, hu = write_phantom(tmp_path, direction, LESIONS)
    pred, batch = perfect_prediction(A3, img_path)
    pred_zyx, hu_zyx, spacing = A3.to_axial_slices(pred, batch)
    assert A3.compute_model_agatston_a3(pred_zyx, hu_zyx, spacing) == pytest.approx(reference_agatston(hu))


def test_coverage_area_scales_with_probability(tmp_path):
    # A3 area is the sum of probabilities: halving every probability halves the score,
    # which only holds if each probability is weighted by its own voxel's HU.
    img_path, hu = write_phantom(tmp_path, LPS, LESIONS)
    pred, batch = perfect_prediction(A3, img_path)
    pred_zyx, hu_zyx, spacing = A3.to_axial_slices(0.5 * pred, batch)
    assert A3.compute_model_agatston_a3(pred_zyx, hu_zyx, spacing) == pytest.approx(0.5 * reference_agatston(hu))


def test_spacing_comes_from_model_grid(tmp_path):
    img_path, _ = write_phantom(tmp_path, RAS, LESIONS)
    pred, batch = perfect_prediction(A3, img_path)
    pred_zyx, hu_zyx, spacing = A3.to_axial_slices(pred, batch)
    assert pred_zyx.shape == hu_zyx.shape
    assert spacing == pytest.approx(SPACING)

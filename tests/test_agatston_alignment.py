"""Regression tests: the A1/A3 Agatston scorers must weight each predicted voxel by its own HU.

Each test runs the scorer's real entry point, evaluate_agatston(), on a synthetic
phantom with a "perfect" model that predicts calcium exactly where the model input is
>= 130 HU. The model score must then equal the phantom's Agatston score, which is
derived by hand below (no scorer code is used as the reference). Synthetic data only;
no checkpoint, DICOM or XML is needed (a missing XML gives a ground truth of 0).

Run from the repository root:  python -m pytest tests/test_agatston_alignment.py
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch

TESTING_DIR = Path(__file__).resolve().parents[1] / "src" / "testing"

LPS = (1, 0, 0, 0, 1, 0, 0, 0, 1)    # identity direction, as read from an axial DICOM series
RAS = (-1, 0, 0, 0, -1, 0, 0, 0, 1)

# Lesions as (x0, x1, y0, y1, z0, z1, HU), half-open voxel ranges.
OFF_CENTRE = (20, 26, 15, 19, 8, 10, 250)    # 6 x 4 = 24 px on 2 slices, weight 2
DENSE = (80, 85, 50, 56, 20, 21, 450)        # 5 x 6 = 30 px on 1 slice, weight 4
BORDER = (0, 4, 90, 100, 39, 40, 160)        # 4 x 10 = 40 px on the last slice, weight 1;
                                             # touches x = 0, y = max and z = max

# Non-cubic volume, unequal in-plane spacing, background below every HU window.
# Pixel area 0.4 * 0.37 = 0.148 mm^2:
#   OFF_CENTRE 24 * 0.148 * 2 * 2 slices = 14.208
#   DENSE      30 * 0.148 * 4            = 17.760
#   BORDER     40 * 0.148 * 1            =  5.920
REALISTIC = dict(size_xyz=(120, 100, 40), spacing=(0.4, 0.37, 3.0), background=-50,
                 lesions=[OFF_CENTRE, DENSE, BORDER], expected=37.888)

# Cube whose background is above HU_MIN, so nothing is cropped and the prediction has
# the same shape as the raw array: the unaligned scorer then ran without an error.
# Pixel area 0.25 mm^2: OFF_CENTRE 24 * 0.25 * 2 * 2 = 24, DENSE 30 * 0.25 * 4 = 30.
CUBE = dict(size_xyz=(96, 96, 96), spacing=(0.5, 0.5, 0.5), background=110,
            lesions=[OFF_CENTRE, DENSE], expected=54.0)


class PerfectModel(torch.nn.Module):
    """Predicts probability `p` wherever the scaled input is at or above 130 HU, else 0."""

    def __init__(self, calcium_level, p):
        super().__init__()
        self.calcium_level = calcium_level
        self.logit = 30.0 if p == 1.0 else float(np.log(p / (1 - p)))

    def forward(self, x):
        return torch.where(x >= self.calcium_level, self.logit, -30.0).to(x.dtype)

    def load_state_dict(self, *args, **kwargs):  # no checkpoint needed
        pass


def write_phantom(path, size_xyz, spacing, background, lesions, direction):
    nx, ny, nz = size_xyz
    hu = np.full((nz, ny, nx), background, np.int16)
    for x0, x1, y0, y1, z0, z1, value in lesions:
        hu[z0:z1, y0:y1, x0:x1] = value
    image = sitk.GetImageFromArray(hu)
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    image.SetOrigin((-10.0, 20.0, -150.0))
    sitk.WriteImage(image, str(path))


def run_scorer(tmp_path, script, phantom, direction, p=1.0):
    """Run <script>.evaluate_agatston() on one phantom and return the model Agatston score."""
    # Copy the script so its outputs (docs/figures relative to the script) land in tmp_path.
    script_copy = tmp_path / "src" / "testing" / f"{script}.py"
    script_copy.parent.mkdir(parents=True)
    shutil.copy(TESTING_DIR / f"{script}.py", script_copy)
    spec = importlib.util.spec_from_file_location(script, script_copy)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)

    scan_dir = tmp_path / "images" / "scan0"
    scan_dir.mkdir(parents=True)
    write_phantom(scan_dir / "scan0_img.nii.gz", direction=direction,
                  **{k: v for k, v in phantom.items() if k != "expected"})
    (scan_dir / "scan0_meta.json").write_text(json.dumps({"original_path": "unused"}))
    pd.DataFrame({"scan_id": ["scan0"], "patient_id": ["0"]}).to_parquet(tmp_path / "split.parquet")
    torch.save({}, tmp_path / "weights.pth")

    scorer.TEST_CSV = str(tmp_path / "split.parquet")
    scorer.DATA_ROOT_ROI = scorer.DATA_ROOT_COV = str(tmp_path / "images")
    scorer.XML_ROOT = str(tmp_path / "no_xml")
    scorer.MODEL_WEIGHTS = str(tmp_path / "weights.pth")
    level = (130 - scorer.HU_MIN) / (scorer.HU_MAX - scorer.HU_MIN)
    scorer.build_model = lambda: PerfectModel(level, p).to(scorer.DEVICE)

    scorer.evaluate_agatston()
    csv = next((tmp_path / "docs" / "figures").glob("agatston_comparison_*.csv"))
    return float(pd.read_csv(csv)["Model_Agatston"].iloc[0])


@pytest.mark.parametrize("script", ["agatston_scoring_a1", "agatston_scoring_a3"])
@pytest.mark.parametrize("direction", [LPS, RAS], ids=["LPS", "RAS"])
def test_cropped_and_padded_volume(tmp_path, script, direction):
    # Crop to the lesions' bounding box, then pad to the patch size; two lesions sit on
    # the crop boundary. The unaligned scorer raised IndexError here.
    score = run_scorer(tmp_path, script, REALISTIC, direction)
    assert score == pytest.approx(REALISTIC["expected"], rel=1e-6)


@pytest.mark.parametrize("script", ["agatston_scoring_a1", "agatston_scoring_a3"])
def test_uncropped_volume_with_matching_shape(tmp_path, script):
    # Shapes coincide, so the unaligned scorer ran and silently returned 0.
    score = run_scorer(tmp_path, script, CUBE, LPS)
    assert score == pytest.approx(CUBE["expected"], rel=1e-6)


def test_coverage_area_is_sum_of_probabilities(tmp_path):
    # A3 area is the sum of probabilities, so p = 0.75 everywhere gives 0.75 x the score.
    score = run_scorer(tmp_path, "agatston_scoring_a3", REALISTIC, LPS, p=0.75)
    assert score == pytest.approx(0.75 * REALISTIC["expected"], rel=1e-4)


def test_binary_mask_thresholds_probabilities(tmp_path):
    # A1 binarises at 0.5, so p = 0.75 everywhere gives the full score.
    score = run_scorer(tmp_path, "agatston_scoring_a1", REALISTIC, LPS, p=0.75)
    assert score == pytest.approx(REALISTIC["expected"], rel=1e-6)

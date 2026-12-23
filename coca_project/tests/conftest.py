import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

# coca_project/src is not a package on sys.path; tests import from it directly.
# COCA_SRC lets the same tests run against another checkout.
SRC = Path(os.environ.get("COCA_SRC", Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(SRC))


@pytest.fixture
def synthetic_ct(tmp_path):
    """Small chest-like CT (HU) with one calcium lesion, plus its label."""
    image = np.full((160, 160, 60), -1000, dtype=np.float32)  # air
    image[20:140, 20:140, 5:55] = -80                         # fat
    image[50:110, 50:110, 10:50] = 40                         # heart
    image[78:82, 78:82, 28:31] = 400                          # calcium
    label = (image == 400).astype(np.uint8)

    paths = {}
    for key, arr in (("image", image), ("label", label)):
        p = tmp_path / f"{key}.nii.gz"
        nib.save(nib.Nifti1Image(arr, np.eye(4)), p)
        paths[key] = str(p)
    return paths

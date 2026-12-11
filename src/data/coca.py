"""COCA case loader: everything the post-processing (src/inference/postprocess.py) needs, on the nnU-Net input grid."""
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
COCA = REPO / "data/COCA_dataset"
TS = REPO / "data/ts_cavities/coca"


def inputs_present(c: str) -> bool:
    paths = [COCA / "nnunet_input" / f"{c}_0000.nii.gz", COCA / "nnunet_pred_ensemble" / f"{c}.nii.gz",
             COCA / "nnunet_pred" / f"{c}.nii.gz", COCA / "heart_masks" / c / "heart.nii.gz",
             COCA / "pericardium_masks" / c / "pericardium_roi.nii.gz"]
    paths += [TS / c / f"{k}.nii.gz" for k in ["pericardium", "mediastinum", "thoracic_cavity", "abdominal_cavity"]]
    return all(p.exists() for p in paths)


def load_case(c: str) -> dict:
    img = nib.load(COCA / "nnunet_input" / f"{c}_0000.nii.gz")
    arr = lambda p: np.asarray(nib.load(p).dataobj)
    L = lambda k: arr(TS / c / f"{k}.nii.gz").astype(bool)
    # heart masks live on the larger resampled grid: crop them onto the nnU-Net input grid via the affines
    src = nib.load(COCA / "heart_masks" / c / "heart.nii.gz")
    off = np.round(np.linalg.inv(src.affine[:3, :3]) @ (img.affine[:3, 3] - src.affine[:3, 3])).astype(int)
    heart = np.asarray(src.dataobj)[tuple(slice(off[i], off[i] + img.shape[i]) for i in range(3))].astype(bool)
    return dict(ct=np.asarray(img.dataobj), pred0=arr(COCA / "nnunet_pred" / f"{c}.nii.gz"),
                pred=arr(COCA / "nnunet_pred_ensemble" / f"{c}.nii.gz"), P_ts=L("pericardium"), M=L("mediastinum"),
                T=L("thoracic_cavity"), A=L("abdominal_cavity"), heart=heart,
                P_sam_raw=arr(COCA / "pericardium_masks" / c / "pericardium_roi.nii.gz").astype(bool),
                zooms=img.header.get_zooms()[:3], affine=img.affine)

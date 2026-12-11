"""Visual Lab grid helpers: map full-FOV volumes (TS masks, heart masks) onto the nnU-Net crop grid."""
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
VL = REPO / "data/visual_lab_nifti"


def crop_slices(p: str) -> tuple:
    """Index slices that cut the full 512² volume of patient `p` down to its nnU-Net crop (offset from affines)."""
    full = nib.load(VL / f"{p}.nii.gz")
    crop = nib.load(VL / "nnunet_input" / f"VL_{p}_0000.nii.gz")
    off = np.round(np.linalg.inv(full.affine[:3, :3]) @ (crop.affine[:3, 3] - full.affine[:3, 3])).astype(int)
    return tuple(slice(off[i], off[i] + crop.shape[i]) for i in range(3))


def load_case(p: str, ensemble_dir: Path) -> dict:
    """Everything exp-014's post-processing needs for patient `p`, on the nnU-Net crop grid (see build_masks)."""
    sl = crop_slices(p)
    crop = nib.load(VL / "nnunet_input" / f"VL_{p}_0000.nii.gz")
    ts = REPO / "data/ts_cavities/vl" / p
    arr = lambda path, s=None: np.asarray(nib.load(path).dataobj)[s] if s else np.asarray(nib.load(path).dataobj)
    L = lambda k: arr(ts / f"{k}.nii.gz", sl).astype(bool)
    return dict(ct=np.asarray(crop.dataobj), pred0=arr(VL / "nnunet_pred" / f"VL_{p}.nii.gz"),
                pred=arr(ensemble_dir / f"VL_{p}.nii.gz"), gt=arr(VL / "nnunet_gt_registered" / f"VL_{p}.nii.gz"),
                P_ts=L("pericardium"), M=L("mediastinum"), T=L("thoracic_cavity"), A=L("abdominal_cavity"),
                heart=arr(VL / "heart_masks" / p / "heart.nii.gz", sl).astype(bool),
                P_sam_raw=arr(VL / "sam2_pericardium" / f"VL_{p}.nii.gz").astype(bool),
                zooms=crop.header.get_zooms()[:3])

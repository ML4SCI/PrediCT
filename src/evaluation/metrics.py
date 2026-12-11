"""Overlap metrics shared by the evaluation experiments (exp-012 onward)."""
import numpy as np
from scipy.ndimage import distance_transform_edt


def dice(a, b):
    """Dice of two boolean masks; NaN when both are empty."""
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan


def recall_precision(pred, gt):
    tp = (pred & gt).sum()
    return (tp / gt.sum() if gt.sum() else np.nan,
            tp / pred.sum() if pred.sum() else np.nan)


def tolerant_dice(pred, gt, spacing_mm, tol_mm=2.0):
    """Boundary-tolerant (surface) Dice, as in exp-010: a voxel is a hit if it lies within `tol_mm` of the other
    mask. This is the "surface Dice @2 mm" in the DP2 gate agreed with Katy (Q-008)."""
    if not pred.any() and not gt.any():
        return np.nan
    if not pred.any() or not gt.any():
        return 0.0
    p_hit = (pred & (distance_transform_edt(~gt, sampling=spacing_mm) <= tol_mm)).sum()
    g_hit = (gt & (distance_transform_edt(~pred, sampling=spacing_mm) <= tol_mm)).sum()
    return float((p_hit + g_hit) / (pred.sum() + gt.sum()))

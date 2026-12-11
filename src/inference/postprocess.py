"""Epi/para post-processing variants from exp-013/014 (ADR-015), shared by exp-014 and later evaluations.

`build_masks(d, cfg)` takes one case on a common grid:
    ct, pred0, pred (nnU-Net labels: 1 epi, 2 para), P_ts, M, T, A (TotalSegmentator pericardium, mediastinum,
    thoracic_cavity, abdominal_cavity), heart, P_sam_raw, zooms
and returns ({variant: (epi, para)}, {mask name: mask}). `cfg` is the exp-014 config `data` block.
"""
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label, median_filter
from skimage.morphology import convex_hull_image


def largest_cc(m):
    lab, n = label(m)
    if n <= 1:
        return m.astype(bool)
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


def slice_hull(m):
    out = np.zeros_like(m, dtype=bool)
    for z in range(m.shape[2]):
        if m[:, :, z].any():
            out[:, :, z] = convex_hull_image(m[:, :, z])
    return out


def slice_fill(m):
    out = np.zeros_like(m, dtype=bool)
    for z in range(m.shape[2]):
        out[:, :, z] = binary_fill_holes(m[:, :, z])
    return out


def shell(P, zooms, mm):
    return distance_transform_edt(~P, sampling=zooms) <= mm


def build_masks(d, cfg):
    lo, hi = cfg["hu_range"]
    A = d["A"]
    fat_raw = (d["ct"] >= lo) & (d["ct"] <= hi)
    fat = fat_raw & ~A
    fat_med = median_filter(fat.astype(np.uint8), size=(*cfg["median_kernel"], 1)).astype(bool)
    P_ts = d["P_ts"]
    P_hull = slice_fill(largest_cc(P_ts)) & ~A
    P_sam = slice_fill(largest_cc(d["P_sam_raw"])) & ~A
    P_nn = slice_fill(largest_cc((d["pred"] == 1) | d["heart"])) & ~A
    P_vote = (P_hull.astype(int) + P_sam + P_nn) >= 2
    med_lung = slice_hull(d["T"]) & ~d["T"] & ~P_vote & ~A
    fg = (d["pred"] > 0) & ~A
    M, z, mm = d["M"], d["zooms"], cfg["shell_mm"]
    sh_ts, sh_hull, sh_vote = shell(P_ts, z, mm), shell(P_hull, z, mm), shell(P_vote, z, mm)
    out = {
        # W0/W1 reproduce exp-013 V4 exactly (no abdominal subtraction)
        "W0_v4_fold0": (fat_raw & P_ts, (d["pred0"] > 0) & (M | sh_ts) & ~P_ts),
        "W1_v4_ens": (fat_raw & P_ts, (d["pred"] > 0) & (M | sh_ts) & ~P_ts),
        "W2_hull": (fat & P_hull, fg & (M | sh_hull) & ~P_hull),
        "W3_vote": (fat & P_vote, fg & (M | sh_vote) & ~P_vote),
        "W4_vote_median": (fat_med & P_vote, fg & fat_med & (M | sh_vote) & ~P_vote),
        "W5_lungmed": (fat & P_vote, fat & med_lung),
        "W6_lungmed_shell": (fat & P_vote, fat & (med_lung | sh_vote) & ~P_vote),
    }
    return out, dict(P_ts=P_ts, P_hull=P_hull, P_sam=P_sam, P_nn=P_nn, P_vote=P_vote, med_lung=med_lung)

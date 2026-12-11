# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Experiment 015: Kettering expert annotations — independent test of the pipeline
#
# **Started:** 2026-11-15
# **Status:** Active (1 of 10 scans returned)
#
# The Kettering residents are labelling the 10 COCA scans selected in exp-011. These labels are the only expert
# ground truth on COCA itself, and they are independent of Visual Lab, where 13 post-processing variants have
# already been scored. This notebook scores the frozen exp-014 variants against each returned scan. It re-runs
# as more scans arrive.

# %% [markdown]
# ## Question
#
# How close are our epi/para masks and volumes to an expert on COCA, the dataset we actually deliver volumes for?
#
# ## Hypothesis
#
# Epi Dice should land near Visual Lab (≈0.72–0.75) if the method transfers. Per the resident's notes, the
# pericardium is largely not visible on this NCCT and was drawn from anatomy. Disagreement may therefore be
# dominated by where the sac is drawn, as on Visual Lab.

# %% [markdown]
# ## Setup

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

EXPERIMENT_DIR = Path(__file__).parent if "__file__" in dir() else Path.cwd()
REPO = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO))
from src.data.coca import load_case  # noqa: E402
from src.evaluation.metrics import dice, recall_precision, tolerant_dice  # noqa: E402
from src.inference.postprocess import build_masks, shell  # noqa: E402

config = yaml.safe_load(open(EXPERIMENT_DIR / "config.yaml"))
PP = yaml.safe_load(open(REPO / config["data"]["postprocess_config"]))["data"]
FIGURES_DIR = EXPERIMENT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
COCA = REPO / "data/COCA_dataset"
TS = REPO / "data/ts_cavities"
ANN = REPO / config["data"]["annotations"]
SCANS = REPO / "data/annotation_test_set/EAT_annotation_scans_v1"
LO, HI = config["data"]["hu_range"]
VARIANTS = config["evaluation"]["variants"]

# %% [markdown]
# ## Data — returned annotations

# %%
manifest = pd.read_csv(SCANS / "manifest.csv", header=None, names=["order", "scan_id", "folder", "double_read"])
returned = sorted(ANN.glob("*.seg.nrrd"))
print(f"{len(returned)} annotation(s) returned:", [f.name for f in returned])
for n in sorted(ANN.glob("*notes.txt")):
    print(f"\n--- {n.name} ---\n{n.read_text().strip()}")


# %%
def read_annotation(path):
    """Resident segments as boolean arrays in sitk (z, y, x) order, plus the sitk geometry."""
    seg = sitk.ReadImage(str(path))
    a = sitk.GetArrayFromImage(seg)
    out = {name: a[..., layer] == value for name, (layer, value) in config["data"]["segments"].items()}
    return out, seg


def read_dicom(folder):
    r = sitk.ImageSeriesReader()
    r.SetFileNames(r.GetGDCMSeriesFileNames(str(folder)))
    return r.Execute()


def to_grid(mask_xyz, ref_nifti_path, target):
    """nibabel-order mask on the nnU-Net grid -> sitk (z, y, x) array on `target` grid (nearest neighbour)."""
    img = sitk.GetImageFromArray(mask_xyz.transpose(2, 1, 0).astype(np.uint8))
    img.CopyInformation(sitk.ReadImage(str(ref_nifti_path)))
    return sitk.GetArrayFromImage(sitk.Resample(img, target, sitk.Transform(), sitk.sitkNearestNeighbor, 0)).astype(bool)


def from_native(mask_zyx, native, target):
    """sitk-order mask on the native grid -> nibabel (x, y, z) array on the nnU-Net grid `target` (nearest)."""
    img = sitk.GetImageFromArray(mask_zyx.astype(np.uint8))
    img.CopyInformation(native)
    out = sitk.Resample(img, target, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return sitk.GetArrayFromImage(out).astype(bool).transpose(2, 1, 0)


# %% [markdown]
# ## Run — our masks for each returned scan
#
# Inputs are the same as the exp-014 COCA QC: TS trunk_cavities, SAM2 pericardium, ensemble and fold-0 nnU-Net
# (`src/data/coca.py`).

# %%
rows, prow, cases = [], [], {}
for f in returned:
    c = f.name.split("__")[0]
    reader = f.name.split("__DX_")[1].split(".")[0]
    order = int(manifest.loc[manifest.scan_id == c, "order"].iloc[0])
    gt, _ = read_annotation(f)
    ct_native = read_dicom(SCANS / "scans" / f"{order:02d}_{c}")
    hu = sitk.GetArrayFromImage(ct_native).astype(float)
    fat_native = (hu >= LO) & (hu <= HI)
    vox_native = float(np.prod(ct_native.GetSpacing())) / 1000
    sp_zyx = ct_native.GetSpacing()[::-1]  # sitk arrays are (z, y, x)

    d = load_case(c)
    out, masks = build_masks(d, PP)
    pe, pp = d["pred"] == 1, d["pred"] == 2
    variants = {
        "V0_raw_ensemble": (pe, pp),
        "shipped_csv": (pe, pp & shell(d["P_sam_raw"], d["zooms"], PP["shell_mm"]) & ~d["P_sam_raw"]),
        **{k: out[k] for k in ["W0_v4_fold0", "W3_vote", "W4_vote_median", "W6_lungmed_shell"]},
    }
    assert list(variants) == VARIANTS
    ref = COCA / "nnunet_input" / f"{c}_0000.nii.gz"
    ref_img = sitk.ReadImage(str(ref))
    vox_07 = float(np.prod(d["zooms"])) / 1000
    # resident labels on our 0.7 mm grid (secondary)
    gt07 = {k: from_native(v, ct_native, ref_img) for k, v in gt.items()}
    ge, gp = gt["epicardial_fat"], gt["paracardial_fat"]
    for v, (e, q) in variants.items():
        en, qn = to_grid(e, ref, ct_native) & fat_native, to_grid(q, ref, ct_native) & fat_native
        re_, pe_ = recall_precision(en, ge)
        rq, pq = recall_precision(qn, gp)
        rows.append(dict(scan_id=c, reader=reader, variant=v, dice_epi=dice(en, ge), dice_para=dice(qn, gp),
                         dice_tat=dice(en | qn, ge | gp), epi_sdice2=tolerant_dice(en, ge, sp_zyx),
                         para_sdice2=tolerant_dice(qn, gp, sp_zyx), tat_sdice2=tolerant_dice(en | qn, ge | gp, sp_zyx),
                         epi_recall=re_, epi_precision=pe_, para_recall=rq,
                         para_precision=pq, epi_mL=en.sum() * vox_native, gt_epi_mL=ge.sum() * vox_native,
                         para_mL=qn.sum() * vox_native, gt_para_mL=gp.sum() * vox_native,
                         dice_epi_07=dice(e, gt07["epicardial_fat"]), dice_para_07=dice(q, gt07["paracardial_fat"]),
                         epi_mL_07=e.sum() * vox_07, para_mL_07=q.sum() * vox_07))
    sac = gt["pericardial_sac"]
    for k in ["P_ts", "P_sam", "P_nn", "P_vote"]:
        Pn = to_grid(masks[k], ref, ct_native)
        prow.append(dict(scan_id=c, estimate=k, dice_vs_sac=dice(Pn, sac), vol_mL=Pn.sum() * vox_native,
                         sac_mL=sac.sum() * vox_native, gt_epi_inside=ge[Pn].sum() / ge.sum(),
                         fat_inside_mL=(fat_native & Pn).sum() * vox_native))
    prow.append(dict(scan_id=c, estimate="resident_sac", dice_vs_sac=1.0, vol_mL=sac.sum() * vox_native,
                     sac_mL=sac.sum() * vox_native, gt_epi_inside=1.0,
                     fat_inside_mL=(fat_native & sac).sum() * vox_native))
    cases[c] = dict(hu=hu, gt=gt, fat=fat_native, ct_native=ct_native, ref=ref, variants=variants, masks=masks)

res = pd.DataFrame(rows)
peri = pd.DataFrame(prow)

# %% [markdown]
# ## Evaluation

# %%
cols = ["dice_epi", "epi_sdice2", "epi_recall", "epi_precision", "epi_mL", "gt_epi_mL", "dice_para", "para_recall",
        "para_precision", "para_mL", "gt_para_mL", "para_sdice2", "dice_tat", "tat_sdice2", "dice_epi_07", "dice_para_07"]
print(res.groupby("variant", sort=False)[cols].mean().round(3).to_string())
print("\nPericardium estimates vs the resident's sac (native grid):")
print(peri.round(3).to_string(index=False))

# %%
json.dump({"per_scan": res.round(4).to_dict(orient="records"), "pericardium": peri.round(4).to_dict(orient="records"),
           "n_scans": int(res.scan_id.nunique())}, open(EXPERIMENT_DIR / "metrics.json", "w"), indent=2)

# %% [markdown]
# ## Visualization
#
# Resident (left) vs W3 (right). Red = epi, green = para; contours: white = resident sac, yellow = TS P,
# cyan = P_vote.

# %%
for c, k in cases.items():
    sac = k["gt"]["pericardial_sac"]
    zs = np.where(sac.any((1, 2)))[0]
    picks = zs[np.linspace(len(zs) * .15, len(zs) * .85, 4).astype(int)]
    e3, q3 = (to_grid(m, k["ref"], k["ct_native"]) & k["fat"] for m in k["variants"]["W3_vote"])
    Pts, Pv = (to_grid(k["masks"][m], k["ref"], k["ct_native"]) for m in ["P_ts", "P_vote"])
    fig, axes = plt.subplots(len(picks), 2, figsize=(9, 4.5 * len(picks)))
    for r, z in enumerate(picks):
        for j, (e, q, t) in enumerate([(k["gt"]["epicardial_fat"], k["gt"]["paracardial_fat"], "resident"),
                                       (e3, q3, "W3_vote")]):
            ax = axes[r, j]
            ax.imshow(np.clip((k["hu"][z] + 250) / 500, 0, 1), cmap="gray")
            rgba = np.zeros(e[z].shape + (4,))
            rgba[e[z]] = (1, 0, 0, .5)
            rgba[q[z]] = (0, 1, 0, .5)
            ax.imshow(rgba)
            for m, col in [(sac, "white"), (Pts, "yellow"), (Pv, "cyan")]:
                if m[z].any():
                    ax.contour(m[z], [.5], colors=col, linewidths=.7)
            ax.set_title(f"{c} z={z} — {t}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"overlay_{c}.png", dpi=90)
    plt.close(fig)

# %% [markdown]
# ## Interpretation
#
# See `README.md` and the `docs/results.md` entry for exp-015.

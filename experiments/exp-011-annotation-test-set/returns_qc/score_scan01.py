"""Score our model on Daniel's scan-01 labels (c1167b5379c9) on the nnU-Net input grid.

Variants: shipped deliverable (ensemble epi; para in 10 mm shell of SAM2 sac) and exp-014 W3/W4/W6,
rebuilt with exp-014's frozen build() code (copied verbatim) and checked against its stored QC volumes.
"""
import json, sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import yaml
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label, median_filter
from skimage.morphology import convex_hull_image

REPO = Path("/Users/shreyaschitransh/code/eat-segmentation")
sys.path.insert(0, str(REPO))
from src.data.slicer_seg import read_slicer_seg, reconcile  # noqa: E402
from src.evaluation.metrics import dice, recall_precision  # noqa: E402

C = "c1167b5379c9"
COCA, TS = REPO / "data/COCA_dataset", REPO / "data/ts_cavities"
EXP = REPO / "experiments/exp-014-final-postproc"
D = yaml.safe_load(open(EXP / "config.yaml"))["data"]
LO, HI = D["hu_range"]


# ---- exp-014 building blocks (verbatim) ----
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


def shell(P, zooms):
    return distance_transform_edt(~P, sampling=zooms) <= D["shell_mm"]


def arr(p):
    return np.asarray(nib.load(p).dataobj)


def onto(target, source_path):
    src = nib.load(source_path)
    off = np.round(np.linalg.inv(src.affine[:3, :3]) @ (target.affine[:3, 3] - src.affine[:3, 3])).astype(int)
    return np.asarray(src.dataobj)[tuple(slice(off[i], off[i] + target.shape[i]) for i in range(3))]


img_path = COCA / "nnunet_input" / f"{C}_0000.nii.gz"
img = nib.load(img_path)
L = lambda k: arr(TS / "coca" / C / f"{k}.nii.gz").astype(bool)
d = dict(ct=np.asarray(img.dataobj), pred0=arr(COCA / "nnunet_pred" / f"{C}.nii.gz"),
         pred=arr(COCA / "nnunet_pred_ensemble" / f"{C}.nii.gz"), P_ts=L("pericardium"), M=L("mediastinum"),
         T=L("thoracic_cavity"), A=L("abdominal_cavity"),
         heart=onto(img, COCA / "heart_masks" / C / "heart.nii.gz").astype(bool),
         P_sam_raw=arr(COCA / "pericardium_masks" / C / "pericardium_roi.nii.gz").astype(bool),
         zooms=img.header.get_zooms()[:3])
A = d["A"]
fat_raw = (d["ct"] >= LO) & (d["ct"] <= HI)
fat = fat_raw & ~A
fat_med = median_filter(fat.astype(np.uint8), size=(*D["median_kernel"], 1)).astype(bool)
P_ts = d["P_ts"]
P_hull = slice_fill(largest_cc(P_ts)) & ~A
P_sam = slice_fill(largest_cc(d["P_sam_raw"])) & ~A
P_nn = slice_fill(largest_cc((d["pred"] == 1) | d["heart"])) & ~A
P_vote = (P_hull.astype(int) + P_sam + P_nn) >= 2
med_lung = slice_hull(d["T"]) & ~d["T"] & ~P_vote & ~A
fg = (d["pred"] > 0) & ~A
M, z = d["M"], d["zooms"]
sh_vote = shell(P_vote, z)
variants = {
    "shipped (ens epi; para ∩ 10mm SAM2 shell)": (d["pred"] == 1, (d["pred"] == 2) & shell(d["P_sam_raw"], z) & ~d["P_sam_raw"]),
    "W3_vote": (fat & P_vote, fg & (M | sh_vote) & ~P_vote),
    "W4_vote_median": (fat_med & P_vote, fg & fat_med & (M | sh_vote) & ~P_vote),
    "W6_lungmed_shell": (fat & P_vote, fat & (med_lung | sh_vote) & ~P_vote),
}
vox = float(np.prod(z)) / 1000

# reproduction check against exp-014 stored QC volumes
qc = json.load(open(EXP / "metrics.json"))
for v in ["W3_vote", "W4_vote_median", "W6_lungmed_shell"]:
    e, q = variants[v]
    print(f"repro {v}: epi {e.sum()*vox:.2f} vs {qc['coca_qc_epi_mL'][C][v]}  para {q.sum()*vox:.2f} vs {qc['coca_qc_para_mL'][C][v]}")

# ---- Daniel's labels onto the nnU-Net grid (nearest neighbour, physical space) ----
ref = sitk.ReadImage(str(img_path))
m = read_slicer_seg(REPO / "data/kettering_annotations" / f"{C}__DX_DC.seg.nrrd", ref)
sac_k, _ = reconcile(m)
T_ = lambda a: np.transpose(a, (2, 1, 0))  # sitk (k,j,i) -> nibabel (i,j,k)
sac = T_(sac_k)
gt_epi = T_(m["epicardial_fat"] & sac_k)
gt_para = T_(m["paracardial_fat"] & ~sac_k)
# definition-consistent alternative: Daniel's regions, fat re-thresholded on this grid
gt_epi_thr = sac & fat_raw
sac_z = np.where(sac.any(axis=(0, 1)))[0]
zclip = np.zeros_like(sac)
zclip[:, :, sac_z.min():sac_z.max() + 1] = True
print(f"\nGT on model grid: epi {gt_epi.sum()*vox:.1f} mL (fat∩sac re-threshold {gt_epi_thr.sum()*vox:.1f}), "
      f"para {gt_para.sum()*vox:.1f} mL (clipped to sac slices {(gt_para & zclip).sum()*vox:.1f}), sac {sac.sum()*vox:.0f} mL")
print(f"crop covers GT: epi {gt_epi.sum()*vox:.1f}/{(m['epicardial_fat']).sum()*np.prod(sitk.ReadImage(str(img_path)).GetSpacing())/1000:.1f}")

rows = {}
for v, (e, q) in variants.items():
    r = {}
    for gname, ge, gq in [("as_labelled", gt_epi, gt_para), ("para_clipped", gt_epi, gt_para & zclip)]:
        qq = q & zclip if gname == "para_clipped" else q
        re_, pe_ = recall_precision(e, ge)
        rq, pq = recall_precision(qq, gq)
        r[gname] = dict(epi_dice=dice(e, ge), epi_rec=re_, epi_prec=pe_, para_dice=dice(qq, gq), para_rec=rq, para_prec=pq,
                        tat_dice=dice(e | qq, ge | gq), epi_mL=e.sum() * vox, para_mL=qq.sum() * vox)
    rows[v] = r
    a, b = r["as_labelled"], r["para_clipped"]
    print(f"{v:42s} epi D {a['epi_dice']:.3f} (R {a['epi_rec']:.2f} P {a['epi_prec']:.2f}) {a['epi_mL']:6.1f} mL | "
          f"para D {a['para_dice']:.3f} -> clipped {b['para_dice']:.3f} (R {b['para_rec']:.2f} P {b['para_prec']:.2f}) {b['para_mL']:6.1f} mL | "
          f"TAT {a['tat_dice']:.3f} -> {b['tat_dice']:.3f}")

print("\nPericardium vs Daniel's sac (Dice; frac of Daniel epi inside):")
peri = {"P_ts": P_ts, "P_sam": P_sam, "P_nn": P_nn, "P_vote": P_vote}
for k, P in peri.items():
    print(f"  {k:7s} Dice {dice(P, sac):.3f}  vol {P.sum()*vox:6.0f} mL  holds {(gt_epi & P).sum()/gt_epi.sum():.2f} of GT epi  "
          f"epi-in-P {(fat_raw & P).sum()*vox:5.1f} mL")
np.savez_compressed(Path(__file__).parent / "scored.npz", sac=sac, gt_epi=gt_epi, gt_para=gt_para, ct=d["ct"],
                    w3_epi=variants["W3_vote"][0], w3_para=variants["W3_vote"][1], sh_epi=variants[list(variants)[0]][0],
                    sh_para=variants[list(variants)[0]][1], P_vote=P_vote)
json.dump(rows, open(Path(__file__).parent / "scores.json", "w"), indent=1, default=float)

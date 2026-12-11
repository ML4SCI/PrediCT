"""
EAT pipeline: non-contrast cardiac CT in, epicardial + paracardial fat volumes out (final definition, ADR-015/016).

    python -m src.pipeline.run_eat_pipeline --input <scans> --output <results> [--device mps|cuda|cpu] [--save-masks]

<scans> is one CT (a .nii/.nii.gz file or a DICOM series folder) or a folder of them: each .nii/.nii.gz file and each
subfolder holding a DICOM series is one scan, named after the file or folder. Writes <results>/eat_volumes.csv (same
columns as handoff/eat_volumes_v2.csv) and, with --save-masks, <results>/masks/<scan>_eat.nii.gz (1 epi, 2 para, on the
cropped 0.7 mm grid). Intermediate files go to <results>/work/ and are reused, so an interrupted run resumes.

Steps per scan (as for the COCA deliverable): resample to 0.7 x 0.7 x 3 mm -> TotalSegmentator heart -> crop around the
heart -> nnU-Net 3-fold ensemble -> SAM2 pericardium -> TotalSegmentator trunk_cavities -> volumes + QC flags.
"""
from __future__ import annotations

import argparse
import csv
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch

from src.data.preprocess import crop_to_heart, read_ct, resample
from src.inference.volumes import FIELDS, add_qc_flags, case_volumes

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO / "nnunet/results/Dataset001_EAT/nnUNetTrainer_250epochs__nnUNetPlans__2d"
SAM2_MODEL = "facebook/sam2.1-hiera-base-plus"   # same as the COCA pericardium masks (exp-005)
CAVITIES = ["pericardium", "mediastinum", "thoracic_cavity", "abdominal_cavity"]


def find_scans(path: Path) -> dict[str, Path]:
    is_nifti = lambda p: p.name.endswith((".nii", ".nii.gz"))
    stem = lambda p: p.name.removesuffix(".gz").removesuffix(".nii")
    if path.is_file():
        return {stem(path): path}
    if any(p.suffix.lower() == ".dcm" for p in path.iterdir()):
        return {path.name: path}
    scans = {stem(p): p for p in sorted(path.iterdir()) if p.is_file() and is_nifti(p)}
    scans.update({p.name: p for p in sorted(path.iterdir()) if p.is_dir()})
    return scans


def run_stage(name, scans, status, fn):
    """Apply fn(scan_id) to every scan still ok; a failure marks that scan failed and the run goes on."""
    todo = [s for s in scans if status[s] == "ok"]
    print(f"[{name}] {len(todo)} scan(s)", flush=True)
    for s in todo:
        try:
            fn(s)
        except Exception:
            status[s] = "failed"
            print(f"  {s}: FAILED in {name}\n{traceback.format_exc(limit=2)}", flush=True)


def onto(target: nib.Nifti1Image, src: nib.Nifti1Image) -> np.ndarray:
    """Crop a same-spacing volume onto `target`'s grid using the affines."""
    off = np.round(np.linalg.inv(src.affine[:3, :3]) @ (target.affine[:3, 3] - src.affine[:3, 3])).astype(int)
    return np.asarray(src.dataobj)[tuple(slice(off[i], off[i] + target.shape[i]) for i in range(3))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL, help="nnU-Net trained model folder (folds 0-2)")
    ap.add_argument("--save-masks", action="store_true")
    args = ap.parse_args()

    scans = find_scans(args.input)
    work = args.output / "work"
    w = {s: work / s for s in scans}
    for d in w.values():
        d.mkdir(parents=True, exist_ok=True)
    status = dict.fromkeys(scans, "ok")
    ts_device = "gpu" if args.device == "cuda" else args.device
    print(f"{len(scans)} scan(s) -> {args.output} on {args.device}", flush=True)

    from totalsegmentator.python_api import totalsegmentator

    def ts(inp, out, **kw):
        totalsegmentator(input=str(inp), output=str(out), device=ts_device, quiet=True, nr_thr_resamp=1, nr_thr_saving=1, **kw)

    # 1. read + resample
    def step_resample(s):
        if not (w[s] / "ct.nii.gz").exists():
            sitk.WriteImage(resample(read_ct(scans[s])), str(w[s] / "ct.nii.gz"), useCompression=True)
    run_stage("resample", scans, status, step_resample)

    # 2. heart mask + crop
    def step_crop(s):
        if not (w[s] / "heart" / "heart.nii.gz").exists():
            ts(w[s] / "ct.nii.gz", w[s] / "heart", task="total", fast=True, roi_subset=["heart"])
        if not (w[s] / "crop_0000.nii.gz").exists() and not crop_to_heart(
                w[s] / "ct.nii.gz", w[s] / "heart" / "heart.nii.gz", w[s] / "crop_0000.nii.gz"):
            status[s] = "no_heart"
    run_stage("heart + crop", scans, status, step_crop)

    # 3. nnU-Net 3-fold ensemble (one model load for all scans)
    todo = [s for s in scans if status[s] == "ok" and not (w[s] / "pred.nii.gz").exists()]
    print(f"[nnU-Net] {len(todo)} scan(s)", flush=True)
    if todo:
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        pred = nnUNetPredictor(device=torch.device(args.device), perform_everything_on_device=args.device == "cuda")
        pred.initialize_from_trained_model_folder(str(args.model_dir), use_folds=(0, 1, 2),
                                                  checkpoint_name="checkpoint_final.pth")
        pred.predict_from_files([[str(w[s] / "crop_0000.nii.gz")] for s in todo], [str(w[s] / "pred") for s in todo],
                                num_processes_preprocessing=1, num_processes_segmentation_export=1)

    # 4. SAM2 pericardium (one model load), with the COCA prompt settings
    todo = [s for s in scans if status[s] == "ok" and not (w[s] / "sam2_pericardium.nii.gz").exists()]
    if todo:
        from src.inference.sam2_predictor import load_sam2_predictor, predict_pericardium_volume
        predictor = load_sam2_predictor(model_id=SAM2_MODEL, device=args.device)

        def step_sam2(s):
            crop = nib.load(w[s] / "crop_0000.nii.gz")
            heart = onto(crop, nib.load(w[s] / "heart" / "heart.nii.gz")).astype(np.uint8)
            peri = predict_pericardium_volume(np.asarray(crop.dataobj).astype(np.float32), heart, predictor)
            nib.save(nib.Nifti1Image(peri, crop.affine), w[s] / "sam2_pericardium.nii.gz")
        run_stage("SAM2", todo, status, step_sam2)

    # 5. TotalSegmentator trunk cavities on the crop
    def step_cavities(s):
        if not all((w[s] / "cavities" / f"{c}.nii.gz").exists() for c in CAVITIES):
            ts(w[s] / "crop_0000.nii.gz", w[s] / "cavities", task="trunk_cavities")
    run_stage("cavities", scans, status, step_cavities)

    # 6. volumes + QC flags
    rows = []
    if args.save_masks:
        (args.output / "masks").mkdir(parents=True, exist_ok=True)
    for s in scans:
        if status[s] != "ok":
            rows.append(dict(scan_id=s, qc_flag=status[s]))
            continue
        try:
            crop = nib.load(w[s] / "crop_0000.nii.gz")
            L = lambda k: np.asarray(nib.load(w[s] / "cavities" / f"{k}.nii.gz").dataobj).astype(bool)
            p = np.asarray(nib.load(w[s] / "pred.nii.gz").dataobj)
            d = dict(ct=np.asarray(crop.dataobj), pred=p, pred0=p, P_ts=L("pericardium"), M=L("mediastinum"),
                     T=L("thoracic_cavity"), A=L("abdominal_cavity"),
                     heart=onto(crop, nib.load(w[s] / "heart" / "heart.nii.gz")).astype(bool),
                     P_sam_raw=np.asarray(nib.load(w[s] / "sam2_pericardium.nii.gz").dataobj).astype(bool),
                     zooms=crop.header.get_zooms()[:3], affine=crop.affine)
            rows.append(case_volumes(s, d, args.output / "masks" / f"{s}_eat.nii.gz" if args.save_masks else None))
        except Exception:
            print(f"  {s}: FAILED in volumes\n{traceback.format_exc(limit=2)}", flush=True)
            rows.append(dict(scan_id=s, qc_flag="failed"))
    add_qc_flags(rows)

    out_csv = args.output / "eat_volumes.csv"
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        wr.writeheader()
        wr.writerows(rows)
    flags = [r["qc_flag"] for r in rows]
    print(f"\n{len(rows)} scan(s) -> {out_csv}\n" + "\n".join(f"  {f}: {flags.count(f)}" for f in sorted(set(flags))))


if __name__ == "__main__":
    main()

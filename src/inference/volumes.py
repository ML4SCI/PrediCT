"""Per-scan fat volumes and QC flags for the final definition (W4, ADR-015/016).

Shared by src/inference/extract_volumes_v2.py (COCA deliverable) and src/pipeline/run_eat_pipeline.py (new data).
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from src.evaluation.metrics import dice
from src.inference.postprocess import build_masks

REPO = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(REPO / "experiments/exp-014-final-postproc/config.yaml"))["data"]
FIELDS = ["scan_id", "epi_mL", "para_mL", "total_mL", "epi_mL_ts", "para_mL_ts", "pericardium_mL",
          "sac_agreement", "quality_score", "qc_flag"]
SAC_AGREEMENT_MIN = 0.80   # P_ts vs P_sam Dice below this = pericardium estimates disagree (exp-014 COCA QC: 0.89-0.94)
MIN_SAC_ML = 200           # a pericardium smaller than this means a failed mask (typical sac 500-1300 mL)


def case_volumes(scan_id: str, d: dict, mask_out: Path | None = None) -> dict:
    """Volumes for one case `d` (see build_masks); optionally saves a 0/1/2 (epi/para) label map on `d`'s grid."""
    out, masks = build_masks(d, CFG)
    vox = float(np.prod(d["zooms"])) / 1000
    (e4, q4), (e0, q0) = out["W4_vote_median"], out["W0_v4_fold0"]
    if mask_out is not None:
        lab = np.zeros(e4.shape, np.uint8)
        lab[q4] = 2
        lab[e4] = 1
        nib.save(nib.Nifti1Image(lab, d["affine"]), mask_out)
    return dict(scan_id=scan_id, epi_mL=e4.sum() * vox, para_mL=q4.sum() * vox, total_mL=(e4.sum() + q4.sum()) * vox,
                epi_mL_ts=e0.sum() * vox, para_mL_ts=q0.sum() * vox, pericardium_mL=masks["P_vote"].sum() * vox,
                sac_agreement=dice(masks["P_hull"], masks["P_sam"]))


def add_qc_flags(rows: list[dict], quality_scores: dict | None = None) -> list[dict]:
    """Fill qc_flag and round in place. Rows without volumes must already carry a qc_flag (e.g. missing_input).
    epi_outlier = beyond 3 IQR of the rows given, so it is only meaningful for a cohort, not a handful of scans."""
    quality_scores = quality_scores or {}
    epi = np.array([r["epi_mL"] for r in rows if "epi_mL" in r])
    q1, q3 = np.percentile(epi, [25, 75]) if len(epi) else (0, 0)
    lo, hi = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
    for r in rows:
        r["quality_score"] = quality_scores.get(r["scan_id"], "")
        if "epi_mL" not in r:
            continue
        flags = []
        if r["pericardium_mL"] < MIN_SAC_ML:
            flags.append("no_pericardium")
        if r["sac_agreement"] < SAC_AGREEMENT_MIN:
            flags.append("low_sac_agreement")
        if len(epi) >= 20 and not lo <= r["epi_mL"] <= hi:
            flags.append("epi_outlier")
        if r["quality_score"] == 3:
            flags.append("hard_case")
        r["qc_flag"] = ";".join(flags) or "ok"
        for k in FIELDS[1:8]:
            r[k] = round(float(r[k]), 3 if k == "sac_agreement" else 2)
    return rows

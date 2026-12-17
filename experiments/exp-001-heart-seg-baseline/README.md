# exp-001: Heart Segmentation Baseline — TotalSegmentator

**Status:** Active
**Started:** 2026-05-14
**Completed:** —

> **For mentors:** The full experiment is in `experiment.ipynb` — open that for the complete narrative (data, code, results, plots, interpretation). This README is the executive summary.

## TL;DR

Uses TotalSegmentator (pre-trained nnU-Net, fast mode) to generate heart ROI masks for all 787 COCA patients. Validates quality on 3 pilot patients, then batch-processes all 787 via `src/inference/generate_heart_masks.py`. Heart masks are dilated by 20mm to define the cardiac ROI for downstream EAT segmentation.

## Question

Does TotalSegmentator reliably segment the heart in COCA non-gated NIfTI scans? Is inference time feasible for 787 patients on M4 Mac (MPS device)?

## Result headline

Pilot (3 patients): heart masks generated successfully on MPS. Heart volumes 916–1162 mL (mean 1000 mL). ROI after 20mm dilation ~3800 mL. **Batch inference: 15s/patient → full 787-patient run ~3.7h.**

## Setup summary

- **Data:** COCA data_resampled/ (NIfTI, 0.7×0.7×3.0mm, 787 patients)
- **Model:** TotalSegmentator v2.13, fast mode, `heart` class only, MPS device (M4)
- **Runtime:** ~15s/patient (measured via batch script with `if __name__ == '__main__':` guard; earlier 670s estimate was erroneous — multiprocessing spawn bug)

## Key metrics

| Metric | Value |
|--------|-------|
| Device | mps (M4 MacBook) |
| Fast mode | True |
| Avg time per patient | 15s |
| Est. total time (787 patients) | ~3.7h |
| Heart volume mean (mL) | 1000 (pilot n=3) |
| Heart volume range | 916–1162 mL |
| ROI vol after 20mm dilation | ~3800 mL |

## Artifacts

- `figures/fig01_heart_mask_overlays.png` — CT + heart mask on 3 patients
- `figures/fig02_roi_dilation.png` — 20mm dilation effect
- `metrics.json` — timing and volume statistics
- `data/COCA_dataset/heart_masks/` — output heart masks (gitignored)
- `data/COCA_dataset/heart_masks/run_log.csv` — per-patient run log

## Notes

- No ground-truth heart segmentation exists for COCA — validation is visual only
- Fast mode uses lower-res nnU-Net (~4× faster than full, slightly lower quality)
- 20mm dilation captures pericardium + paracardial fat region for EAT analysis
- Batch script: `python src/inference/generate_heart_masks.py --device mps`

# exp-005: SAM2 Pericardium Bootstrapping

**Status:** Complete  
**Date:** 2026-06-06  
**Week:** 3

## Question

Does SAM2.1 (base+), prompted with a heart bounding box, reliably segment the pericardial sac in COCA non-contrast CT?

## Result

**100% of heart slices predicted on all 14/14 score-1 patients.** The ≥80% decision gate is cleared.

| Metric | Value |
|--------|-------|
| Patients | 14/14 (all score-1) |
| Total slices | 553 |
| Slices predicted | 553 (100%) |
| Pericardial volume (mean) | ~1000 mL |
| Pericardial volume (range) | 770–1743 mL |
| Avg runtime | 24.1 s/patient |

Two patients (`e1190d07add9`, `f966f429ee58`) have ~1700 mL volumes; QC figures confirm anatomically large hearts, not over-segmentation.

## Method

- For each axial slice with ≥200 heart voxels, prompt SAM2 with the heart mask bounding box (+ 8px pad)
- Input: mediastinal window [-160, +240] HU → uint8 RGB
- Output: highest-scoring SAM2 mask = pericardial sac interior
- Masks saved as NIfTI to `data/COCA_dataset/pericardium_masks/{pid}/pericardium_roi.nii.gz` (ROI crop space)

## Artifacts

- `experiment.py` / `experiment.ipynb` — full pipeline
- `figures/fig01_qc_pilot_*.png` — CT + blue pericardium + red epicardial fat overlay (14 patients)
- `metrics.json` — per-patient slice counts and volumes
- `data/COCA_dataset/pericardium_masks/` — 14 NIfTI pericardium masks

## Next Steps

1. Manual QC on first 10 pseudo-labels — check pericardium boundary quality
2. Extend to score-2 patients (~25 additional) if QC passes
3. Use masks as pseudo-labels for nnU-Net training (Week 5)

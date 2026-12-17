# exp-008: Visual Lab Inference — Decision Point 2

**Status:** Complete (corrected 2026-07-01)  
**Started:** 2026-06-19  
**Decision gate:** epi Dice ≥ 0.75 AND para Dice ≥ 0.65 → **NOT CLEARED** (epi ≈ 0.18)

> **Correction (2026-07-01):** The Visual Lab is **NCCT**, not CCTA — same modality as
> COCA, no domain shift. The first run reported epi Dice 0.034 due to two harness bugs
> (BMP colour decode looked for magenta while epi fat is RED; GT slice stack was Z-reversed
> vs the CT). Both fixed. Corrected epi Dice ≈ 0.18 (≈0.30 best-aligned), epi volume
> Pearson r = 0.87. DP2 still not cleared, but the gap is definitional (pseudo-label vs
> expert epi boundary), and the per-patient volume deliverable is validated. See
> `docs/results.md` (2026-07-01) and the corrected ADR-012.

## What

Run nnU-Net 2D fold 0 (trained on COCA pseudo-labels) on the Visual Lab 20-patient expert-annotated held-out test set. Compute epi/para Dice and volume Pearson r against BMP ground truth.

## Why

This is Decision Point 2: the first external validation against expert annotations. It determines whether the peri/para split is working well enough to commit to the full COCA inference pipeline.

## Pipeline

1. DICOM → NIfTI (full volume, sorted by ImagePositionPatient Z)
2. TotalSegmentator heart mask per patient
3. Cardiac ROI crop (same dilation_vox = [29,29,7] as training)
4. BMP GT → NIfTI label crop (0=BG, 1=epi, 2=para)
5. `nnUNetv2_predict` on crops
6. Dice + volume Pearson r per patient

## Key numbers (corrected 2026-07-01)

| Metric | Original (buggy) | Corrected | Threshold | Pass? |
|--------|------------------|-----------|-----------|-------|
| Epi Dice (mean) | 0.034 | 0.182 (≈0.30 best-aligned) | ≥ 0.75 | No |
| Para Dice (mean) | 0.114 | 0.113 | ≥ 0.65 | No |
| Epi volume Pearson r | 0.850 | 0.867 | — | — |
| Epi mL pred / GT | 110 / 13 | 107 / 81 | — | — |

## Data

- **Input:** `data/Dicom _ Treino/` (20 patients, **NCCT**, 512×512×~39-48 slices)
- **GT:** `data/GroundTruth-FatRange/Ground Truth - Fat Range/` (BMP, **red=epi, green=para, blue=pericardium**)
- **Intermediate NIfTIs:** `data/visual_lab_nifti/` (gitignored)
- **Model:** `nnunet/results/Dataset001_EAT/nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0/`

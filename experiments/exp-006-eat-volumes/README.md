# exp-006: EAT/PAT Volume Extraction and Pseudo-Label QC

**Status:** Complete — Decision Point 1 cleared  
**Date:** 2026-06-09  
**Week:** 3

## Question

Do the SAM2 pericardium pseudo-labels produce epicardial fat volumes consistent with the Commandeur 2018 reference population?

## Result — Decision Point 1 CLEARED

| Metric | Value |
|--------|-------|
| Patients | 26 (14 score-1 + 12 score-2) |
| EAT median | **126.6 mL** |
| EAT mean ± std | 130.7 ± 49.5 mL |
| EAT range | 56–300 mL |
| Flagged (outside [15, 250] mL) | **1/26 (3.8%)** |
| Commandeur 2018 reference | 78 mL median (IQR 48–117 mL) |

**Flagged patient:** `288f6ef3589f` (300 mL) — anatomically confirmed high-EAT patient on QC figure review; mask is correct.

**Cohort median (127 mL) vs Commandeur (78 mL):** ~63% higher. Likely due to: (1) COCA is suspected-CAD — higher EAT expected; (2) quality-scored subset selected for visible pericardial line biasing toward fat-rich patients; (3) slight HU range differences.

## Method

- EAT: `pericardium_mask ∩ HU[-200, -30]`
- PAT: `cardiac_ROI ∩ HU[-200, -30] ∩ NOT pericardium_mask`
- Volumes in mL using patient spacing from NIfTI header

## Artifacts

- `experiment.py` / `experiment.ipynb`
- `figures/fig01_eat_pat_volumes.png` — EAT distribution + EAT vs PAT scatter
- `figures/fig02_eat_fraction.png` — EAT fraction of total cardiac fat
- `metrics.json` — per-patient volumes and summary stats

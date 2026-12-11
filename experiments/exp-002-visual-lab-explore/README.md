# exp-002: Visual Lab Annotation Pixel-Level Study

**Status:** Active
**Started:** 2026-05-14
**Completed:** —

> **For mentors:** The full experiment is in `experiment.ipynb` — open that for the complete narrative (data, code, results, plots, interpretation). This README is the executive summary.

## TL;DR

Pixel-level exploration of the Visual Lab Cardiac Fat Database to understand the BMP annotation format (red = epicardial, green = paracardial), DICOM structure, HU distributions at labeled pixels, and per-patient statistics. This is a prerequisite for all downstream model work.

## Question

Can we reliably extract separate epicardial and paracardial fat labels from the Visual Lab BMP ground truth files?

## Result headline

*To be filled after running experiment.*

## Setup summary

- **Data:** 20 Visual Lab patients (DICOM + BMP GT, fat HU range [-200, -30])
- **Model:** No model — exploratory analysis only
- **Runtime:** < 5 minutes

## Key metrics

| Metric | Value |
|--------|-------|
| Patients with GT | — |
| Epi/para labels exclusive (no overlap) | — |
| Epi HU in [-200,-30] fraction | — |
| Para HU in [-200,-30] fraction | — |
| Slices per patient (range) | — |

## Artifacts

- `figures/fig01_annotation_overlay.png` — CT + epi + para overlay for one slice
- `figures/fig02_hu_distributions.png` — HU at labeled pixels (5 patients)
- `figures/fig03_per_patient_stats.png` — pixel counts and slices per patient
- `metrics.json` — machine-readable summary statistics

## Key finding (anticipated)

The BMP color encoding (R=epi, G=para) is the primary finding to confirm. Once confirmed,
this drives `docs/visual-lab-convention.md` and all downstream label extraction code.

Note: Dataset has 20 patients total, not 5 as initially documented. All 20 remain held-out
test per ADR-005 — this gives stronger validation statistics.

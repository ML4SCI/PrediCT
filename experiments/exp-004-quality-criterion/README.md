# exp-004: Pericardial Line Visibility — Quality Criterion

**Status:** Active — awaiting scores
**Started:** 2026-05-15
**Completed:** TBD (after scoring ~30 patients)

> **For mentors:** Open `experiment.ipynb` for the full narrative. This README is the executive summary.

## TL;DR

Defines the operational quality criterion (ADR-003) for pericardial line visibility. Generates scoring figures for 30 random COCA patients; scores are entered manually into `data/quality_scores.csv`. The distribution informs how many patients are eligible for SAM2 pseudo-labeling.

## Question

What fraction of COCA patients have a clearly visible pericardial line (score 1), partially visible (score 2), or poor/absent (score 3)?

## Scoring rubric

| Score | Label | Description |
|-------|-------|-------------|
| 1 | Clear | Pericardial sac visible as continuous line in ≥3 consecutive axial slices |
| 2 | Partial | Visible on some slices/partial arc; usable with careful SAM2 prompting |
| 3 | Poor | Invisible, FOV truncated, motion artifact; hold out (ADR-003) |

## How to score

1. Open `figures/fig01_scoring_grid_page01.png` through `...page05.png`
2. For each patient (labeled by scan_id on the left), decide 1/2/3 using the rubric
3. Enter scores in `data/quality_scores.csv` (already has 30 rows pre-populated)
4. Re-run the **Evaluation** section of `experiment.ipynb` to see the distribution

## Result headline

TBD after scoring.

## Setup summary

- **Data:** 30 random COCA patients (seed=42) from the 785 with heart masks
- **Window:** Mediastinal [-160, +240] HU (best for pericardium, from exp-003)
- **Slices shown:** 4 evenly-spaced axial slices per patient (basal → apical)
- **Runtime:** ~30s to generate figures; scoring is manual

## Linked

- ADR: ADR-003 (quality gate for training data)
- Entry in `docs/results.md`: TBD
- Predecessor: exp-003 (established mediastinal window as best for pericardium)
- Successor: exp-005 (SAM2 prompting, uses quality-filtered patient list)
- Module: `src/data/splits.py` — generates train/val/hard_cases splits from scores

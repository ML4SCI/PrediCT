# exp-017: QC of the final COCA volume deliverable

**Question:** Is `eat_volumes_v2.csv` (ADR-016: W4 = pericardium vote + 3×3 median, for every COCA scan) fit to hand to PrediCT?

**Answer:** Yes, with one documented limitation (epi likely reads high at the cardiac base).

## Coverage
- **787 rows** (every COCA scan).
- **785 with volumes.** 2 are `missing_input`: 02645573f01f and 9c69dfe283d3, whose CT data is missing (Q-006).
- **QC flags:**

| Flag | Scans | Detail |
|---|---|---|
| `ok` | 782 | |
| `hard_case` | 1 | 0e0bfac97f0b: quality score 3, streak artefact; volumes plausible |
| `low_sac_agreement` | 1 | 2659bb0c3c29: SAM2 wrapped the chest wall; the vote's other two estimates carry it |
| `epi_outlier` | 1 | bc9bbe56c802: 449 mL epi, a genuinely very fatty patient with a large heart; overlays look anatomically right |

## Distributions (785 scans, mL)

| | Mean | Median (IQR) | Range |
|---|---|---|---|
| Epi v2 (final) | 115.5 | 107.0 (71.2–150.3) | 3.5–449.2 |
| Epi v1 (previously shipped) | 119.8 | 110.6 (76.7–151.8) | 15.4–416.9 |
| Epi TotalSegmentator-only (`epi_mL_ts`) | 113.6 | 106.4 (68.8–146.9) | 8.8–462.5 |
| Para v2 | 124.2 | 104.6 (62.5–166.0) | 11.1–598.8 |
| Para v1 | 142.4 | 130.4 (90.6–179.5) | 31.5–472.2 |
| Total v2 | 239.7 | 215.1 (137.2–313.9) | 17.1–1016.8 |

**Literature:**
- Commandeur 2018 (NCCT): epi median 78 (IQR 57–106).
- Rodrigues 2016: mean epi 97.9, para 103.6.
- Wang 2025: EAT mean 118.9 (range 41–253).

**v1 → v2 per patient:**
- Rank is almost unchanged: Spearman epi 0.995, para 0.954.
- Epi v2/v1 median ratio is 0.956 (IQR 0.92–0.99). On COCA the change is a modest −4% for epi and −13% for mean para, smaller than the −16%/−53% bias difference measured on Visual Lab.

## Interpretation
1. **For PrediCT, which uses each patient's position in the distribution, v1 and v2 are nearly interchangeable** (rank ρ 0.995 for epi). v2 is the better-validated definition (exp-014/016) and is the one to use.
2. **Absolute epi probably still reads high.**
   - The COCA median of 107 mL sits above Commandeur's 78 mL.
   - On the one Kettering expert scan, W4 gave 101 vs 68 mL.
   - The overlays show why: at the cardiac base the pericardium vote extends over the great vessels, the same base-of-heart disagreement as exp-015.
   - Treat epi mL as relative, not absolute. Retraining against expert base-of-heart labels is the fix, and it is out of scope (ADR-016).
3. **The flags work.** Each flagged scan is a real special case, and none is a silent failure.

Files: `experiment.py` → `metrics.json`, `figures/distributions.png`, `figures/overlays.png` (6 random + 3 flagged scans, 3 slices each).

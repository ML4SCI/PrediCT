# exp-015: Kettering expert annotations — independent test on COCA

**Question:** How close are our epi/para masks and volumes to an expert on COCA, the dataset we deliver volumes for? This is independent of Visual Lab, where 13 variants have already been scored.

**Status:** 1 of 10 scans returned: c1167b5379c9, reader DC (resident), "typical median" case, flagged for double read. Re-run `experiment.py` as more arrive.

**Method:**
- The variants are the frozen exp-014 ones (`src/inference/postprocess.py`), plus the raw ensemble and the current shipped CSV definition.
- Main comparison is on the resident's native grid (0.46 mm): our masks are upsampled with nearest neighbour, then fat is re-thresholded on the native HU.
- The 0.7 mm grid gives the same numbers to ±0.01.

## Scan 1 — c1167b5379c9

The resident's epi is exactly the fat-range voxels inside their drawn sac (67.8 mL both ways). So their definition matches ours, and **all** epi disagreement comes from where the sac line is drawn.

| Variant | Epi Dice | Epi R / P | Epi mL (GT 67.8) | Para Dice | Para mL (GT 216.7) | TAT Dice |
|---|---|---|---|---|---|---|
| V0 raw ensemble | 0.527 | 0.69 / 0.43 | 109.4 | 0.277 | 775.6 | 0.446 |
| **shipped CSV (current deliverable)** | 0.527 | 0.69 / 0.43 | **109.4 (+61%)** | 0.433 | **154.5 (−29%)** | 0.730 |
| **W0 = exp-013 V4 (TS pericardium)** | **0.628** | 0.71 / 0.56 | 85.8 (+26%) | **0.659** | 212.1 | 0.823 |
| W3 pericardium vote (ADR-015) | 0.553 | 0.70 / 0.46 | 103.5 | 0.612 | 143.7 | **0.843** |
| W4 vote + median | 0.538 | 0.67 / 0.45 | 100.8 | 0.598 | 133.8 | 0.828 |
| W6 vote + lung mediastinum ∪ shell | 0.553 | 0.70 / 0.46 | 103.5 | 0.531 | 129.4 | 0.795 |

**Pericardium estimates vs the resident's sac (950 mL):**

| Estimate | Dice vs sac | Fat inside (mL) | GT epi inside |
|---|---|---|---|
| TS | 0.928 | 90.5 | 77% |
| SAM2 | 0.899 | 113.0 | 73% |
| nnU-Net-implied sac | 0.842 | 109.8 | 71% |
| Vote | 0.920 | 107.9 | 75% |

## What this one scan says (n = 1, so directional only)
1. **The sacs agree as volumes (Dice 0.92–0.93) but not where the fat is.** EAT lives in the rim right at the sac line, so a few-mm disagreement in the line moves 20–40 mL of fat between epi and para. Epi Dice (0.53–0.63) is lower than on Visual Lab, while para (0.61–0.66) and TAT (0.82–0.84) are higher.
2. **Total fat is about right; the split is not.** All variants over-call epi:
   - W0: 86 mL, +26% against GT 67.8.
   - The **current shipped CSV: 109 mL, +61%**, with para under-called by 29%.
   - W0's epi + para (298 mL) is close to the resident's total (284 mL).
3. **The pericardium vote, which helped on Visual Lab, hurts here.** Its extra false-positive epi is at the **base of the heart** (superior third: 31 mL FP vs 12 mL for TS alone): SAM2 and the nnU-Net sac extend over the great vessels, where this resident draws the sac tight. Visual Lab's experts and this resident place the sac differently at the base. That is a definitional disagreement, not something more tuning can fix.
4. **The resident's own note:** "a lot of the pericardium I cannot see … a lot of [it] is assumption based on anatomy." The double read of this scan will give inter-reader epi Dice, which is the real ceiling for any method.

**Not changed:** ADR-015 stays in place until more scans arrive. One scan cannot overturn 20 Visual Lab patients, but it is a clear warning against locking the pipeline on Visual Lab alone.

Files: `experiment.py` → `metrics.json`, `figures/overlay_c1167b5379c9.png` (resident vs W3; white = resident sac, yellow = TS, cyan = vote).

# exp-016: Decision Point 2 re-report on the agreed metrics

**Question:** Where does the pipeline stand on the DP2 gate Katy approved in August (Q-008: surface Dice @2 mm + volume correlation), now that the Visual Lab GT is registered (exp-012)?

**Method:**
- The metrics are added to variants already scored on Visual Lab (exp-012/013/014); there are no new variants.
- Also included is the definition behind the currently shipped CSV (`eat_volumes_ensemble.csv`).
- Surface Dice @2 mm = exp-010's boundary-tolerant Dice, now in `src/evaluation/metrics.py`.

## Visual Lab, 20 patients (means; volume bias = summed predicted / summed GT − 1)

| Variant | Epi Dice | **Epi sDice@2mm** | Para Dice | **Para sDice@2mm** | TAT sDice@2mm | **Epi vol r** | **Para vol r** | TAT vol r | Epi vol bias | Para vol bias |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 raw nnU-Net (fold 0) | 0.713 | 0.861 | 0.319 | 0.406 | 0.656 | 0.880 | 0.761 | 0.854 | +20% | +269% |
| shipped CSV | 0.717 | 0.862 | 0.379 | 0.530 | 0.815 | 0.879 | 0.867 | 0.946 | +16% | +53% |
| W0 TS pericardium | 0.725 | 0.856 | 0.514 | 0.680 | 0.894 | 0.876 | 0.912 | 0.983 | +15% | +40% |
| **W3 pericardium vote (ADR-015)** | **0.752** | **0.873** | 0.527 | 0.704 | 0.893 | 0.885 | 0.907 | 0.982 | **+6%** | +21% |
| W4 vote + 3×3 median | 0.741 | 0.872 | **0.545** | **0.712** | **0.898** | **0.886** | 0.912 | **0.983** | **+5%** | **+9%** |
| W6 vote + lung mediastinum ∪ shell | 0.752 | 0.873 | 0.536 | 0.690 | 0.884 | 0.885 | 0.921 | 0.980 | +6% | +22% |

## Interpretation
1. **On the agreed gate the pipeline looks good.** Epi surface Dice @2 mm is **0.87** (August: 0.37, measured on mis-registered GT) and epi volume r is 0.88–0.89. Para surface Dice is 0.69–0.71 with volume r 0.91–0.92. Total fat (TAT) volume r is **0.98**.
2. **The shipped CSV is the weakest post-processed definition.** Its epi bias is +16% and para bias +53%. W3/W4 cut that to about +5% epi and +9–21% para, consistent with the first Kettering scan, where the shipped CSV over-called epi by +61%.
3. **On strict Dice, epi only sits at the original bar** (0.752 vs 0.75) and para is 0.53–0.55 against 0.65. Katy's August reasoning still holds: PrediCT uses where a patient sits in the volume distribution, so the volume r and bias numbers matter most.
4. **Volume r cannot be read as calibration.** All variants correlate about 0.88 for epi; what separates them is **bias**. W3/W4 are the first definitions with single-digit epi bias.

Files: `experiment.py` → `metrics.json`. Runtime about 6 min on the M4 (distance transforms).

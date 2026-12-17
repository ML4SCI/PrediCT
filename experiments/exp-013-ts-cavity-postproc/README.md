# exp-013: Bound epi/para with TotalSegmentator cavity masks

**Question:** Do TotalSegmentator `trunk_cavities` masks (pericardium P, mediastinum M) fix the boundary errors exp-012 found? In exp-012, epi spilled past the pericardium and para picked up chest-wall fat.

**Setup:** TS 2.13.0 was run on Perlmutter (job 60383935) for the 20 Visual Lab CTs and the 10 COCA Kettering test-set scans. The nnU-Net predictions are the unchanged exp-008 outputs (COCA: the ensemble). Scoring uses the exp-012 registered GT. V0–V3 were fixed in `config.yaml` before scoring. **V4 was added after seeing V0–V3** and reuses the pre-existing shipped 10 mm shell (`src/inference/apply_para_shell.py`), so it has no parameter chosen on Visual Lab. All variants are reported.

## Visual Lab (20 patients, mean of per-patient values)

| Variant | Epi Dice | Epi R / P | Para Dice | Para R / P | TAT Dice | Epi vol r | Para vol r |
|---|---|---|---|---|---|---|---|
| V0 baseline (raw nnU-Net) | 0.713 | 0.79 / 0.66 | 0.319 | 0.75 / 0.21 | 0.576 | 0.880 | 0.761 |
| V1 para ∩ M | 0.713 | 0.79 / 0.66 | 0.371 | 0.28 / 0.63 | 0.722 | 0.880 | 0.867 |
| V2A epi ∩ P | 0.695 | 0.67 / 0.73 | 0.411 | 0.34 / 0.57 | 0.683 | 0.891 | 0.834 |
| V2B epi = fat in P | 0.725 | 0.77 / 0.71 | 0.411 | 0.34 / 0.57 | 0.750 | 0.876 | 0.834 |
| V3 TS only (no nnU-Net) | 0.725 | 0.77 / 0.71 | 0.419 | 0.33 / 0.61 | 0.756 | 0.876 | 0.849 |
| **V4 = V2B + para in (M ∪ 10 mm shell)** | **0.725** | 0.77 / 0.71 | **0.514** | 0.65 / 0.44 | **0.797** | 0.876 | **0.912** |

Epi Dice median for V2B and V4 is 0.738.

**TS coverage of the expert labels** (diagnostic only, not used to choose anything):
- 80% of GT epi lies inside TS P (min 48%). Of the GT epi that falls outside P, 61% is within 3 mm of it.
- Only 34% of GT para lies inside TS M. 46% of GT para lies outside both P and M, mostly in a thin rim just outside P.

## COCA QC (10 scans, no labels)
- **Epi:** V2B changes epi volume by a median of −8% against raw nnU-Net. V2A cuts it by −27%, which is too aggressive.
- **Para:** raw nnU-Net para is 90–800 mL because it includes subcutaneous and back-muscle fat. The shipped CSV already applies the 10 mm shell (86–180 mL). V4 gives 26–220 mL.
- **Overlays** (`figures/overlay_coca.png`): V2B and V4 remove the chest-wall and paraspinal false positives. On the hard case 0e0bfac97f0b they also drop a spurious posterior "epi" blob.

## Interpretation
1. **Epi gains are small:** 0.713 → 0.725. That is below the hypothesis (0.75–0.80) and still under the DP2 bar of 0.75. The limit is TS's pericardium itself: it misses 20% of the expert's EAT, mostly within 3 mm of the boundary. V2A (clipping the prediction) loses recall. V2B gains +0.08–0.10 on DLag, DSan, ISou and JMir. The overlays show DLag and AXav, where nnU-Net had labelled the epicardial band as para. It loses where TS's P is too tight (AEdu, DSil, VMar: −0.09 to −0.20).
2. **Para:** Rodrigues's "mediastinal" fat is not TS's mediastinum. Much of it is a thin rim hugging the outside of the pericardium. Our existing 10 mm shell captures this better than M does. V4 lifts para from 0.32 to 0.51 and para volume r to 0.91. That is still under 0.65.
3. **TAT (epi + para) Dice rises from 0.58 to 0.80.** The published comparison is Commandeur's 0.905 on in-domain NCCT.
4. **V3 ≈ V2B:** for epi, a TS pericardium plus HU threshold matches nnU-Net + TS. The nnU-Net's value for epi now depends on beating TS's pericardium, which is a pericardium-quality problem. That argues for step 3: retrain with pericardium-aware labels, or train a better pericardium model.

**Not done:** P dilation or shell-width sweeps. Choosing either on Visual Lab would be tuning on the test set.

Files: `experiment.py` (jupytext) → `metrics.json`, `figures/overlay_vl.png`, `figures/overlay_coca.png`, `figures/dice_by_variant.png`.

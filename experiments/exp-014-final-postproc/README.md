# exp-014: Final post-processing round (no retraining)

**Question:** Can better pericardium and mediastinum masks, built without retraining, lift Visual Lab epi above 0.75 and para toward 0.65?

**Method:** Ideas came from the references:
- ref1 morphological layer and ref4 morphology (pericardium cleanup);
- a vote over 3 pericardium estimates: TotalSegmentator (TS), SAM2 (exp-005 pipeline, run on VL here) and the sac implied by nnU-Net;
- Commandeur's 3×3 median;
- Rodrigues's "mediastinal space", built as a lung-bounded mediastinum from TS `thoracic_cavity`;
- a 3-fold + TTA nnU-Net ensemble (VL had only ever used fold 0).

Variants and parameters were frozen in `config.yaml`. COCA QC ran first (10 Kettering scans). That QC caused one documented revision *before* VL scoring: convex hulls overreached at the cardiac base, so hole filling replaced them and TS `abdominal_cavity` is now subtracted. Visual Lab was then scored **once**. Total VL attempts across exp-013 and exp-014: 6 + 7 = 13 variants.

## Visual Lab (20 patients; mean, bootstrap 95% CI, paired Δ vs W0)

| Variant | Epi Dice | Δ epi vs W0 | Para Dice | Δ para vs W0 | TAT Dice |
|---|---|---|---|---|---|
| W0 exp-013 V4, fold 0 (reference) | 0.725 [0.694, 0.756] | — | 0.514 | — | 0.797 |
| W1 V4 + 3-fold TTA ensemble | 0.725 | 0 | 0.517 | +0.003 | 0.799 |
| W2 P_ts hole-filled, abdomen removed | 0.725 | 0 | 0.529 | | 0.789 |
| **W3 pericardium vote** | **0.752 [0.723, 0.778]** | **+0.027 [+0.009, +0.047], 15/20 improved** | 0.527 | +0.013 [−0.010, +0.037] | 0.787 |
| W4 vote + 3×3 median | 0.741 | +0.016 [−0.003, +0.037] | **0.545 [0.520, 0.570]** | **+0.031 [+0.008, +0.055]** | 0.797 |
| W5 vote + lung-bounded mediastinum | 0.752 | +0.027 | 0.445 | | 0.761 |
| W6 vote + lung mediastinum ∪ shell | 0.752 | +0.027 | 0.536 | +0.022 [−0.006, +0.050] | 0.793 |

Volume correlation: epi r = 0.885 (W3), para r = 0.907–0.943.

Fraction of GT epi inside each pericardium estimate:

| P_ts | P_sam | P_nn | P_vote |
|---|---|---|---|
| 0.796 | 0.757 | 0.771 | 0.805 |

## Interpretation
1. **The pericardium vote is the only reliable epi gain:** +0.027, with a CI that excludes 0 and 15 of 20 patients improving. The largest gains are on the patients where TS's pericardium failed: AEdu +0.15, VMar +0.08, FGas +0.07. Epi is now **0.752, right at the DP2 bar.** The bootstrap gives P(mean > 0.75) = 0.54, so it is "at the threshold", not "cleared".
2. **The rest give little or nothing:**
   - The ensemble/TTA changes nothing.
   - Hole filling changes nothing, since TS masks have no holes.
   - The 3×3 median trades epi −0.011 for para +0.018.
   - The lung-bounded mediastinum alone hurts para (recall 0.40), because it misses the rim just outside the pericardium. It only helps when combined with the shell.
3. **Para is capped at about 0.53–0.55**, well short of 0.65.
4. **Remaining epi error (`figures/overlay_vl.png`):** on VMar, DLag and AFre the expert's pericardium line encloses large fat pads that *all three* automated estimates place outside the sac. Every estimate holds only 76–80% of GT epi. Post-processing cannot recover this; only a pericardium model that learns the expert's line can. **This round exhausts post-processing.**

**For the deliverable:** use W3 epi (fat inside the pericardium vote), with para from W4 or W6. Picking per-compartment bests across variants is a selection on VL and must be reported as such. W3 as a single coherent variant gives epi 0.752 / para 0.527 / TAT 0.787.

Files:
- `experiment.py` (jupytext; `RUN_VISUAL_LAB` gate) → `metrics.json`, `figures/overlay_coca_{a,b}.png`, `figures/overlay_vl.png`
- `run_sam2_visual_lab.py` → `data/visual_lab_nifti/sam2_pericardium/`
- Ensemble: `nnUNetv2_predict -d 1 -c 2d -f 0 1 2 -tr nnUNetTrainer_250epochs -chk checkpoint_final.pth -device mps` → `data/visual_lab_nifti/nnunet_pred_ens3_tta/`

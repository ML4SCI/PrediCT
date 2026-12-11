# exp-012 — Visual Lab GT registration fix

**Question:** Why is external (Visual Lab) Dice so far below the literature (0.82–0.94) when internal Dice is 0.85?

**Finding:** The Visual Lab GT BMPs are in Rodrigues 2016's *registered* frame (§3.1): every patient rescaled to 0.35 mm pixels and translated. The DICOMs keep native spacing (0.26–0.39 mm). exp-008/010 only matched slices, so the GT sat 1–30 mm off in-plane — only ~40% of GT labels landed on fat HU (exp-002 had already shown 43%).

**Method (prediction-free):** per patient, choose rescale factor, slice offset and one in-plane shift that put the GT labels on fat HU (every Rodrigues label is fat by construction), shifts estimated by matching the BMP's own CT background to the DICOM. Then re-score the **unchanged** exp-008 predictions.

| Metric (20 patients) | exp-008/010 GT | Registered GT |
|---|---|---|
| GT labels on fat HU | ~0.40 | 0.954 |
| Epi Dice (strict) | 0.183 | **0.713** (median 0.724, range 0.58–0.79) |
| Epi recall / precision | 0.22 / 0.16 | 0.793 / 0.655 |
| Para Dice (raw prediction) | 0.114 | 0.319 (recall 0.748, precision 0.208) |

**Remaining error (figures/overlay_*.png):** epi over-reaches the expert pericardium boundary (precision < recall); para includes chest-wall fat outside the mediastinum.

Script: `realign_and_rescore.py` → `metrics.json`; registered GT crops in `data/visual_lab_nifti/nnunet_gt_registered/`.

# EAT volumes for PrediCT — COCA cohort

`eat_volumes_v2.csv` gives epicardial and paracardial fat volumes for every scan in the Stanford COCA non-contrast cardiac CT dataset (787 scans; 785 with volumes). Use `epi_mL` and `para_mL` as features. They are the final, validated definition. This file replaces `eat_volumes_ensemble.csv` (v1).

Check the file after loading it into your pipeline:

```bash
python handoff/validate_volumes.py handoff/eat_volumes_v2.csv
```

## Columns

| Column | Meaning |
|---|---|
| `scan_id` | COCA scan identifier (12 hex characters) |
| `epi_mL` | **Epicardial fat**, mL: fat-range voxels (−200 to −30 HU) inside the pericardial sac |
| `para_mL` | **Paracardial fat**, mL: fat outside the sac, in the mediastinum or within 10 mm of the sac |
| `total_mL` | `epi_mL + para_mL` |
| `epi_mL_ts`, `para_mL_ts` | Sensitivity version: the same, with the sac taken from TotalSegmentator alone |
| `pericardium_mL` | Volume of the pericardial sac used for `epi_mL` |
| `sac_agreement` | Dice between two independent sac estimates (TotalSegmentator vs SAM2); below 0.80 is flagged |
| `quality_score` | Manual pericardium-visibility score (1 clear, 2 partial, 3 not traceable), only for the 154 scans that were scored |
| `qc_flag` | `ok`, or one or more of the flags below, joined by `;` |

| `qc_flag` | Scans | Meaning | Suggested handling |
|---|---|---|---|
| `ok` | 782 | No issues | Use |
| `missing_input` | 2 | No CT data in the COCA release (02645573f01f, 9c69dfe283d3) | Exclude; volumes are blank |
| `hard_case` | 1 | Pericardium not traceable on visual review | Use with caution, or exclude in a sensitivity analysis |
| `low_sac_agreement` | 1 | Sac estimates disagree; one failed and was out-voted | Use with caution |
| `epi_outlier` | 1 | Epi more than 3 IQR above the cohort | Checked visually: a real, very fatty patient. Use |

## How the volumes are made

For each scan (resampled to 0.7 × 0.7 × 3 mm and cropped to the heart):
1. A 2D nnU-Net (3-fold ensemble, trained on SAM2-bootstrapped pseudo-labels from quality-filtered COCA scans) segments epicardial and paracardial fat.
2. The pericardial sac comes from a vote of three estimates: TotalSegmentator, SAM2 and the sac implied by the nnU-Net. A voxel is inside when at least two agree.
3. Epicardial fat = fat-range voxels inside the sac (3×3 median-filtered). Paracardial fat = nnU-Net fat outside the sac, within the TotalSegmentator mediastinum or 10 mm of the sac, excluding the abdomen.

The code is `src/inference/extract_volumes_v2.py`; the decisions are in project ADRs 015 and 016.

## Validation

**Visual Lab Cardiac Fat Database:** 20 expert-annotated patients, never used for training (exp-016).

| | Epicardial | Paracardial | Total fat |
|---|---|---|---|
| Surface Dice @2 mm | 0.87 | 0.71 | 0.90 |
| Volume correlation (Pearson r) | 0.89 | 0.91 | 0.98 |
| Volume bias | +5% | +9% | — |
| Strict Dice | 0.74 | 0.55 | 0.80 |

**Kettering Health expert annotation:** 1 COCA scan so far (exp-015). The method agrees well on total fat (surface Dice 0.90) but puts more fat in epicardial than the expert: 101 vs 68 mL.

## Known limitations

- **Absolute epicardial volumes probably read high.** The cohort median is 107 mL; Commandeur 2018 reports a median of 78 mL on non-contrast CT. At the base of the heart, the sac used here extends over the great vessels, where some experts close it tighter. Patient **ranking** is robust: v1 and v2 agree at Spearman 0.995, and volume correlation with experts is 0.89. So the volumes suit features that depend on a patient's position in the cohort, such as percentiles and z-scores, better than absolute clinical cut-offs.
- **Para depends on the definition of paracardial fat.** Use `total_mL` if a definition-robust feature is needed: correlation 0.98, surface Dice 0.90.
- Non-contrast 3 mm CT only; not validated on contrast CT or other scanners.

## Running on new scans

One command runs the whole pipeline. It takes non-contrast cardiac CT in and gives the same CSV columns out:

```bash
python -m src.pipeline.run_eat_pipeline --input /path/to/scans --output /path/to/results --save-masks
```

- **`--input`:** one CT, or a folder of them. Each `.nii`/`.nii.gz` file is one scan, and so is each subfolder holding one DICOM series. Scans are named after the file or folder.
- **Output:**
  - `results/eat_volumes.csv`: the columns above.
  - `results/masks/<scan>_eat.nii.gz`: label 1 = epicardial, 2 = paracardial. Written only with `--save-masks`.
- **Each scan goes through:** resample to 0.7 × 0.7 × 3 mm → TotalSegmentator heart mask → crop around the heart → nnU-Net 3-fold ensemble → SAM2 pericardium → TotalSegmentator cavities → volumes and QC flags. These are the same steps that produced the COCA CSV.
- **Interrupted runs resume:** intermediate files are kept in `results/work/` and reused.
- **Failures don't stop the run.** A scan where a step fails, or no heart is found, gets `qc_flag` `failed` or `no_heart`.
- **`--device`:** defaults to `cuda` when available, otherwise `mps`. `cpu` works but is slow.
- **Check the result:** `python handoff/validate_volumes.py /path/to/results/eat_volumes.csv`

**Speed.** On an M4 MacBook, a scan takes about 1–2 minutes after the first run. The first run downloads the TotalSegmentator and SAM2 weights. A GPU node is much faster.

**`epi_outlier`** is computed within the batch you run, so it needs about 20 or more scans to mean anything.

**Setup.**

```bash
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/sam2.git
```

The nnU-Net weights (3 folds, about 160 MB each) are not in git. Place the folder `nnUNetTrainer_250epochs__nnUNetPlans__2d/` (with `fold_0`–`fold_2/checkpoint_final.pth`, `plans.json` and `dataset.json`) under `nnunet/results/Dataset001_EAT/`, or pass its path with `--model-dir`. Ask the project owner for the weights.

**Tested:** three COCA scans run from raw input (one DICOM folder, two NIfTI files) reproduce this CSV to within 1.5 mL for epi and 0.5 mL for total fat. The small differences come from re-running the stochastic steps.

**Scope:** validated on 3 mm non-contrast cardiac CT (COCA, Visual Lab). Other protocols, such as contrast CT, thin slices or other scanners, should be spot-checked with `--save-masks` before their volumes are used.

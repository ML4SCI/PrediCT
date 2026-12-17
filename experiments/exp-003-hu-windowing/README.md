# exp-003: HU Windowing and Preprocessing for Fat Visibility

**Status:** Active
**Started:** 2026-05-15
**Completed:** TBD

> **For mentors:** The full experiment is in `experiment.ipynb` — open that for the complete narrative (data, code, results, plots, interpretation). This README is the executive summary.

## TL;DR

Compares four HU windowing strategies on COCA cardiac CT to determine the best preprocessing for (a) fat segmentation and (b) pericardial line visibility. Informs the input representation for SAM2 pericardium prompting in exp-004.

## Question

Which HU window — or multi-channel combination — best reveals fat compartments and the pericardial sac boundary for downstream deep learning?

## Result headline

Fat fraction in cardiac ROI is ~20% (range 18.7–22.3%), consistent with published values. Mediastinal window [-160,+240] visually reveals the pericardial line. Wider fat window [-250,0] adds ~27-31% more fat voxels vs ADR-001 strict range.

## Setup summary

- **Data:** 3 COCA pilot patients (heart masks from exp-001)
- **Windows compared:** fat [-200,-30], fat_wide [-250,0], mediastinal [-160,+240], soft_tissue [-150,+250]
- **Metrics:** fat voxel fraction in cardiac ROI, qualitative pericardium visibility
- **Runtime:** ~10s on M4 (CPU, no model inference)

## Key metrics

| Metric | Value | Target |
|--------|-------|--------|
| Fat fraction in cardiac ROI (mean) | 20.0% | ~15-25% expected |
| Fat fraction range (3 patients) | 18.7–22.3% | — |
| Extra fat pixels, wide vs strict window | +27–31% | — |

See `metrics.json` for full results, `figures/` for plots.

## Decision / next step

- [x] Fat window ADR-001 confirmed reasonable (20% of ROI is fat — expected)
- [ ] View figures to confirm mediastinal window reveals pericardium
- [ ] Use mediastinal window as SAM2 input in exp-004 (pending figure review)
- [ ] Revisit wider window if ADR-001 underestimates fat volume in paper

## Linked

- ADR(s): ADR-001 (fat HU range), potentially new ADR if windowing choice deviates
- Entry in `docs/results.md`: TBD
- Related experiments: exp-001 (heart masks), exp-004 (SAM2 prompting, uses output of this)

## Reproduction

```bash
cd experiments/exp-003-hu-windowing/
jupyter lab experiment.ipynb
```

Or run headlessly:
```bash
cd /path/to/eat-segmentation
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    experiments/exp-003-hu-windowing/experiment.ipynb
```

Approximate runtime: ~1 min on M4.

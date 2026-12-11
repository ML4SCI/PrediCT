# exp-010 — Validation-Harness Quick Wins (Visual Lab external Dice)

**Started:** 2026-07-10 · **Status:** Active

## Question
The 2026-07-10 diagnostic (docs/results.md, ADR-014) hypothesised that the low Visual Lab
Dice (exp-008: epi 0.18 / para 0.11) was dominated by a fixable validation-harness
problem. This experiment implements the no-retraining quick wins and tests that hypothesis
against real numbers. **The model and its predictions are unchanged** — only how GT is
aligned and how para is scored. (Visual Lab stays test-only, ADR-005.)

## What we did
- **A. Alignment fix** — the exp-008 z-offset objective matched the annotation footprint to
  the *whole-slice* fat mask (contaminated by subcutaneous fat). We restrict it to fat
  inside a dilated heart neighbourhood and search both stack orientations.
- **B. Para-shell Dice** — recompute para Dice against a pericardium-shell-restricted
  prediction (proxy pericardium = filled epi prediction), matching the deliverable's extent.
- **Boundary-tolerant (surface) Dice @2 mm** — the clinically appropriate agreement metric
  for thin fat structures, where strict volumetric Dice is dominated by sub-voxel boundary
  placement.
- **C. TTA** — re-run inference without `--disable_tta` (separate `nnunet_pred_tta/`).

## Result

| Metric | exp-008 harness | exp-010 harness |
|--------|-----------------|-----------------|
| Epi Dice (strict) | 0.181 | **0.183** (flat) |
| Align IoU | 0.093 | 0.126 |
| **Epi Dice @2 mm (surface)** | — | **0.374** |
| Para Dice | 0.114 (raw) | **0.149** (shell) |
| Epi volume Pearson r | 0.870 | 0.870 |

TTA (quick win C) changes nothing: epi Dice 0.181 strict / 0.373 @2 mm, para-shell 0.148 —
TTA is not a lever here (the limiter is structural, not prediction noise).

## Interpretation (key finding — refines the diagnostic)
- **The alignment objective was NOT the epi lever.** Fixing it raised align-IoU but left
  epi Dice essentially unchanged — the global z-offset was already near-optimal.
- **The low epi Dice is structural, not a bug.** In the best-aligned patients (e.g. ACel)
  the prediction and GT trace the *same* fat structures (see `figures/overlay_ACel.png`),
  yet strict Dice caps ~0.42 because epicardial fat is a thin, tortuous trace. A 2 mm
  boundary tolerance **doubles** measured agreement (0.18 → **0.37**).
- **Para-shell recovers some para Dice** (0.11 → 0.15) by matching predicted extent to the
  expert band.
- **Volume agreement is unchanged and strong** (epi r=0.87) — the deliverable holds.

## Takeaway for Decision Point 2
Strict volumetric Dice structurally understates agreement on thin fat. Report **surface
Dice @2 mm** + **volume correlation** as the honest metrics; the remaining gap to expert
tracings is definitional and needs a definition-matched NCCT test (Q-007), not model
retraining. See ADR-014 (updated 2026-07-10).

## Files
- `experiment.py` — self-contained; reuses exp-008 predictions
- `metrics.json` — per-patient + summary
- `figures/overlay_{ACel,EGra,CLis}.png` — pred-epi (cyan) vs GT-epi (red), old vs new align

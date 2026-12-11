# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Experiment 016: Decision Point 2 re-report on the agreed metrics
#
# **Started:** 2026-12-11
# **Status:** Completed
#
# In August, Katy agreed (Q-008) to gate Decision Point 2 on **surface Dice @2 mm + volume correlation** instead of
# strict Dice. At that time the surface Dice she saw was 0.37, and it was measured against Visual Lab GT that
# was later found to be mis-registered (exp-012). This notebook recomputes the agreed metrics on the registered GT
# for variants that have **already** been scored (exp-012/013/014). It adds metrics only, no new variants.

# %% [markdown]
# ## Question
#
# Where does the pipeline stand on the DP2 gate Katy approved, now that the GT is registered?

# %% [markdown]
# ## Setup

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EXPERIMENT_DIR = Path(__file__).parent if "__file__" in dir() else Path.cwd()
REPO = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO))
from src.data.visual_lab import load_case  # noqa: E402
from src.evaluation.metrics import dice, tolerant_dice  # noqa: E402
from src.inference.postprocess import build_masks, shell  # noqa: E402

config = yaml.safe_load(open(EXPERIMENT_DIR / "config.yaml"))
PP = yaml.safe_load(open(REPO / config["data"]["postprocess_config"]))["data"]
TOL = config["evaluation"]["tol_mm"]
VARIANTS = list(config["evaluation"]["variants"])

# %% [markdown]
# ## Run — 20 Visual Lab patients, registered GT

# %%
rows = []
for p in sorted(x.name for x in (REPO / "data/ts_cavities/vl").iterdir()):
    d = load_case(p, REPO / config["data"]["ensemble"])
    out, _ = build_masks(d, PP)
    z = d["zooms"]
    variants = {
        "V0_raw_fold0": (d["pred0"] == 1, d["pred0"] == 2),
        "shipped_csv": (d["pred"] == 1, (d["pred"] == 2) & shell(d["P_sam_raw"], z, PP["shell_mm"]) & ~d["P_sam_raw"]),
        **{k: out[k] for k in VARIANTS[2:]},
    }
    assert list(variants) == VARIANTS
    ge, gp = d["gt"] == 1, d["gt"] == 2
    vox = float(np.prod(z)) / 1000
    for v, (e, q) in variants.items():
        rows.append(dict(patient=p, variant=v,
                         epi_dice=dice(e, ge), epi_sdice2=tolerant_dice(e, ge, z, TOL),
                         para_dice=dice(q, gp), para_sdice2=tolerant_dice(q, gp, z, TOL),
                         tat_dice=dice(e | q, ge | gp), tat_sdice2=tolerant_dice(e | q, ge | gp, z, TOL),
                         epi_mL=e.sum() * vox, gt_epi_mL=ge.sum() * vox, para_mL=q.sum() * vox, gt_para_mL=gp.sum() * vox))
res = pd.DataFrame(rows)

# %% [markdown]
# ## Evaluation

# %%
g = res.groupby("variant", sort=False)
summary = g[["epi_dice", "epi_sdice2", "para_dice", "para_sdice2", "tat_dice", "tat_sdice2"]].mean()
summary["epi_vol_r"] = g.apply(lambda x: np.corrcoef(x.epi_mL, x.gt_epi_mL)[0, 1])
summary["para_vol_r"] = g.apply(lambda x: np.corrcoef(x.para_mL, x.gt_para_mL)[0, 1])
summary["tat_vol_r"] = g.apply(lambda x: np.corrcoef(x.epi_mL + x.para_mL, x.gt_epi_mL + x.gt_para_mL)[0, 1])
summary["epi_vol_bias_pct"] = g.apply(lambda x: 100 * (x.epi_mL.sum() / x.gt_epi_mL.sum() - 1))
summary["para_vol_bias_pct"] = g.apply(lambda x: 100 * (x.para_mL.sum() / x.gt_para_mL.sum() - 1))
print(summary.round(3).to_string())
print(f"\nFor reference, August (unregistered GT, exp-010): epi surface Dice @2 mm = "
      f"{config['evaluation']['reference_exp010_tol_dice_epi_unregistered_gt']}")

# %%
json.dump({"visual_lab_summary": summary.round(4).to_dict(orient="index"),
           "visual_lab_per_patient": res.round(4).to_dict(orient="records")},
          open(EXPERIMENT_DIR / "metrics.json", "w"), indent=2)

# %% [markdown]
# ## Interpretation
#
# See `README.md`.

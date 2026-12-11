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
# # Experiment 017: QC of the final COCA volume deliverable
#
# **Started:** 2026-12-11
# **Status:** Completed
#
# `eat_volumes_v2.csv` is the final deliverable (ADR-016): W4 volumes (pericardium vote + 3×3 median) for every COCA
# scan, made with `src/inference/extract_volumes_v2.py`. This notebook checks it before handoff. It compares the
# distributions with v1 and published ranges, looks at how individual patients moved, and shows overlays on random
# and flagged scans.

# %% [markdown]
# ## Setup

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

EXPERIMENT_DIR = Path(__file__).parent if "__file__" in dir() else Path.cwd()
REPO = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO))
from src.data.coca import load_case  # noqa: E402
from src.inference.postprocess import build_masks  # noqa: E402

config = yaml.safe_load(open(EXPERIMENT_DIR / "config.yaml"))
PP = yaml.safe_load(open(REPO / config["data"]["postprocess_config"]))["data"]
FIGURES_DIR = EXPERIMENT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
rng = np.random.default_rng(config["seed"])

# %% [markdown]
# ## Data

# %%
v2 = pd.read_csv(REPO / config["data"]["v2"], dtype={"scan_id": str})
v1 = pd.read_csv(REPO / config["data"]["v1"], dtype={"scan_id": str})
v1["scan_id"] = v1.scan_id.str.replace(".nii", "", regex=False)
both = v2.merge(v1[["scan_id", "epi_mL", "para_mL"]], on="scan_id", suffixes=("", "_v1"))
ok = v2[v2.qc_flag != "missing_input"]
print(f"v2 rows: {len(v2)}; with volumes: {len(ok)}; matched to v1: {len(both)}")
print(v2.qc_flag.value_counts().to_string())
print("\nFlagged scans:\n", v2[~v2.qc_flag.isin(["ok"])].to_string(index=False))

# %% [markdown]
# ## Evaluation — distributions vs v1 and literature

# %%
def describe(s):
    q = s.quantile([.25, .5, .75])
    return f"mean {s.mean():6.1f} | median {q[.5]:6.1f} (IQR {q[.25]:.1f}-{q[.75]:.1f}) | range {s.min():.1f}-{s.max():.1f}"


lit = config["literature"]
for name, col in [("epi v2 (W4)", ok.epi_mL), ("epi v1", both.epi_mL_v1), ("epi TS-only (W0)", ok.epi_mL_ts),
                  ("para v2 (W4)", ok.para_mL), ("para v1", both.para_mL_v1), ("total v2", ok.total_mL)]:
    print(f"{name:17s} {describe(col)}")
print(f"\nLiterature: Commandeur 2018 epi median {lit['commandeur_2018_eat_median_iqr'][0]} "
      f"(IQR {lit['commandeur_2018_eat_median_iqr'][1]}-{lit['commandeur_2018_eat_median_iqr'][2]}); "
      f"Rodrigues 2016 mean epi {lit['rodrigues_2016_mean_epi_para'][0]}, para {lit['rodrigues_2016_mean_epi_para'][1]}; "
      f"Wang 2025 EAT mean {lit['wang_2025_eat_mean_range'][0]} (range {lit['wang_2025_eat_mean_range'][1]}-{lit['wang_2025_eat_mean_range'][2]})")

# %%
# how individual patients moved: rank agreement and the change
b = both[both.qc_flag != "missing_input"]
rho_epi, rho_para = spearmanr(b.epi_mL, b.epi_mL_v1)[0], spearmanr(b.para_mL, b.para_mL_v1)[0]
ratio = b.epi_mL / b.epi_mL_v1
print(f"Spearman v1 vs v2: epi {rho_epi:.3f}, para {rho_para:.3f}")
print(f"epi v2/v1 ratio: median {ratio.median():.3f} (IQR {ratio.quantile(.25):.3f}-{ratio.quantile(.75):.3f})")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
bins = np.linspace(0, 300, 61)
ax[0].hist(b.epi_mL_v1, bins, alpha=.5, label="v1 (shipped)")
ax[0].hist(b.epi_mL, bins, alpha=.5, label="v2 (final)")
ax[0].axvspan(*lit["commandeur_2018_eat_median_iqr"][1:], color="gray", alpha=.15, label="Commandeur IQR")
ax[0].set(title="Epicardial fat (mL)", xlabel="mL")
ax[0].legend()
ax[1].hist(b.para_mL_v1, np.linspace(0, 500, 51), alpha=.5, label="v1")
ax[1].hist(b.para_mL, np.linspace(0, 500, 51), alpha=.5, label="v2")
ax[1].set(title="Paracardial fat (mL)", xlabel="mL")
ax[1].legend()
ax[2].scatter(b.epi_mL_v1, b.epi_mL, s=6, alpha=.5)
m = max(b.epi_mL_v1.max(), b.epi_mL.max())
ax[2].plot([0, m], [0, m], "k--", lw=.8)
ax[2].set(title=f"Epi per patient (Spearman {rho_epi:.2f})", xlabel="v1 mL", ylabel="v2 mL")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "distributions.png", dpi=100)
plt.close(fig)

# %% [markdown]
# ## Visualization — random and flagged scans
#
# Red = epi, green = para (v2). Contours: yellow = TS pericardium, magenta = SAM2, white = pericardium vote.

# %%
flagged = v2[~v2.qc_flag.isin(["ok", "missing_input"])].scan_id.tolist()
random_ids = list(rng.choice(ok[ok.qc_flag == "ok"].scan_id, config["qc"]["n_random_overlays"], replace=False))
picks = random_ids + flagged
fig, axes = plt.subplots(len(picks), 3, figsize=(10, 3.3 * len(picks)))
for r, c in enumerate(picks):
    d = load_case(c)
    out, masks = build_masks(d, PP)
    e, q = out["W4_vote_median"]
    zs = np.where(masks["P_vote"].any((0, 1)))[0]
    for j, z in enumerate(zs[np.linspace(len(zs) * .2, len(zs) * .8, 3).astype(int)]):
        ax = axes[r, j]
        f = lambda a: a[:, :, z].T
        ax.imshow(f(np.clip((d["ct"] + 250) / 500, 0, 1)), cmap="gray")
        rgba = np.zeros(f(e).shape + (4,))
        rgba[f(e)] = (1, 0, 0, .5)
        rgba[f(q)] = (0, 1, 0, .5)
        ax.imshow(rgba)
        for k, col in [("P_ts", "yellow"), ("P_sam", "magenta"), ("P_vote", "white")]:
            if f(masks[k]).any():
                ax.contour(f(masks[k]), [.5], colors=col, linewidths=.6)
        flag = v2.loc[v2.scan_id == c, "qc_flag"].iloc[0]
        ax.set_title(f"{c} z={z} [{flag}]", fontsize=7)
        ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "overlays.png", dpi=80)
plt.close(fig)

# %%
json.dump({"n_rows": len(v2), "n_with_volumes": len(ok), "qc_flags": v2.qc_flag.value_counts().to_dict(),
           "epi_v2": ok.epi_mL.describe().round(2).to_dict(), "epi_v1": b.epi_mL_v1.describe().round(2).to_dict(),
           "para_v2": ok.para_mL.describe().round(2).to_dict(), "para_v1": b.para_mL_v1.describe().round(2).to_dict(),
           "spearman_v1_v2": {"epi": round(rho_epi, 4), "para": round(rho_para, 4)},
           "epi_ratio_v2_v1_median": round(float(ratio.median()), 4), "overlay_ids": picks},
          open(EXPERIMENT_DIR / "metrics.json", "w"), indent=2)

# %% [markdown]
# ## Interpretation
#
# See `README.md`.

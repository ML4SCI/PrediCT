# exp-011 — Expert-annotation test set selection

**Question:** Which 5–10 COCA scans should the Kettering residents label as a matched-definition external test set (Q-007)?

**Pool:** 623 scans never used in training or tuning (`splits_v1` unscored + hard_cases, minus the 9 exp-009 visualisation patients).

**Method:**
- `candidates.py` builds `candidates.csv` (predicted volumes, SAM2 sac and heart volumes, slice counts).
- `render_candidates.py` draws contact sheets (`figures/`) for random draws per epi-volume band and for difficult-case shortlists.
- Typical scans: the first two random draws (seed 2026) per band, restricted to 40–60 slices and `epi_flag=ok`; checked by eye for artifacts only.
- Difficult scans: the one expert-scored hard case plus three low-fat (<P10 epi) scans where the pericardium looked indistinct. The high sac/heart-ratio shortlist was rejected: those scans have abundant fat and a visible pericardial line.

**Result:** `selection.csv`. Orders 1–5 give 3 typical + 2 difficult; 1–10 give 6 + 4. Orders 1–2 are double-read. Package: `data/annotation_test_set/EAT_annotation_scans_v1.zip` (gitignored).

**Caveat:** "difficult" for orders 5, 9 and 10 rests on a thumbnail judgement, not a formal visibility score.

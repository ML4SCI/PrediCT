"""
Patient split utilities for EAT segmentation.

Splits are based on:
  - quality_score (1=clear, 2=partial, 3=poor)
  - Reproducible random seed for train/val split on COCA
  - Visual Lab patients are always test-only (ADR-005)
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCORES_CSV = REPO_ROOT / "data" / "quality_scores.csv"
HEART_MASKS_DIR = REPO_ROOT / "data" / "COCA_dataset" / "heart_masks"
RESAMPLED_DIR = REPO_ROOT / "data" / "COCA_dataset" / "data_resampled"


def load_quality_scores(csv_path: Path = SCORES_CSV) -> dict[str, int]:
    """Load quality_scores.csv → {scan_id: score}. Only returns scored entries."""
    scores: dict[str, int] = {}
    if not csv_path.exists():
        return scores
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            val = row.get("quality_score", "").strip()
            if val.isdigit():
                scores[row["scan_id"]] = int(val)
    return scores


def get_all_coca_ids() -> list[str]:
    """Return all COCA scan IDs that have a heart mask."""
    return sorted(
        p.name for p in RESAMPLED_DIR.iterdir()
        if p.is_dir() and (HEART_MASKS_DIR / p.name / "heart.nii.gz").exists()
    )


def make_splits(
    quality_scores: dict[str, int],
    val_fraction: float = 0.15,
    seed: int = 42,
    min_quality: int = 2,
) -> dict[str, list[str]]:
    """Create train/val/hard_cases splits from quality scores.

    Args:
        quality_scores: {scan_id: score} from load_quality_scores()
        val_fraction: fraction of usable patients to hold for validation
        seed: random seed for reproducibility
        min_quality: maximum score to include in train/val (1=clear only, 2=clear+partial)

    Returns:
        dict with keys: train, val, hard_cases, unscored
    """
    all_ids = get_all_coca_ids()

    usable = [sid for sid in all_ids if quality_scores.get(sid, 99) <= min_quality]
    hard = [sid for sid in all_ids if quality_scores.get(sid, 99) == 3]
    unscored = [sid for sid in all_ids if sid not in quality_scores]

    rng = random.Random(seed)
    shuffled = usable[:]
    rng.shuffle(shuffled)

    n_val = max(1, int(len(shuffled) * val_fraction))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])

    return {
        "train": train,
        "val": val,
        "hard_cases": sorted(hard),
        "unscored": sorted(unscored),
    }


def splits_summary(splits: dict[str, list[str]]) -> str:
    total = sum(len(v) for v in splits.values())
    lines = [f"Patient splits (total w/ heart mask: ~785):"]
    for key, ids in splits.items():
        pct = 100 * len(ids) / total if total else 0
        lines.append(f"  {key:12s}: {len(ids):4d}  ({pct:.0f}%)")
    return "\n".join(lines)

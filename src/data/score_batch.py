"""
Generate pericardial visibility scoring figures for the next N unscored patients.

Picks the next BATCH_SIZE unscored COCA patients (alphabetical order for
reproducibility), generates a 6-patient × 4-slice scoring grid, and appends
blank rows to data/quality_scores.csv so the user can fill in scores.

Usage:
    python src/data/score_batch.py              # default: 30 patients
    python src/data/score_batch.py --batch-size 50
    python src/data/score_batch.py --dry-run    # show which patients would be scored
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loaders import crop_to_roi, get_cardiac_roi_bbox, load_coca_patient, window_hu
from src.data.splits import load_quality_scores

DATA_ROOT = REPO_ROOT / "data" / "COCA_dataset"
RESAMPLED_DIR = DATA_ROOT / "data_resampled"
HEART_MASKS_DIR = DATA_ROOT / "heart_masks"
SCORES_CSV = REPO_ROOT / "data" / "quality_scores.csv"
FIGURES_DIR = REPO_ROOT / "data" / "scoring_figures"

WIN_LO, WIN_HI = -160.0, 240.0
DIL = (29, 29, 7)
PATIENTS_PER_PAGE = 6


def get_slice_indices(ct_crop: np.ndarray) -> list[int]:
    nz = ct_crop.shape[2]
    return [max(0, nz//5), max(0, 2*nz//5), min(nz-1, 3*nz//5), min(nz-1, 4*nz//5)]


def generate_scoring_figures(batch_ids: list[str], batch_num: int, batch_dir: Path) -> None:
    batch_dir.mkdir(parents=True, exist_ok=True)
    n_pages = (len(batch_ids) + PATIENTS_PER_PAGE - 1) // PATIENTS_PER_PAGE

    for page in range(n_pages):
        page_ids = batch_ids[page * PATIENTS_PER_PAGE : (page + 1) * PATIENTS_PER_PAGE]
        n_rows = len(page_ids)

        fig, axes = plt.subplots(n_rows, 4, figsize=(10, n_rows * 2.5))
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        fig.suptitle(
            f"Pericardial visibility scoring — batch {batch_num:02d}, "
            f"page {page+1}/{n_pages} "
            f"(patients {page*PATIENTS_PER_PAGE+1}–{min((page+1)*PATIENTS_PER_PAGE, len(batch_ids))})\n"
            "Mediastinal window [-160, +240] HU  |  Score 1=clear  2=partial  3=poor",
            fontsize=9, y=1.01
        )

        for row, pid in enumerate(page_ids):
            p = load_coca_patient(pid, resampled_dir=RESAMPLED_DIR, heart_masks_dir=HEART_MASKS_DIR)
            roi = get_cardiac_roi_bbox(p["heart_mask"], dilation_vox=DIL, array_shape=p["ct"].shape)
            crop = crop_to_roi(p["ct"], roi, heart_mask=p["heart_mask"])
            ct_c = crop["ct_crop"]
            slices = get_slice_indices(ct_c)

            # Global row index across all batches (for CSV row reference)
            global_idx = (batch_num - 1) * len(batch_ids) + page * PATIENTS_PER_PAGE + row + 1

            for col, z in enumerate(slices):
                img = window_hu(ct_c[:, :, z], lo=WIN_LO, hi=WIN_HI)
                ax = axes[row, col]
                ax.imshow(img.T, cmap="gray", origin="lower")
                ax.axis("off")
                if col == 0:
                    ax.text(
                        0.02, 0.97, f"#{global_idx}  {pid}",
                        transform=ax.transAxes, fontsize=6.5, color="yellow",
                        va="top", ha="left",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0),
                    )
                ax.text(
                    0.98, 0.03, f"z={z}",
                    transform=ax.transAxes, fontsize=5.5, color="white", va="bottom", ha="right",
                )

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fname = batch_dir / f"scoring_grid_batch{batch_num:02d}_page{page+1:02d}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {fname.name}")


def append_to_scores_csv(batch_ids: list[str]) -> int:
    existing = set()
    if SCORES_CSV.exists():
        with open(SCORES_CSV) as f:
            for row in csv.DictReader(f):
                existing.add(row["scan_id"])

    new_ids = [pid for pid in batch_ids if pid not in existing]
    if not new_ids:
        print("All patients already in quality_scores.csv — no rows added.")
        return 0

    with open(SCORES_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scan_id", "quality_score", "notes"])
        if SCORES_CSV.stat().st_size == 0:
            writer.writeheader()
        for pid in new_ids:
            writer.writerow({"scan_id": pid, "quality_score": "", "notes": ""})

    return len(new_ids)


def main():
    parser = argparse.ArgumentParser(description="Generate scoring figures for next unscored patients")
    parser.add_argument("--batch-size", type=int, default=30, help="Patients per batch (default: 30)")
    parser.add_argument("--dry-run", action="store_true", help="Print which patients would be scored, don't generate figures")
    args = parser.parse_args()

    # All available patients (have heart mask)
    available = sorted(
        p.name for p in RESAMPLED_DIR.iterdir()
        if p.is_dir() and (HEART_MASKS_DIR / p.name / "heart.nii.gz").exists()
    )

    # Already scored
    scored = set(load_quality_scores().keys())
    unscored = [pid for pid in available if pid not in scored]

    # Determine batch number (how many batches have been generated before)
    batch_dirs = sorted(FIGURES_DIR.glob("batch_*")) if FIGURES_DIR.exists() else []
    batch_num = len(batch_dirs) + 1

    batch_ids = unscored[:args.batch_size]

    print(f"Total available: {len(available)}")
    print(f"Already scored:  {len(scored)}")
    print(f"Unscored:        {len(unscored)}")
    print(f"This batch:      {len(batch_ids)} patients (batch {batch_num:02d})")

    if not batch_ids:
        print("Nothing to score — all patients already scored!")
        return

    if args.dry_run:
        print("\nWould score these patients:")
        for pid in batch_ids:
            print(f"  {pid}")
        return

    batch_dir = FIGURES_DIR / f"batch_{batch_num:02d}"
    print(f"\nGenerating figures → {batch_dir}")
    generate_scoring_figures(batch_ids, batch_num, batch_dir)

    n_added = append_to_scores_csv(batch_ids)
    print(f"\nAdded {n_added} blank rows to {SCORES_CSV}")
    print(f"\nNext steps:")
    print(f"  1. Open {batch_dir}/ and view the scoring grid figures")
    print(f"  2. Fill in quality_score (1/2/3) for each patient in {SCORES_CSV}")
    print(f"  3. Run exp-004 evaluation section or src/data/splits.py to see updated distribution")


if __name__ == "__main__":
    main()

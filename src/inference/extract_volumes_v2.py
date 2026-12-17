"""
Final COCA fat volumes (ADR-016): W4 definition = pericardium vote + 3x3 median (ADR-015), plus W0 sensitivity columns.

Needs, per scan: nnU-Net ensemble + fold-0 predictions, TS heart mask, SAM2 pericardium, TS trunk_cavities
(src/inference/generate_cavity_masks.py). Writes one row per COCA scan, including scans with missing inputs.
For new data, use src/pipeline/run_eat_pipeline.py instead (it runs every step).

Usage:
    python src/inference/extract_volumes_v2.py [--workers 4]
Output: data/COCA_dataset/eat_volumes_v2.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.data.coca import COCA, inputs_present, load_case  # noqa: E402
from src.data.splits import load_quality_scores  # noqa: E402
from src.inference.volumes import FIELDS, add_qc_flags, case_volumes  # noqa: E402

OUT = COCA / "eat_volumes_v2.csv"


def one(c: str) -> dict:
    if not inputs_present(c):
        return dict(scan_id=c, qc_flag="missing_input")
    return case_volumes(c, load_case(c))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    all_ids = sorted(p.name for p in (COCA / "data_resampled").iterdir() if p.is_dir())
    with Pool(args.workers) as pool:
        rows = add_qc_flags(pool.map(one, all_ids, chunksize=4), load_quality_scores())

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    flags = [r["qc_flag"] for r in rows]
    print(f"{len(rows)} scans -> {OUT}\n" + "\n".join(f"  {f}: {flags.count(f)}" for f in sorted(set(flags))))


if __name__ == "__main__":
    main()

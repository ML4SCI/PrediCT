"""
Batch TotalSegmentator trunk_cavities masks (pericardium, mediastinum, thoracic and abdominal cavity) for COCA.

Runs on the nnU-Net input crops, so the masks share the grid of the predictions (ADR-015/016).
Output: data/ts_cavities/coca/<scan_id>/{pericardium,mediastinum,thoracic_cavity,abdominal_cavity}.nii.gz

Usage:
    python src/inference/generate_cavity_masks.py --shard 0 --total-shards 3
"""
from __future__ import annotations

import argparse
import csv
import time
import traceback
from pathlib import Path

from totalsegmentator.python_api import totalsegmentator
from tqdm import tqdm

from generate_heart_masks import get_device

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = REPO_ROOT / "data" / "COCA_dataset" / "nnunet_input"
OUT_DIR = REPO_ROOT / "data" / "ts_cavities" / "coca"
CLASSES = ["pericardium", "mediastinum", "thoracic_cavity", "abdominal_cavity"]


def process_one(scan_id: str, device: str) -> dict:
    out_dir = OUT_DIR / scan_id
    result = {"scan_id": scan_id, "status": "ok", "time_s": 0.0, "error": ""}
    if all((out_dir / f"{c}.nii.gz").exists() for c in CLASSES):
        result["status"] = "cached"
        return result

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        totalsegmentator(input=str(INPUT_DIR / f"{scan_id}_0000.nii.gz"), output=str(out_dir),
                         task="trunk_cavities", device=device, quiet=True,
                         nr_thr_resamp=1, nr_thr_saving=1)  # extra workers swap a 16 GB laptop
    except Exception:
        result["status"] = "error"
        result["error"] = traceback.format_exc(limit=3)
    result["time_s"] = time.time() - t0
    return result


def main():
    parser = argparse.ArgumentParser(description="Batch TotalSegmentator trunk_cavities masks")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--shard", type=int, default=0, help="Shard index (0-based)")
    parser.add_argument("--total-shards", type=int, default=1, help="Total number of shards")
    args = parser.parse_args()

    device = get_device(args.device)
    all_ids = sorted(p.name.removesuffix("_0000.nii.gz") for p in INPUT_DIR.glob("*_0000.nii.gz"))
    scan_ids = [s for i, s in enumerate(all_ids) if i % args.total_shards == args.shard]
    print(f"Device: {device}, shard {args.shard}/{args.total_shards}: {len(scan_ids)} of {len(all_ids)} scans")

    log_rows, times = [], []
    for sid in tqdm(scan_ids, desc=f"Cavities shard {args.shard}"):
        result = process_one(sid, device)
        log_rows.append(result)
        if result["status"] == "ok":
            times.append(result["time_s"])
            eta_h = sum(times) / len(times) * (len(scan_ids) - len(log_rows)) / 3600
            tqdm.write(f"  {sid}: {result['time_s']:.1f}s | ETA {eta_h:.1f}h")
        elif result["status"] == "error":
            tqdm.write(f"  ERROR {sid}: {result['error'][:100]}")

    log_path = OUT_DIR / f"run_log_shard{args.shard}.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scan_id", "status", "time_s", "error"])
        writer.writeheader()
        writer.writerows(log_rows)
    ok = sum(r["status"] in ("ok", "cached") for r in log_rows)
    print(f"\nDone: {ok}/{len(scan_ids)} ok, {sum(r['status'] == 'error' for r in log_rows)} errors. Log: {log_path}")


if __name__ == "__main__":
    main()

"""
Integration check for the PrediCT handoff: run this after loading eat_volumes_v2.csv into the downstream pipeline.

    python handoff/validate_volumes.py [path/to/eat_volumes.csv] [--expected-rows N]

Checks the schema, unique scans, numeric ranges, total = epi + para, and that only known QC flags appear. With no
path it checks handoff/eat_volumes_v2.csv and expects one row per COCA scan (787); for a pipeline run on new data,
pass that run's eat_volumes.csv (row count not checked unless --expected-rows is given).
Exits non-zero on the first failure.
"""
import sys
from pathlib import Path

import pandas as pd

COLUMNS = ["scan_id", "epi_mL", "para_mL", "total_mL", "epi_mL_ts", "para_mL_ts", "pericardium_mL",
           "sac_agreement", "quality_score", "qc_flag"]
FLAGS = {"ok", "missing_input", "no_pericardium", "low_sac_agreement", "epi_outlier", "hard_case",
         "no_heart", "failed"}   # the last two come from src/pipeline/run_eat_pipeline.py
COCA_ROWS = 787  # every COCA scan, including the 2 with no CT data (Q-006)


def check(cond, msg):
    if not cond:
        sys.exit(f"FAIL: {msg}")
    print(f"ok   {msg}")


def main(path, expected_rows=None):
    df = pd.read_csv(path, dtype={"scan_id": str})
    check(list(df.columns) == COLUMNS, f"columns are {COLUMNS}")
    if expected_rows is not None:
        check(len(df) == expected_rows, f"{expected_rows} rows (got {len(df)})")
    check(df.scan_id.is_unique, "scan_id is unique")
    flags = set(f for v in df.qc_flag for f in str(v).split(";"))
    check(flags <= FLAGS, f"qc_flag values are known (got {sorted(flags)})")
    vol = df[~df.qc_flag.isin(["missing_input", "no_heart", "failed"])]
    check(vol[COLUMNS[1:7]].notna().all().all(), "no missing volumes outside missing_input rows")
    check((vol[COLUMNS[1:7]] >= 0).all().all(), "volumes are non-negative")
    check(((vol.total_mL - vol.epi_mL - vol.para_mL).abs() < 0.05).all(), "total_mL = epi_mL + para_mL")
    check(vol.epi_mL.between(1, 600).all(), "epi_mL within 1-600 mL")
    check(vol.sac_agreement.between(0, 1).all(), "sac_agreement within 0-1")
    print(f"\nPASS: {len(vol)} scans with volumes; {int((df.qc_flag == 'ok').sum())} with qc_flag ok")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--expected-rows", type=int)
    a = ap.parse_args()
    if a.path is None:
        main(Path(__file__).parent / "eat_volumes_v2.csv", COCA_ROWS)
    else:
        main(a.path, a.expected_rows)

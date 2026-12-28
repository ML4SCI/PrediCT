import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset_splitter import create_nnunet_split


def make_df(n_patients=40, scans_per_patient=3):
    rows = []
    for patient_number in range(n_patients):
        patient_id = f"P{patient_number:03d}"
        for scan_number in range(scans_per_patient):
            rows.append(
                {
                    "patient_id": patient_id,
                    "scan_id": f"{patient_id}_{scan_number}",
                    "has_pos": int(patient_number % 3 == 0),
                }
            )
    return pd.DataFrame(rows)


def run_split(df, tmp_path):
    source_path = tmp_path / "metadata_summary.parquet"
    df.to_parquet(source_path, index=False)
    create_nnunet_split(source_path, tmp_path)
    return [
        pd.read_parquet(tmp_path / f"{name}_split.parquet")
        for name in ("train", "val", "test")
    ]


def test_no_patient_is_in_more_than_one_split(tmp_path):
    train, val, test = run_split(make_df(), tmp_path)
    patient_sets = [set(split["patient_id"]) for split in (train, val, test)]

    assert not (patient_sets[0] & patient_sets[1])
    assert not (patient_sets[0] & patient_sets[2])
    assert not (patient_sets[1] & patient_sets[2])


def test_all_scans_are_kept_once(tmp_path):
    df = make_df()
    train, val, test = run_split(df, tmp_path)
    scan_ids = pd.concat([split["scan_id"] for split in (train, val, test)])

    assert len(scan_ids) == len(df)
    assert set(scan_ids) == set(df["scan_id"])
    assert scan_ids.is_unique


def test_patient_is_positive_if_any_scan_is_positive(tmp_path):
    df = make_df()
    positive_patients = set(df["patient_id"].unique()[:12])
    df["has_pos"] = 0
    positive_scan = df["scan_id"].str.endswith("_0")
    df.loc[df["patient_id"].isin(positive_patients) & positive_scan, "has_pos"] = 1

    train, val, test = run_split(df, tmp_path)
    positive_patient_counts = [
        split.groupby("patient_id")["has_pos"].max().sum()
        for split in (train, val, test)
    ]

    assert positive_patient_counts == [8, 2, 2]


@pytest.mark.parametrize("bad_id", [None, np.nan, "", "  ", "Unknown", " unknown "])
def test_missing_patient_id_raises(tmp_path, bad_id):
    df = make_df()
    df.loc[0, "patient_id"] = bad_id

    with pytest.raises(ValueError, match="patient_id"):
        run_split(df, tmp_path)


@pytest.mark.parametrize("missing_column", ["patient_id", "has_pos"])
def test_missing_required_column_raises(tmp_path, missing_column):
    df = make_df().drop(columns=missing_column)

    with pytest.raises(ValueError, match=missing_column):
        run_split(df, tmp_path)

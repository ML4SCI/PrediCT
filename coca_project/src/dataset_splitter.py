import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

def create_nnunet_split(parquet_path, output_dir):
    """Split scan metadata into patient-disjoint train, validation, and test sets.

    Patients are stratified by a label that is positive when any of their scans
    has ``has_pos`` set. The scan-level rows are then written to three parquet
    files in ``output_dir``.

    Args:
        parquet_path: Path to the input metadata parquet file.
        output_dir: Directory for the generated split parquet files.

    Raises:
        ValueError: If required columns are missing or patient IDs are invalid.
    """
    # Load the frozen contract
    df = pd.read_parquet(parquet_path)

    required_columns = {"patient_id", "has_pos"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {', '.join(sorted(missing_columns))}"
        )

    missing_patient_ids = df["patient_id"].isna() | df["patient_id"].map(
        lambda patient_id: isinstance(patient_id, str)
        and (not patient_id.strip() or patient_id.strip().casefold() == "unknown")
    )
    if missing_patient_ids.any():
        raise ValueError(
            "patient_id contains missing or placeholder values "
            "(None, empty string, or 'Unknown')."
        )

    patient_labels = (
        df.groupby("patient_id", as_index=False, sort=False)["has_pos"].max()
    )

    # 1. First split: Separate out the TEST set (15%) by patient.
    # A patient's label is positive if any of their scans has a positive finding.
    train_val_patients, test_patients = train_test_split(
        patient_labels,
        test_size=0.15,
        random_state=42,
        stratify=patient_labels["has_pos"]
    )

    # 2. Second split: Separate TRAIN and VAL from the remaining 85% by patient.
    # 0.176 of 85% is roughly 15% of the total
    train_patients, val_patients = train_test_split(
        train_val_patients,
        test_size=0.176,
        random_state=42,
        stratify=train_val_patients["has_pos"]
    )

    train_ids = set(train_patients["patient_id"])
    val_ids = set(val_patients["patient_id"])
    test_ids = set(test_patients["patient_id"])
    train_df = df[df["patient_id"].isin(train_ids)]
    val_df = df[df["patient_id"].isin(val_ids)]
    test_df = df[df["patient_id"].isin(test_ids)]

    # 3. Save the scan-level splits
    output_dir = Path(output_dir)
    train_df.to_parquet(output_dir / "train_split.parquet", index=False)
    val_df.to_parquet(output_dir / "val_split.parquet", index=False)
    test_df.to_parquet(output_dir / "test_split.parquet", index=False)

    print(f"--- Data Split Complete ---")
    print(
        f"Train: {len(train_df)} cases ({train_df['has_pos'].sum()} pos, "
        f"{len(train_ids)} patients)"
    )
    print(
        f"Val:   {len(val_df)} cases ({val_df['has_pos'].sum()} pos, "
        f"{len(val_ids)} patients)"
    )
    print(
        f"Test:  {len(test_df)} cases ({test_df['has_pos'].sum()} pos, "
        f"{len(test_ids)} patients)"
    )

if __name__ == "__main__":
    PARQUET = r"C:\coca_project\data_canonical\tables\metadata_summary.parquet"
    OUT = r"C:\coca_project\data_canonical\tables"
    create_nnunet_split(PARQUET, OUT)
"""Tests for coca_gated_dataset_audit.py per-patient and per-annotation reporting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import SimpleITK as sitk

import COCA_processor
import coca_gated_dataset_audit as audit
from coca_gated_dataset_audit import (
    AnnotationMappingRecord,
    audit_series,
    run_dataset_audit,
)
from conftest import write_synthetic_dicom_series, write_synthetic_plist_xml


def test_audit_valid_series_passes_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(COCA_processor, "USE_TOTAL_SEGMENTATOR", False)
    proc = COCA_processor.COCAProcessor(str(tmp_path))
    s_dir = proc.dicom_root / "VALID_01" / "study" / "series"
    xml_path = proc.xml_root / "VALID_01.xml"

    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(64, 64, 8),
        spacing_xyz=(0.5, 0.5, 3.0),
        patient_id="VALID_01",
        series_uid="1.2.826.0.1.3680043.8.498.7001",
    )
    write_synthetic_plist_xml(
        xml_path,
        {
            2: [(12.0, 10.0), (20.0, 10.0), (20.0, 18.0), (12.0, 18.0)],
            4: [(14.0, 12.0), (19.0, 12.0), (19.0, 16.0), (14.0, 16.0)],
        },
    )
    proc.process_all()

    patients_df, annotations_df = run_dataset_audit(tmp_path)
    assert len(patients_df) == 1
    assert len(annotations_df) == 2
    assert bool(patients_df.iloc[0]["slice_geometry_ok"]) is True
    assert bool(patients_df.iloc[0]["pre_resample_alignment_ok"]) is True
    assert bool(patients_df.iloc[0]["post_resample_alignment_ok"]) is True
    assert int(patients_df.iloc[0]["mapped_count"]) == 2
    assert int(patients_df.iloc[0]["unmapped_count"]) == 0
    assert int(patients_df.iloc[0]["out_of_tolerance_count"]) == 0
    assert int(patients_df.iloc[0]["geometry_mismatch_count"]) == 0
    assert (annotations_df["status"] == "mapped").all()
    assert (annotations_df["slice_error_mm"] == 0.0).all()


def test_audit_reports_unmapped_out_of_range_and_parse_errors(tmp_path: Path) -> None:
    s_dir = tmp_path / "series"
    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(32, 32, 6),
        spacing_xyz=(0.5, 0.5, 3.0),
        patient_id="UNMAPPED_PAT",
        series_uid="1.2.826.0.1.3680043.8.498.7002",
    )

    # 1) Out-of-range ImageIndex (index 8 on a 6-slice scan -> 3 slices past max = 9.0 mm) + empty Point_px
    xml_path = tmp_path / "UNMAPPED_PAT.xml"
    write_synthetic_plist_xml(
        xml_path,
        {
            8: [(10.0, 10.0), (15.0, 10.0), (15.0, 15.0)],
            2: [],
        },
    )
    p_rec, a_recs = audit_series(
        patient_id="UNMAPPED_PAT",
        scan_id="scan_unmapped",
        series_dir=s_dir,
        xml_path=xml_path,
    )
    assert p_rec.unmapped_count == 2
    reasons = {r.reason for r in a_recs}
    assert "image_index_out_of_range" in reasons
    assert "empty_point_px" in reasons
    oor_rec = [r for r in a_recs if r.reason == "image_index_out_of_range"][0]
    assert pytest.approx(oor_rec.slice_error_mm, abs=1e-4) == 9.0

    # 2) Malformed XML must be reported as parse_error rather than swallowed
    bad_xml = tmp_path / "BAD.xml"
    bad_xml.write_text("<plist><not_closed>", encoding="utf-8")
    p_bad, a_bad = audit_series(
        patient_id="BAD_XML",
        scan_id="scan_bad",
        series_dir=s_dir,
        xml_path=bad_xml,
    )
    assert p_bad.parse_error_count == 1
    assert a_bad[0].status == "parse_error"
    assert a_bad[0].reason.startswith("xml_parse_error:")


def test_audit_reports_out_of_tolerance_mapping_records(tmp_path: Path) -> None:
    """External mapping records exceeding slice tolerance are flagged with measured mm error."""
    s_dir = tmp_path / "series"
    xml_path = tmp_path / "TOL.xml"
    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(32, 32, 6),
        spacing_xyz=(0.5, 0.5, 3.0),
        patient_id="TOL_PAT",
        series_uid="1.2.826.0.1.3680043.8.498.7003",
    )
    write_synthetic_plist_xml(xml_path, {2: [(10.0, 10.0), (15.0, 10.0), (15.0, 15.0)]})

    injected = [
        AnnotationMappingRecord(
            patient_id="TOL_PAT",
            scan_id="scan_tol",
            series_dir=str(s_dir),
            xml_path=str(xml_path),
            annotation_index=0,
            roi_index=0,
            roi_name="LAD",
            xml_image_index=2,
            point_px_count=3,
            mapped_slice_index=2,
            dicom_file=str(s_dir / "slice_002.dcm"),
            status="mapped",
            reason="ok",
            expected_slice_pos_mm=-41.9,
            matched_slice_pos_mm=-44.0,
            slice_error_mm=2.1,  # > 0.5 * 3.0 = 1.5 mm tolerance
            in_plane_error_mm=0.0,
            drawn_voxel_count=12,
        )
    ]
    p_rec, a_recs = audit_series(
        patient_id="TOL_PAT",
        scan_id="scan_tol",
        series_dir=s_dir,
        xml_path=xml_path,
        mapping_records=injected,
    )
    assert p_rec.out_of_tolerance_count == 1
    assert a_recs[0].status == "out_of_tolerance"
    assert "slice_error_exceeds_tolerance" in a_recs[0].reason
    assert pytest.approx(a_recs[0].slice_error_mm, abs=1e-6) == 2.1


def test_audit_reports_geometry_mismatch_and_cli_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end audit run reports mixed valid, gap, unmapped, and post-resample mismatch."""
    monkeypatch.setattr(COCA_processor, "USE_TOTAL_SEGMENTATOR", False)
    proc = COCA_processor.COCAProcessor(str(tmp_path))

    # Patient A: valid
    s_a = proc.dicom_root / "PAT_A" / "study" / "series"
    write_synthetic_dicom_series(
        s_a, size_xyz=(32, 32, 6), spacing_xyz=(0.5, 0.5, 3.0),
        patient_id="PAT_A", series_uid="1.2.826.0.1.3680043.8.498.8001",
    )
    write_synthetic_plist_xml(proc.xml_root / "PAT_A.xml", {
        2: [(10.0, 10.0), (16.0, 10.0), (16.0, 16.0), (10.0, 16.0)],
    })

    # Patient B: non-contiguous gap + out-of-range annotation
    s_b = proc.dicom_root / "PAT_B" / "study" / "series"
    write_synthetic_dicom_series(
        s_b, size_xyz=(32, 32, 6), spacing_xyz=(0.5, 0.5, 3.0),
        slice_z_offsets_mm=[0.0, 3.0, 9.0, 12.0, 15.0, 18.0],  # 6mm gap at slice 1->2
        patient_id="PAT_B", series_uid="1.2.826.0.1.3680043.8.498.8002",
    )
    write_synthetic_plist_xml(proc.xml_root / "PAT_B.xml", {
        4: [(10.0, 10.0), (16.0, 10.0), (16.0, 16.0), (10.0, 16.0)],
        9: [(10.0, 10.0), (16.0, 10.0), (16.0, 16.0), (10.0, 16.0)],
    })

    proc.process_all()

    # Corrupt Patient A's resampled mask origin by 4.0mm to test post-resample mismatch detection
    scan_a = proc.generate_stable_id(str(s_a.resolve()), "PAT_A")
    seg_a_path = proc.out_images_base / scan_a / f"{scan_a}_seg.nii.gz"
    seg_a = sitk.ReadImage(str(seg_a_path))
    ox, oy, oz = seg_a.GetOrigin()
    seg_a.SetOrigin((ox + 4.0, oy, oz))
    sitk.WriteImage(seg_a, str(seg_a_path), useCompression=True)

    out_dir = tmp_path / "audit_out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["coca_gated_dataset_audit.py", "--project-root", str(tmp_path), "--out-dir", str(out_dir)],
    )
    rc = audit.main()
    assert rc == 0

    assert (out_dir / "audit_patients.csv").exists()
    assert (out_dir / "audit_annotations.csv").exists()
    report = json.loads((out_dir / "audit_report.json").read_text())

    by_patient = {p["patient_id"]: p for p in report["patients"]}
    assert by_patient["PAT_A"]["post_resample_alignment_ok"] is False
    assert by_patient["PAT_A"]["geometry_mismatch_count"] == 1
    assert by_patient["PAT_B"]["slice_geometry_ok"] is False
    assert by_patient["PAT_B"]["unmapped_count"] == 1
    assert by_patient["PAT_B"]["out_of_tolerance_count"] == 1
    assert by_patient["PAT_B"]["max_slice_error_mm"] >= 3.0

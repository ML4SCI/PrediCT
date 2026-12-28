"""Tests for CT/mask alignment, no-regression baselines, and in-plane geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

import COCA_processor
from coca_gated_dataset_audit import (
    audit_series,
    pixel_to_patient_mm,
    read_dicom_series_slice_geometry,
    slice_normal_from_iop,
    verify_ct_mask_alignment,
)
from conftest import (
    rotation_matrix_z_x,
    write_synthetic_dicom_series,
    write_synthetic_plist_xml,
)

BASELINES_DIR = Path(__file__).resolve().parent / "baselines"

BASELINE_SPECS = [
    (
        "axial_square",
        (64, 64, 10),
        (0.5, 0.5, 3.0),
        (-100.0, -100.0, -50.0),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        {
            3: [(12.0, 10.0), (23.0, 10.0), (23.0, 19.0), (12.0, 19.0)],
            5: [(14.0, 12.0), (20.0, 12.0), (20.0, 17.0), (14.0, 17.0)],
        },
    ),
    (
        "axial_nonsquare",
        (64, 48, 12),
        (0.4, 0.6, 2.5),
        (-80.0, -60.0, -30.0),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        {
            2: [(12.0, 10.0), (22.0, 10.0), (22.0, 18.0), (12.0, 18.0)],
            7: [(15.0, 11.0), (21.0, 11.0), (21.0, 16.0), (15.0, 16.0)],
        },
    ),
    (
        "rotated_oblique",
        (64, 64, 10),
        (0.5, 0.75, 2.0),
        (-50.0, -70.0, -20.0),
        rotation_matrix_z_x(30.0, 10.0),
        {
            1: [(12.0, 10.0), (22.0, 10.0), (22.0, 18.0), (12.0, 18.0)],
            6: [(13.0, 12.0), (19.0, 12.0), (19.0, 17.0), (13.0, 17.0)],
        },
    ),
]


def test_target_spacing_unchanged() -> None:
    assert COCA_processor.TARGET_SPACING == (0.5, 0.5, 3)


@pytest.mark.parametrize("idx,spec", list(enumerate(BASELINE_SPECS)))
def test_no_regression_against_unmodified_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    idx: int,
    spec: tuple,
) -> None:
    """Already-correct mappings produce voxel-identical masks and identical geometry."""
    name, size_xyz, spacing_xyz, origin_xyz, direction_3x3, polygons = spec
    baseline_npz = np.load(BASELINES_DIR / f"{name}.npz")
    baseline_meta = json.loads((BASELINES_DIR / f"{name}.json").read_text())
    patient_id = baseline_meta["patient_id"]

    monkeypatch.setattr(COCA_processor, "USE_TOTAL_SEGMENTATOR", False)
    proc = COCA_processor.COCAProcessor(str(tmp_path))
    s_dir = proc.dicom_root / patient_id / "study" / "series"
    xml_path = proc.xml_root / f"{patient_id}.xml"

    write_synthetic_dicom_series(
        s_dir,
        size_xyz=size_xyz,
        spacing_xyz=spacing_xyz,
        origin_xyz=origin_xyz,
        direction_3x3=direction_3x3,
        patient_id=patient_id,
        series_uid=f"1.2.826.0.1.3680043.8.498.200{idx}",
    )
    write_synthetic_plist_xml(xml_path, polygons)

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(s_dir))
    reader.SetFileNames(dicom_names)
    raw_img = reader.Execute()
    raw_mask_arr, seg_slices = proc.parse_plist_filled(xml_path, sitk.GetArrayFromImage(raw_img).shape)
    raw_mask_img = sitk.GetImageFromArray(raw_mask_arr)
    raw_mask_img.CopyInformation(raw_img)

    proc.process_all()
    scan_id = proc.generate_stable_id(str(s_dir.resolve()), patient_id)
    scan_folder = proc.out_images_base / scan_id
    res_img = sitk.ReadImage(str(scan_folder / f"{scan_id}_img.nii.gz"))
    res_seg = sitk.ReadImage(str(scan_folder / f"{scan_id}_seg.nii.gz"))
    res_seg_arr = sitk.GetArrayFromImage(res_seg)

    # Voxel-identical masks (pre-resample and post-resample)
    assert np.array_equal(raw_mask_arr, baseline_npz["raw_mask"])
    assert np.array_equal(res_seg_arr, baseline_npz["resampled_mask"])
    assert seg_slices == baseline_meta["seg_slices"]

    # Identical geometry (pre-resample and post-resample)
    assert list(raw_img.GetSize()) == baseline_meta["raw"]["size"]
    assert np.allclose(raw_img.GetSpacing(), baseline_meta["raw"]["spacing"], atol=1e-7)
    assert np.allclose(raw_img.GetOrigin(), baseline_meta["raw"]["origin"], atol=1e-5)
    assert np.allclose(raw_img.GetDirection(), baseline_meta["raw"]["direction"], atol=1e-7)

    assert list(res_img.GetSize()) == baseline_meta["resampled"]["size"]
    assert list(res_seg.GetSize()) == baseline_meta["resampled"]["seg_size"]
    assert np.allclose(res_img.GetSpacing(), baseline_meta["resampled"]["spacing"], atol=1e-7)
    assert np.allclose(res_seg.GetSpacing(), baseline_meta["resampled"]["seg_spacing"], atol=1e-7)
    assert np.allclose(res_img.GetOrigin(), baseline_meta["resampled"]["origin"], atol=1e-4)
    assert np.allclose(res_seg.GetOrigin(), baseline_meta["resampled"]["seg_origin"], atol=1e-4)
    assert np.allclose(res_img.GetDirection(), baseline_meta["resampled"]["direction"], atol=1e-6)
    assert np.allclose(res_seg.GetDirection(), baseline_meta["resampled"]["seg_direction"], atol=1e-6)

    # Alignment checks pass pre- and post-resample
    slice_geom = read_dicom_series_slice_geometry(dicom_names, series_dir=s_dir, volume=raw_img)
    assert slice_geom.passed
    pre_res = verify_ct_mask_alignment(raw_img, raw_mask_img, stage="pre_resample", slice_geometry=slice_geom)
    post_res = verify_ct_mask_alignment(res_img, res_seg, stage="post_resample")
    assert pre_res.passed
    assert post_res.passed


def test_alignment_detects_non_contiguous_slice_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CT and mask sharing one SimpleITK header must still fail if slice spacing has a gap."""
    monkeypatch.setattr(COCA_processor, "USE_TOTAL_SEGMENTATOR", False)
    proc = COCA_processor.COCAProcessor(str(tmp_path))
    s_dir = proc.dicom_root / "GAP_PAT" / "study" / "series"
    xml_path = proc.xml_root / "GAP_PAT.xml"

    # 9 slices with a missing slice between index 3 (z=9mm) and index 4 (z=15mm) -> 6mm gap instead of 3mm
    offsets = [0.0, 3.0, 6.0, 9.0, 15.0, 18.0, 21.0, 24.0, 27.0]
    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(64, 64, len(offsets)),
        spacing_xyz=(0.5, 0.5, 3.0),
        slice_z_offsets_mm=offsets,
        patient_id="GAP_PAT",
        series_uid="1.2.826.0.1.3680043.8.498.3001",
    )
    write_synthetic_plist_xml(
        xml_path,
        {5: [(12.0, 10.0), (22.0, 10.0), (22.0, 18.0), (12.0, 18.0)]},
    )

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(s_dir))
    reader.SetFileNames(dicom_names)
    ct = reader.Execute()
    mask_arr, _ = proc.parse_plist_filled(xml_path, sitk.GetArrayFromImage(ct).shape)
    mask = sitk.GetImageFromArray(mask_arr)
    mask.CopyInformation(ct)  # Shares the exact same SimpleITK header!

    slice_geom = read_dicom_series_slice_geometry(dicom_names, series_dir=s_dir, volume=ct)
    assert not slice_geom.is_contiguous
    assert not slice_geom.passed
    assert len(slice_geom.gaps) == 1
    assert slice_geom.gaps[0].lower_slice_index == 3
    assert slice_geom.gaps[0].upper_slice_index == 4
    assert pytest.approx(slice_geom.gaps[0].gap_error_mm, abs=1e-4) == 3.0

    pre_align = verify_ct_mask_alignment(ct, mask, stage="pre_resample", slice_geometry=slice_geom)
    assert not pre_align.passed
    assert not pre_align.contiguous_slices_ok
    assert any("slice_spacing_gap" in r for r in pre_align.reasons)

    # Processor must flag it in metadata rather than silently accepting it
    proc.process_all()
    scan_id = proc.generate_stable_id(str(s_dir.resolve()), "GAP_PAT")
    meta = json.loads((proc.out_images_base / scan_id / f"{scan_id}_meta.json").read_text())
    assert meta["alignment"]["slice_geometry_ok"] is False
    assert meta["alignment"]["pre_resample_ok"] is False
    assert meta["alignment"]["max_slice_gap_error_mm"] >= 3.0


@pytest.mark.parametrize(
    "fault_field,expected_reason_prefix",
    [
        ("size", "size_mismatch"),
        ("spacing", "spacing_mismatch"),
        ("origin", "origin_mismatch"),
        ("direction", "direction_mismatch"),
        ("slice_order_reversed", "non_monotonic_slice_order"),
        ("slice_order_duplicate_ipp", "duplicate_slice_position"),
        ("slice_order_z_flip", "mask_slice_axis_mismatch_with_cross_xy"),
    ],
)
def test_alignment_fault_injection_pre_and_post_resample(
    tmp_path: Path,
    fault_field: str,
    expected_reason_prefix: str,
) -> None:
    """Injecting any CT/mask geometry fault must cause verify_ct_mask_alignment to fail."""
    s_dir = tmp_path / "series"
    if fault_field == "slice_order_duplicate_ipp":
        offsets = [0.0, 3.0, 6.0, 6.0, 9.0, 12.0]
    else:
        offsets = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]

    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(32, 32, len(offsets)),
        spacing_xyz=(0.5, 0.5, 3.0),
        slice_z_offsets_mm=offsets,
        patient_id="FAULT_PAT",
        series_uid=f"1.2.826.0.1.3680043.8.498.400.{fault_field}",
    )
    reader = sitk.ImageSeriesReader()
    dicom_names = list(reader.GetGDCMSeriesFileNames(str(s_dir)))
    if fault_field == "slice_order_reversed":
        dicom_names = list(reversed(dicom_names))
    reader.SetFileNames(dicom_names)
    ct = reader.Execute()
    slice_geom = read_dicom_series_slice_geometry(dicom_names, series_dir=s_dir, volume=ct)

    if fault_field == "size":
        mask = sitk.Image((32, 32, 5), sitk.sitkUInt8)
        mask.SetSpacing(ct.GetSpacing())
        mask.SetOrigin(ct.GetOrigin())
        mask.SetDirection(ct.GetDirection())
    else:
        mask = sitk.Image(ct.GetSize(), sitk.sitkUInt8)
        mask.CopyInformation(ct)
        if fault_field == "spacing":
            mask.SetSpacing((0.5, 0.6, 3.0))
        elif fault_field == "origin":
            ox, oy, oz = ct.GetOrigin()
            mask.SetOrigin((ox + 2.0, oy, oz))
        elif fault_field == "direction":
            rot = rotation_matrix_z_x(15.0, 0.0)
            mask.SetDirection(rot)
        elif fault_field == "slice_order_z_flip":
            d = list(ct.GetDirection())
            d[8] = -d[8]
            mask.SetDirection(tuple(d))

    if fault_field in ("slice_order_reversed", "slice_order_duplicate_ipp"):
        res = verify_ct_mask_alignment(ct, mask, stage="pre_resample", slice_geometry=slice_geom)
    else:
        pre = verify_ct_mask_alignment(ct, mask, stage="pre_resample", slice_geometry=slice_geom)
        post = verify_ct_mask_alignment(ct, mask, stage="post_resample")
        assert not pre.passed
        assert any(expected_reason_prefix in r for r in pre.reasons)
        res = post

    assert not res.passed
    assert any(expected_reason_prefix in r for r in res.reasons)


def test_in_plane_nonsquare_pixel_spacing_and_swapped_point_px() -> None:
    """Verify Point_px=(col, row), PixelSpacing=[row_sp, col_sp], and swapped Point_px fault."""
    ipp = (-80.0, -60.0, -30.0)
    iop = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    pixel_spacing = (0.6, 0.4)  # [row_spacing=0.6, col_spacing=0.4]
    col, row = 15.0, 25.0

    p = pixel_to_patient_mm(col, row, ipp, iop, pixel_spacing)
    # P = IPP + col*0.4*X + row*0.6*Y = (-80 + 6.0, -60 + 15.0, -30)
    expected = np.array([-74.0, -45.0, -30.0])
    assert np.allclose(p, expected, atol=1e-6)

    # Fault: swapping (col, row) in Point_px shifts physical location significantly
    p_swapped_px = pixel_to_patient_mm(row, col, ipp, iop, pixel_spacing)
    shift_mm = float(np.linalg.norm(p_swapped_px - p))
    # dx = (25-15)*0.4 = 4.0mm, dy = (15-25)*0.6 = -6.0mm -> sqrt(16 + 36) = sqrt(52)
    assert pytest.approx(shift_mm, abs=1e-6) == float(np.sqrt(52.0))
    assert shift_mm > 1.0

    # Fault: swapping PixelSpacing order [col_sp, row_sp] also shifts P
    p_swapped_ps = pixel_to_patient_mm(col, row, ipp, iop, (0.4, 0.6))
    ps_shift_mm = float(np.linalg.norm(p_swapped_ps - p))
    assert ps_shift_mm > 1.0


def test_in_plane_rotated_orientation_formula_and_raster(tmp_path: Path) -> None:
    """Verify P = IPP + col*PS[1]*X + row*PS[0]*Y and normal cross(X, Y) under 3D rotation."""
    direction = rotation_matrix_z_x(30.0, 10.0)
    iop = direction[:6]
    x_vec = np.array(iop[0:3])
    y_vec = np.array(iop[3:6])
    z_vec = slice_normal_from_iop(iop)
    assert np.allclose(z_vec, np.array(direction[6:9]), atol=1e-6)

    s_dir = tmp_path / "rot_series"
    origin = (-50.0, -70.0, -20.0)
    spacing_xyz = (0.5, 0.75, 2.0)  # (col_spacing=0.5, row_spacing=0.75, slice_spacing=2.0)
    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(64, 64, 8),
        spacing_xyz=spacing_xyz,
        origin_xyz=origin,
        direction_3x3=direction,
        patient_id="ROT_INPLANE",
        series_uid="1.2.826.0.1.3680043.8.498.5001",
    )

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(s_dir))
    reader.SetFileNames(dicom_names)
    vol = reader.Execute()
    geom = read_dicom_series_slice_geometry(dicom_names, series_dir=s_dir, volume=vol)
    assert geom.passed

    sl2 = geom.slices[2]
    col, row = 20.0, 30.0
    p_formula = pixel_to_patient_mm(col, row, sl2.ipp, sl2.iop, sl2.pixel_spacing)
    # Must match SimpleITK TransformIndexToPhysicalPoint((col, row, slice_idx))
    p_sitk = np.array(vol.TransformContinuousIndexToPhysicalPoint((col, row, 2.0)))
    assert np.allclose(p_formula, p_sitk, atol=1e-5)

    # Naive axis-aligned calculation ignoring rotated IOP must disagree
    p_naive = np.array(sl2.ipp) + np.array([col * sl2.pixel_spacing[1], row * sl2.pixel_spacing[0], 0.0])
    assert float(np.linalg.norm(p_formula - p_naive)) > 5.0

    # End-to-end raster check: ROI matching synthetic calcium box [rows 10:20, cols 12:24]
    # must land on HU=350 voxels, while swapped (row, col) Point_px misses it.
    xml_ok = tmp_path / "rot_ok.xml"
    xml_swapped = tmp_path / "rot_swapped.xml"
    write_synthetic_plist_xml(xml_ok, {2: [(12.0, 10.0), (23.0, 10.0), (23.0, 19.0), (12.0, 19.0)]})
    write_synthetic_plist_xml(xml_swapped, {2: [(10.0, 12.0), (10.0, 23.0), (19.0, 23.0), (19.0, 12.0)]})

    proc = COCA_processor.COCAProcessor(str(tmp_path / "proc"))
    ct_arr = sitk.GetArrayFromImage(vol)
    mask_ok, _ = proc.parse_plist_filled(xml_ok, ct_arr.shape)
    mask_swapped, _ = proc.parse_plist_filled(xml_swapped, ct_arr.shape)

    assert int(mask_ok[2].sum()) > 0
    assert np.all(ct_arr[mask_ok > 0] == 350)
    assert not np.array_equal(mask_ok, mask_swapped)
    assert np.any(ct_arr[mask_swapped > 0] != 350)


def test_wrong_point_px_out_of_bounds_flagged_in_mm(tmp_path: Path) -> None:
    """Out-of-bounds Point_px is flagged by audit with exact measured error in mm."""
    s_dir = tmp_path / "oob_series"
    xml_path = tmp_path / "OOB.xml"
    write_synthetic_dicom_series(
        s_dir,
        size_xyz=(32, 32, 6),
        spacing_xyz=(0.5, 0.75, 3.0),  # col_sp=0.5, row_sp=0.75
        direction_3x3=rotation_matrix_z_x(25.0, 0.0),
        patient_id="OOB",
        series_uid="1.2.826.0.1.3680043.8.498.6001",
    )
    # col=41 is 10 pixels past max col index 31 -> 10 * 0.5 = 5.0 mm out of bounds
    write_synthetic_plist_xml(
        xml_path,
        {2: [(41.0, 10.0), (43.0, 10.0), (43.0, 15.0), (41.0, 15.0)]},
    )

    p_rec, a_recs = audit_series(
        patient_id="OOB",
        scan_id="oob_scan",
        series_dir=s_dir,
        xml_path=xml_path,
    )
    assert p_rec.out_of_tolerance_count == 1
    assert a_recs[0].status == "out_of_tolerance"
    assert a_recs[0].reason == "point_px_out_of_bounds"
    # max col is 43 -> 12 pixels past 31 * 0.5 mm/px = 6.0 mm
    assert pytest.approx(a_recs[0].in_plane_error_mm, abs=1e-4) == 6.0

"""Audit and geometry verification for the Stanford COCA gated dataset.

Implements:
1. Per-slice DICOM geometry verification using GetGDCMSeriesFileNames slice order
   and each file's ImagePositionPatient, ImageOrientationPatient, and PixelSpacing.
2. In-plane coordinate transformation:
   P = IPP + col * PixelSpacing[1] * X + row * PixelSpacing[0] * Y
   with slice distance measured along normal = cross(X, Y).
3. Pre-resample and post-resample CT/mask alignment checks (size, spacing,
   origin, direction, slice order, and contiguous slice spacing).
4. Per-patient and per-annotation audit records reporting unmapped annotations,
   out-of-tolerance matches, geometry mismatches, and parse errors with explicit
   reasons and measured error in mm.
"""
from __future__ import annotations

import argparse
import json
import plistlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import SimpleITK as sitk


AnnotationStatus = Literal[
    "mapped",
    "unmapped",
    "out_of_tolerance",
    "geometry_mismatch",
    "parse_error",
]

DEFAULT_GAP_ABS_TOL_MM = 0.05
DEFAULT_GAP_REL_TOL = 0.01
DEFAULT_SPACING_TOL_MM = 1e-6
DEFAULT_ORIGIN_TOL_MM = 1e-4
DEFAULT_DIRECTION_TOL = 1e-6


def _parse_dicom_floats(raw: str, expected_len: int) -> tuple[float, ...] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split("\\") if p.strip()]
    if len(parts) < expected_len:
        return None
    try:
        return tuple(float(parts[i]) for i in range(expected_len))
    except ValueError:
        return None


def _parse_point_2d(point_str: str) -> tuple[float, float]:
    cleaned = point_str.replace("(", "").replace(")", "").strip()
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 2D Point_px '(col, row)', got {point_str!r}")
    return float(parts[0]), float(parts[1])


def pixel_to_patient_mm(
    col: float,
    row: float,
    ipp: Sequence[float],
    iop: Sequence[float],
    pixel_spacing: Sequence[float],
) -> np.ndarray:
    """Convert 2D pixel (col, row) to 3D DICOM patient coordinates in mm.

    Point_px is (column, row).
    DICOM PixelSpacing is [row_spacing, column_spacing].
    With X = IOP[0:3] and Y = IOP[3:6]:
        P = IPP + col * PixelSpacing[1] * X + row * PixelSpacing[0] * Y
    """
    ipp_arr = np.asarray(ipp, dtype=np.float64)
    x_vec = np.asarray(iop[0:3], dtype=np.float64)
    y_vec = np.asarray(iop[3:6], dtype=np.float64)
    row_spacing = float(pixel_spacing[0])
    col_spacing = float(pixel_spacing[1])
    return ipp_arr + col * col_spacing * x_vec + row * row_spacing * y_vec


def slice_normal_from_iop(iop: Sequence[float]) -> np.ndarray:
    """Compute unit slice normal cross(X, Y) from ImageOrientationPatient."""
    x_vec = np.asarray(iop[0:3], dtype=np.float64)
    y_vec = np.asarray(iop[3:6], dtype=np.float64)
    normal = np.cross(x_vec, y_vec)
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12:
        raise ValueError(f"Degenerate ImageOrientationPatient; cross(X, Y) has zero norm: {iop}")
    return normal / norm


@dataclass
class SliceMetadata:
    slice_index: int
    file_path: str
    ipp: tuple[float, float, float]
    iop: tuple[float, float, float, float, float, float]
    pixel_spacing: tuple[float, float]  # [row_spacing, col_spacing]
    rows: int
    cols: int
    normal_pos_mm: float
    slice_thickness_mm: float | None = None


@dataclass
class SliceGap:
    lower_slice_index: int
    upper_slice_index: int
    delta_mm: float
    expected_spacing_mm: float
    gap_error_mm: float
    reason: str


@dataclass
class SeriesSliceGeometry:
    series_dir: str
    num_slices: int
    slices: list[SliceMetadata] = field(default_factory=list)
    normal: tuple[float, float, float] | None = None
    nominal_spacing_mm: float | None = None
    is_monotonic: bool = True
    is_contiguous: bool = True
    iop_consistent: bool = True
    pixel_spacing_consistent: bool = True
    slice_order_ok: bool = True
    gaps: list[SliceGap] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    max_gap_error_mm: float = 0.0

    @property
    def passed(self) -> bool:
        return (
            self.num_slices > 0
            and self.is_monotonic
            and self.is_contiguous
            and self.iop_consistent
            and self.pixel_spacing_consistent
            and self.slice_order_ok
            and len(self.issues) == 0
        )


def read_dicom_series_slice_geometry(
    dicom_names: Sequence[str | Path],
    *,
    series_dir: str | Path = "",
    volume: sitk.Image | None = None,
    gap_abs_tol_mm: float = DEFAULT_GAP_ABS_TOL_MM,
    gap_rel_tol: float = DEFAULT_GAP_REL_TOL,
    direction_tol: float = DEFAULT_DIRECTION_TOL,
    spacing_tol_mm: float = DEFAULT_SPACING_TOL_MM,
) -> SeriesSliceGeometry:
    """Inspect every DICOM file in GetGDCMSeriesFileNames order and check geometry."""
    files = [str(p) for p in dicom_names]
    geom = SeriesSliceGeometry(series_dir=str(series_dir), num_slices=len(files))

    if not files:
        geom.is_monotonic = False
        geom.is_contiguous = False
        geom.slice_order_ok = False
        geom.issues.append("no_dicom_files")
        return geom

    reader = sitk.ImageFileReader()
    raw_meta: list[tuple[int, str, tuple[float, ...], tuple[float, ...], tuple[float, ...], int, int, float | None]] = []

    for idx, fpath in enumerate(files):
        reader.SetFileName(fpath)
        reader.ReadImageInformation()
        size = reader.GetSize()
        cols, rows = int(size[0]), int(size[1])

        ipp = _parse_dicom_floats(reader.GetMetaData("0020|0032") if reader.HasMetaDataKey("0020|0032") else "", 3)
        iop = _parse_dicom_floats(reader.GetMetaData("0020|0037") if reader.HasMetaDataKey("0020|0037") else "", 6)
        ps = _parse_dicom_floats(reader.GetMetaData("0028|0030") if reader.HasMetaDataKey("0028|0030") else "", 2)
        st = None
        if reader.HasMetaDataKey("0018|0050"):
            st_parsed = _parse_dicom_floats(reader.GetMetaData("0018|0050"), 1)
            if st_parsed:
                st = st_parsed[0]

        if ipp is None or iop is None or ps is None:
            missing = [
                name
                for name, val in (("IPP(0020|0032)", ipp), ("IOP(0020|0037)", iop), ("PixelSpacing(0028|0030)", ps))
                if val is None
            ]
            geom.slice_order_ok = False
            geom.is_contiguous = False
            geom.issues.append(f"slice_{idx}_missing_metadata:{','.join(missing)}")
            return geom

        raw_meta.append((idx, fpath, ipp, iop, ps, rows, cols, st))

    ref_iop = raw_meta[0][3]
    ref_ps = raw_meta[0][4]
    try:
        ref_normal = slice_normal_from_iop(ref_iop)
    except ValueError as exc:
        geom.slice_order_ok = False
        geom.is_contiguous = False
        geom.issues.append(str(exc))
        return geom

    geom.normal = (float(ref_normal[0]), float(ref_normal[1]), float(ref_normal[2]))

    for idx, fpath, ipp, iop, ps, rows, cols, st in raw_meta:
        if float(np.max(np.abs(np.asarray(iop) - np.asarray(ref_iop)))) > direction_tol:
            geom.iop_consistent = False
            geom.issues.append(f"inconsistent_iop_at_slice_{idx}")
        if float(np.max(np.abs(np.asarray(ps) - np.asarray(ref_ps)))) > spacing_tol_mm:
            geom.pixel_spacing_consistent = False
            geom.issues.append(f"inconsistent_pixel_spacing_at_slice_{idx}")

        normal_pos = float(np.dot(np.asarray(ipp, dtype=np.float64), ref_normal))
        geom.slices.append(
            SliceMetadata(
                slice_index=idx,
                file_path=fpath,
                ipp=(float(ipp[0]), float(ipp[1]), float(ipp[2])),
                iop=(float(iop[0]), float(iop[1]), float(iop[2]), float(iop[3]), float(iop[4]), float(iop[5])),
                pixel_spacing=(float(ps[0]), float(ps[1])),
                rows=rows,
                cols=cols,
                normal_pos_mm=normal_pos,
                slice_thickness_mm=st,
            )
        )

    positions = [s.normal_pos_mm for s in geom.slices]
    if len(positions) >= 2:
        deltas = np.diff(positions)
        pos_deltas = [float(d) for d in deltas if d > 0]
        nominal = float(np.median(pos_deltas)) if pos_deltas else float(np.median(np.abs(deltas)))
        geom.nominal_spacing_mm = nominal
        tol = max(gap_abs_tol_mm, gap_rel_tol * abs(nominal))

        for k, delta in enumerate(deltas):
            delta_f = float(delta)
            if delta_f <= 0.0:
                geom.is_monotonic = False
                geom.is_contiguous = False
                geom.slice_order_ok = False
                err_mm = abs(delta_f - nominal)
                geom.max_gap_error_mm = max(geom.max_gap_error_mm, err_mm)
                reason = "duplicate_slice_position" if abs(delta_f) <= 1e-6 else "non_monotonic_slice_order"
                geom.gaps.append(
                    SliceGap(
                        lower_slice_index=k,
                        upper_slice_index=k + 1,
                        delta_mm=delta_f,
                        expected_spacing_mm=nominal,
                        gap_error_mm=err_mm,
                        reason=reason,
                    )
                )
                if reason not in geom.issues:
                    geom.issues.append(reason)
            else:
                err_mm = abs(delta_f - nominal)
                if err_mm > tol:
                    geom.is_contiguous = False
                    geom.max_gap_error_mm = max(geom.max_gap_error_mm, err_mm)
                    geom.gaps.append(
                        SliceGap(
                            lower_slice_index=k,
                            upper_slice_index=k + 1,
                            delta_mm=delta_f,
                            expected_spacing_mm=nominal,
                            gap_error_mm=err_mm,
                            reason="slice_spacing_gap",
                        )
                    )
                    if "slice_spacing_gap" not in geom.issues:
                        geom.issues.append("slice_spacing_gap")
    elif geom.slices[0].slice_thickness_mm is not None:
        geom.nominal_spacing_mm = geom.slices[0].slice_thickness_mm

    if volume is not None:
        vol_dir = np.asarray(volume.GetDirection(), dtype=np.float64).reshape(3, 3)
        vol_x = vol_dir[:, 0]
        vol_y = vol_dir[:, 1]
        vol_z = vol_dir[:, 2]
        if float(np.max(np.abs(vol_x - np.asarray(ref_iop[0:3])))) > direction_tol:
            geom.slice_order_ok = False
            geom.issues.append("volume_direction_x_mismatch_with_iop")
        if float(np.max(np.abs(vol_y - np.asarray(ref_iop[3:6])))) > direction_tol:
            geom.slice_order_ok = False
            geom.issues.append("volume_direction_y_mismatch_with_iop")
        if float(np.linalg.norm(vol_z - ref_normal)) > direction_tol:
            geom.slice_order_ok = False
            geom.issues.append("volume_direction_z_mismatch_with_cross_xy")

        vol_spacing = volume.GetSpacing()
        # SimpleITK spacing is (col_spacing, row_spacing, slice_spacing)
        if (
            abs(vol_spacing[0] - ref_ps[1]) > spacing_tol_mm
            or abs(vol_spacing[1] - ref_ps[0]) > spacing_tol_mm
        ):
            geom.pixel_spacing_consistent = False
            geom.issues.append("volume_inplane_spacing_mismatch_with_pixel_spacing")
        if geom.nominal_spacing_mm is not None and abs(vol_spacing[2] - geom.nominal_spacing_mm) > max(gap_abs_tol_mm, spacing_tol_mm):
            geom.is_contiguous = False
            geom.issues.append("volume_z_spacing_mismatch_with_ipp_deltas")

    return geom


@dataclass
class AlignmentCheckResult:
    stage: str
    passed: bool
    size_ok: bool
    spacing_ok: bool
    origin_ok: bool
    direction_ok: bool
    slice_order_ok: bool
    contiguous_slices_ok: bool
    spacing_error_mm: float
    origin_error_mm: float
    direction_error: float
    max_slice_gap_error_mm: float
    reasons: list[str] = field(default_factory=list)


def verify_ct_mask_alignment(
    ct: sitk.Image,
    mask: sitk.Image,
    *,
    stage: str = "unspecified",
    slice_geometry: SeriesSliceGeometry | None = None,
    spacing_tol_mm: float = DEFAULT_SPACING_TOL_MM,
    origin_tol_mm: float = DEFAULT_ORIGIN_TOL_MM,
    direction_tol: float = DEFAULT_DIRECTION_TOL,
) -> AlignmentCheckResult:
    """Verify CT and mask share size, spacing, origin, direction, and valid slice order."""
    reasons: list[str] = []

    ct_size = tuple(ct.GetSize())
    mask_size = tuple(mask.GetSize())
    size_ok = ct_size == mask_size
    if not size_ok:
        reasons.append(f"size_mismatch:ct={ct_size},mask={mask_size}")

    ct_spacing = np.asarray(ct.GetSpacing(), dtype=np.float64)
    mask_spacing = np.asarray(mask.GetSpacing(), dtype=np.float64)
    spacing_err = float(np.max(np.abs(ct_spacing - mask_spacing)))
    spacing_ok = spacing_err <= spacing_tol_mm
    if not spacing_ok:
        reasons.append(f"spacing_mismatch:max_err_mm={spacing_err:.6g}")

    ct_origin = np.asarray(ct.GetOrigin(), dtype=np.float64)
    mask_origin = np.asarray(mask.GetOrigin(), dtype=np.float64)
    origin_err = float(np.max(np.abs(ct_origin - mask_origin)))
    origin_ok = origin_err <= origin_tol_mm
    if not origin_ok:
        reasons.append(f"origin_mismatch:max_err_mm={origin_err:.6g}")

    ct_dir = np.asarray(ct.GetDirection(), dtype=np.float64)
    mask_dir = np.asarray(mask.GetDirection(), dtype=np.float64)
    dir_err = float(np.max(np.abs(ct_dir - mask_dir)))
    direction_ok = dir_err <= direction_tol
    if not direction_ok:
        reasons.append(f"direction_mismatch:max_err={dir_err:.6g}")

    # Verify slice axis normal matches cross(X, Y) in volume direction
    ct_dir_m = ct_dir.reshape(3, 3)
    mask_dir_m = mask_dir.reshape(3, 3)
    ct_cross = np.cross(ct_dir_m[:, 0], ct_dir_m[:, 1])
    mask_cross = np.cross(mask_dir_m[:, 0], mask_dir_m[:, 1])
    slice_order_ok = True
    if float(np.linalg.norm(ct_cross - ct_dir_m[:, 2])) > direction_tol:
        slice_order_ok = False
        reasons.append("ct_slice_axis_mismatch_with_cross_xy")
    if float(np.linalg.norm(mask_cross - mask_dir_m[:, 2])) > direction_tol:
        slice_order_ok = False
        reasons.append("mask_slice_axis_mismatch_with_cross_xy")

    contiguous_ok = True
    max_gap_err = 0.0
    if slice_geometry is not None:
        max_gap_err = slice_geometry.max_gap_error_mm
        if not slice_geometry.slice_order_ok or not slice_geometry.is_monotonic:
            slice_order_ok = False
            for iss in slice_geometry.issues:
                if iss not in reasons:
                    reasons.append(iss)
        if not slice_geometry.is_contiguous:
            contiguous_ok = False
            for iss in slice_geometry.issues:
                if iss not in reasons:
                    reasons.append(iss)
        if not slice_geometry.iop_consistent or not slice_geometry.pixel_spacing_consistent:
            for iss in slice_geometry.issues:
                if iss not in reasons:
                    reasons.append(iss)

    passed = (
        size_ok
        and spacing_ok
        and origin_ok
        and direction_ok
        and slice_order_ok
        and contiguous_ok
        and len(reasons) == 0
    )

    return AlignmentCheckResult(
        stage=stage,
        passed=passed,
        size_ok=size_ok,
        spacing_ok=spacing_ok,
        origin_ok=origin_ok,
        direction_ok=direction_ok,
        slice_order_ok=slice_order_ok,
        contiguous_slices_ok=contiguous_ok,
        spacing_error_mm=spacing_err,
        origin_error_mm=origin_err,
        direction_error=dir_err,
        max_slice_gap_error_mm=max_gap_err,
        reasons=reasons,
    )


@dataclass
class AnnotationMappingRecord:
    """Interface record between mapping logic and dataset audit."""
    patient_id: str
    scan_id: str
    series_dir: str
    xml_path: str
    annotation_index: int
    roi_index: int
    roi_name: str | None
    xml_image_index: int | None
    point_px_count: int
    mapped_slice_index: int | None
    dicom_file: str | None
    status: AnnotationStatus
    reason: str
    expected_slice_pos_mm: float | None = None
    matched_slice_pos_mm: float | None = None
    slice_error_mm: float | None = None
    in_plane_error_mm: float | None = None
    drawn_voxel_count: int = 0


@dataclass
class PatientAuditRecord:
    patient_id: str
    scan_id: str
    series_dir: str
    xml_path: str
    num_slices: int
    nominal_slice_spacing_mm: float | None
    slice_geometry_ok: bool
    pre_resample_alignment_ok: bool | None
    post_resample_alignment_ok: bool | None
    total_annotations: int
    mapped_count: int
    unmapped_count: int
    out_of_tolerance_count: int
    geometry_mismatch_count: int
    parse_error_count: int
    max_slice_error_mm: float
    max_in_plane_error_mm: float
    reasons: list[str] = field(default_factory=list)


def _compute_oob_in_plane_error_mm(
    points_px: Sequence[tuple[float, float]],
    rows: int,
    cols: int,
    ipp: Sequence[float],
    iop: Sequence[float],
    pixel_spacing: Sequence[float],
) -> float:
    """Compute max Euclidean distance (mm) outside [0, cols-1] x [0, rows-1] in patient coords."""
    max_err = 0.0
    for col, row in points_px:
        clamped_col = min(max(col, 0.0), float(cols - 1))
        clamped_row = min(max(row, 0.0), float(rows - 1))
        if clamped_col != col or clamped_row != row:
            p_actual = pixel_to_patient_mm(col, row, ipp, iop, pixel_spacing)
            p_clamped = pixel_to_patient_mm(clamped_col, clamped_row, ipp, iop, pixel_spacing)
            err = float(np.linalg.norm(p_actual - p_clamped))
            max_err = max(max_err, err)
    return max_err


def audit_series(
    *,
    patient_id: str,
    scan_id: str,
    series_dir: Path,
    xml_path: Path,
    raw_ct: sitk.Image | None = None,
    raw_mask: sitk.Image | None = None,
    resampled_ct: sitk.Image | None = None,
    resampled_mask: sitk.Image | None = None,
    mapping_records: Sequence[AnnotationMappingRecord] | None = None,
    slice_tol_mm: float | None = None,
    gap_abs_tol_mm: float = DEFAULT_GAP_ABS_TOL_MM,
    gap_rel_tol: float = DEFAULT_GAP_REL_TOL,
) -> tuple[PatientAuditRecord, list[AnnotationMappingRecord]]:
    """Audit one patient/series against DICOM geometry, XML annotations, and CT/mask pairs."""
    dicom_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series_dir))
    if raw_ct is None and dicom_names:
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(dicom_names)
        raw_ct = reader.Execute()

    slice_geom = read_dicom_series_slice_geometry(
        dicom_names,
        series_dir=series_dir,
        volume=raw_ct,
        gap_abs_tol_mm=gap_abs_tol_mm,
        gap_rel_tol=gap_rel_tol,
    )

    pre_align: AlignmentCheckResult | None = None
    if raw_ct is not None and raw_mask is not None:
        pre_align = verify_ct_mask_alignment(
            raw_ct, raw_mask, stage="pre_resample", slice_geometry=slice_geom
        )

    post_align: AlignmentCheckResult | None = None
    if resampled_ct is not None and resampled_mask is not None:
        post_align = verify_ct_mask_alignment(
            resampled_ct, resampled_mask, stage="post_resample"
        )

    series_reasons: list[str] = list(slice_geom.issues)
    if pre_align is not None and not pre_align.passed:
        for r in pre_align.reasons:
            if r not in series_reasons:
                series_reasons.append(f"pre_resample:{r}")
    if post_align is not None and not post_align.passed:
        for r in post_align.reasons:
            if r not in series_reasons:
                series_reasons.append(f"post_resample:{r}")

    nominal_spacing = slice_geom.nominal_spacing_mm
    effective_slice_tol = (
        slice_tol_mm
        if slice_tol_mm is not None
        else (0.5 * nominal_spacing if nominal_spacing and nominal_spacing > 0 else 1.5)
    )

    annotations: list[AnnotationMappingRecord] = []
    if mapping_records is not None:
        for rec in mapping_records:
            rec_copy = AnnotationMappingRecord(**asdict(rec))
            if rec_copy.status == "mapped":
                if rec_copy.slice_error_mm is not None and rec_copy.slice_error_mm > effective_slice_tol:
                    rec_copy.status = "out_of_tolerance"
                    rec_copy.reason = (
                        f"slice_error_exceeds_tolerance:{rec_copy.slice_error_mm:.4f}>{effective_slice_tol:.4f}"
                    )
                elif series_reasons:
                    rec_copy.status = "geometry_mismatch"
                    rec_copy.reason = ";".join(series_reasons)
                    if rec_copy.slice_error_mm is None:
                        rec_copy.slice_error_mm = slice_geom.max_gap_error_mm
            annotations.append(rec_copy)
    elif xml_path.exists():
        try:
            with open(xml_path, "rb") as f:
                data = plistlib.load(f)
            if not isinstance(data, dict) or not isinstance(data.get("Images", []), list):
                raise ValueError("Invalid COCA plist structure: expected dict with 'Images' list")
        except Exception as exc:
            annotations.append(
                AnnotationMappingRecord(
                    patient_id=patient_id,
                    scan_id=scan_id,
                    series_dir=str(series_dir),
                    xml_path=str(xml_path),
                    annotation_index=-1,
                    roi_index=-1,
                    roi_name=None,
                    xml_image_index=None,
                    point_px_count=0,
                    mapped_slice_index=None,
                    dicom_file=None,
                    status="parse_error",
                    reason=f"xml_parse_error:{exc}",
                )
            )
            data = None

        if data is not None:
            total_slices = slice_geom.num_slices
            raw_mask_arr = sitk.GetArrayFromImage(raw_mask) if raw_mask is not None else None
            z0 = slice_geom.slices[0].normal_pos_mm if slice_geom.slices else None

            for ann_idx, img_entry in enumerate(data.get("Images", [])):
                raw_img_idx = img_entry.get("ImageIndex", None)
                try:
                    z_idx = int(raw_img_idx) if raw_img_idx is not None else None
                except (TypeError, ValueError):
                    z_idx = None

                rois = img_entry.get("ROIs", []) or []
                for roi_idx, roi in enumerate(rois):
                    roi_name = roi.get("Name")
                    raw_pts = roi.get("Point_px", []) or []
                    if not raw_pts:
                        annotations.append(
                            AnnotationMappingRecord(
                                patient_id=patient_id,
                                scan_id=scan_id,
                                series_dir=str(series_dir),
                                xml_path=str(xml_path),
                                annotation_index=ann_idx,
                                roi_index=roi_idx,
                                roi_name=roi_name,
                                xml_image_index=z_idx,
                                point_px_count=0,
                                mapped_slice_index=None,
                                dicom_file=None,
                                status="unmapped",
                                reason="empty_point_px",
                            )
                        )
                        continue

                    try:
                        parsed_pts = [_parse_point_2d(p) for p in raw_pts]
                    except Exception as exc:
                        annotations.append(
                            AnnotationMappingRecord(
                                patient_id=patient_id,
                                scan_id=scan_id,
                                series_dir=str(series_dir),
                                xml_path=str(xml_path),
                                annotation_index=ann_idx,
                                roi_index=roi_idx,
                                roi_name=roi_name,
                                xml_image_index=z_idx,
                                point_px_count=len(raw_pts),
                                mapped_slice_index=None,
                                dicom_file=None,
                                status="parse_error",
                                reason=f"point_px_parse_error:{exc}",
                            )
                        )
                        continue

                    if z_idx is None or total_slices == 0 or z_idx < 0 or z_idx >= total_slices:
                        err_mm = None
                        if z_idx is not None and total_slices > 0 and nominal_spacing is not None:
                            dist_slices = -z_idx if z_idx < 0 else (z_idx - (total_slices - 1))
                            err_mm = float(dist_slices * nominal_spacing)
                        annotations.append(
                            AnnotationMappingRecord(
                                patient_id=patient_id,
                                scan_id=scan_id,
                                series_dir=str(series_dir),
                                xml_path=str(xml_path),
                                annotation_index=ann_idx,
                                roi_index=roi_idx,
                                roi_name=roi_name,
                                xml_image_index=z_idx,
                                point_px_count=len(parsed_pts),
                                mapped_slice_index=None,
                                dicom_file=None,
                                status="unmapped",
                                reason="image_index_out_of_range",
                                slice_error_mm=err_mm,
                            )
                        )
                        continue

                    sl = slice_geom.slices[z_idx] if z_idx < len(slice_geom.slices) else None
                    expected_pos = (
                        float(z0 + z_idx * nominal_spacing)
                        if (z0 is not None and nominal_spacing is not None)
                        else None
                    )
                    matched_pos = sl.normal_pos_mm if sl is not None else None
                    slice_err = (
                        abs(expected_pos - matched_pos)
                        if (expected_pos is not None and matched_pos is not None)
                        else None
                    )

                    in_plane_err = 0.0
                    if sl is not None:
                        in_plane_err = _compute_oob_in_plane_error_mm(
                            parsed_pts,
                            rows=sl.rows,
                            cols=sl.cols,
                            ipp=sl.ipp,
                            iop=sl.iop,
                            pixel_spacing=sl.pixel_spacing,
                        )

                    drawn_voxels = 0
                    if raw_mask_arr is not None and 0 <= z_idx < raw_mask_arr.shape[0]:
                        drawn_voxels = int(np.sum(raw_mask_arr[z_idx] > 0))

                    status: AnnotationStatus = "mapped"
                    reasons_list: list[str] = []
                    if in_plane_err > 0.0:
                        status = "out_of_tolerance"
                        reasons_list.append("point_px_out_of_bounds")
                    if slice_err is not None and slice_err > effective_slice_tol:
                        status = "out_of_tolerance"
                        reasons_list.append(
                            "slice_position_error_exceeds_tolerance"
                            if not slice_geom.gaps
                            else "slice_spacing_gap"
                        )
                    if series_reasons:
                        if status == "mapped":
                            status = "geometry_mismatch"
                        reasons_list.extend(series_reasons)
                        if slice_err is None or slice_err == 0.0:
                            slice_err = slice_geom.max_gap_error_mm
                    if status == "mapped" and raw_mask_arr is not None and drawn_voxels == 0:
                        status = "unmapped"
                        reasons_list.append("zero_voxels_in_mapped_slice")
                    reason = ";".join(dict.fromkeys(reasons_list)) if reasons_list else "ok"

                    annotations.append(
                        AnnotationMappingRecord(
                            patient_id=patient_id,
                            scan_id=scan_id,
                            series_dir=str(series_dir),
                            xml_path=str(xml_path),
                            annotation_index=ann_idx,
                            roi_index=roi_idx,
                            roi_name=roi_name,
                            xml_image_index=z_idx,
                            point_px_count=len(parsed_pts),
                            mapped_slice_index=z_idx,
                            dicom_file=sl.file_path if sl is not None else None,
                            status=status,
                            reason=reason,
                            expected_slice_pos_mm=expected_pos,
                            matched_slice_pos_mm=matched_pos,
                            slice_error_mm=slice_err,
                            in_plane_error_mm=in_plane_err,
                            drawn_voxel_count=drawn_voxels,
                        )
                    )

    max_slice_err = max(
        [a.slice_error_mm for a in annotations if a.slice_error_mm is not None]
        + [slice_geom.max_gap_error_mm],
        default=0.0,
    )
    max_in_plane_err = max(
        [a.in_plane_error_mm for a in annotations if a.in_plane_error_mm is not None],
        default=0.0,
    )

    patient_record = PatientAuditRecord(
        patient_id=patient_id,
        scan_id=scan_id,
        series_dir=str(series_dir),
        xml_path=str(xml_path),
        num_slices=slice_geom.num_slices,
        nominal_slice_spacing_mm=nominal_spacing,
        slice_geometry_ok=slice_geom.passed,
        pre_resample_alignment_ok=pre_align.passed if pre_align is not None else None,
        post_resample_alignment_ok=post_align.passed if post_align is not None else None,
        total_annotations=len(annotations),
        mapped_count=sum(1 for a in annotations if a.status == "mapped"),
        unmapped_count=sum(1 for a in annotations if a.status == "unmapped"),
        out_of_tolerance_count=sum(1 for a in annotations if a.status == "out_of_tolerance"),
        geometry_mismatch_count=sum(1 for a in annotations if a.status == "geometry_mismatch"),
        parse_error_count=sum(1 for a in annotations if a.status == "parse_error"),
        max_slice_error_mm=float(max_slice_err),
        max_in_plane_error_mm=float(max_in_plane_err),
        reasons=series_reasons,
    )
    return patient_record, annotations


def run_dataset_audit(
    project_root: Path,
    *,
    out_dir: Path | None = None,
    slice_tol_mm: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit all DICOM series and XML/canonical outputs under a COCA project_root."""
    try:
        from COCA_processor import COCAProcessor
    except ImportError:
        from .COCA_processor import COCAProcessor

    proc = COCAProcessor(str(project_root))
    series_dirs = proc.discover_series()
    patient_rows: list[dict[str, Any]] = []
    ann_rows: list[dict[str, Any]] = []

    for s_dir in series_dirs:
        patient_id = proc._patient_id_from_path(s_dir, proc.dicom_root)
        xml_path = proc.xml_root / f"{patient_id}.xml"
        scan_id = proc.generate_stable_id(str(s_dir.resolve()), patient_id)
        scan_folder = proc.out_images_base / scan_id

        res_img_path = scan_folder / f"{scan_id}_img.nii.gz"
        res_seg_path = scan_folder / f"{scan_id}_seg.nii.gz"
        res_img = sitk.ReadImage(str(res_img_path)) if res_img_path.exists() else None
        res_seg = sitk.ReadImage(str(res_seg_path)) if res_seg_path.exists() else None

        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(str(s_dir))
        raw_ct = None
        raw_mask = None
        if dicom_names:
            reader.SetFileNames(dicom_names)
            raw_ct = reader.Execute()
            arr = sitk.GetArrayFromImage(raw_ct)
            mask_arr, _ = proc.parse_plist_filled(xml_path, arr.shape)
            raw_mask = sitk.GetImageFromArray(mask_arr)
            raw_mask.CopyInformation(raw_ct)

        p_rec, a_recs = audit_series(
            patient_id=patient_id,
            scan_id=scan_id,
            series_dir=s_dir,
            xml_path=xml_path,
            raw_ct=raw_ct,
            raw_mask=raw_mask,
            resampled_ct=res_img,
            resampled_mask=res_seg,
            slice_tol_mm=slice_tol_mm,
        )
        patient_rows.append(asdict(p_rec))
        ann_rows.extend(asdict(a) for a in a_recs)

    patients_df = pd.DataFrame(patient_rows)
    annotations_df = pd.DataFrame(ann_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        patients_df.to_csv(out_dir / "audit_patients.csv", index=False)
        annotations_df.to_csv(out_dir / "audit_annotations.csv", index=False)
        (out_dir / "audit_report.json").write_text(
            json.dumps(
                {
                    "patients": patient_rows,
                    "annotations": ann_rows,
                },
                indent=2,
            )
        )

    return patients_df, annotations_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit COCA gated DICOM/XML alignment.")
    parser.add_argument("--project-root", type=Path, required=True, help="Root directory of COCA project.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to write audit CSV/JSON outputs.")
    parser.add_argument("--slice-tol-mm", type=float, default=None, help="Override slice error tolerance in mm.")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.project_root / "data_canonical" / "tables" / "audit")
    patients_df, annotations_df = run_dataset_audit(
        args.project_root,
        out_dir=out_dir,
        slice_tol_mm=args.slice_tol_mm,
    )
    print(f"Audited {len(patients_df)} series, {len(annotations_df)} annotations.")
    if not patients_df.empty:
        print(patients_df[[
            "patient_id",
            "scan_id",
            "total_annotations",
            "mapped_count",
            "unmapped_count",
            "out_of_tolerance_count",
            "geometry_mismatch_count",
            "parse_error_count",
            "max_slice_error_mm",
            "max_in_plane_error_mm",
            "slice_geometry_ok",
            "pre_resample_alignment_ok",
            "post_resample_alignment_ok",
            "reasons",
        ]].to_string(index=False))
    if not annotations_df.empty:
        flagged = annotations_df[annotations_df["status"] != "mapped"]
        if not flagged.empty:
            print("\nFlagged annotations:")
            print(flagged[[
                "patient_id",
                "annotation_index",
                "roi_index",
                "xml_image_index",
                "status",
                "reason",
                "slice_error_mm",
                "in_plane_error_mm",
            ]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

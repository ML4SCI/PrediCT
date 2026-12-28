"""Shared synthetic DICOM/XML fixtures for COCA alignment and audit tests."""
from __future__ import annotations

import plistlib
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import SimpleITK as sitk

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def rotation_matrix_z_x(deg_z: float, deg_x: float) -> tuple[float, ...]:
    """Return a flattened 3x3 direction cosine matrix rotated around Z then X."""
    rz = np.deg2rad(deg_z)
    rx = np.deg2rad(deg_x)
    mz = np.array([
        [np.cos(rz), -np.sin(rz), 0.0],
        [np.sin(rz), np.cos(rz), 0.0],
        [0.0, 0.0, 1.0],
    ])
    mx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(rx), -np.sin(rx)],
        [0.0, np.sin(rx), np.cos(rx)],
    ])
    m = mx @ mz
    return tuple(float(v) for v in m.reshape(-1))


def write_synthetic_dicom_series(
    series_dir: Path,
    *,
    size_xyz: tuple[int, int, int] = (64, 64, 10),
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 3.0),
    origin_xyz: tuple[float, float, float] = (-100.0, -100.0, -50.0),
    direction_3x3: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    patient_id: str = "SYNTH_001",
    series_uid: str = "1.2.826.0.1.3680043.8.498.10001",
    study_uid: str = "1.2.826.0.1.3680043.8.498.10000",
    slice_z_offsets_mm: Sequence[float] | None = None,
    per_slice_iop: dict[int, Sequence[float]] | None = None,
    per_slice_pixel_spacing: dict[int, Sequence[float]] | None = None,
) -> list[Path]:
    """Write a synthetic CT DICOM series using SimpleITK with full geometry tags."""
    series_dir.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = size_xyz
    sx, sy, sz = spacing_xyz
    z_vec = np.array(direction_3x3[6:9], dtype=float)
    origin = np.array(origin_xyz, dtype=float)

    offsets = (
        list(slice_z_offsets_mm)
        if slice_z_offsets_mm is not None
        else [k * sz for k in range(nz)]
    )

    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    written: list[Path] = []

    for k, z_off in enumerate(offsets):
        arr_2d = np.full((ny, nx), -1000, dtype=np.int16)
        arr_2d[10:20, 12:24] = 350
        slice_img = sitk.GetImageFromArray(arr_2d)

        iop = tuple(per_slice_iop[k]) if per_slice_iop and k in per_slice_iop else direction_3x3[:6]
        ps = tuple(per_slice_pixel_spacing[k]) if per_slice_pixel_spacing and k in per_slice_pixel_spacing else (sy, sx)

        slice_img.SetSpacing((ps[1], ps[0]))
        ipp = origin + float(z_off) * z_vec

        slice_img.SetMetaData("0008|0018", f"{series_uid}.{k + 1}")
        slice_img.SetMetaData("0008|0060", "CT")
        slice_img.SetMetaData("0010|0020", patient_id)
        slice_img.SetMetaData("0018|0050", f"{sz:.8f}")
        slice_img.SetMetaData("0020|000d", study_uid)
        slice_img.SetMetaData("0020|000e", series_uid)
        slice_img.SetMetaData("0020|0011", "1")
        slice_img.SetMetaData("0020|0013", str(k + 1))
        slice_img.SetMetaData("0020|0032", "\\".join(f"{v:.8f}" for v in ipp))
        slice_img.SetMetaData("0020|0037", "\\".join(f"{v:.8f}" for v in iop))
        slice_img.SetMetaData("0028|0030", f"{ps[0]:.8f}\\{ps[1]:.8f}")

        out_path = series_dir / f"slice_{k:03d}.dcm"
        writer.SetFileName(str(out_path))
        writer.Execute(slice_img)
        written.append(out_path)

    return written


def write_synthetic_plist_xml(
    xml_path: Path,
    slice_polygons: dict[int, list[tuple[float, float]]],
    *,
    roi_name: str = "LAD",
) -> None:
    """Write a synthetic COCA plist XML file."""
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for z_idx, pts in slice_polygons.items():
        images.append({
            "ImageIndex": int(z_idx),
            "ROIs": [{
                "Name": roi_name,
                "Point_px": [f"({x:.6f}, {y:.6f})" for x, y in pts],
            }],
        })
    with open(xml_path, "wb") as f:
        plistlib.dump({"Images": images}, f)

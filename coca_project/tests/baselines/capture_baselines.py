"""Capture deterministic baseline masks & geometry from unmodified COCA_processor.py."""
from __future__ import annotations

import json
import plistlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC_DIR))
import COCA_processor  # noqa: E402


def write_synthetic_dicom_series(
    series_dir: Path,
    *,
    size_xyz: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
    origin_xyz: tuple[float, float, float],
    direction_3x3: tuple[float, ...],
    patient_id: str,
    series_uid: str,
    study_uid: str = "1.2.826.0.1.3680043.8.498.10000",
) -> None:
    series_dir.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = size_xyz
    sx, sy, sz = spacing_xyz
    z_vec = np.array(direction_3x3[6:9], dtype=float)
    origin = np.array(origin_xyz, dtype=float)

    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    iop_str = "\\".join(f"{v:.8f}" for v in direction_3x3[:6])
    ps_str = f"{sy:.8f}\\{sx:.8f}"

    for k in range(nz):
        arr_2d = np.full((ny, nx), -1000, dtype=np.int16)
        arr_2d[10:20, 12:24] = 350
        slice_img = sitk.GetImageFromArray(arr_2d)
        slice_img.SetSpacing((sx, sy))

        ipp = origin + k * sz * z_vec
        ipp_str = "\\".join(f"{v:.8f}" for v in ipp)

        slice_img.SetMetaData("0008|0018", f"{series_uid}.{k + 1}")
        slice_img.SetMetaData("0008|0060", "CT")
        slice_img.SetMetaData("0010|0020", patient_id)
        slice_img.SetMetaData("0018|0050", f"{sz:.8f}")
        slice_img.SetMetaData("0020|000d", study_uid)
        slice_img.SetMetaData("0020|000e", series_uid)
        slice_img.SetMetaData("0020|0011", "1")
        slice_img.SetMetaData("0020|0013", str(k + 1))
        slice_img.SetMetaData("0020|0032", ipp_str)
        slice_img.SetMetaData("0020|0037", iop_str)
        slice_img.SetMetaData("0028|0030", ps_str)

        writer.SetFileName(str(series_dir / f"slice_{k:03d}.dcm"))
        writer.Execute(slice_img)


def write_synthetic_plist_xml(
    xml_path: Path,
    slice_polygons: dict[int, list[tuple[float, float]]],
) -> None:
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for z_idx, pts in slice_polygons.items():
        images.append({
            "ImageIndex": int(z_idx),
            "ROIs": [{
                "Name": "LAD",
                "Point_px": [f"({x:.6f}, {y:.6f})" for x, y in pts],
            }],
        })
    with open(xml_path, "wb") as f:
        plistlib.dump({"Images": images}, f)


def rotation_matrix_z_x(deg_z: float, deg_x: float) -> tuple[float, ...]:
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
    # SimpleITK Direction is row-major 3x3 whose columns are X, Y, Z axes.
    # For IOP, X = m[:, 0], Y = m[:, 1], Z = cross(X, Y) = m[:, 2].
    return tuple(float(v) for v in m.reshape(-1))


CASES = [
    {
        "name": "axial_square",
        "patient_id": "BASE_AXIAL_SQ",
        "size_xyz": (64, 64, 10),
        "spacing_xyz": (0.5, 0.5, 3.0),
        "origin_xyz": (-100.0, -100.0, -50.0),
        "direction_3x3": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        "polygons": {
            3: [(12.0, 10.0), (23.0, 10.0), (23.0, 19.0), (12.0, 19.0)],
            5: [(14.0, 12.0), (20.0, 12.0), (20.0, 17.0), (14.0, 17.0)],
        },
    },
    {
        "name": "axial_nonsquare",
        "patient_id": "BASE_NONSQ",
        "size_xyz": (64, 48, 12),
        "spacing_xyz": (0.4, 0.6, 2.5),
        "origin_xyz": (-80.0, -60.0, -30.0),
        "direction_3x3": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        "polygons": {
            2: [(12.0, 10.0), (22.0, 10.0), (22.0, 18.0), (12.0, 18.0)],
            7: [(15.0, 11.0), (21.0, 11.0), (21.0, 16.0), (15.0, 16.0)],
        },
    },
    {
        "name": "rotated_oblique",
        "patient_id": "BASE_ROTATED",
        "size_xyz": (64, 64, 10),
        "spacing_xyz": (0.5, 0.75, 2.0),
        "origin_xyz": (-50.0, -70.0, -20.0),
        "direction_3x3": rotation_matrix_z_x(30.0, 10.0),
        "polygons": {
            1: [(12.0, 10.0), (22.0, 10.0), (22.0, 18.0), (12.0, 18.0)],
            6: [(13.0, 12.0), (19.0, 12.0), (19.0, 17.0), (13.0, 17.0)],
        },
    },
]


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    COCA_processor.USE_TOTAL_SEGMENTATOR = False

    for idx, case in enumerate(CASES):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = COCA_processor.COCAProcessor(str(root))
            s_dir = proc.dicom_root / case["patient_id"] / "study" / "series"
            xml_path = proc.xml_root / f"{case['patient_id']}.xml"

            write_synthetic_dicom_series(
                s_dir,
                size_xyz=case["size_xyz"],
                spacing_xyz=case["spacing_xyz"],
                origin_xyz=case["origin_xyz"],
                direction_3x3=case["direction_3x3"],
                patient_id=case["patient_id"],
                series_uid=f"1.2.826.0.1.3680043.8.498.200{idx}",
            )
            write_synthetic_plist_xml(xml_path, case["polygons"])

            # Load raw DICOM exactly as COCAProcessor does
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(str(s_dir))
            reader.SetFileNames(dicom_names)
            raw_img = reader.Execute()
            raw_arr = sitk.GetArrayFromImage(raw_img)
            raw_mask_arr, seg_slices = proc.parse_plist_filled(xml_path, raw_arr.shape)

            # Also run full process_all()
            proc.process_all()
            scan_id = proc.generate_stable_id(str(s_dir.resolve()), case["patient_id"])
            scan_folder = root / "data_canonical" / "images" / scan_id
            res_img = sitk.ReadImage(str(scan_folder / f"{scan_id}_img.nii.gz"))
            res_seg = sitk.ReadImage(str(scan_folder / f"{scan_id}_seg.nii.gz"))
            res_seg_arr = sitk.GetArrayFromImage(res_seg)

            np.savez_compressed(
                out_dir / f"{case['name']}.npz",
                raw_mask=raw_mask_arr,
                resampled_mask=res_seg_arr,
            )
            geom = {
                "name": case["name"],
                "patient_id": case["patient_id"],
                "seg_slices": seg_slices,
                "raw": {
                    "size": list(raw_img.GetSize()),
                    "spacing": list(raw_img.GetSpacing()),
                    "origin": list(raw_img.GetOrigin()),
                    "direction": list(raw_img.GetDirection()),
                    "voxel_sum": int(raw_mask_arr.sum()),
                },
                "resampled": {
                    "size": list(res_img.GetSize()),
                    "spacing": list(res_img.GetSpacing()),
                    "origin": list(res_img.GetOrigin()),
                    "direction": list(res_img.GetDirection()),
                    "seg_size": list(res_seg.GetSize()),
                    "seg_spacing": list(res_seg.GetSpacing()),
                    "seg_origin": list(res_seg.GetOrigin()),
                    "seg_direction": list(res_seg.GetDirection()),
                    "voxel_sum": int(res_seg_arr.sum()),
                },
            }
            (out_dir / f"{case['name']}.json").write_text(json.dumps(geom, indent=2))
            print(f"Captured baseline {case['name']}: raw_sum={geom['raw']['voxel_sum']}, res_sum={geom['resampled']['voxel_sum']}")


if __name__ == "__main__":
    main()

"""Read Kettering annotator 3D Slicer segmentations (.seg.nrrd) into our 0/1/2/3 label map.

Annotators return three named segments (see the "3D Slicer Guide — EAT Annotation" doc):
pericardial_sac (filled), epicardial_fat (fat inside the sac), paracardial_fat (fat outside it).
The sac and epi overlap by design, so Slicer stores them in separate layers. Arrays are (k, j, i),
SimpleITK order, on the grid of the reference CT read from the same DICOM series.
"""
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

SEGMENTS = ("pericardial_sac", "epicardial_fat", "paracardial_fat")


def load_dicom_series(dicom_dir: Path) -> sitk.Image:
    """Read one DICOM series folder as an HU volume (the grid annotators labelled on)."""
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(dicom_dir)))
    return reader.Execute()


def read_slicer_seg(seg_path: Path, reference: sitk.Image) -> dict[str, np.ndarray]:
    """Return {segment name: bool mask} resampled onto `reference`; segments are matched by name, not order."""
    seg = sitk.ReadImage(str(seg_path))
    meta = {k: seg.GetMetaData(k) for k in seg.GetMetaDataKeys()}
    n_layers = seg.GetNumberOfComponentsPerPixel()
    masks = {}
    i = 0
    while f"Segment{i}_Name" in meta:
        name = meta[f"Segment{i}_Name"].strip()
        layer = int(meta.get(f"Segment{i}_Layer", 0))
        value = int(meta[f"Segment{i}_LabelValue"])
        layer_img = sitk.VectorIndexSelectionCast(seg, layer) if n_layers > 1 else seg
        binary = sitk.Cast(layer_img == value, sitk.sitkUInt8)
        # Slicer may save a cropped extent; nearest-neighbour onto the CT grid by physical position
        on_ref = sitk.Resample(binary, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        masks[name] = sitk.GetArrayFromImage(on_ref).astype(bool)
        i += 1
    missing = [s for s in SEGMENTS if s not in masks]
    if missing:
        raise ValueError(f"{seg_path.name}: missing segments {missing}; found {sorted(masks)}")
    return masks


def pericardium_line(sac: np.ndarray) -> np.ndarray:
    """One-voxel in-plane contour of the filled sac, per axial slice."""
    eroded = ndimage.binary_erosion(sac, structure=ndimage.generate_binary_structure(2, 1)[None])
    return sac & ~eroded


def reconcile(masks: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Return the sac to use plus QC warnings for the two known annotator slips.

    "Allow overlap" off: the epi threshold cut its voxels out of the sac, so sac and epi are disjoint → sac ∪ epi.
    Sac edited after Step 2 without clearing epi: epi has stale voxels outside the sac → keep the drawn sac, warn.
    """
    sac, epi = masks["pericardial_sac"], masks["epicardial_fat"]
    warnings = []
    if epi.any() and not (epi & sac).any():
        warnings.append("sac and epi disjoint (Allow overlap was off): using sac ∪ epi")
        return sac | epi, warnings
    stale = int((epi & ~sac).sum())
    if stale:
        warnings.append(f"{stale} epi voxels outside the sac (sac edited after Step 2?): dropped")
    return sac, warnings


def to_label_map(masks: dict[str, np.ndarray]) -> np.ndarray:
    """0 background · 1 epicardial fat · 2 paracardial fat · 3 pericardium line (fat labels win on overlap)."""
    sac, _ = reconcile(masks)
    epi = masks["epicardial_fat"] & sac
    para = masks["paracardial_fat"] & ~sac
    label = np.zeros(sac.shape, np.uint8)
    label[pericardium_line(sac)] = 3
    label[para] = 2
    label[epi] = 1
    return label


def save_label_map(label: np.ndarray, reference: sitk.Image, out_path: Path) -> None:
    img = sitk.GetImageFromArray(label)
    img.CopyInformation(reference)
    sitk.WriteImage(img, str(out_path), useCompression=True)

"""Map COCA XML annotation points onto DICOM slices by physical geometry (#22).

``COCA_processor.py`` treated an annotation's ``ImageIndex`` as a NumPy z index, so an
annotation was skipped or drawn on the wrong slice whenever the XML numbering and the
DICOM volume ordering disagreed. This module works out where each slice actually is in
patient space, so an annotation's ``Point_mm`` can be matched to the slice whose plane
contains it, and so ``ImageIndex`` can be checked against that instead of trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

#: How far (mm) a point may sit from a slice plane and still belong to that slice.
#: Half a typical slice spacing is the natural bound; the default is generous enough
#: for 1 mm to 3 mm reconstructions without reaching across a gap.
DEFAULT_TOLERANCE_MM = 1.5


@dataclass(frozen=True)
class SliceGeometry:
    """Where each slice of a DICOM series sits in patient space."""

    positions_mm: np.ndarray  # (N,) signed distance of each slice along the normal
    order: np.ndarray  # (N,) index into the series for each sorted position
    row_cosine: np.ndarray  # (3,) direction of increasing column index
    column_cosine: np.ndarray  # (3,) direction of increasing row index
    pixel_spacing_mm: tuple[float, float]  # (row spacing, column spacing)
    origin_mm: np.ndarray  # (3,) ImagePositionPatient of the first slice in the series

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.row_cosine, self.column_cosine)

    @property
    def spacing_mm(self) -> float:
        if len(self.positions_mm) < 2:
            return 0.0
        return float(np.median(np.abs(np.diff(np.sort(self.positions_mm)))))


def _vectors(slices: Sequence[dict]) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    first = slices[0]
    row = np.asarray(first["ImageOrientationPatient"][:3], dtype=float)
    column = np.asarray(first["ImageOrientationPatient"][3:], dtype=float)
    spacing = first["PixelSpacing"]
    return row, column, (float(spacing[0]), float(spacing[1]))


def slice_geometry_from_slices(slices: Sequence[dict]) -> SliceGeometry:
    """Build the geometry from per-slice DICOM metadata.

    Each entry needs ``ImagePositionPatient`` (3 values), and the series needs one
    ``ImageOrientationPatient`` (6 values) and ``PixelSpacing`` (2 values), which are
    the same for every slice of a series.
    """
    if not slices:
        raise ValueError("a DICOM series needs at least one slice")

    row, column, spacing = _vectors(slices)
    normal = np.cross(row, column)
    norm = np.linalg.norm(normal)
    if norm == 0:
        raise ValueError("ImageOrientationPatient gives a degenerate slice orientation")
    normal = normal / norm

    positions = np.array(
        [float(np.dot(np.asarray(s["ImagePositionPatient"], dtype=float), normal))
         for s in slices]
    )
    order = np.argsort(positions, kind="stable")
    return SliceGeometry(
        positions_mm=positions[order],
        order=order,
        row_cosine=row,
        column_cosine=column,
        pixel_spacing_mm=spacing,
        origin_mm=np.asarray(slices[0]["ImagePositionPatient"], dtype=float),
    )


def slice_index_for_point(
    point_mm: Iterable[float],
    geometry: SliceGeometry,
    *,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
) -> int | None:
    """Return the series index of the slice containing ``point_mm``, or None.

    ``None`` means the point is not on any slice of this series within
    ``tolerance_mm``, so the caller should report it rather than draw it somewhere.
    """
    point = np.asarray(list(point_mm), dtype=float)
    if point.shape != (3,):
        raise ValueError(f"point_mm must have three values, got {point.shape[0]}")

    distance = point @ (geometry.normal / np.linalg.norm(geometry.normal))
    nearest = int(np.argmin(np.abs(geometry.positions_mm - distance)))
    if abs(geometry.positions_mm[nearest] - distance) > tolerance_mm:
        return None
    return int(geometry.order[nearest])


def pixel_from_point_mm(
    point_mm: Iterable[float], geometry: SliceGeometry
) -> tuple[float, float]:
    """Convert a patient-space point to (row, column) pixels on its slice."""
    point = np.asarray(list(point_mm), dtype=float)
    offset = point - geometry.origin_mm
    row_mm = float(np.dot(offset, geometry.column_cosine))
    column_mm = float(np.dot(offset, geometry.row_cosine))
    row_spacing, column_spacing = geometry.pixel_spacing_mm
    return row_mm / row_spacing, column_mm / column_spacing


def slice_geometry_from_grid(
    origin: Sequence[float],
    direction: Sequence[float],
    spacing: Sequence[float],
    size: Sequence[int],
) -> SliceGeometry:
    """Build the geometry from a SimpleITK-style image grid.

    ``direction`` is the 9-value direction matrix, ``spacing`` the three voxel sizes
    and ``size`` the three dimensions, so a volume that is already loaded needs no
    per-slice DICOM metadata.
    """
    origin = np.asarray(origin, dtype=float)
    matrix = np.asarray(direction, dtype=float).reshape(3, 3)
    spacing = np.asarray(spacing, dtype=float)
    size = np.asarray(size, dtype=int)

    row_cosine = matrix[:, 0]
    column_cosine = matrix[:, 1]
    normal = matrix[:, 2]
    positions = np.array([float(np.dot(origin + k * spacing[2] * normal, normal))
                          for k in range(int(size[2]))])
    return SliceGeometry(
        positions_mm=positions,
        order=np.arange(int(size[2])),
        row_cosine=row_cosine,
        column_cosine=column_cosine,
        pixel_spacing_mm=(float(spacing[0]), float(spacing[1])),
        origin_mm=origin,
    )


def _first_point_mm(entry: dict) -> list[float] | None:
    """The first ``Point_mm`` of an annotation entry, as three floats."""
    for roi in entry.get("ROIs", []):
        for raw in roi.get("Point_mm", []):
            parts = str(raw).replace("(", "").replace(")", "").split(",")
            if len(parts) == 3:
                try:
                    return [float(part) for part in parts]
                except ValueError:
                    continue
    return None


def resolve_annotation_slice(
    entry: dict,
    geometry: SliceGeometry | None,
    num_slices: int,
    *,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
) -> tuple[int | None, str | None]:
    """Which slice an XML annotation belongs to, and why it could not be placed.

    Returns ``(z, None)`` when the annotation maps to a slice, and ``(None, reason)``
    when it does not, so the caller can report it instead of dropping it silently.
    When a geometry is available the annotation's ``Point_mm`` decides the slice and
    the XML ``ImageIndex`` is only checked against it, because the two need not agree
    (#22).
    """
    index = entry.get("ImageIndex")
    point_mm = _first_point_mm(entry)

    if geometry is not None and point_mm is not None:
        mapped = slice_index_for_point(point_mm, geometry, tolerance_mm=tolerance_mm)
        if mapped is None:
            return None, f"Point_mm {point_mm} is not within {tolerance_mm} mm of any slice"
        if index is not None and int(index) != mapped:
            return mapped, (
                f"ImageIndex {index} points at a different slice than Point_mm {point_mm}"
            )
        return mapped, None

    if index is None:
        return None, "annotation has no ImageIndex and no Point_mm"
    z = int(index)
    if z < 0 or z >= num_slices:
        return None, f"ImageIndex {z} is outside the volume (0..{num_slices - 1})"
    return z, None

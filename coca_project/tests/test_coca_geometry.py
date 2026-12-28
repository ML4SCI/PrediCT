"""COCA XML annotations must be placed on slices by physical geometry (#22).

``COCA_processor.py`` used an annotation's ``ImageIndex`` as a NumPy z index, so an
annotation was skipped or drawn on the wrong slice whenever the XML numbering and the
DICOM ordering disagreed. These tests cover the geometry that replaces it, and the
diagnostics for annotations that cannot be placed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coca_geometry import (
    DEFAULT_TOLERANCE_MM,
    resolve_annotation_slice,
    slice_geometry_from_grid,
    slice_geometry_from_slices,
    slice_index_for_point,
)

# axial grid: 4 slices 3 mm apart, 0.5 mm in plane
ORIGIN = [0.0, 0.0, 0.0]
IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1]
SPACING = [0.5, 0.5, 3.0]


def _grid(size_z: int = 4):
    return slice_geometry_from_grid(ORIGIN, IDENTITY, SPACING, [512, 512, size_z])


def _entry(image_index, point_mm=None):
    entry = {"ImageIndex": image_index, "ROIs": []}
    if point_mm is not None:
        entry["ROIs"] = [{"Point_mm": [f"({point_mm[0]},{point_mm[1]},{point_mm[2]})"]}]
    return entry


def test_a_non_zero_image_index_maps_to_the_slice_at_that_position():
    geometry = _grid()

    z, note = resolve_annotation_slice(_entry(2, (10.0, 10.0, 6.0)), geometry, 4)

    assert (z, note) == (2, None)


def test_a_reversed_series_still_maps_by_position():
    slices = [
        {"ImagePositionPatient": [0.0, 0.0, float(z)],
         "ImageOrientationPatient": [1, 0, 0, 0, 1, 0],
         "PixelSpacing": [0.5, 0.5]}
        for z in (9.0, 6.0, 3.0, 0.0)          # newest first, as some exports are
    ]
    geometry = slice_geometry_from_slices(slices)

    z, note = resolve_annotation_slice(_entry(1, (0.0, 0.0, 6.0)), geometry, 4)

    assert note is None
    assert z == 1, "the point at 6 mm is the second entry of this series"


def test_non_contiguous_slice_positions_are_matched_by_distance():
    slices = [
        {"ImagePositionPatient": [0.0, 0.0, float(z)],
         "ImageOrientationPatient": [1, 0, 0, 0, 1, 0],
         "PixelSpacing": [0.5, 0.5]}
        for z in (0.0, 3.0, 12.0)              # a gap where 6 and 9 would be
    ]
    geometry = slice_geometry_from_slices(slices)

    assert resolve_annotation_slice(_entry(2, (0.0, 0.0, 11.6)), geometry, 3)[0] == 2
    # A point in the gap belongs to no slice and must be reported, not rounded onto one.
    z, note = resolve_annotation_slice(_entry(1, (0.0, 0.0, 7.5)), geometry, 3)
    assert z is None
    assert "not within" in note


def test_an_image_index_that_contradicts_the_point_is_reported():
    geometry = _grid()

    z, note = resolve_annotation_slice(_entry(0, (0.0, 0.0, 6.0)), geometry, 4)

    assert z == 2, "the physical position wins over the XML index"
    assert "different slice" in note


def test_an_out_of_range_index_without_a_point_is_reported():
    geometry = _grid()

    z, note = resolve_annotation_slice(_entry(9), geometry, 4)

    assert z is None
    assert "outside the volume" in note


def test_an_annotation_with_neither_index_nor_point_is_reported():
    z, note = resolve_annotation_slice({"ROIs": []}, _grid(), 4)

    assert z is None
    assert "no ImageIndex and no Point_mm" in note


def test_without_geometry_the_index_is_used_as_before():
    # The old behaviour has to stay available for callers that have no volume at hand.
    assert resolve_annotation_slice(_entry(3), None, 4) == (3, None)


def test_the_tolerance_is_the_one_the_caller_asks_for():
    geometry = _grid()

    assert slice_index_for_point([0.0, 0.0, 4.2], geometry) == 1        # 1.2 mm away
    assert slice_index_for_point([0.0, 0.0, 4.2], geometry, tolerance_mm=0.5) is None
    assert DEFAULT_TOLERANCE_MM == 1.5


def test_pixel_coordinates_come_from_the_slice_geometry():
    from coca_geometry import pixel_from_point_mm

    geometry = _grid()

    row, column = pixel_from_point_mm([1.0, 2.0, 0.0], geometry)

    assert (row, column) == pytest.approx((4.0, 2.0))


def test_the_old_index_rule_would_pick_the_wrong_slice_here():
    # The bug the issue reports, stated as a test: on this reversed series the XML
    # index 1 is the slice at 6 mm, while the annotation's Point_mm is at 0 mm.
    slices = [
        {"ImagePositionPatient": [0.0, 0.0, float(z)],
         "ImageOrientationPatient": [1, 0, 0, 0, 1, 0],
         "PixelSpacing": [0.5, 0.5]}
        for z in (9.0, 6.0, 3.0, 0.0)
    ]
    geometry = slice_geometry_from_slices(slices)
    entry = _entry(1, (0.0, 0.0, 0.0))

    old_rule = int(entry["ImageIndex"])
    new_rule, note = resolve_annotation_slice(entry, geometry, 4)

    assert old_rule == 1
    assert new_rule == 3
    assert "different slice" in note

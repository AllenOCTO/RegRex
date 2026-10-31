"""Vectorized target windows, stored metadata resolution and explicit legacy behavior."""

import numpy as np
import pytest

from regrex.data.targets.target_geometry import compute_target_windows, resolve_target_coordinates

ATTRS = {
    "sequence_length": 2048,
    "target_length": 896,
    "bin_size": 128,
    "target_alignment": "bin_grid",
    "target_mode": "central_window",
}


@pytest.mark.parametrize(
    "window,length,target,bin_size,alignment,expected",
    [
        ((1000, 2000, 0, 0), 1000, 1000, 100, "bin_grid", (1000, 2000, 0, 0)),
        ((0, 100, 400, 0), 500, 500, 100, "bin_grid", (0, 100, 400, 0)),
        ((1000, 2000, 0, 0), 1000, 200, 100, "bin_grid", (1400, 1600, 0, 0)),
        ((0, 800, 200, 0), 1000, 200, 100, "bin_grid", (200, 400, 0, 0)),
        ((10_000, 12_048, 0, 0), 2048, 896, 128, "bin_grid", (10_512, 11_408, 0, 0)),
        ((0, 1498, 550, 0), 2048, 896, 128, "bin_grid", (0, 858, 38, 0)),
        ((0, 2114, 0, 0), 2114, 500, 500, "bp_centered", (807, 1307, 0, 0)),
        ((0, 2048, 0, 0), 2048, 896, 128, "bp_centered", (576, 1472, 0, 0)),
        ((0, 10, 0, 0), 10, 3, 1, "bp_centered", (3, 6, 0, 0)),
    ],
)
def test_exact_target_windows(window, length, target, bin_size, alignment, expected):
    arrays = np.array([window]).T
    actual = compute_target_windows(*arrays, length, target, bin_size, alignment)
    np.testing.assert_array_equal(np.column_stack(actual), [expected])


def test_target_length_must_be_a_bin_multiple():
    arrays = np.array([[0, 2048, 0, 0]]).T
    with pytest.raises(ValueError, match="not divisible by bin_size"):
        compute_target_windows(*arrays, 2048, 900, 128)


def test_empty_target_windows():
    arrays = [np.array([], dtype=np.int64) for _ in range(4)]
    actual = compute_target_windows(*arrays, 2048, 896, 128)
    assert all(array.shape == (0,) and array.dtype == np.int64 for array in actual)


def test_target_windows_reject_broadcasting():
    with pytest.raises(AssertionError, match="matching"):
        compute_target_windows(np.array([0, 10]), np.array([8]), np.array([0]), np.array([0]), 8, 4, 2)


def resolve(source, selected=None, length=2048, bins=7):
    return resolve_target_coordinates(
        source, source if selected is None else selected, input_length=length, stored_bins=bins, label="test"
    )


def test_derived_targets_inherit_the_source_coordinates():
    assert resolve(ATTRS, {}) == (2048, 512, 1408, 128)


@pytest.mark.parametrize(
    "key,value", [("target_alignment", "bp_centered"), ("sequence_length", 1024), ("bin_size", 64)]
)
def test_derived_targets_cannot_change_bin_geometry(key, value):
    with pytest.raises(ValueError, match="differs from its source"):
        resolve(ATTRS, {key: value})


@pytest.mark.parametrize("key", ["sequence_length", "target_length", "bin_size"])
def test_explicit_placement_requires_complete_metadata(key):
    attrs = {name: value for name, value in ATTRS.items() if name != key}
    with pytest.raises(ValueError, match=f"positive integer {key}"):
        resolve(attrs)


@pytest.mark.parametrize("key,value", [("sequence_length", 2050), ("target_length", 768), ("bin_size", True)])
def test_inconsistent_metadata_is_rejected(key, value):
    with pytest.raises(ValueError):
        resolve({**ATTRS, key: value})


def test_legacy_placement_is_unknown_and_warned(caplog):
    attrs = {key: value for key, value in ATTRS.items() if key != "target_alignment"}
    assert resolve(attrs) is None
    assert "not verified coordinates" in caplog.text
    assert "target_alignment" not in attrs


def test_bed_region_does_not_get_invented_spatial_coordinates():
    assert resolve({"target_mode": "bed_region", "target_alignment": None}, bins=1) is None


def test_nominal_input_excludes_shift_flanks():
    assert resolve(ATTRS, length=2048) == (2048, 512, 1408, 128)
    with pytest.raises(ValueError, match="excluding flanks"):
        resolve(ATTRS, length=2054)

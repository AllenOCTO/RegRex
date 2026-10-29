"""Stored metadata resolution and explicit legacy behavior."""

import pytest

from regrex.data.targets.target_geometry import resolve_target_coordinates

ATTRS = {
    "sequence_length": 2048,
    "target_length": 896,
    "bin_size": 128,
    "target_alignment": "bin_grid",
    "target_mode": "central_window",
}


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

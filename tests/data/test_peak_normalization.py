"""Tests for CREsted-style peak normalization on scalar zarr targets."""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from regrex.data.peak_normalization import (
    PEAK_NORMALIZATION_ATTR,
    normalize_peaks,
    plot_normalization_weights,
)


@pytest.fixture
def peak_zarr(tmp_path):
    zarr_root = tmp_path / "peaks.zarr"
    species = "mouse"
    target_matrix = np.array(
        [
            [10.0, 5.0, 2.5],
            [9.0, 4.5, 2.25],
            [20.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )

    root = zarr.open_group(str(zarr_root), mode="w")
    group = root.create_group(species)
    group.attrs["celltype_names"] = ["high", "middle", "low"]
    group.create_array("target", data=target_matrix[:, None, :])

    return zarr_root, species, target_matrix


def test_normalize_peaks_preview_is_chunk_size_independent(peak_zarr):
    zarr_root, species, original = peak_zarr

    full = normalize_peaks(
        zarr_root,
        species,
        gini_std_threshold=0.0,
        top_k_percent=1.0,
        chunk_size=100,
        inplace=False,
    )
    chunked = normalize_peaks(
        zarr_root,
        species,
        gini_std_threshold=0.0,
        top_k_percent=1.0,
        chunk_size=2,
        inplace=False,
    )

    np.testing.assert_allclose(full["weights"], [1.0, 2.0, 4.0])
    np.testing.assert_allclose(chunked["weights"], full["weights"])
    np.testing.assert_allclose(chunked["top_peak_means"], [9.5, 4.75, 2.375])
    assert chunked["broad_top_peak_counts"] == [2, 2, 2]
    target = zarr.open_group(str(zarr_root), mode="r")[species]["target"]
    np.testing.assert_array_equal(target[:, 0, :], original)
    assert PEAK_NORMALIZATION_ATTR not in target.attrs


def test_normalize_peaks_scales_targets_and_records_metadata(peak_zarr):
    zarr_root, species, original = peak_zarr

    metadata = normalize_peaks(
        zarr_root,
        species,
        gini_std_threshold=0.0,
        top_k_percent=1.0,
        chunk_size=2,
    )

    target = zarr.open_group(str(zarr_root), mode="r")[species]["target"]
    np.testing.assert_allclose(target[:, 0, :], original * np.array([1.0, 2.0, 4.0]))
    assert metadata["status"] == "complete"
    assert metadata["celltype_names"] == ["high", "middle", "low"]
    assert "crested_reference_version" not in metadata
    assert "algorithm" not in metadata
    assert "implementation" not in metadata
    assert "fingerprint" not in metadata
    assert target.attrs[PEAK_NORMALIZATION_ATTR] == metadata

    with pytest.raises(ValueError, match="already exists"):
        normalize_peaks(zarr_root, species, gini_std_threshold=0.0, top_k_percent=1.0)


def test_plot_normalization_weights_renders_from_zarr_metadata(peak_zarr, tmp_path):
    zarr_root, species, _ = peak_zarr
    normalize_peaks(zarr_root, species, gini_std_threshold=0.0, top_k_percent=1.0)

    output_path = tmp_path / "plots" / "weights.png"
    result = plot_normalization_weights(zarr_root, species, output_path, dpi=72)

    assert result == output_path
    assert output_path.stat().st_size > 0


def test_invalid_selection_fails_before_mutation(peak_zarr):
    zarr_root, species, original = peak_zarr

    with pytest.raises(ValueError, match="selects no peaks"):
        normalize_peaks(
            zarr_root,
            species,
            gini_std_threshold=0.0,
            top_k_percent=0.1,
        )

    target = zarr.open_group(str(zarr_root), mode="r")[species]["target"]
    np.testing.assert_array_equal(target[:, 0, :], original)
    assert PEAK_NORMALIZATION_ATTR not in target.attrs


def test_normalize_peaks_rejects_multibin_target(tmp_path):
    zarr_root = tmp_path / "multibin.zarr"
    root = zarr.open_group(str(zarr_root), mode="w")
    group = root.create_group("mouse")
    group.create_array("target", data=np.ones((4, 2, 3), dtype=np.float32))

    with pytest.raises(ValueError, match=r"requires scalar targets.*\(N, 1, C\)"):
        normalize_peaks(zarr_root, "mouse", top_k_percent=1.0)

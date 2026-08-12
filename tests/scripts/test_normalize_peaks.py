"""Tests for the peak-normalization script workflow."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import zarr

_SCRIPT = Path(__file__).parents[2] / "scripts" / "normalize_peaks.py"
_SPEC = importlib.util.spec_from_file_location("normalize_peaks_script", _SCRIPT)
normalization_script = importlib.util.module_from_spec(_SPEC)
sys.modules["normalize_peaks_script"] = normalization_script
_SPEC.loader.exec_module(normalization_script)


def test_run_normalizes_target_and_writes_plot(tmp_path):
    zarr_root = tmp_path / "peaks.zarr"
    matrix = np.array(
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
    group = root.create_group("mouse")
    group.attrs["celltype_names"] = ["high", "middle", "low"]
    group.create_array("target", data=matrix[:, None, :])

    plot_dir = tmp_path / "plots"
    plots = normalization_script.run(
        {
            "zarr_root": str(zarr_root),
            "species": ["mouse"],
            "gini_std_threshold": 0.0,
            "top_k_percent": 1.0,
            "chunk_size": 2,
            "plot": {"enabled": True, "output_dir": str(plot_dir), "dpi": 72},
        }
    )

    np.testing.assert_allclose(group["target"][:, 0, :], matrix * np.array([1.0, 2.0, 4.0]))
    assert plots == [plot_dir / "mouse_peak_normalization_weights.png"]
    assert plots[0].stat().st_size > 0

"""Isolated regression coverage for target statistics and plotting preparation."""

import runpy
from pathlib import Path
from unittest.mock import Mock, call

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import zarr

import regrex.plotting as plotting
from regrex.data.storage import annotation_storage

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "viz_targets.py"


@pytest.mark.parametrize(
    ("regions", "bins"),
    [(3, 2), (10000, 1), (10001, 1)],
    ids=["flatten-without-sampling", "sampling-boundary", "sample-over-limit"],
)
def test_viz_targets_preserves_statistics_and_plot_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regions: int, bins: int
) -> None:
    """Keep full-data statistics, per-track sampling, and ordered plot inputs unchanged."""
    count = regions * bins
    values = np.arange(count, dtype=np.float64)
    tracks = [values, -2 * values[::-1]]
    targets = np.stack(tracks, axis=-1).reshape(regions, bins, 2)
    # Deliberately nonalphabetical names distinguish annotation order from numeric labels.
    names = ["Zeta", "Alpha"]
    open_dataset = Mock(return_value={"Homo_sapiens": {"target": targets}})
    annotation = Mock()
    annotation.read.return_value = pd.DataFrame({"track_id": names})
    resolve = Mock(return_value=annotation)
    # A reversed tail makes both the selected subset and its ordering observable.
    choice = Mock(side_effect=lambda data, size, replace: data[-size:][::-1].copy())
    plot_distributions = Mock(return_value=Mock(axes=[Mock()]))
    savefig = Mock()
    show = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(zarr, "open", open_dataset)
    monkeypatch.setattr(annotation_storage, "resolve", resolve)
    monkeypatch.setattr(np.random, "choice", choice)
    monkeypatch.setattr(plotting, "plot_distributions", plot_distributions)
    monkeypatch.setattr(plt, "tight_layout", Mock())
    monkeypatch.setattr(plt, "savefig", savefig)
    monkeypatch.setattr(plt, "show", show)

    runpy.run_path(str(SCRIPT_PATH), run_name="__main__")

    open_dataset.assert_called_once()
    dataset_path = open_dataset.call_args.args[0]
    open_dataset.assert_called_once_with(dataset_path, mode="r")
    resolve.assert_called_once_with(dataset_path, "Homo_sapiens", "tracks")
    annotation.read.assert_called_once_with()

    # Closed-form expectations for equally spaced values avoid duplicating the script's reductions.
    span = count - 1
    expected_stats = pd.DataFrame(
        {
            "cell_type_idx": [0, 1],
            "min": [0.0, -2.0 * span],
            "max": [float(span), 0.0],
            "mean": [span / 2, -float(span)],
            "median": [span / 2, -float(span)],
            "q25": [0.25 * span, -1.5 * span],
            "q75": [0.75 * span, -0.5 * span],
            "q95": [0.95 * span, -0.1 * span],
            "q99": [0.99 * span, -0.02 * span],
            "std": [np.sqrt((count**2 - 1) / 12), 2 * np.sqrt((count**2 - 1) / 12)],
            "n_zeros": [1, 1],
            "n_nonzeros": [span, span],
            "cell_type_name": names,
        }
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "celltype_statistics.csv"), expected_stats, rtol=1e-12, atol=1e-12
    )

    if count > 10000:
        assert choice.call_count == 2
        for recorded, original in zip(choice.call_args_list, tracks, strict=True):
            assert len(recorded.args) == 1
            np.testing.assert_array_equal(recorded.args[0], original)
            assert recorded.kwargs == {"size": 10000, "replace": False}
        prepared = [track[-10000:][::-1] for track in tracks]
    else:
        choice.assert_not_called()
        prepared = tracks

    assert plot_distributions.call_count == 2
    for recorded, kind in zip(plot_distributions.call_args_list, ["box", "violin"], strict=True):
        assert len(recorded.args) == 2
        arrays, labels = recorded.args
        assert labels == ["1", "2"]
        assert len(arrays) == 2
        for actual, expected in zip(arrays, prepared, strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert recorded.kwargs["kind"] == kind
        assert recorded.kwargs["colors"] == [plotting.SIGNAL_COLORS["predicted"]] * 2
    assert plot_distributions.call_args_list[0].kwargs["showfliers"] is False
    assert plot_distributions.call_args_list[1].kwargs["showmeans"] is True
    assert plot_distributions.call_args_list[1].kwargs["showmedians"] is True
    assert savefig.call_args_list == [
        call("celltype_boxplots.png", dpi=150, bbox_inches="tight"),
        call("celltype_violinplots.png", dpi=150, bbox_inches="tight"),
    ]
    assert show.call_count == 2
    assert {path.name for path in tmp_path.iterdir()} == {"celltype_statistics.csv"}

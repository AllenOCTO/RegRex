"""Heatmaps: colour scales, missing cells, annotations and tick limits."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from regrex.plotting import PlotBudgetWarning, plot_heatmap
from regrex.plotting.heatmaps import MISSING_COLOR


def test_diverging_heatmap_is_symmetric_and_greys_missing_cells():
    values = np.array([[0.8, -0.2], [np.nan, 0.1]])
    fig = plot_heatmap(values, row_labels=["r1", "r2"], col_labels=["c1", "c2"], kind="diverging", annotate=True)
    ax = fig.axes[0]
    image = ax.images[0]
    assert image.get_clim() == (-0.8, 0.8)
    assert image.cmap.get_bad()[:3] == pytest.approx(plt.matplotlib.colors.to_rgb(MISSING_COLOR))
    assert sorted(t.get_text() for t in ax.texts) == ["-0.20", "0.10", "0.80"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["r1", "r2"]
    assert fig.axes[1].get_ylabel() == ""  # colorbar present with empty label
    plt.close(fig)


def test_sequential_heatmap_uses_data_range_and_hides_dense_ticks():
    values = np.arange(12.0).reshape(3, 4)
    fig = plot_heatmap(
        values, col_labels=list("abcd"), row_labels=list("xyz"), max_tick_labels=3, colorbar=False, vmin=0, vmax=11
    )
    ax = fig.axes[0]
    assert ax.images[0].get_clim() == (0, 11)
    assert list(ax.get_xticks()) == []  # 4 columns exceed the limit
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y", "z"]
    assert len(fig.axes) == 1
    plt.close(fig)


def test_heatmap_validates_inputs_and_warns_on_budget():
    with pytest.raises(ValueError, match="shape"):
        plot_heatmap(np.zeros(3))
    with pytest.raises(ValueError, match="row_labels"):
        plot_heatmap(np.zeros((2, 2)), row_labels=["a"])
    with pytest.raises(ValueError, match="kind"):
        plot_heatmap(np.zeros((2, 2)), kind="rainbow")
    with pytest.warns(PlotBudgetWarning):
        fig = plot_heatmap(np.zeros((4, 4)), max_cells=4)
    plt.close(fig)
    outer, ax = plt.subplots()
    assert plot_heatmap(np.zeros((2, 2)), ax=ax) is outer
    plt.close(outer)

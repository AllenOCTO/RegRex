"""Measured-vs-predicted scatter: metrics on exactly the drawn points."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

from regrex.plotting import SIGNAL_COLORS, PlotBudgetWarning, paired_metrics, plot_measured_predicted


@pytest.fixture()
def pairs():
    rng = np.random.default_rng(11)
    measured = rng.normal(size=40)
    predicted = 0.5 * measured + rng.normal(scale=0.3, size=40)
    measured[3] = np.nan
    predicted[7] = np.inf
    return measured, predicted


def test_paired_metrics_use_finite_pairs_only(pairs):
    measured, predicted = pairs
    result = paired_metrics(measured, predicted)
    keep = np.isfinite(measured) & np.isfinite(predicted)
    assert result["n"] == 38
    assert result["pearson"] == pytest.approx(stats.pearsonr(measured[keep], predicted[keep]).statistic)
    assert result["spearman"] == pytest.approx(stats.spearmanr(measured[keep], predicted[keep]).statistic)


def test_paired_metrics_handle_constant_and_bad_input():
    assert np.isnan(paired_metrics(np.ones(5), np.arange(5.0))["pearson"])
    with pytest.raises(ValueError, match="same shape"):
        paired_metrics(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="unknown metric"):
        paired_metrics(np.arange(3.0), np.arange(3.0), metrics=("kendall",))


def test_scatter_draws_finite_points_highlights_and_annotation(pairs):
    measured, predicted = pairs
    highlight = np.zeros(40, dtype=bool)
    highlight[:10] = True
    fig = plot_measured_predicted(
        measured,
        predicted,
        highlight=highlight,
        highlight_label="sig",
        base_label="rest",
        zero_lines=True,
        metrics=("pearson", "spearman"),
    )
    ax = fig.axes[0]
    base, top = ax.collections
    assert len(base.get_offsets()) + len(top.get_offsets()) == 38
    assert len(top.get_offsets()) == 8  # indices 3 and 7 were non-finite; both were highlighted
    assert tuple(top.get_facecolor()[0][:3]) == pytest.approx(plt.matplotlib.colors.to_rgb(SIGNAL_COLORS["highlight"]))
    text = ax.texts[0].get_text()
    assert text.startswith("n = 38, r = ") and "ρ = " in text
    assert len([line for line in ax.lines if line.get_linestyle() == "--"]) == 1  # identity
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["rest", "sig", "y = x"]
    plt.close(fig)


def test_scatter_validates_and_warns(pairs):
    measured, predicted = pairs
    with pytest.raises(ValueError, match="highlight"):
        plot_measured_predicted(measured, predicted, highlight=np.ones(3, dtype=bool))
    with pytest.warns(PlotBudgetWarning):
        fig = plot_measured_predicted(measured, predicted, max_points=5)
    plt.close(fig)
    outer, ax = plt.subplots()
    assert plot_measured_predicted(measured, predicted, ax=ax, identity=False) is outer
    assert not [line for line in ax.lines if line.get_linestyle() == "--"]
    assert ax.get_legend() is None  # nothing drawn is worth naming
    plt.close(outer)


def test_scatter_density_bins_replace_markers(pairs):
    measured, predicted = pairs
    fig = plot_measured_predicted(measured, predicted, density=8, max_points=5)  # no budget warning for bins
    ax = fig.axes[0]
    (hexagons,) = ax.collections
    assert hexagons.get_array().sum() == 38  # every finite pair lands in exactly one hexagon
    assert len(hexagons.get_offsets()) < 38
    assert ax.texts[0].get_text().startswith("n = 38")
    assert fig.axes[1].get_ylabel() == "Points per hexagon (log scale)"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["y = x"]  # the diagonal names itself
    plt.close(fig)
    for bad in (0, 1, True, 2.5):
        with pytest.raises(ValueError, match="density must be an integer grid size of at least 2"):
            plot_measured_predicted(measured, predicted, density=bad)
    with pytest.raises(ValueError, match="highlight or density, not both"):
        plot_measured_predicted(measured, predicted, density=8, highlight=np.ones(40, dtype=bool))

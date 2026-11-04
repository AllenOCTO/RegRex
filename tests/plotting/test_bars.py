"""Grouped and signed bars."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from regrex.plotting import CATEGORY_COLORS, SIGNAL_COLORS, plot_grouped_bars, plot_signed_bars


def test_grouped_bars_place_series_in_fixed_colours_with_gaps_for_missing():
    frame = pd.DataFrame({"m1": [0.2, 0.5], "m2": [0.9, np.nan]}, index=["astro", "vip"])
    fig = plot_grouped_bars(frame, ylabel="acc", reference=0.5, reference_label="mean")
    ax = fig.axes[0]
    heights = [p.get_height() for p in ax.patches]
    assert heights[:2] == [0.2, 0.5] and heights[2] == 0.9 and np.isnan(heights[3])
    assert [to_hex(p.get_facecolor()) for p in ax.patches][::2] == [CATEGORY_COLORS[0], CATEGORY_COLORS[1]]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["astro", "vip"]
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ["m1", "m2", "mean"]
    plt.close(fig)


def test_grouped_bars_accept_a_series_and_reject_empty_or_mismatched_colours():
    fig = plot_grouped_bars(pd.Series([1.0, 2.0], index=["a", "b"], name="r"))
    assert fig.axes[0].get_legend() is None
    plt.close(fig)
    with pytest.raises(ValueError, match="at least one"):
        plot_grouped_bars(pd.DataFrame())
    with pytest.raises(ValueError, match="colors"):
        plot_grouped_bars(pd.DataFrame({"a": [1.0]}), colors=["#000", "#fff"])


def test_signed_bars_colour_by_sign_and_support_horizontal_categories():
    values = np.array([1.5, -0.5, 0.0])
    fig = plot_signed_bars(values, ["x", "y", "z"], horizontal=True, value_label="effect")
    ax = fig.axes[0]
    widths = [p.get_width() for p in ax.patches]
    np.testing.assert_allclose(widths, values)
    colours = [to_hex(p.get_facecolor()) for p in ax.patches]
    assert colours == [SIGNAL_COLORS["positive"], SIGNAL_COLORS["negative"], SIGNAL_COLORS["positive"]]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y", "z"]
    assert ax.yaxis_inverted() and ax.get_xlabel() == "effect"
    plt.close(fig)


def test_signed_bars_positional_with_single_colour():
    x = np.array([-3, -2, -1, 0, 1])
    fig = plot_signed_bars(np.array([1, -1, 2, -2, 0.5]), x=x, color="#123456", axis_label="pos")
    ax = fig.axes[0]
    centres = [p.get_x() + p.get_width() / 2 for p in ax.patches]
    np.testing.assert_allclose(centres, x)
    assert {to_hex(p.get_facecolor()) for p in ax.patches} == {"#123456"}
    assert ax.get_xlim() == (-3.5, 1.5)
    plt.close(fig)


def test_signed_bars_validate_inputs():
    with pytest.raises(ValueError, match="labels"):
        plot_signed_bars(np.ones(3), ["a"])
    with pytest.raises(ValueError, match="x must"):
        plot_signed_bars(np.ones(3), x=np.ones(2))
    with pytest.raises(ValueError, match="either labels"):
        plot_signed_bars(np.ones(2), ["a", "b"], x=np.arange(2))

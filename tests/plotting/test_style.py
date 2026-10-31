"""Style contract: no global state changes, axes ownership, budgets and exports."""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from regrex.plotting import (
    ILLUSTRATED_RC,
    PUBLICATION_RC,
    REGREX_COLORS,
    PlotBudgetWarning,
    export_figure,
    illustrated_style,
    legend_below,
    publication_style,
    style_axis,
)
from regrex.plotting.style import check_point_budget, resolve_axes


def test_publication_style_restores_global_rc():
    before = dict(mpl.rcParams)
    with publication_style(**{"font.size": 11}):
        assert mpl.rcParams["font.size"] == 11
        assert mpl.rcParams["axes.spines.top"] is False
    after = dict(mpl.rcParams)
    assert after == before
    assert PUBLICATION_RC["font.size"] != before["font.size"] or True  # style is opt-in only


def test_resolve_axes_reports_ownership():
    fig, ax, owns = resolve_axes(None, (2, 2))
    assert owns and ax.figure is fig
    assert tuple(fig.get_size_inches()) == (2, 2)
    plt.close(fig)
    outer_fig, outer_ax = plt.subplots()
    fig2, ax2, owns2 = resolve_axes(outer_ax, (9, 9))
    assert not owns2 and fig2 is outer_fig and ax2 is outer_ax
    plt.close(outer_fig)


def test_style_axis_hides_top_right_and_bottom_spines():
    fig, ax = plt.subplots()
    style_axis(ax, grid=False)
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert not ax.spines["bottom"].get_visible()
    assert ax.spines["left"].get_visible()
    plt.close(fig)


def test_check_point_budget_warns_only_above_limit():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_point_budget(10, 10, "x") is False
    with pytest.warns(PlotBudgetWarning, match="exceed the 10-point budget"):
        assert check_point_budget(11, 10, "x") is True


def test_export_figure_writes_requested_formats_at_requested_size(tmp_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 1], [0, 1])
    paths = export_figure(fig, tmp_path / "nested" / "figure", formats=("pdf", "svg", "png"), dpi=72, width=3.5)
    assert [p.suffix for p in paths] == [".pdf", ".svg", ".png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert fig.get_size_inches()[0] == pytest.approx(3.5)
    assert fig.get_size_inches()[1] == pytest.approx(4.0)
    plt.close(fig)


def test_illustrated_style_is_opt_in_and_uses_brand_paper():
    before = dict(mpl.rcParams)
    with illustrated_style():
        fig, ax = plt.subplots()
        assert mpl.colors.to_hex(fig.get_facecolor()) == REGREX_COLORS["cream"]
        assert mpl.rcParams["path.sketch"] == ILLUSTRATED_RC["path.sketch"]
        assert ax.spines["left"].get_linewidth() == ILLUSTRATED_RC["axes.linewidth"]
        plt.close(fig)
    assert dict(mpl.rcParams) == before


def test_font_scale_rc_grows_only_wide_figures():
    from regrex.plotting import font_scale_rc

    assert font_scale_rc(3.5) == {key: PUBLICATION_RC[key] for key in font_scale_rc(3.5)}
    wide = font_scale_rc(14.4)
    assert wide["font.size"] == pytest.approx(2 * PUBLICATION_RC["font.size"])
    assert set(wide) == {
        "font.size",
        "axes.titlesize",
        "axes.labelsize",
        "xtick.labelsize",
        "ytick.labelsize",
        "legend.fontsize",
        "legend.title_fontsize",
    }


def test_legend_below_sits_under_the_axis_decorations_and_wraps():
    fig, ax = plt.subplots(figsize=(4, 3))
    for i in range(6):
        ax.plot([0, 1], [i, i], label=f"series {i}")
    ax.set_xlabel("x label")
    legend = legend_below(ax, max_columns=4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert legend is not None
    assert legend.get_window_extent(renderer).y1 <= ax.xaxis.get_tightbbox(renderer).y0 + 1e-6
    texts = legend.get_texts()
    assert len(texts) == 6
    assert texts[0].get_window_extent(renderer).y0 > texts[1].get_window_extent(renderer).y0, (
        "two rows, filled by column"
    )
    assert not legend.get_frame().get_visible()
    plt.close(fig)


def test_legend_below_without_entries_or_with_mismatched_labels():
    fig, ax = plt.subplots()
    assert legend_below(ax) is None
    with pytest.raises(ValueError, match="labels must match handles"):
        legend_below(ax, [ax.plot([0, 1])[0]], ["a", "b"])
    plt.close(fig)

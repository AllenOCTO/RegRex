"""Style contract: no global state changes, axes ownership, budgets and exports."""

import contextlib
import re
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.font_manager import FontProperties, findfont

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


@pytest.mark.parametrize("ambient", ["default", "publication_style", "style_use"])
def test_export_keeps_the_requested_canvas(tmp_path, ambient):
    """3.5 x 2.5 in at 72 dpi is 252 x 180 whatever ``savefig.bbox`` the surrounding style sets."""
    from PIL import Image

    with mpl.rc_context():
        if ambient == "style_use":
            plt.style.use(PUBLICATION_RC)
        with publication_style() if ambient == "publication_style" else contextlib.nullcontext():
            ambient_bbox = mpl.rcParams["savefig.bbox"]
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1], label="trend")
            ax.set_xlabel("a long x label that must fit inside the canvas")
            legend_below(ax)
            png, pdf = export_figure(fig, tmp_path / "fig", formats=("png", "pdf"), dpi=72, width=3.5, height=2.5)
            assert mpl.rcParams["savefig.bbox"] == ambient_bbox  # the surrounding settings are untouched
            assert Image.open(png).size == (252, 180)
            media_box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", pdf.read_bytes())
            assert media_box and (float(media_box.group(1)), float(media_box.group(2))) == (252.0, 180.0)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for box in (ax.get_legend().get_window_extent(renderer), ax.xaxis.label.get_window_extent(renderer)):
                assert box.y0 >= 0 and box.x0 >= 0 and box.x1 <= fig.bbox.width  # inside, not cropped away
            plt.close(fig)
    assert mpl.rcParams["savefig.bbox"] is None  # back to the matplotlib default after the test's own context


def test_legend_below_wraps_long_labels_inside_the_figure():
    labels = [
        f"experiments/2026-10/very_long_run_name_{name}/checkpoints/best (n=200) (AUC = 0.50)"
        for name in ("alpha", "beta")
    ]
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    for label in labels:
        ax.plot([0, 1], [0, 1], label=label)
    ax.set_xlabel("False positive rate")
    legend = legend_below(ax, max_columns=3)
    fig.tight_layout()
    fig.set_dpi(300)  # export resolution
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0
    texts = [text.get_text() for text in legend.get_texts()]
    assert ["".join(text.split()) for text in texts] == ["".join(label.split()) for label in labels]  # nothing lost
    assert all("\n" in text for text in texts)
    plt.close(fig)


def test_legend_below_wraps_to_the_figure_width():
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    for name in ["V1_human_DCNN_2048 (AUC=1.000, n=4)", "V1_mouse_DCNN_2048 (AUC=1.000, n=4)", "chance"]:
        ax.plot([0, 1], [0, 1], label=name)
    legend = legend_below(ax, max_columns=3)
    fig.tight_layout()
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    assert legend._ncols < 3
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0
    plt.close(fig)


def test_styled_helpers_keep_the_style_while_drawing_and_honour_caller_overrides():
    from regrex.plotting import plot_heatmap

    fig = plot_heatmap(np.arange(6.0).reshape(2, 3), annotate=True, colorbar=True)
    annotation = fig.axes[0].texts[0]
    assert annotation.get_fontsize() == PUBLICATION_RC["xtick.labelsize"]
    assert fig.axes[1].yaxis.get_ticklabels()[0].get_fontsize() == PUBLICATION_RC["ytick.labelsize"]
    assert fig.axes[0].xaxis.label.get_fontsize() == PUBLICATION_RC["axes.labelsize"]
    plt.close(fig)
    with publication_style(**{"axes.labelsize": 16, "xtick.labelsize": 12}):
        fig = plot_heatmap(np.arange(6.0).reshape(2, 3), annotate=True, xlabel="x")
    assert fig.axes[0].xaxis.label.get_fontsize() == 16  # the caller's override is not reset
    assert fig.axes[0].texts[0].get_fontsize() == 12
    plt.close(fig)
    fig, ax = plt.subplots()  # caller-owned axes keep the caller's rc
    plot_heatmap(np.arange(6.0).reshape(2, 3), ax=ax, xlabel="x")
    assert (
        ax.xaxis.label.get_fontsize() == mpl.rcParams["axes.labelsize"]
        or ax.xaxis.label.get_fontsize()
        == mpl.font_manager.FontProperties(size=mpl.rcParams["axes.labelsize"]).get_size_in_points()
    )
    plt.close(fig)


def test_styled_text_keeps_the_resolved_font_when_drawn_outside_the_style():
    """Layout under the style and export after it must use the same font, or wrapped labels clip."""
    from regrex.plotting import plot_roc

    labels = [f"experiments/2026-10/very_long_run_name_{name}/checkpoints/best (n=200)" for name in ("alpha", "beta")]
    rng = np.random.default_rng(0)
    curves = {label: (rng.integers(0, 2, 200), rng.random(200)) for label in labels}
    with mpl.rc_context({"font.sans-serif": ["DejaVu Serif"]}):  # a machine whose default sans-serif differs
        fig = plot_roc(curves, title="held-out")  # styled helper: fonts resolved under PUBLICATION_RC
        fig.set_dpi(300)  # export resolution, drawn outside the style like a writer's savefig
        fig.canvas.draw()
        legend = fig.axes[0].get_legend()
        texts = [*legend.get_texts(), fig.axes[0].title, fig.axes[0].xaxis.label, *fig.axes[0].get_xticklabels()]
        families = {tuple(text.get_fontfamily()) for text in texts}
        assert len(families) == 1, families  # every text resolved to the same concrete family under the style
        (family,) = families.pop()
        assert family != "sans-serif" and family in PUBLICATION_RC["font.sans-serif"], (
            family
        )  # installed, not the alias
        assert findfont(FontProperties(family=family), fallback_to_default=False)  # and still resolvable outside it
        box = legend.get_window_extent(fig.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0
    plt.close(fig)


def test_documented_composition_exports_with_labels_and_legend_inside(tmp_path, caplog):
    """The `docs/api/plotting.md` two-panel composition on caller-owned axes, with its tight_layout call."""
    from PIL import Image

    from regrex.plotting import plot_contribution_scores, plot_measured_predicted

    rng = np.random.default_rng(1)
    start, tss, length = 1000, 1080, 161
    scores = rng.normal(0, 1, size=(length, 4))
    sequence = rng.integers(0, 4, size=length)
    measured = rng.normal(0, 1, size=120)
    predicted = 0.5 * measured + rng.normal(0, 0.5, size=120)
    significant = np.abs(measured) > 1.2

    def compose():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [2, 1]})
        plot_contribution_scores(
            scores, sequence, ax=axes[0], start=start, origin=tss, strand="-", mark=tss, tick_step=25
        )
        plot_measured_predicted(measured, predicted, ax=axes[1], highlight=significant, highlight_label="P < 1e-5")
        return fig, axes

    with publication_style():
        fig, axes = compose()
        fig.tight_layout()
        with caplog.at_level("WARNING", logger="regrex.plotting.style"):
            (png,) = export_figure(fig, tmp_path / "figure_2", formats=("png",), dpi=100)
        assert not caplog.records, [record.message for record in caplog.records]
        assert Image.open(png).size == (720, 240)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in (axes[1].get_legend(), axes[0].xaxis.label, axes[1].xaxis.label, *axes[1].get_xticklabels()):
            box = artist.get_window_extent(renderer)
            assert box.y0 >= 0 and box.x0 >= 0 and box.x1 <= fig.bbox.width, artist
        plt.close(fig)

        fig, _ = compose()  # without the documented layout call the overflow is reported, not silent
        with caplog.at_level("WARNING", logger="regrex.plotting.style"):
            export_figure(fig, tmp_path / "figure_2_unlaid", formats=("png",), dpi=100)
        assert any("outside" in record.message or "cut off" in record.message for record in caplog.records)
        plt.close(fig)

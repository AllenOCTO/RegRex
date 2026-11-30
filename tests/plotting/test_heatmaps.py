"""Heatmaps: colour scales, missing cells, annotations, ticks and column spans."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from regrex.plotting import PlotBudgetWarning, plot_heatmap
from regrex.plotting.heatmaps import MISSING_COLOR


@pytest.fixture(autouse=True)
def close_created_figures():
    """Close figures even when a validation or geometry assertion fails."""
    existing = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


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


@pytest.mark.parametrize(
    ("groups", "centres", "separators"),
    [
        ([("zeta", 0, 2), ("alpha", 2, 5), ("middle", 5, 8)], [0.5, 3, 6], [1.5, 4.5]),
        ([("zeta", 1, 3), ("alpha", 5, 7)], [1.5, 5.5], [0.5, 2.5, 4.5, 6.5]),
        ([("all", 0, 8)], [3.5], []),
        ([("single", 3, 4)], [3], [2.5, 3.5]),
        ([("numpy", np.int64(0), np.int32(3)), ("last", np.int32(3), np.int64(8))], [1, 5], [2.5]),
    ],
    ids=["adjacent-deduplicated", "gaps-and-uncovered-ends", "whole-matrix", "one-column", "numpy-integers"],
)
def test_column_groups_draw_half_open_boundaries_and_centres_without_reordering(groups, centres, separators):
    values = np.array([[8, 3, 6, 1, 7, 2, 5, 4], [80, 30, 60, 10, 70, 20, 50, 40]])
    original = values.copy()
    columns = list("hcfagbde")
    fig = plot_heatmap(values, col_labels=columns, column_groups=groups, colorbar=False)
    ax = fig.axes[0]
    np.testing.assert_array_equal(ax.images[0].get_array(), original)
    np.testing.assert_array_equal(values, original)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == columns
    assert len(ax.child_axes) == 1
    top = ax.child_axes[0]
    np.testing.assert_allclose(top.get_xticks(), centres)
    assert [tick.get_text() for tick in top.get_xticklabels()] == [group[0] for group in groups]
    assert [tick.get_rotation() for tick in top.get_xticklabels()] == [90] * len(groups)
    assert len(ax.lines) == len(separators)
    for line, boundary in zip(ax.lines, separators, strict=True):
        np.testing.assert_allclose(line.get_xdata(), [boundary, boundary])
        np.testing.assert_allclose(line.get_ydata(), [0, 1])
        assert mpl.colors.to_hex(line.get_color()) == "#ffffff"
        # Separators span the axes height, not the range of matrix row centres.
        endpoints = line.get_transform().transform(line.get_xydata())
        np.testing.assert_allclose(endpoints[:, 1], [ax.bbox.y0, ax.bbox.y1])
    fig.canvas.draw()
    np.testing.assert_allclose(top.get_xlim(), ax.get_xlim())
    assert top.bbox.y0 == pytest.approx(ax.bbox.y1)


@pytest.mark.parametrize(
    "groups",
    [
        [("negative", -1, 2)],
        [("past-end", 0, 9)],
        [("outside", 8, 9)],
        [("empty", 2, 2)],
        [("reversed", 4, 2)],
        [("first", 0, 4), ("overlap", 3, 6)],
        [("late", 5, 8), ("early", 0, 2)],
        [("fractional-start", 0.5, 2)],
        [("fractional-end", 0, 2.5)],
        [("integral-float", 0.0, 2.0)],
        [("bool-start", False, 2)],
        [("bool-end", 0, True)],
        [("numpy-bool-start", np.bool_(False), 2)],
        [("numpy-bool-end", 0, np.bool_(True))],
        [("missing-end", 0)],
        [("extra", 0, 2, 3)],
        [()],
    ],
)
def test_invalid_column_spans_are_rejected_not_sorted_or_coerced(groups):
    with pytest.raises(ValueError, match="column_groups"):
        plot_heatmap(np.zeros((2, 8)), column_groups=groups)


@pytest.mark.parametrize("grouping", [None, [], ()])
def test_empty_or_omitted_column_groups_preserve_the_ungrouped_plot(grouping):
    values = np.array([[3.0, 1.0, np.nan], [5.0, 4.0, 2.0]])
    options = {"col_labels": list("cab"), "row_labels": ["second", "first"], "annotate": True}
    baseline = plot_heatmap(values, **options)
    grouped = plot_heatmap(values, column_groups=grouping, group_xlabel="unused", **options)
    baseline.canvas.draw()
    grouped.canvas.draw()
    assert len(grouped.axes) == len(baseline.axes) == 2
    np.testing.assert_allclose(grouped.get_size_inches(), baseline.get_size_inches())
    for actual, expected in zip(grouped.axes, baseline.axes, strict=True):
        np.testing.assert_allclose(actual.get_position().bounds, expected.get_position().bounds)
    actual, expected = grouped.axes[0], baseline.axes[0]
    assert not actual.child_axes and not actual.lines
    np.testing.assert_array_equal(actual.images[0].get_array(), expected.images[0].get_array())
    assert actual.images[0].get_clim() == expected.images[0].get_clim()
    assert [tick.get_text() for tick in actual.get_xticklabels()] == list("cab")
    assert [(text.get_position(), text.get_text()) for text in actual.texts] == [
        (text.get_position(), text.get_text()) for text in expected.texts
    ]


@pytest.mark.parametrize("col_labels", [None, list("abcdefgh")])
def test_group_labels_are_independent_of_hidden_column_labels(col_labels):
    fig = plot_heatmap(
        np.zeros((2, 8)),
        col_labels=col_labels,
        max_tick_labels=3,
        column_groups=[("late name", 0, 2), ("early name", 4, 8)],
        group_xlabel="Cell families",
        group_label_rotation=35,
        colorbar=False,
    )
    ax = fig.axes[0]
    assert not len(ax.get_xticks())
    top = ax.child_axes[0]
    assert top.get_xlabel() == "Cell families"
    assert [tick.get_text() for tick in top.get_xticklabels()] == ["late name", "early name"]
    assert [tick.get_rotation() for tick in top.get_xticklabels()] == [35, 35]
    np.testing.assert_allclose(top.get_xticks(), [0.5, 5.5])


def test_grouped_heatmap_reuses_caller_axes_without_relayout_or_resize():
    fig, axes = plt.subplots(1, 2, figsize=(8, 5))
    fig.subplots_adjust(left=0.17, right=0.91, bottom=0.21, top=0.68, wspace=0.4)
    positions = [ax.get_position().bounds for ax in axes]
    size = fig.get_size_inches().copy()
    sibling_line = axes[1].plot([0, 1], [3, 4])[0]
    result = plot_heatmap(
        np.arange(12).reshape(2, 6),
        column_groups=[("one", 0, 2), ("two", 2, 6)],
        group_xlabel="Groups",
        ax=axes[0],
        figsize=(1, 1),
        colorbar=False,
    )
    fig.canvas.draw()
    assert result is fig
    assert fig.axes == list(axes)
    np.testing.assert_allclose(fig.get_size_inches(), size)
    for ax, position in zip(axes, positions, strict=True):
        np.testing.assert_allclose(ax.get_position().bounds, position)
    assert len(axes[0].images) == 1 and len(axes[0].child_axes) == 1
    assert list(axes[1].lines) == [sibling_line]


@pytest.mark.parametrize("rotation", [0, 45, 90])
def test_group_labels_axis_label_and_title_fit_canvas_without_overlap(rotation):
    fig = plot_heatmap(
        np.arange(24).reshape(3, 8),
        column_groups=[("Excitatory family", 0, 4), ("Inhibitory family", 4, 8)],
        group_xlabel="Cell type groups",
        group_label_rotation=rotation,
        title="Grouped regulatory activity",
        figsize=(7.2, 4.8),
        colorbar=True,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    top = ax.child_axes[0]
    # The publication style uses a left title; do not accidentally check the empty centre title.
    title = next(
        text
        for text in ax.get_children()
        if isinstance(text, mpl.text.Text) and text.get_text() == "Grouped regulatory activity"
    )
    assert title.get_text() == "Grouped regulatory activity"
    decorations = [*top.get_xticklabels(), top.xaxis.label, title]
    boxes = [text.get_window_extent(renderer) for text in decorations]
    for box in boxes:
        assert box.x0 >= -1e-6 and box.y0 >= -1e-6
        assert box.x1 <= fig.bbox.width + 1e-6 and box.y1 <= fig.bbox.height + 1e-6
    for index, box in enumerate(boxes):
        for other in boxes[index + 1 :]:
            assert not box.overlaps(other)


def test_grouped_heatmap_restores_rc_on_success_and_validation_error():
    with mpl.rc_context({"font.size": 17, "axes.labelsize": 15}):
        before = dict(mpl.rcParams)
        plot_heatmap(np.zeros((2, 4)), column_groups=[("group", 0, 4)], colorbar=False)
        assert dict(mpl.rcParams) == before
        with pytest.raises(ValueError, match="column_groups"):
            plot_heatmap(np.zeros((2, 4)), column_groups=[("bad", 0, 0)])
        assert dict(mpl.rcParams) == before


def test_colorbar_extends_only_where_values_exceed_the_limits():
    values = np.array([[-0.4, 0.5], [0.9, np.nan]])
    below = plot_heatmap(values, vmin=0.0, vmax=1.0)
    assert below.axes[0].images[0].colorbar.extend == "min"  # nothing reaches the top of the scale
    both = plot_heatmap(values, vmin=0.0, vmax=0.8)
    assert both.axes[0].images[0].colorbar.extend == "both"
    inside = plot_heatmap(values, vmin=-1.0, vmax=1.0)
    assert inside.axes[0].images[0].colorbar.extend == "neither"  # the missing cell is grey, not clipped

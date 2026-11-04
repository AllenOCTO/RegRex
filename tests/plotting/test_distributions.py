"""Prepared distributions: values, artist geometry, optional summaries and state isolation."""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_rgba

from regrex.plotting import PlotBudgetWarning, plot_distributions
from regrex.plotting.palettes import ordered_colors


@pytest.fixture(autouse=True)
def close_created_figures():
    """Also clean up figures allocated before an exception or failed assertion."""
    existing = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


def point_collections(ax):
    return [artist for artist in ax.collections if isinstance(artist, PathCollection)]


def line_segments(ax):
    """Read summary marks in data coordinates, excluding violin bodies and point overlays."""
    return [
        segment
        for artist in ax.collections
        if isinstance(artist, LineCollection) and artist.get_visible()
        for segment in artist.get_segments()
    ]


@pytest.mark.parametrize("kind", ["box", "violin"])
@pytest.mark.parametrize("custom_colors", [False, True])
def test_ordered_groups_keep_empty_slots_colours_and_all_unsorted_points(kind, custom_colors):
    groups = [np.array([8.0, 1.0, 4.0, 2.0]), np.array([]), np.array([30.0, 10.0, 20.0])]
    originals = [group.copy() for group in groups]
    for group in groups:
        group.setflags(write=False)
    labels = ["zeta (n=4)", "missing (n=0)", "alpha (n=3)"]
    colors = ["#123456", "#abcdef", "#b03060"] if custom_colors else None
    expected_colors = colors if custom_colors else list(ordered_colors(labels).values())
    fig = plot_distributions(
        groups,
        labels,
        kind=kind,
        colors=colors,
        points=True,
        jitter=0,
        width=0.8,
        alpha=0.35,
        point_color="#cc3300",
        point_size=13,
        point_alpha=0.7,
        label_rotation=30,
        xlabel="Groups",
        ylabel="Activity",
        title="Prepared values",
    )
    ax = fig.axes[0]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == labels
    assert [tick.get_rotation() for tick in ax.get_xticklabels()] == [30] * 3
    np.testing.assert_array_equal(ax.get_xticks(), [1, 2, 3])
    np.testing.assert_allclose(ax.get_xlim(), [0.5, 3.5])
    assert ax.get_xlabel() == "Groups" and ax.get_ylabel() == "Activity"
    assert ax.get_title(loc="left") == "Prepared values"
    overlays = point_collections(ax)
    assert len(overlays) == 2
    for overlay, position, original in zip(overlays, [1, 3], [originals[0], originals[2]], strict=True):
        np.testing.assert_array_equal(overlay.get_offsets()[:, 0], np.full(original.size, position))
        np.testing.assert_array_equal(overlay.get_offsets()[:, 1], original)
        np.testing.assert_allclose(overlay.get_sizes(), [13])
        np.testing.assert_allclose(overlay.get_facecolors(), [to_rgba("#cc3300", 0.7)])
    bodies = (
        list(ax.patches)
        if kind == "box"
        else [artist for artist in ax.collections if isinstance(artist, PolyCollection)]
    )
    assert len(bodies) == 2
    for body, position, color in zip(bodies, [1, 3], [expected_colors[0], expected_colors[2]], strict=True):
        np.testing.assert_allclose(np.asarray(body.get_facecolor()).reshape(-1, 4), [to_rgba(color, 0.35)])
        vertices = body.get_path().vertices if kind == "box" else body.get_paths()[0].vertices
        np.testing.assert_allclose([vertices[:, 0].min(), vertices[:, 0].max()], [position - 0.4, position + 0.4])
    for group, original in zip(groups, originals, strict=True):
        np.testing.assert_array_equal(group, original)
        assert not group.flags.writeable


@pytest.mark.parametrize("kind", ["box", "violin"])
def test_all_empty_groups_retain_their_labelled_slots_without_artists(kind):
    fig = plot_distributions([np.array([]), np.array([])], ["second", "first"], kind=kind, points=True)
    ax = fig.axes[0]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["second", "first"]
    np.testing.assert_array_equal(ax.get_xticks(), [1, 2])
    assert ax.get_xlim() == (0.5, 2.5)
    assert not ax.patches and not ax.lines and not ax.collections


@pytest.mark.parametrize("kind", ["box", "violin"])
@pytest.mark.parametrize(
    ("values", "labels", "message"),
    [
        ([], [], "at least one group"),
        ([np.ones(2)], [], "one label per group"),
        ([np.ones(2)], ["a", "b"], "one label per group"),
        ([np.array(1.0)], ["scalar"], "1-D"),
        ([np.ones((2, 2))], ["matrix"], "1-D"),
        ([np.empty((0, 2))], ["empty matrix"], "1-D"),
    ],
)
def test_distribution_group_and_label_validation(kind, values, labels, message):
    with pytest.raises(ValueError, match=message):
        plot_distributions(values, labels, kind=kind)


def test_distribution_labels_are_required():
    with pytest.raises(TypeError, match="labels"):
        plot_distributions([np.arange(3.0)])


@pytest.mark.parametrize("kind", ["box", "violin"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_groups_are_rejected_not_filtered_before_any_drawing(kind, bad_value):
    fig, ax = plt.subplots()
    groups = [np.array([1.0, 2.0]), np.array([3.0, bad_value, 4.0])]
    originals = [group.copy() for group in groups]
    with pytest.raises(ValueError, match="finite"):
        plot_distributions(groups, ["valid", "invalid"], kind=kind, points=True, ax=ax)
    assert not ax.patches and not ax.lines and not ax.collections
    for group, original in zip(groups, originals, strict=True):
        np.testing.assert_array_equal(group, original)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kind": "density"}, "kind"),
        ({"colors": []}, "colors"),
        ({"colors": ["red", "blue"]}, "colors"),
        ({"jitter": -0.1}, "jitter"),
        ({"jitter": np.nan}, "jitter"),
        ({"jitter": np.inf}, "jitter"),
        ({"width": 0}, "width"),
        ({"width": -0.1}, "width"),
        ({"width": 1.1}, "width"),
        ({"width": np.nan}, "width"),
        ({"width": np.inf}, "width"),
        ({"alpha": -0.1}, "alpha"),
        ({"alpha": 1.1}, "alpha"),
        ({"alpha": np.nan}, "alpha"),
        ({"point_alpha": -0.1}, "point_alpha"),
        ({"point_alpha": 1.1}, "point_alpha"),
        ({"point_alpha": np.nan}, "point_alpha"),
        ({"point_size": -1}, "point_size"),
        ({"point_size": np.inf}, "point_size"),
        ({"point_size": np.nan}, "point_size"),
    ],
)
def test_distribution_options_are_validated(options, message):
    with pytest.raises(ValueError, match=message):
        plot_distributions([np.arange(3.0)], ["group"], **options)


@pytest.mark.parametrize("showmedians", [False, True])
@pytest.mark.parametrize("showmeans", [False, True])
@pytest.mark.parametrize("showextrema", [False, True])
def test_violin_summary_segments_show_actual_medians_means_and_extrema(showmedians, showmeans, showextrema):
    values = np.array([0.0, 1.0, 2.0, 3.0, 9.0])
    fig = plot_distributions(
        [values],
        ["group"],
        kind="violin",
        width=0.8,
        showmedians=showmedians,
        showmeans=showmeans,
        showextrema=showextrema,
    )
    ax = fig.axes[0]
    bodies = [artist for artist in ax.collections if isinstance(artist, PolyCollection)]
    assert len(bodies) == 1
    vertices = bodies[0].get_paths()[0].vertices
    np.testing.assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [0, 9])
    expected = []
    if showmedians:
        expected.append([[0.8, 2], [1.2, 2]])
    if showmeans:
        expected.append([[0.8, 3], [1.2, 3]])
    if showextrema:
        expected.extend([[[0.8, 0], [1.2, 0]], [[0.8, 9], [1.2, 9]], [[1, 0], [1, 9]]])
    actual = line_segments(ax)
    assert len(actual) == len(expected)
    for segment in expected:
        assert sum(np.allclose(candidate, segment) for candidate in actual) == 1
    assert not point_collections(ax)


@pytest.mark.parametrize("summaries", [False, True])
def test_singleton_and_constant_violins_are_horizontal_marks_at_the_supplied_values(summaries):
    fig = plot_distributions(
        [np.array([7.0]), np.array([]), np.full(4, -2.0)],
        ["singleton", "empty", "constant"],
        kind="violin",
        width=0.6,
        colors=["#123456", "#ffffff", "#abcdef"],
        showmedians=summaries,
        showmeans=summaries,
        showextrema=summaries,
    )
    ax = fig.axes[0]
    assert not any(isinstance(artist, PolyCollection) for artist in ax.collections)
    np.testing.assert_allclose(line_segments(ax), [[[0.7, 7], [1.3, 7]], [[2.7, -2], [3.3, -2]]])
    marks = [artist for artist in ax.collections if isinstance(artist, LineCollection)]
    for mark, color in zip(marks, ["#123456", "#abcdef"], strict=True):
        np.testing.assert_allclose(mark.get_colors(), [to_rgba(color)])


@pytest.mark.parametrize("showmedians", [False, True])
@pytest.mark.parametrize("showmeans", [False, True])
@pytest.mark.parametrize("showextrema", [False, True])
@pytest.mark.parametrize("showfliers", [False, True])
def test_box_summary_geometry_and_full_point_overlay_are_independent(showmedians, showmeans, showextrema, showfliers):
    values = np.array([0.0, 1.0, 2.0, 3.0, 100.0])
    fig = plot_distributions(
        [values],
        ["group"],
        width=0.8,
        points=True,
        jitter=0,
        showmedians=showmedians,
        showmeans=showmeans,
        showextrema=showextrema,
        showfliers=showfliers,
    )
    ax = fig.axes[0]
    assert len(ax.patches) == 1
    vertices = ax.patches[0].get_path().vertices
    np.testing.assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [1, 3])
    visible = [line for line in ax.lines if line.get_visible()]
    medians = [line for line in visible if np.array_equal(line.get_ydata(), [2, 2])]
    assert len(medians) == int(showmedians)
    if showmedians:
        np.testing.assert_allclose(medians[0].get_xdata(), [0.6, 1.4])
    means = [line for line in visible if line.get_marker() == "^"]
    assert len(means) == int(showmeans)
    if showmeans:
        np.testing.assert_allclose(means[0].get_xydata(), [[1, 21.2]])
    fliers = [line for line in visible if line.get_marker() == "o"]
    assert len(fliers) == int(showfliers)
    if showfliers:
        np.testing.assert_allclose(fliers[0].get_xydata(), [[1, 100]])
    whiskers_and_caps = [
        line for line in visible if len(line.get_ydata()) == 2 and not np.array_equal(line.get_ydata(), [2, 2])
    ]
    expected = [[[1, 1], [1, 0]], [[1, 3], [1, 3]], [[0.8, 0], [1.2, 0]], [[0.8, 3], [1.2, 3]]]
    assert len(whiskers_and_caps) == (4 if showextrema else 0)
    if showextrema:
        for segment in expected:
            assert sum(np.allclose(line.get_xydata(), segment) for line in whiskers_and_caps) == 1
    overlays = point_collections(ax)
    assert len(overlays) == 1
    np.testing.assert_array_equal(overlays[0].get_offsets()[:, 1], values)


def test_singleton_and_constant_boxes_use_matplotlib_degenerate_geometry():
    groups = [np.array([7.0]), np.full(4, -2.0)]
    fig = plot_distributions([groups[0], np.array([]), groups[1]], ["single", "empty", "constant"], width=0.6)
    ax = fig.axes[0]
    reference_fig, reference_ax = plt.subplots()
    reference = reference_ax.boxplot(groups, positions=[1, 3], widths=0.6, manage_ticks=False, patch_artist=True)
    assert len(ax.patches) == 2
    for actual, expected, position, value in zip(ax.patches, reference["boxes"], [1, 3], [7, -2], strict=True):
        vertices = actual.get_path().vertices
        np.testing.assert_allclose(vertices, expected.get_path().vertices)
        np.testing.assert_allclose(vertices[:, 1], value)
        np.testing.assert_allclose([vertices[:, 0].min(), vertices[:, 0].max()], [position - 0.3, position + 0.3])
    assert len(ax.lines) == len(reference_ax.lines)
    for actual, expected in zip(ax.lines, reference_ax.lines, strict=True):
        np.testing.assert_allclose(actual.get_xydata(), expected.get_xydata())
    assert not point_collections(ax)
    plt.close(reference_fig)


def test_violin_summaries_use_explicit_group_palette_not_axes_color_cycle():
    colors = ["#123456", "#123456", "#b03060"]
    fig = plot_distributions([np.arange(4.0)] * 3, ["a", "b", "c"], kind="violin", colors=colors, showmeans=True)
    for index, color in enumerate(colors):
        summaries = [artist for artist in fig.axes[0].collections if isinstance(artist, LineCollection)][
            index * 5 : (index + 1) * 5
        ]
        assert len(summaries) == 5
        for summary in summaries:
            np.testing.assert_allclose(summary.get_colors(), [to_rgba(color)])


@pytest.mark.parametrize("kind", ["box", "violin"])
def test_jitter_is_seeded_local_bounded_reproducible_and_preserves_input_order(kind):
    groups = [np.array([9.0, 1.0, 8.0, 2.0]), np.array([]), np.array([6.0, 3.0, 5.0, 4.0])]
    originals = [group.copy() for group in groups]
    # Preserve the ambient state even if a regression accidentally mutates it.
    state = np.random.get_state()
    try:
        snapshots = []
        for seed in [37, 37, 91]:
            fig = plot_distributions(groups, ["z", "empty", "a"], kind=kind, points=True, jitter=0.2, seed=seed)
            snapshots.append([artist.get_offsets().copy() for artist in point_collections(fig.axes[0])])
            after = np.random.get_state()
            assert after[0] == state[0] and after[2:] == state[2:]
            np.testing.assert_array_equal(after[1], state[1])
        expected_rng = np.random.default_rng(37)
        for index, (position, values) in enumerate(zip([1, 3], [groups[0], groups[2]], strict=True)):
            first, repeat, other_seed = [snapshot[index] for snapshot in snapshots]
            np.testing.assert_array_equal(first, repeat)
            assert not np.array_equal(first[:, 0], other_seed[:, 0])
            np.testing.assert_allclose(first[:, 0], position + expected_rng.uniform(-0.2, 0.2, values.size))
            assert np.all(np.abs(first[:, 0] - position) <= 0.2)
            for snapshot in [first, repeat, other_seed]:
                np.testing.assert_array_equal(snapshot[:, 1], values)
    finally:
        np.random.set_state(state)
    for group, original in zip(groups, originals, strict=True):
        np.testing.assert_array_equal(group, original)


@pytest.mark.parametrize("kind", ["box", "violin"])
def test_distribution_reuses_caller_axes_without_resize_relayout_or_sibling_changes(kind):
    with mpl.rc_context({"axes.labelsize": 14}):
        fig, axes = plt.subplots(1, 2, figsize=(9, 5))
        fig.subplots_adjust(left=0.2, right=0.9, bottom=0.25, top=0.8, wspace=0.5)
        positions = [ax.get_position().bounds for ax in axes]
        size = fig.get_size_inches().copy()
        sibling_line = axes[1].plot([0, 1], [8, 9])[0]
        before = dict(mpl.rcParams)
        result = plot_distributions([np.arange(4.0)], ["group"], kind=kind, ax=axes[0], figsize=(1, 1), xlabel="x")
        fig.canvas.draw()
        assert dict(mpl.rcParams) == before
        assert result is fig and fig.axes == list(axes)
        np.testing.assert_allclose(fig.get_size_inches(), size)
        for ax, position in zip(axes, positions, strict=True):
            np.testing.assert_allclose(ax.get_position().bounds, position)
        assert list(axes[1].lines) == [sibling_line]
        assert axes[0].xaxis.label.get_fontsize() == 14


@pytest.mark.parametrize("kind", ["box", "violin"])
def test_distribution_restores_rc_on_success_validation_and_drawing_error(kind):
    with mpl.rc_context({"font.size": 17, "axes.labelsize": 15, "axes.spines.top": True}):
        before = dict(mpl.rcParams)
        fig = plot_distributions([np.arange(4.0)], ["group"], kind=kind)
        fig.canvas.draw()
        assert dict(mpl.rcParams) == before
        with pytest.raises(ValueError, match="finite"):
            plot_distributions([np.array([np.nan])], ["invalid"], kind=kind)
        assert dict(mpl.rcParams) == before
        # A bad artist colour raises after figure creation, exercising context unwinding too.
        with pytest.raises(ValueError, match="color|Color|RGBA"):
            plot_distributions([np.arange(4.0)], ["group"], kind=kind, colors=["not-a-colour"])
        assert dict(mpl.rcParams) == before


@pytest.mark.parametrize("kind", ["box", "violin"])
@pytest.mark.parametrize(("points", "budget", "warns"), [(False, 1, False), (True, 5, False), (True, 4, True)])
def test_overlay_budget_counts_all_groups_warns_only_above_limit_and_never_samples(kind, points, budget, warns):
    groups = [np.array([8.0, 2.0]), np.array([]), np.array([9.0, 1.0, 4.0])]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PlotBudgetWarning)
        fig = plot_distributions(groups, ["first", "empty", "last"], kind=kind, points=points, max_points=budget)
    budget_warnings = [warning for warning in caught if issubclass(warning.category, PlotBudgetWarning)]
    assert len(budget_warnings) == int(warns)
    if warns:
        assert "distribution overlay" in str(budget_warnings[0].message)
    overlays = point_collections(fig.axes[0])
    assert len(overlays) == (2 if points else 0)
    if points:
        np.testing.assert_array_equal(
            np.concatenate([artist.get_offsets()[:, 1] for artist in overlays]), [8, 2, 9, 1, 4]
        )

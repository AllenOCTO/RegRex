"""Stacked genomic tracks and the training callback wrapper."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from regrex.plotting import CATEGORY_COLORS, SIGNAL_COLORS, PlotBudgetWarning, create_track_plot, plot_tracks


@pytest.fixture()
def profiles():
    rng = np.random.default_rng(3)
    values = rng.gamma(2.0, 1.0, size=(20, 3))
    values[:, 2] *= 4  # one dominant track
    return values


def _fill_vertices(collection):
    (path,) = collection.get_paths()
    return path.vertices


def _step(ax, index=0):
    """The *index*-th stairs patch of a step-drawn row: (edges, values)."""
    patch = [p for p in ax.patches if hasattr(p, "get_data")][index]
    values, edges, _ = patch.get_data()
    return np.asarray(edges), np.asarray(values)


def test_plot_tracks_draws_one_row_per_track_with_given_coordinates(profiles):
    x = 7_000_000 + np.arange(20) * 128.0
    fig, axes = plot_tracks(profiles, ["b", "a", "c"], x=x, xlabel="chr2 (bp)")
    assert len(axes) == 3 and all(ax.figure is fig for ax in axes)
    for ax, label, color in zip(axes, ["b", "a", "c"], CATEGORY_COLORS[:3], strict=True):
        assert ax.get_ylabel() == label
        assert to_hex(ax.yaxis.label.get_color()) == color
        edges, values = _step(ax)
        np.testing.assert_allclose(values, profiles[:, ["b", "a", "c"].index(label)])
        assert edges[0] == pytest.approx(x[0] - 64) and edges[-1] == pytest.approx(x[-1] + 64)  # full outer bins
        np.testing.assert_allclose(ax.get_xlim(), (edges[0], edges[-1]))
    top = profiles.max() * 1.05
    assert all(ax.get_ylim()[1] == pytest.approx(top) for ax in axes)
    fig.canvas.draw()
    assert "," in axes[-1].get_xticklabels()[1].get_text()  # genomic coordinates, no 1e6 offset
    assert axes[-1].get_xlabel() == "chr2 (bp)"
    plt.close(fig)


def test_plot_tracks_values_match_input_and_per_row_scaling(profiles):
    fig, axes = plot_tracks(profiles, ["x", "y", "z"], share_y=False, step=False)
    vertices = _fill_vertices(axes[1].collections[0])
    upper = vertices[(vertices[:, 1] != 0)]  # the filled upper edge
    np.testing.assert_allclose(sorted(upper[:, 1])[-5:], sorted(profiles[:, 1])[-5:])
    assert axes[1].get_ylim()[1] == pytest.approx(profiles[:, 1].max() * 1.05)
    assert axes[2].get_ylim()[1] > axes[1].get_ylim()[1]
    plt.close(fig)


def test_reference_underlay_highlight_and_supplied_axes(profiles):
    outer, outer_axes = plt.subplots(3, 1)
    fig, axes = plot_tracks(
        profiles,
        ["a", "b", "c"],
        reference=profiles * 0.5,
        highlight=[(3, 5)],
        highlight_labels=["win"],
        axes=outer_axes,
        reference_label="target",
    )
    assert fig is outer and list(axes) == list(outer_axes)
    assert len([p for p in axes[0].patches if hasattr(p, "get_data")]) == 2  # reference + profile
    assert to_hex(_step_patches(axes[0])[0].get_facecolor()[:3]) == SIGNAL_COLORS["observed"]
    np.testing.assert_allclose(_step(axes[0], 0)[1], profiles[:, 0] * 0.5)
    spans = [p for p in axes[1].patches if not hasattr(p, "get_data")]  # highlight spans, not the step fills
    assert (spans[0].get_x(), spans[0].get_width()) == (3, 2)
    assert [t.get_text() for t in axes[0].texts] == ["win"] and len(axes[1].texts) == 0
    assert axes[-1].get_legend().get_texts()[0].get_text() == "target"  # one key, under the bottom row
    plt.close(outer)


def _step_patches(ax):
    return [p for p in ax.patches if hasattr(p, "get_data")]


def test_limits_cover_reference_and_signed_values_per_share_mode():
    profiles = np.array([[1.0, -1.0], [2.0, -2.0], [2.0, 0.5]])
    reference = np.array([[20.0, 0.0], [1.0, -21.0], [0.0, 0.0]])
    fig, axes = plot_tracks(profiles, ["a", "b"], reference=reference, share_y=False)
    assert axes[0].get_ylim() == pytest.approx((0.0, 21.0))  # reference peak of 20 stays visible
    assert axes[1].get_ylim() == pytest.approx((-21.0 * 1.05, 0.5 * 1.05))
    plt.close(fig)
    fig, axes = plot_tracks(profiles, ["a", "b"], reference=reference, share_y=True)
    assert all(ax.get_ylim() == pytest.approx((-21.0 * 1.05, 21.0)) for ax in axes)  # both bounds shared
    plt.close(fig)


def test_single_bin_is_drawn_one_bin_wide():
    fig, axes = plot_tracks(np.array([[3.0]]), ["one"])
    edges, values = _step(axes[0])
    np.testing.assert_allclose(edges, [-0.5, 0.5])
    np.testing.assert_allclose(values, [3.0])
    plt.close(fig)
    fig, axes = plot_tracks(np.array([[3.0]]), ["one"], x=np.array([1000.0]), bin_width=128)
    np.testing.assert_allclose(_step(axes[0])[0], [936.0, 1064.0])
    plt.close(fig)


def _intervals(ax):
    """Sorted ``(left, right, values)`` of every stairs patch on *ax*."""
    out = []
    for patch in _step_patches(ax):
        values, edges, _ = patch.get_data()
        out.append((float(edges[0]), float(edges[-1]), list(np.asarray(values))))
    return sorted(out)


@pytest.mark.parametrize("target_first", [True, False])
def test_shared_axes_cover_both_windows_in_either_drawing_order(target_first):
    target_x, prediction_x = np.arange(16, 1024, 32), np.arange(272, 768, 32)  # [0, 1024] and [256, 768]
    target, prediction = np.full((32, 1), 8.0), np.ones((16, 1))
    fig, axes = plt.subplots(2, 1, sharex=True)
    calls = [(target, target_x, axes[0]), (prediction, prediction_x, axes[1])]
    for values, x, ax in calls if target_first else calls[::-1]:
        plot_tracks(values, ["row"], x=x, axes=[ax])
    assert axes[0].get_xlim() == axes[1].get_xlim() == (0, 1024)
    plt.close(fig)


def test_same_axes_grow_to_both_windows_and_caller_limits_win():
    target_x, prediction_x = np.arange(16, 1024, 32), np.arange(272, 768, 32)
    target, prediction = np.full((32, 1), 8.0), np.ones((16, 1))
    fig, ax = plt.subplots()
    plot_tracks(prediction, ["p"], x=prediction_x, axes=[ax])
    plot_tracks(target, ["t"], x=target_x, axes=[ax])
    assert ax.get_xlim() == (0, 1024)
    assert ax.get_ylim()[1] >= 8.0  # the taller first-drawn signal is still in view
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.set_xlim(100, 900)
    plot_tracks(target, ["t"], x=target_x, axes=[ax])
    assert ax.get_xlim() == (100, 900)
    plt.close(fig)

    fig, axes = plot_tracks(prediction, ["p"], x=prediction_x)  # standalone: exactly its own window
    assert axes[0].get_xlim() == (256, 768)
    plt.close(fig)


def test_caller_fixed_limits_survive_every_row_and_later_overlays():
    target_x, prediction_x = np.arange(16, 1024, 32), np.arange(272, 768, 32)
    target, prediction = np.full((32, 1), 8.0), np.ones((16, 1))

    fig, axes = plt.subplots(2, 1, sharex=True)
    axes[0].set_xlim(100, 900)  # fixed before any row is drawn
    plot_tracks(prediction, ["p"], x=prediction_x, axes=[axes[0]])
    plot_tracks(target, ["t"], x=target_x, axes=[axes[1]])  # the wider second row must not widen the view
    assert axes[0].get_xlim() == axes[1].get_xlim() == (100, 900)
    plt.close(fig)

    fig, ax = plt.subplots()
    plot_tracks(prediction, ["p"], x=prediction_x, axes=[ax])
    ax.set_xlim(400, 600)  # zoom between calls
    ax.set_ylim(0, 2)
    plot_tracks(target, ["t"], x=target_x, axes=[ax])
    assert ax.get_xlim() == (400, 600) and ax.get_ylim() == (0, 2)
    plt.close(fig)


def test_explicit_bin_width_draws_the_actual_intervals_and_keeps_the_gap():
    fig, axes = plot_tracks(np.array([[1.0], [2.0]]), ["a"], x=np.array([1000.0, 2000.0]), bin_width=128)
    assert _intervals(axes[0]) == [(936.0, 1064.0, [1.0]), (1936.0, 2064.0, [2.0])]
    assert axes[0].get_xlim() == (936.0, 2064.0)
    plt.close(fig)

    fig, axes = plot_tracks(np.array([[3.0]]), ["a"], x=np.array([1000.0]), bin_width=128)
    assert _intervals(axes[0]) == [(936.0, 1064.0, [3.0])]
    plt.close(fig)

    values = np.arange(4, dtype=float)[:, None]
    fig, axes = plot_tracks(values, ["a"], x=np.arange(64, 512, 128, dtype=float), bin_width=128)
    assert _intervals(axes[0]) == [(0.0, 512.0, [0.0, 1.0, 2.0, 3.0])]  # one contiguous run
    np.testing.assert_allclose(_step(axes[0])[0], [0, 128, 256, 384, 512])
    plt.close(fig)

    with pytest.raises(ValueError, match="overlap"):
        plot_tracks(np.ones((2, 1)), ["a"], x=np.array([1000.0, 1100.0]), bin_width=128)


def test_plot_tracks_validates_shapes_and_budget(profiles):
    with pytest.raises(ValueError, match="labels"):
        plot_tracks(profiles, ["a"])
    with pytest.raises(ValueError, match="reference"):
        plot_tracks(profiles, ["a", "b", "c"], reference=profiles[:5])
    with pytest.raises(ValueError, match="x must"):
        plot_tracks(profiles, ["a", "b", "c"], x=np.arange(3))
    with pytest.raises(ValueError, match="axes"):
        plot_tracks(profiles, ["a", "b", "c"], axes=plt.subplots(2, 1)[1])
    plt.close("all")
    with pytest.warns(PlotBudgetWarning):
        fig, _ = plot_tracks(profiles, ["a", "b", "c"], max_points=10)
    plt.close(fig)


def test_many_tracks_share_the_prediction_colour(profiles):
    wide = np.tile(profiles, (1, 4))  # 12 tracks
    fig, axes = plot_tracks(wide, [f"t{i}" for i in range(12)])
    assert {to_hex(ax.yaxis.label.get_color()) for ax in axes} == {SIGNAL_COLORS["predicted"]}
    plt.close(fig)


class TestCreateTrackPlot:
    def test_one_row_per_cell_type_with_target_underlay(self):
        output = np.random.default_rng(0).random((50, 3))
        target = np.random.default_rng(1).random((50, 3))
        fig = create_track_plot(output, target, ["Cell_a", "Cell_b", "Cell_c"], sample_idx=2, title_prefix="human")
        assert fig._suptitle.get_text() == "human - Sample 2"
        rows = [ax for ax in fig.axes if ax.get_ylabel()]
        assert [ax.get_ylabel() for ax in rows] == ["Cell a", "Cell b", "Cell c"]
        assert all(len(_step_patches(ax)) == 2 for ax in rows)
        shared = max(output.max(), target.max()) * 1.05
        assert all(ax.get_ylim()[1] == pytest.approx(shared) for ax in rows)
        plt.close(fig)

    def test_excluded_bins_are_blank_and_do_not_set_limits(self):
        """An excluded bin may hold Inf or NaN; it must neither break nor stretch the axes."""
        output = np.ones((8, 2))
        target = np.ones((8, 2))
        target[2, 0] = np.inf
        target[5, 1] = np.nan
        mask = np.ones((8, 2), dtype=bool)
        mask[2, 0] = False
        mask[5, 1] = False
        fig = create_track_plot(output, target, ["a", "b"], mask=mask)
        for ax in fig.axes:
            low, high = ax.get_ylim()
            assert np.isfinite([low, high]).all() and high <= 1.1 + 1e-6
        plt.close(fig)

        with pytest.raises(ValueError, match="mask shape"):
            create_track_plot(output, target, ["a", "b"], mask=mask[:4])

    def test_empty_celltype_names_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            create_track_plot(np.zeros((10, 0)), np.zeros((10, 0)), [])

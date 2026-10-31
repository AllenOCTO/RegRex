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


def test_plot_tracks_draws_one_row_per_track_with_given_coordinates(profiles):
    x = 7_000_000 + np.arange(20) * 128.0
    fig, axes = plot_tracks(profiles, ["b", "a", "c"], x=x, xlabel="chr2 (bp)")
    assert len(axes) == 3 and all(ax.figure is fig for ax in axes)
    for ax, label, color in zip(axes, ["b", "a", "c"], CATEGORY_COLORS[:3], strict=True):
        assert ax.get_ylabel() == label
        assert to_hex(ax.yaxis.label.get_color()) == color
        vertices = _fill_vertices(ax.collections[0])
        assert vertices[:, 0].min() == pytest.approx(x[0]) and vertices[:, 0].max() == pytest.approx(x[-1])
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
    assert len(axes[0].collections) == 2  # reference + profile
    assert to_hex(axes[0].collections[0].get_facecolor()[0][:3]) == SIGNAL_COLORS["observed"]
    spans = list(axes[1].patches)
    assert (spans[0].get_x(), spans[0].get_width()) == (3, 2)
    assert [t.get_text() for t in axes[0].texts] == ["win"] and len(axes[1].texts) == 0
    assert axes[-1].get_legend().get_texts()[0].get_text() == "target"  # one key, under the bottom row
    plt.close(outer)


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
        assert all(len(ax.collections) == 2 for ax in rows)
        shared = max(output.max(), target.max()) * 1.05
        assert all(ax.get_ylim()[1] == pytest.approx(shared) for ax in rows)
        plt.close(fig)

    def test_empty_celltype_names_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            create_track_plot(np.zeros((10, 0)), np.zeros((10, 0)), [])
